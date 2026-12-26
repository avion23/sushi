//! Engine-neutral Dyadic-Compensated Sparse RoPE & Absorbed-MLA KV-Cache math and carry-tree (v2).
//!
//! Pure host-testable Zig (zero Metal/arch imports):
//! - Step 1: exact partition `(n_t, b_t, s_t)` conserving `|H_t| + b_t * B == t + 1`.
//! - Step 2: self-inverse `fwht32InPlace`, affine `Q_4`/`Q_8`, interleaved tail RoPE.
//! - Step 3: C^1 lag compression `psiLag`, `phaseWidth`, Dirichlet damping `(alpha_m, beta_m)`.
//! - Step 4: SO(2)-invariant interleaved coordinate variance `so2VarianceInterleaved`.
//! - Step 5: `SharedKvTree` (H_kv = 1, FP32 vector sums + i64 counts/positions, open partial leaf)
//!   with zero-DRAM subtraction `M_t (-) P_t` conserving 100% of unselected rows.
//! - Step 6: Pade-saturated 2nd-order cumulant `padeDelta` and exact `R(t - delta) D(w)` alignment
//!   for architectures that apply inverse RoPE `R(-t)` to attention output on tail RoPE dims.
const std = @import("std");

pub const two_pi: f64 = 2.0 * std.math.pi;
pub const eps_scale: f32 = 1e-8;
pub const max_tree_nodes: usize = 24;

pub const Config = struct {
    enabled: bool = false,
    block_size: usize = 64,
    l_ctx: usize = 1_048_576,
    l_knee: usize = 786_432,
    l_cap: f32 = 1_048_575.0,
    gain: f32 = 1.0,
    delta_max: f32 = 3.0,
    gamma: f32 = 2.8840315, // sqrt(2 * ln(64))

    pub fn init(l_ctx: usize, block_size: usize, knee_frac: f32, gain: f32, delta_max: f32) Config {
        const eff_ctx = @max(@as(usize, 2), l_ctx);
        const eff_blk: usize = if (block_size >= 2 and (block_size & (block_size - 1)) == 0) block_size else 64;
        const frac = std.math.clamp(knee_frac, 0.1, 0.99);
        const raw_knee: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(eff_ctx)) * frac));
        const eff_knee = @min(raw_knee, eff_ctx - 2);
        const eff_cap: f32 = @floatFromInt(eff_ctx - 1);
        const eff_gain = @max(0.0, gain);
        const eff_dmax = @max(1e-4, delta_max);
        const eff_gamma: f32 = @floatCast(@sqrt(2.0 * @log(@as(f64, @floatFromInt(eff_blk)))));
        return .{
            .enabled = true,
            .block_size = eff_blk,
            .l_ctx = eff_ctx,
            .l_knee = eff_knee,
            .l_cap = eff_cap,
            .gain = eff_gain,
            .delta_max = eff_dmax,
            .gamma = eff_gamma,
        };
    }

    pub fn fromEnvPrefix(l_ctx: usize, env_prefix: EnvNames) Config {
        if (!envOn(env_prefix.enabled)) return .{ .l_ctx = l_ctx };
        const blk = envUsize(env_prefix.block) orelse 64;
        const gain = envF32(env_prefix.gain) orelse 1.0;
        const dmax = envF32(env_prefix.delta_max) orelse 3.0;
        const frac = envF32(env_prefix.knee_frac) orelse 0.75;
        return init(l_ctx, blk, frac, gain, dmax);
    }

    pub const EnvNames = struct {
        enabled: [*:0]const u8,
        block: [*:0]const u8,
        gain: [*:0]const u8,
        delta_max: [*:0]const u8,
        knee_frac: [*:0]const u8,
    };

    /// Returns 0 when disabled so stock prefix-cache namespaces stay byte-identical.
    pub fn digest(self: Config) u64 {
        if (!self.enabled) return 0;
        var h = std.hash.XxHash64.init(0xD7AD_1C02_0000_0001);
        h.update(std.mem.asBytes(&self.block_size));
        h.update(std.mem.asBytes(&self.l_ctx));
        h.update(std.mem.asBytes(&self.l_knee));
        h.update(std.mem.asBytes(&self.l_cap));
        h.update(std.mem.asBytes(&self.gain));
        h.update(std.mem.asBytes(&self.delta_max));
        h.update(std.mem.asBytes(&self.gamma));
        const d = h.final();
        return if (d == 0) 1 else d;
    }
};

fn envOn(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.ascii.eqlIgnoreCase(s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

fn envUsize(name: [*:0]const u8) ?usize {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.fmt.parseInt(usize, s, 10) catch null;
}

fn envF32(name: [*:0]const u8) ?f32 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const v = std.fmt.parseFloat(f32, s) catch return null;
    return if (std.math.isFinite(v)) v else null;
}

// ── Step 1: exact partition ──────────────────────────────────────────────

pub const Partition = struct { n_t: usize, b_t: usize, s_t: usize };

pub fn partitionStep(t: usize, sink_tokens: usize, block_size: usize, window_blocks: usize) Partition {
    std.debug.assert(block_size >= 2 and (block_size & (block_size - 1)) == 0);
    if (t < sink_tokens) return .{ .n_t = 0, .b_t = 0, .s_t = sink_tokens };
    const n_t = (t - sink_tokens) / block_size + 1;
    const b_t = n_t -| window_blocks;
    const s_t = sink_tokens + b_t * block_size;
    return .{ .n_t = n_t, .b_t = b_t, .s_t = s_t };
}

// ── Step 2: self-inverse H_32, affine Q_nu, interleaved tail RoPE ────────

/// Orthogonal normalized 32-wide fast Walsh-Hadamard transform on each 32-element chunk (self-inverse).
pub fn fwht32InPlace(v: []f32) void {
    std.debug.assert(v.len % 32 == 0);
    const inv_sqrt32: f32 = @floatCast(1.0 / @sqrt(32.0));
    var off: usize = 0;
    while (off < v.len) : (off += 32) {
        const chunk = v[off .. off + 32];
        var step: usize = 1;
        while (step < 32) : (step <<= 1) {
            var i: usize = 0;
            while (i < 32) : (i += step * 2) {
                var j: usize = 0;
                while (j < step) : (j += 1) {
                    const a = chunk[i + j];
                    const b = chunk[i + j + step];
                    chunk[i + j] = a + b;
                    chunk[i + j + step] = a - b;
                }
            }
        }
        for (chunk) |*x| x.* *= inv_sqrt32;
    }
}

pub fn quantizeAffine(src: []const f32, nu: u4, group_size: usize, q_out: []u8, scale_out: []f32, min_out: []f32) void {
    std.debug.assert(nu == 4 or nu == 8);
    std.debug.assert(group_size == 16 or group_size == 32);
    std.debug.assert(src.len % group_size == 0 and q_out.len == src.len);
    const n_grp = src.len / group_size;
    std.debug.assert(scale_out.len == n_grp and min_out.len == n_grp);
    const qmax: f32 = @floatFromInt((@as(u32, 1) << nu) - 1);
    for (0..n_grp) |g| {
        const s = src[g * group_size ..][0..group_size];
        var mn = s[0];
        var mx = s[0];
        for (s[1..]) |x| {
            mn = @min(mn, x);
            mx = @max(mx, x);
        }
        const delta = @max(mx - mn, eps_scale) / qmax;
        scale_out[g] = delta;
        min_out[g] = mn;
        const dst = q_out[g * group_size ..][0..group_size];
        for (s, dst) |x, *q| {
            const r = std.math.clamp(@round((x - mn) / delta), 0.0, qmax);
            q.* = @intFromFloat(r);
        }
    }
}

pub fn dequantizeAffine(q: []const u8, scale: []const f32, min: []const f32, group_size: usize, dst: []f32) void {
    std.debug.assert(q.len == dst.len and q.len % group_size == 0);
    const n_grp = q.len / group_size;
    for (0..n_grp) |g| {
        const sc = scale[g];
        const mn = min[g];
        for (0..group_size) |i| {
            const idx = g * group_size + i;
            dst[idx] = @as(f32, @floatFromInt(q[idx])) * sc + mn;
        }
    }
}

/// Rotate interleaved adjacent pairs `(rope_offset + 2m, rope_offset + 2m + 1)` by `pos` (or `-pos` if `inverse`).
pub fn rotateTailInterleaved(vec: []f32, rope_offset: usize, freqs: []const f32, pos: f32, inverse: bool) void {
    std.debug.assert(rope_offset + freqs.len * 2 <= vec.len);
    const sign: f64 = if (inverse) -1.0 else 1.0;
    const pf: f64 = pos;
    for (freqs, 0..) |theta, m| {
        const ang = sign * pf * @as(f64, theta);
        const c: f32 = @floatCast(@cos(ang));
        const s: f32 = @floatCast(@sin(ang));
        const pair0 = rope_offset + 2 * m;
        const x0 = vec[pair0];
        const x1 = vec[pair0 + 1];
        vec[pair0] = x0 * c - x1 * s;
        vec[pair0 + 1] = x0 * s + x1 * c;
    }
}

// ── Step 3: C^1 lag compression & Dirichlet damping ──────────────────────

pub fn psiLag(delta: f32, l_knee: f32, l_cap: f32) f32 {
    if (delta <= l_knee) return @max(0.0, delta);
    const span: f64 = @as(f64, l_cap) - @as(f64, l_knee);
    if (span <= 0.0) return l_knee;
    const x: f64 = (@as(f64, delta) - @as(f64, l_knee)) / span;
    return @floatCast(@as(f64, l_knee) + span * std.math.tanh(x));
}

pub fn phaseWidth(t: f32, a: f32, z: f32, l_knee: f32, l_cap: f32) f32 {
    const w = psiLag(t - a, l_knee, l_cap) - psiLag(t - z, l_knee, l_cap) + 1.0;
    return @max(1.0, w);
}

pub const Damping = struct { alpha: f32, beta: f32 };

pub fn dirichletDamping(w: f32, theta: f32) Damping {
    if (w <= 1.0 or theta == 0.0) return .{ .alpha = 1.0, .beta = 1.0 };
    const wf: f64 = w;
    const th: f64 = theta;
    const wt = wf * th;
    if (wt >= two_pi) return .{ .alpha = 0.0, .beta = 0.0 };
    // Avoid cancellation near theta -> 0 using Taylor limit.
    if (th < 1e-5) {
        const w2m1 = wf * wf - 1.0;
        const th2 = th * th;
        return .{
            .alpha = @floatCast(std.math.clamp(1.0 - w2m1 * th2 / 24.0, -1.0, 1.0)),
            .beta = @floatCast(std.math.clamp(1.0 - w2m1 * th2 / 6.0, -1.0, 1.0)),
        };
    }
    const alpha = @sin(0.5 * wt) / (wf * @sin(0.5 * th));
    const beta = @sin(wt) / (wf * @sin(th));
    return .{
        .alpha = @floatCast(std.math.clamp(alpha, -1.0, 1.0)),
        .beta = @floatCast(std.math.clamp(beta, -1.0, 1.0)),
    };
}

// ── Step 4 & 6: SO(2)-invariant variance & Pade cumulant ─────────────────

pub fn so2VarianceInterleaved(
    k_bar: []const f32,
    d2: []const f32,
    freqs: []const f32,
    rope_offset: usize,
    w: f32,
    out_sigma2: []f32,
) void {
    std.debug.assert(k_bar.len == d2.len and k_bar.len == out_sigma2.len);
    std.debug.assert(rope_offset + freqs.len * 2 <= k_bar.len);
    for (0..rope_offset) |i| {
        out_sigma2[i] = @max(0.0, d2[i] - k_bar[i] * k_bar[i]);
    }
    for (freqs, 0..) |theta, m| {
        const damp = dirichletDamping(w, theta);
        const pair0 = rope_offset + 2 * m;
        const pair1 = pair0 + 1;
        const e_m = 0.5 * (d2[pair0] + d2[pair1]);
        const a2 = damp.alpha * damp.alpha;
        const omb = 1.0 - damp.beta;
        out_sigma2[pair0] = @max(0.0, omb * e_m + damp.beta * d2[pair0] - a2 * k_bar[pair0] * k_bar[pair0]);
        out_sigma2[pair1] = @max(0.0, omb * e_m + damp.beta * d2[pair1] - a2 * k_bar[pair1] * k_bar[pair1]);
    }
    for (rope_offset + freqs.len * 2..k_bar.len) |i| {
        out_sigma2[i] = @max(0.0, d2[i] - k_bar[i] * k_bar[i]);
    }
}

pub fn padeDelta(v_bg: f32, gain: f32, delta_max: f32) f32 {
    if (v_bg <= 0.0 or gain <= 0.0 or delta_max <= 0.0) return 0.0;
    const raw = 0.5 * gain * v_bg;
    return raw / (1.0 + raw / delta_max);
}

// ── Step 5: Shared-KV (H_kv = 1) FP32/INT64 Dyadic Carry-Tree ────────────

pub const ResidualBucket = struct {
    m_rem: i64 = 0,
    p_bar: f32 = 0.0,
    a: i64 = 0,
    z: i64 = 0,
    u_bar: []f32,
    d2: []f32,
};

pub const SharedKvTree = struct {
    pub const Node = struct {
        level: u8,
        m: i64,
        s_p: i64,
        a: i64,
        z: i64,
        s_u: []f32,
        s_u2: []f32,
    };

    gpa: std.mem.Allocator,
    dim: usize,
    block_size: usize,
    nodes: [max_tree_nodes]?Node = @splat(null),
    n_nodes: usize = 0,
    // Open partial leaf (< block_size) so rows past the last full block are also conserved.
    open_m: i64 = 0,
    open_s_p: i64 = 0,
    open_a: i64 = 0,
    open_z: i64 = 0,
    open_s_u: []f32,
    open_s_u2: []f32,
    total_rows: i64 = 0,

    pub fn init(gpa: std.mem.Allocator, dim: usize, block_size: usize) !SharedKvTree {
        const open_su = try gpa.alloc(f32, dim);
        errdefer gpa.free(open_su);
        const open_su2 = try gpa.alloc(f32, dim);
        @memset(open_su, 0.0);
        @memset(open_su2, 0.0);
        return .{
            .gpa = gpa,
            .dim = dim,
            .block_size = block_size,
            .open_s_u = open_su,
            .open_s_u2 = open_su2,
        };
    }

    pub fn deinit(self: *SharedKvTree) void {
        for (self.nodes[0..self.n_nodes]) |*slot| {
            if (slot.*) |nd| {
                self.gpa.free(nd.s_u);
                self.gpa.free(nd.s_u2);
                slot.* = null;
            }
        }
        self.n_nodes = 0;
        self.gpa.free(self.open_s_u);
        self.gpa.free(self.open_s_u2);
    }

    pub fn reset(self: *SharedKvTree) void {
        for (self.nodes[0..self.n_nodes]) |*slot| {
            if (slot.*) |nd| {
                self.gpa.free(nd.s_u);
                self.gpa.free(nd.s_u2);
                slot.* = null;
            }
        }
        self.n_nodes = 0;
        self.open_m = 0;
        self.open_s_p = 0;
        self.open_a = 0;
        self.open_z = 0;
        @memset(self.open_s_u, 0.0);
        @memset(self.open_s_u2, 0.0);
        self.total_rows = 0;
    }

    pub fn clone(self: *const SharedKvTree, gpa: std.mem.Allocator) !SharedKvTree {
        var out = try SharedKvTree.init(gpa, self.dim, self.block_size);
        errdefer out.deinit();
        @memcpy(out.open_s_u, self.open_s_u);
        @memcpy(out.open_s_u2, self.open_s_u2);
        out.open_m = self.open_m;
        out.open_s_p = self.open_s_p;
        out.open_a = self.open_a;
        out.open_z = self.open_z;
        out.total_rows = self.total_rows;
        for (0..self.n_nodes) |i| {
            const nd = self.nodes[i].?;
            const su = try gpa.alloc(f32, self.dim);
            errdefer gpa.free(su);
            const su2 = try gpa.alloc(f32, self.dim);
            @memcpy(su, nd.s_u);
            @memcpy(su2, nd.s_u2);
            out.nodes[i] = .{
                .level = nd.level,
                .m = nd.m,
                .s_p = nd.s_p,
                .a = nd.a,
                .z = nd.z,
                .s_u = su,
                .s_u2 = su2,
            };
            out.n_nodes += 1;
        }
        return out;
    }

    pub fn totalMass(self: *const SharedKvTree) i64 {
        var sum: i64 = self.open_m;
        for (self.nodes[0..self.n_nodes]) |slot| if (slot) |nd| {
            sum += nd.m;
        };
        return sum;
    }

    pub fn pushRow(self: *SharedKvTree, u_pre_rope: []const f32, row_idx: i64, tok_pos: i64) !void {
        std.debug.assert(u_pre_rope.len == self.dim);
        if (self.open_m == 0) {
            self.open_a = row_idx;
            self.open_z = row_idx;
        } else {
            self.open_a = @min(self.open_a, row_idx);
            self.open_z = @max(self.open_z, row_idx);
        }
        self.open_m += 1;
        self.open_s_p += tok_pos;
        for (u_pre_rope, self.open_s_u, self.open_s_u2) |x, *su, *su2| {
            su.* += x;
            su2.* += x * x;
        }
        self.total_rows += 1;

        if (@as(usize, @intCast(self.open_m)) == self.block_size) {
            const su = try self.gpa.alloc(f32, self.dim);
            errdefer self.gpa.free(su);
            const su2 = try self.gpa.alloc(f32, self.dim);
            @memcpy(su, self.open_s_u);
            @memcpy(su2, self.open_s_u2);
            if (self.n_nodes >= max_tree_nodes) return error.DyadicTreeFull;
            self.nodes[self.n_nodes] = .{
                .level = 0,
                .m = self.open_m,
                .s_p = self.open_s_p,
                .a = self.open_a,
                .z = self.open_z,
                .s_u = su,
                .s_u2 = su2,
            };
            self.n_nodes += 1;
            self.open_m = 0;
            self.open_s_p = 0;
            self.open_a = 0;
            self.open_z = 0;
            @memset(self.open_s_u, 0.0);
            @memset(self.open_s_u2, 0.0);
            // Binary-carry merge while top two entries share level.
            while (self.n_nodes >= 2) {
                const top = self.nodes[self.n_nodes - 1].?;
                const prev = self.nodes[self.n_nodes - 2].?;
                if (top.level != prev.level) break;
                var merged = prev;
                merged.level += 1;
                merged.m += top.m;
                merged.s_p += top.s_p;
                merged.a = @min(prev.a, top.a);
                merged.z = @max(prev.z, top.z);
                for (merged.s_u, top.s_u) |*dst, src| dst.* += src;
                for (merged.s_u2, top.s_u2) |*dst, src| dst.* += src;
                self.gpa.free(top.s_u);
                self.gpa.free(top.s_u2);
                self.nodes[self.n_nodes - 1] = null;
                self.nodes[self.n_nodes - 2] = merged;
                self.n_nodes -= 1;
            }
        }
    }

    /// Zero-DRAM subtraction `M_t (-) P_t` over individual selected row indices.
    /// `selected_indices` may contain negatives (`-1` padding) or duplicates; duplicates are ignored.
    /// `selected_u_pre_rope` holds `[selected_indices.len * dim]` pre-RoPE f32 rows.
    /// `ratio` maps row index `j` to token position `j * ratio`.
    /// Returns the number of active residual buckets written to `out_buckets`.
    /// Caller owns scratch slices inside `out_buckets[0..count]` (pre-allocated with length `dim`).
    pub fn buildResiduals(
        self: *const SharedKvTree,
        selected_indices: []const i32,
        selected_u_pre_rope: []const f32,
        ratio: i64,
        scratch_alloc: std.mem.Allocator,
        out_buckets: []ResidualBucket,
    ) !usize {
        std.debug.assert(selected_u_pre_rope.len == selected_indices.len * self.dim);
        // Copy and sort unique valid indices with their original positions in selected_indices.
        const Entry = struct { row: i32, pos: usize };
        const entries = try scratch_alloc.alloc(Entry, selected_indices.len);
        defer scratch_alloc.free(entries);
        var ne: usize = 0;
        for (selected_indices, 0..) |idx, i| {
            if (idx < 0 or @as(i64, idx) >= self.total_rows) continue;
            entries[ne] = .{ .row = idx, .pos = i };
            ne += 1;
        }
        std.sort.pdq(Entry, entries[0..ne], {}, struct {
            fn lt(_: void, a: Entry, b: Entry) bool {
                return a.row < b.row;
            }
        }.lt);
        var nu: usize = 0;
        for (0..ne) |i| {
            if (nu > 0 and entries[i].row == entries[nu - 1].row) continue;
            entries[nu] = entries[i];
            nu += 1;
        }
        const uniq = entries[0..nu];

        var out_n: usize = 0;
        const max_b = self.n_nodes + (if (self.open_m > 0) @as(usize, 1) else 0);
        for (0..max_b) |bi| {
            const is_open = (bi == self.n_nodes);
            const m_tot: i64 = if (is_open) self.open_m else self.nodes[bi].?.m;
            const sp_tot: i64 = if (is_open) self.open_s_p else self.nodes[bi].?.s_p;
            const a_b: i64 = if (is_open) self.open_a else self.nodes[bi].?.a;
            const z_b: i64 = if (is_open) self.open_z else self.nodes[bi].?.z;
            const su_tot = if (is_open) self.open_s_u else self.nodes[bi].?.s_u;
            const su2_tot = if (is_open) self.open_s_u2 else self.nodes[bi].?.s_u2;

            var m_rem = m_tot;
            var sp_rem = sp_tot;
            const dst = &out_buckets[out_n];
            @memcpy(dst.u_bar, su_tot);
            @memcpy(dst.d2, su2_tot);

            for (uniq) |e| {
                const r: i64 = e.row;
                if (r < a_b or r > z_b) continue;
                m_rem -= 1;
                sp_rem -= r * ratio;
                const row_vec = selected_u_pre_rope[e.pos * self.dim ..][0..self.dim];
                for (dst.u_bar, dst.d2, row_vec) |*su, *su2, x| {
                    su.* -= x;
                    su2.* -= x * x;
                }
            }
            if (m_rem <= 0) continue;
            const inv: f32 = 1.0 / @as(f32, @floatFromInt(m_rem));
            for (dst.u_bar, dst.d2) |*u, *d2v| {
                u.* *= inv;
                d2v.* = @max(0.0, d2v.* * inv);
            }
            dst.m_rem = m_rem;
            dst.p_bar = @as(f32, @floatCast(@as(f64, @floatFromInt(sp_rem)) / @as(f64, @floatFromInt(m_rem))));
            dst.a = a_b * ratio;
            dst.z = z_b * ratio;
            out_n += 1;
        }
        return out_n;
    }
};

/// Compute post-RoPE-aligned key/value `u_eff_post` and per-head logit bias `Delta_(b,g) + ln(m')`
/// for architectures like DeepSeek-V4.1 that apply inverse RoPE `R(-t)` to attention outputs on tail dims.
pub fn computeAlignedBucket(
    bucket: *const ResidualBucket,
    q_post_row: []const f32, // [H * dim]
    num_heads: usize,
    dim: usize,
    rope_offset: usize,
    freqs: []const f32,
    t: f32,
    scale: f32,
    cfg: Config,
    u_eff_out: []f32, // [dim]
    sigma2_scratch: []f32, // [dim]
    q_rot_scratch: []f32, // [dim]
    bucket_logits_out: []f32, // [H]
) void {
    const l_knee: f32 = @floatFromInt(cfg.l_knee);
    const delta = psiLag(t - bucket.p_bar, l_knee, cfg.l_cap);
    const w = phaseWidth(t, @floatFromInt(bucket.a), @floatFromInt(bucket.z), l_knee, cfg.l_cap);

    // 1) Damped key/value rotated by `t - delta` so dot(q_post, u_eff_post) == dot(R(+delta) q0, D(w) u0)
    //    and R(-t) u_eff_post == R(-delta) D(w) u0 after the output epilogue.
    @memcpy(u_eff_out, bucket.u_bar);
    for (freqs, 0..) |theta, m| {
        const damp = dirichletDamping(w, theta);
        const pair0 = rope_offset + 2 * m;
        u_eff_out[pair0] *= damp.alpha;
        u_eff_out[pair0 + 1] *= damp.alpha;
    }
    rotateTailInterleaved(u_eff_out, rope_offset, freqs, t - delta, false);

    // 2) SO(2)-invariant variance in the pre-RoPE-rotated frame (where q_tilde = R(delta - t) q_post).
    so2VarianceInterleaved(bucket.u_bar, bucket.d2, freqs, rope_offset, w, sigma2_scratch);
    const log_m: f32 = @floatCast(@log(@as(f64, @floatFromInt(bucket.m_rem))));
    const scale2 = scale * scale;
    for (0..num_heads) |h| {
        const qh = q_post_row[h * dim ..][0..dim];
        var dot: f32 = 0.0;
        for (qh, u_eff_out) |qv, uv| dot += qv * uv;
        @memcpy(q_rot_scratch, qh);
        rotateTailInterleaved(q_rot_scratch, rope_offset, freqs, delta - t, false);
        var v_bg: f32 = 0.0;
        for (q_rot_scratch, sigma2_scratch) |qv, sv| v_bg += qv * qv * sv;
        v_bg *= scale2;
        const dlt = padeDelta(v_bg, cfg.gain, cfg.delta_max);
        bucket_logits_out[h] = scale * dot + dlt + log_m;
    }
}
