//! Engine-neutral QJL-Fenwick sparse KV cache, randomized FWHT sketching, KIVI 3-bit packing,
//! bit-sliced `@popCount` routing, and overflow-proof online softmax residual attention.
//!
//! Pure host-testable Zig with zero Metal or architecture imports:
//! - Step 0: `RademacherFwht128`, `LowDriftMask`, `MlaSubspace` (`V_64` orthonormal projector + `H_512`).
//! - Step 1-2: `Config`, KIVI 3-bit asymmetric packing (per-channel & per-token G32),
//!   `QjlTile1` (18 B logical), `QjlTile2` (34 B logical), `FenwickStack` (<= 24 roots, `m_r, s_u` only).
//! - Step 3: `QueryBitplanes` (4-bit bit-sliced `@popCount` scoring), `selectSharedAndRoundRobin`.
//! - Step 4: `attendFenwickMaxShifted` (`Delta_D = 0`, `eta_g in {0, 1}`, post-RoPE aligned tail).
const std = @import("std");
const dyadic = @import("dyadic_kv.zig");
const expectError = @import("test_expect.zig").expectError;

pub const max_roots: usize = 24;
pub const sketch_dim: usize = 128;
pub const max_rope_pairs: usize = 256;
pub const virtual_group_size: usize = 16;

// Optimal symmetric Gaussian 2-bit Lloyd-Max parameters (N(0, 1)).
pub const lloyd2_tau: f32 = 0.9816;
pub const lloyd2_low: f32 = 0.4528;
pub const lloyd2_high: f32 = 1.5104;
pub const lloyd2_delta: f32 = lloyd2_high - lloyd2_low;
pub const lloyd2_corr: f32 = 0.8825; // E[Z * Z_hat] = E[Z_hat^2] for unbiased scaling

pub const qjl1_scale_const: f32 = @floatCast(@sqrt(std.math.pi * 0.5) / 128.0);

pub const RouterKind = enum(u8) {
    dsa = 0,
    qjl = 1,

    pub fn parse(raw: []const u8) ?RouterKind {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "dsa")) return .dsa;
        if (std.ascii.eqlIgnoreCase(s, "qjl")) return .qjl;
        return null;
    }

    pub fn name(self: RouterKind) []const u8 {
        return switch (self) {
            .dsa => "dsa",
            .qjl => "qjl",
        };
    }
};

pub const EnvNames = struct {
    enabled: [*:0]const u8,
    router: [*:0]const u8,
    sketch_bits: [*:0]const u8,
    eta: [*:0]const u8,
    topk_blocks: [*:0]const u8,
    window: [*:0]const u8,
};

pub const Config = struct {
    enabled: bool = false,
    chunk_size: usize = 64, // C
    sub_block: usize = 16, // B
    tile_size: usize = 4, // a
    sink_tokens: usize = 4, // S
    window_chunks: usize = 8, // W
    top_p: usize = 32, // P
    k_shared: usize = 16,
    k_per_head: usize = 16,
    sketch_bits: u8 = 1, // 1 or 2
    eta: f32 = 1.0, // [0.0, 1.0]
    router: RouterKind = .dsa,

    pub fn fromEnvPrefix(env: EnvNames) Config {
        if (!envOn(env.enabled)) return .{};
        var cfg = Config{ .enabled = true };
        if (envSpan(env.router)) |raw| {
            if (RouterKind.parse(raw)) |rk| cfg.router = rk;
        }
        if (envUsize(env.sketch_bits)) |b| {
            cfg.sketch_bits = if (b >= 2) 2 else 1;
        }
        if (envSpan(env.eta)) |raw| {
            if (parseEta(raw)) |e| cfg.eta = e;
        }
        if (envUsize(env.topk_blocks)) |p| {
            if (p > 0) {
                cfg.top_p = p;
                cfg.k_shared = @max(@as(usize, 1), p / 2);
                cfg.k_per_head = @max(@as(usize, 1), p - cfg.k_shared);
            }
        }
        if (envUsize(env.window)) |w| {
            cfg.window_chunks = w;
        }
        return cfg;
    }

    /// Returns 0 when disabled so stock prefix-cache namespaces stay byte-identical.
    pub fn digest(self: Config) u64 {
        if (!self.enabled) return 0;
        var h = std.hash.XxHash64.init(0x0A1F_E471_C000_0001);
        h.update(std.mem.asBytes(&self.chunk_size));
        h.update(std.mem.asBytes(&self.sub_block));
        h.update(std.mem.asBytes(&self.tile_size));
        h.update(std.mem.asBytes(&self.sink_tokens));
        h.update(std.mem.asBytes(&self.window_chunks));
        h.update(std.mem.asBytes(&self.top_p));
        h.update(std.mem.asBytes(&self.k_shared));
        h.update(std.mem.asBytes(&self.k_per_head));
        h.update(std.mem.asBytes(&self.sketch_bits));
        h.update(std.mem.asBytes(&self.eta));
        const rk: u8 = @intFromEnum(self.router);
        h.update(std.mem.asBytes(&rk));
        const d = h.final();
        return if (d == 0) 1 else d;
    }
};

fn envSpan(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    return std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
}

fn envOn(name: [*:0]const u8) bool {
    const s = envSpan(name) orelse return false;
    return std.ascii.eqlIgnoreCase(s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

fn envUsize(name: [*:0]const u8) ?usize {
    const s = envSpan(name) orelse return null;
    return std.fmt.parseInt(usize, s, 10) catch null;
}

fn parseEta(raw: []const u8) ?f32 {
    const v = std.fmt.parseFloat(f32, raw) catch return null;
    if (!std.math.isFinite(v)) return null;
    return std.math.clamp(v, 0.0, 1.0);
}

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9E37_79B9_7F4A_7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

// ── Step 0: Rademacher FWHT-128, LowDriftMask, MlaSubspace ───────────────

pub fn fwht128InPlace(v: *[sketch_dim]f32) void {
    const inv_sqrt128: f32 = @floatCast(1.0 / @sqrt(128.0));
    var step: usize = 1;
    while (step < sketch_dim) : (step <<= 1) {
        var i: usize = 0;
        while (i < sketch_dim) : (i += step * 2) {
            var j: usize = 0;
            while (j < step) : (j += 1) {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    for (v) |*x| x.* *= inv_sqrt128;
}

pub fn fwht512InPlace(v: *[512]f32) void {
    const inv_sqrt512: f32 = @floatCast(1.0 / @sqrt(512.0));
    var step: usize = 1;
    while (step < 512) : (step <<= 1) {
        var i: usize = 0;
        while (i < 512) : (i += step * 2) {
            var j: usize = 0;
            while (j < step) : (j += 1) {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    for (v) |*x| x.* *= inv_sqrt512;
}

pub const RademacherFwht128 = struct {
    eps: [sketch_dim]f32,
    seed: u64,

    pub fn init(layer_seed: u64) RademacherFwht128 {
        var st = layer_seed ^ 0x517C_C1B7_2722_0A95;
        var eps: [sketch_dim]f32 = undefined;
        var i: usize = 0;
        while (i < sketch_dim) : (i += 64) {
            const bits = splitmix64(&st);
            for (0..64) |b| {
                eps[i + b] = if (((bits >> @intCast(b)) & 1) == 1) 1.0 else -1.0;
            }
        }
        return .{ .eps = eps, .seed = layer_seed };
    }

    /// Forward randomized orthogonal transform `Q x = H_128 D_eps x`.
    pub fn apply(self: *const RademacherFwht128, src: *const [sketch_dim]f32, dst: *[sketch_dim]f32) void {
        for (src, self.eps, dst) |x, e, *d| d.* = x * e;
        fwht128InPlace(dst);
    }

    /// Exact inverse `Q^T y = D_eps H_128 y`.
    pub fn applyInverse(self: *const RademacherFwht128, src: *const [sketch_dim]f32, dst: *[sketch_dim]f32) void {
        dst.* = src.*;
        fwht128InPlace(dst);
        for (self.eps, dst) |e, *d| d.* *= e;
    }
};

pub const LowDriftMask = struct {
    n_pairs: usize,
    keep: [max_rope_pairs]bool = @splat(false),
    kept_count: usize = 0,

    /// Computes `J_sig = { m : 3 * theta_m < pi / 2 }`.
    pub fn init(freqs: []const f32) LowDriftMask {
        std.debug.assert(freqs.len <= max_rope_pairs);
        const threshold: f64 = std.math.pi * 0.5;
        var mask = LowDriftMask{ .n_pairs = freqs.len };
        for (freqs, 0..) |theta, m| {
            const ok = (3.0 * @as(f64, @abs(theta))) < threshold;
            mask.keep[m] = ok;
            if (ok) mask.kept_count += 1;
        }
        return mask;
    }

    pub fn isLowDrift(self: *const LowDriftMask, m: usize) bool {
        return m < self.n_pairs and self.keep[m];
    }

    /// Applies `pi_rot` to interleaved adjacent RoPE pairs `(rope_offset + 2m, rope_offset + 2m + 1)`,
    /// preserving `m in J_sig` and zeroing fast pairs.
    pub fn piRotInterleaved(self: *const LowDriftMask, vec: []f32, rope_offset: usize) void {
        std.debug.assert(rope_offset + self.n_pairs * 2 <= vec.len);
        for (0..self.n_pairs) |m| {
            if (!self.keep[m]) {
                vec[rope_offset + 2 * m] = 0.0;
                vec[rope_offset + 2 * m + 1] = 0.0;
            }
        }
    }
};

pub const MlaSubspace = struct {
    gpa: std.mem.Allocator,
    d_nope: usize,
    rank: usize,
    apply_h512: bool,
    /// Orthonormal basis rows `[rank, d_nope]` (`V^T V = I_rank`).
    v_rows: []f32,

    pub fn deinit(self: *MlaSubspace) void {
        self.gpa.free(self.v_rows);
    }

    pub fn virtualGroupCount(num_heads: usize) usize {
        return (num_heads + virtual_group_size - 1) / virtual_group_size;
    }

    pub fn virtualGroupOf(head: usize) usize {
        return head / virtual_group_size;
    }

    /// Deterministic subspace iteration SVD computing orthonormal `V_64` from stacked weight matrix
    /// `stacked_w` (`[n_rows, d_nope]`), with optional `H_512` Hadamard conjugation.
    pub fn fromStackedWeights(
        gpa: std.mem.Allocator,
        stacked_w: []const f32,
        n_rows: usize,
        d_nope: usize,
        target_rank: usize,
        n_iters: usize,
        seed: u64,
        apply_h512: bool,
    ) !MlaSubspace {
        std.debug.assert(stacked_w.len == n_rows * d_nope);
        const rank = @min(target_rank, @min(d_nope, n_rows));
        std.debug.assert(rank > 0);
        if (apply_h512) std.debug.assert(d_nope == 512);

        const a_buf = try gpa.alloc(f32, n_rows * d_nope);
        defer gpa.free(a_buf);
        @memcpy(a_buf, stacked_w);
        if (apply_h512) {
            for (0..n_rows) |r| {
                const row: *[512]f32 = a_buf[r * 512 ..][0..512];
                fwht512InPlace(row);
            }
        }

        const v_rows = try gpa.alloc(f32, rank * d_nope);
        errdefer gpa.free(v_rows);
        const next_v = try gpa.alloc(f32, rank * d_nope);
        defer gpa.free(next_v);
        const tmp_y = try gpa.alloc(f64, n_rows);
        defer gpa.free(tmp_y);

        var st = seed ^ 0xA076_1D64_78BD_642F;
        for (0..rank) |k| {
            const row = v_rows[k * d_nope ..][0..d_nope];
            for (row) |*x| {
                const u: f64 = @as(f64, @floatFromInt(splitmix64(&st) >> 11)) * (1.0 / 9007199254740992.0);
                x.* = @floatCast(u - 0.5);
            }
        }
        orthonormalizeRows(v_rows, rank, d_nope);

        const iters = @max(@as(usize, 1), n_iters);
        for (0..iters) |_| {
            for (0..rank) |k| {
                const vk = v_rows[k * d_nope ..][0..d_nope];
                // y = A * v_k
                for (0..n_rows) |r| {
                    const ar = a_buf[r * d_nope ..][0..d_nope];
                    var acc: f64 = 0.0;
                    for (ar, vk) |av, vv| acc += @as(f64, av) * @as(f64, vv);
                    tmp_y[r] = acc;
                }
                // next_v_k = A^T * y
                const nk = next_v[k * d_nope ..][0..d_nope];
                @memset(nk, 0.0);
                for (0..n_rows) |r| {
                    const yr = tmp_y[r];
                    if (yr == 0.0) continue;
                    const ar = a_buf[r * d_nope ..][0..d_nope];
                    for (nk, ar) |*dst, av| {
                        dst.* = @floatCast(@as(f64, dst.*) + yr * @as(f64, av));
                    }
                }
            }
            @memcpy(v_rows, next_v);
            orthonormalizeRows(v_rows, rank, d_nope);
        }

        return .{
            .gpa = gpa,
            .d_nope = d_nope,
            .rank = rank,
            .apply_h512 = apply_h512,
            .v_rows = v_rows,
        };
    }

    /// Deterministic fallback identity-like orthonormal subspace when weight matrices are unavailable.
    pub fn initDeterministic(gpa: std.mem.Allocator, d_nope: usize, target_rank: usize, seed: u64, apply_h512: bool) !MlaSubspace {
        const rank = @min(target_rank, d_nope);
        const v_rows = try gpa.alloc(f32, rank * d_nope);
        errdefer gpa.free(v_rows);
        var st = seed ^ 0xD1B5_4A32_D192_ED03;
        for (0..rank) |k| {
            const row = v_rows[k * d_nope ..][0..d_nope];
            for (row) |*x| {
                const u: f64 = @as(f64, @floatFromInt(splitmix64(&st) >> 11)) * (1.0 / 9007199254740992.0);
                x.* = @floatCast(u - 0.5);
            }
        }
        orthonormalizeRows(v_rows, rank, d_nope);
        return .{
            .gpa = gpa,
            .d_nope = d_nope,
            .rank = rank,
            .apply_h512 = apply_h512,
            .v_rows = v_rows,
        };
    }

    pub fn project(self: *const MlaSubspace, x_nope: []const f32, out_z: []f32) void {
        std.debug.assert(x_nope.len == self.d_nope and out_z.len == self.rank);
        for (0..self.rank) |k| {
            const vk = self.v_rows[k * self.d_nope ..][0..self.d_nope];
            var acc: f64 = 0.0;
            for (vk, x_nope) |vv, xv| acc += @as(f64, vv) * @as(f64, xv);
            out_z[k] = @floatCast(acc);
        }
    }
};

fn orthonormalizeRows(rows: []f32, rank: usize, dim: usize) void {
    for (0..rank) |k| {
        const rk = rows[k * dim ..][0..dim];
        // Two passes of Modified Gram-Schmidt for tight FP32 orthogonality.
        for (0..2) |_| {
            for (0..k) |j| {
                const rj = rows[j * dim ..][0..dim];
                var dot: f64 = 0.0;
                for (rk, rj) |a, b| dot += @as(f64, a) * @as(f64, b);
                for (rk, rj) |*a, b| a.* = @floatCast(@as(f64, a.*) - dot * @as(f64, b));
            }
        }
        var norm2: f64 = 0.0;
        for (rk) |a| norm2 += @as(f64, a) * @as(f64, a);
        if (norm2 <= 1e-18) {
            // Rank-deficient fallback: pick canonical basis vector with smallest overlap against prior rows.
            var best_c: usize = k % dim;
            var best_ov: f64 = std.math.inf(f64);
            for (0..dim) |c| {
                var ov: f64 = 0.0;
                for (0..k) |j| {
                    const v: f64 = rows[j * dim + c];
                    ov += v * v;
                }
                if (ov < best_ov) {
                    best_ov = ov;
                    best_c = c;
                }
            }
            @memset(rk, 0.0);
            rk[best_c] = 1.0;
            for (0..k) |j| {
                const rj = rows[j * dim ..][0..dim];
                var dot: f64 = 0.0;
                for (rk, rj) |a, b| dot += @as(f64, a) * @as(f64, b);
                for (rk, rj) |*a, b| a.* = @floatCast(@as(f64, a.*) - dot * @as(f64, b));
            }
            norm2 = 0.0;
            for (rk) |a| norm2 += @as(f64, a) * @as(f64, a);
        }
        const inv: f64 = 1.0 / @sqrt(norm2);
        for (rk) |*a| a.* = @floatCast(@as(f64, a.*) * inv);
    }
}

// ── Step 1-2: KIVI Asymmetric 3-Bit Packing ──────────────────────────────

pub fn packed3BitBytes(n_vals: usize) usize {
    return (n_vals * 3 + 7) / 8;
}

fn write3Bit(dst: []u8, idx: usize, val: u3) void {
    const bit_off = idx * 3;
    const byte_off = bit_off >> 3;
    const shift: u3 = @intCast(bit_off & 7);
    const v: u16 = val;
    const lo_mask: u8 = @truncate(~(@as(u16, 0x7) << shift));
    dst[byte_off] = (dst[byte_off] & lo_mask) | @as(u8, @truncate(v << shift));
    if (shift > 5) {
        const hi_shift: u3 = @intCast(8 - @as(usize, shift));
        const hi_mask: u8 = @truncate(~(@as(u16, 0x7) >> hi_shift));
        dst[byte_off + 1] = (dst[byte_off + 1] & hi_mask) | @as(u8, @truncate(v >> hi_shift));
    }
}

fn read3Bit(src: []const u8, idx: usize) u3 {
    const bit_off = idx * 3;
    const byte_off = bit_off >> 3;
    const shift: u3 = @intCast(bit_off & 7);
    var word: u16 = src[byte_off];
    if (shift > 5) word |= @as(u16, src[byte_off + 1]) << 8;
    return @truncate((word >> shift) & 0x7);
}

/// KIVI asymmetric 3-bit per-channel quantization across `n_tokens` tokens (layout `[n_tokens, dim]`).
/// `packed_out` length must be `dim * packed3BitBytes(n_tokens)`.
/// Exact `h == l` guard sets `scale = 0.0`, `zero = l`, and codes = `0`.
pub fn quantize3BitPerChannel(
    src: []const f32,
    n_tokens: usize,
    dim: usize,
    packed_out: []u8,
    scale_out: []f32,
    zero_out: []f32,
) void {
    const stride = packed3BitBytes(n_tokens);
    std.debug.assert(src.len == n_tokens * dim);
    std.debug.assert(packed_out.len == dim * stride);
    std.debug.assert(scale_out.len == dim and zero_out.len == dim);
    @memset(packed_out, 0);
    if (n_tokens == 0) {
        @memset(scale_out, 0.0);
        @memset(zero_out, 0.0);
        return;
    }
    for (0..dim) |c| {
        var l = src[c];
        var h = src[c];
        for (1..n_tokens) |t| {
            const x = src[t * dim + c];
            l = @min(l, x);
            h = @max(h, x);
        }
        zero_out[c] = l;
        const ch_dst = packed_out[c * stride ..][0..stride];
        if (h == l) {
            scale_out[c] = 0.0;
            continue;
        }
        const scale = (h - l) / 7.0;
        scale_out[c] = scale;
        const inv = 1.0 / scale;
        for (0..n_tokens) |t| {
            const x = src[t * dim + c];
            const q: u3 = @intFromFloat(std.math.clamp(@round((x - l) * inv), 0.0, 7.0));
            write3Bit(ch_dst, t, q);
        }
    }
}

pub fn dequantize3BitPerChannel(
    packed_src: []const u8,
    scale: []const f32,
    zero: []const f32,
    n_tokens: usize,
    dim: usize,
    dst: []f32,
) void {
    const stride = packed3BitBytes(n_tokens);
    std.debug.assert(packed_src.len == dim * stride);
    std.debug.assert(scale.len == dim and zero.len == dim);
    std.debug.assert(dst.len == n_tokens * dim);
    for (0..dim) |c| {
        const sc = scale[c];
        const zr = zero[c];
        const ch_src = packed_src[c * stride ..][0..stride];
        for (0..n_tokens) |t| {
            const q = read3Bit(ch_src, t);
            dst[t * dim + c] = zr + @as(f32, @floatFromInt(q)) * sc;
        }
    }
}

/// KIVI asymmetric 3-bit per-token quantization with group size 32 (for GQA values).
pub fn quantize3BitPerTokenG32(
    src: []const f32,
    n_tokens: usize,
    dim: usize,
    packed_out: []u8,
    scale_out: []f32,
    zero_out: []f32,
) void {
    std.debug.assert(dim % 32 == 0);
    const n_grp = dim / 32;
    const grp_bytes = packed3BitBytes(32); // 12 bytes
    std.debug.assert(src.len == n_tokens * dim);
    std.debug.assert(packed_out.len == n_tokens * n_grp * grp_bytes);
    std.debug.assert(scale_out.len == n_tokens * n_grp);
    std.debug.assert(zero_out.len == n_tokens * n_grp);
    @memset(packed_out, 0);
    for (0..n_tokens) |t| {
        for (0..n_grp) |g| {
            const s = src[t * dim + g * 32 ..][0..32];
            const dst = packed_out[(t * n_grp + g) * grp_bytes ..][0..grp_bytes];
            var l = s[0];
            var h = s[0];
            for (s[1..]) |x| {
                l = @min(l, x);
                h = @max(h, x);
            }
            zero_out[t * n_grp + g] = l;
            if (h == l) {
                scale_out[t * n_grp + g] = 0.0;
                continue;
            }
            const scale = (h - l) / 7.0;
            scale_out[t * n_grp + g] = scale;
            const inv = 1.0 / scale;
            for (0..32) |i| {
                const q: u3 = @intFromFloat(std.math.clamp(@round((s[i] - l) * inv), 0.0, 7.0));
                write3Bit(dst, i, q);
            }
        }
    }
}

pub fn dequantize3BitPerTokenG32(
    packed_src: []const u8,
    scale: []const f32,
    zero: []const f32,
    n_tokens: usize,
    dim: usize,
    dst: []f32,
) void {
    std.debug.assert(dim % 32 == 0);
    const n_grp = dim / 32;
    const grp_bytes = packed3BitBytes(32);
    std.debug.assert(packed_src.len == n_tokens * n_grp * grp_bytes);
    std.debug.assert(dst.len == n_tokens * dim);
    for (0..n_tokens) |t| {
        for (0..n_grp) |g| {
            const sc = scale[t * n_grp + g];
            const zr = zero[t * n_grp + g];
            const src_g = packed_src[(t * n_grp + g) * grp_bytes ..][0..grp_bytes];
            const dst_g = dst[t * dim + g * 32 ..][0..32];
            for (0..32) |i| {
                dst_g[i] = zr + @as(f32, @floatFromInt(read3Bit(src_g, i))) * sc;
            }
        }
    }
}

// ── Step 2: 1-bit & 2-bit QJL Sketch Tiles ───────────────────────────────

pub const QjlTile1 = struct {
    pub const logical_bytes: usize = 18;
    k_bits: [2]u64,
    gamma: f16,

    pub fn encode(proj: *const [sketch_dim]f32, l2_norm: f32) QjlTile1 {
        var bits: [2]u64 = .{ 0, 0 };
        for (proj, 0..) |x, i| {
            if (x >= 0.0) {
                bits[i >> 6] |= (@as(u64, 1) << @intCast(i & 63));
            }
        }
        return .{
            .k_bits = bits,
            .gamma = @floatCast(qjl1_scale_const * l2_norm),
        };
    }

    pub fn toLogicalBytes(self: QjlTile1) [logical_bytes]u8 {
        var out: [logical_bytes]u8 = undefined;
        std.mem.writeInt(u64, out[0..8], self.k_bits[0], .little);
        std.mem.writeInt(u64, out[8..16], self.k_bits[1], .little);
        const gb: u16 = @bitCast(self.gamma);
        std.mem.writeInt(u16, out[16..18], gb, .little);
        return out;
    }

    pub fn decodeDot(self: QjlTile1, q_proj: *const [sketch_dim]f32) f32 {
        var acc: f32 = 0.0;
        for (0..sketch_dim) |i| {
            const bit = (self.k_bits[i >> 6] >> @intCast(i & 63)) & 1;
            const s: f32 = if (bit == 1) 1.0 else -1.0;
            acc += q_proj[i] * s;
        }
        return acc * @as(f32, @floatCast(self.gamma));
    }
};

pub const QjlTile2 = struct {
    pub const logical_bytes: usize = 34;
    k_sign: [2]u64,
    k_mag: [2]u64,
    gamma: f16,

    /// Encodes a rotated 128-d vector with threshold `tau_2 = 0.9816 * sqrt(L2_sq / 128)`.
    pub fn encode(proj: *const [sketch_dim]f32, l2_sq: f32) QjlTile2 {
        const sigma: f32 = @sqrt(@max(0.0, l2_sq) / 128.0);
        const tau_2: f32 = lloyd2_tau * sigma;
        var k_sign: [2]u64 = .{ 0, 0 };
        var k_mag: [2]u64 = .{ 0, 0 };
        for (proj, 0..) |x, i| {
            const w = i >> 6;
            const sh: u6 = @intCast(i & 63);
            if (x >= 0.0) k_sign[w] |= (@as(u64, 1) << sh);
            if (@abs(x) >= tau_2) k_mag[w] |= (@as(u64, 1) << sh);
        }
        return .{
            .k_sign = k_sign,
            .k_mag = k_mag,
            .gamma = @floatCast(sigma / lloyd2_corr),
        };
    }

    pub fn toLogicalBytes(self: QjlTile2) [logical_bytes]u8 {
        var out: [logical_bytes]u8 = undefined;
        std.mem.writeInt(u64, out[0..8], self.k_sign[0], .little);
        std.mem.writeInt(u64, out[8..16], self.k_sign[1], .little);
        std.mem.writeInt(u64, out[16..24], self.k_mag[0], .little);
        std.mem.writeInt(u64, out[24..32], self.k_mag[1], .little);
        const gb: u16 = @bitCast(self.gamma);
        std.mem.writeInt(u16, out[32..34], gb, .little);
        return out;
    }

    pub fn decodeDot(self: QjlTile2, q_proj: *const [sketch_dim]f32) f32 {
        var acc: f32 = 0.0;
        for (0..sketch_dim) |i| {
            const w = i >> 6;
            const sh: u6 = @intCast(i & 63);
            const s: f32 = if (((self.k_sign[w] >> sh) & 1) == 1) 1.0 else -1.0;
            const m: f32 = if (((self.k_mag[w] >> sh) & 1) == 1) lloyd2_high else lloyd2_low;
            acc += q_proj[i] * s * m;
        }
        return acc * @as(f32, @floatCast(self.gamma));
    }
};

// ── Step 2: Bit-Indexed Fenwick Stack (<= 24 roots, m_r & s_u only) ──────

pub const FenwickResidual = struct {
    m_rem: i64 = 0,
    p_bar: f32 = 0.0,
    a: i64 = 0,
    z: i64 = 0,
    u_bar: []f32,
};

pub const SubBlockSubtract = struct {
    chunk_idx: usize,
    m_sub: i64,
    s_p_sub: i64,
    sum_u: []const f32,
};

/// Bit-indexed Fenwick carry-stack holding at most 24 FP32 first-moment roots `(m_r, s_u)`.
/// Contains no second-moment accumulator (`s_u2`).
pub const FenwickStack = struct {
    pub const Root = struct {
        m_r: i64,
        s_p: i64,
        a: i64,
        z: i64,
        s_u: []f32,
    };

    gpa: std.mem.Allocator,
    dim: usize,
    chunk_size: usize,
    roots: [max_roots]?Root = @splat(null),
    n_chunks: usize = 0,
    total_rows: i64 = 0,

    pub fn init(gpa: std.mem.Allocator, dim: usize, chunk_size: usize) FenwickStack {
        return .{ .gpa = gpa, .dim = dim, .chunk_size = chunk_size };
    }

    pub fn deinit(self: *FenwickStack) void {
        for (&self.roots) |*slot| {
            if (slot.*) |rt| {
                self.gpa.free(rt.s_u);
                slot.* = null;
            }
        }
        self.n_chunks = 0;
        self.total_rows = 0;
    }

    pub fn reset(self: *FenwickStack) void {
        self.deinit();
    }

    pub fn clone(self: *const FenwickStack, gpa: std.mem.Allocator) !FenwickStack {
        var out = FenwickStack.init(gpa, self.dim, self.chunk_size);
        errdefer out.deinit();
        out.n_chunks = self.n_chunks;
        out.total_rows = self.total_rows;
        for (0..max_roots) |b| {
            if (self.roots[b]) |rt| {
                const su = try gpa.alloc(f32, self.dim);
                @memcpy(su, rt.s_u);
                out.roots[b] = .{
                    .m_r = rt.m_r,
                    .s_p = rt.s_p,
                    .a = rt.a,
                    .z = rt.z,
                    .s_u = su,
                };
            }
        }
        return out;
    }

    /// O(1) root bit index owning finalized chunk `i < m` (`m == n_chunks`).
    pub inline fn rootBitFor(i: usize, m: usize) usize {
        std.debug.assert(i < m);
        const x: u32 = @intCast(i ^ m);
        return 31 - @clz(x);
    }

    pub fn activeRootCount(self: *const FenwickStack) usize {
        return @popCount(self.n_chunks);
    }

    pub fn totalMass(self: *const FenwickStack) i64 {
        var sum: i64 = 0;
        for (self.roots) |slot| if (slot) |rt| {
            sum += rt.m_r;
        };
        return sum;
    }

    /// Carry-merge a finalized chunk `(chunk_count, chunk_sp, chunk_a, chunk_z, chunk_sum_u)`.
    pub fn finalizeChunk(
        self: *FenwickStack,
        chunk_count: i64,
        chunk_sp: i64,
        chunk_a: i64,
        chunk_z: i64,
        chunk_sum_u: []const f32,
    ) !void {
        std.debug.assert(chunk_sum_u.len == self.dim);
        std.debug.assert(chunk_count > 0);
        if (self.n_chunks >= (@as(usize, 1) << max_roots) - 1) return error.FenwickStackFull;

        const carry_u = try self.gpa.alloc(f32, self.dim);
        errdefer self.gpa.free(carry_u);
        @memcpy(carry_u, chunk_sum_u);
        var carry_m = chunk_count;
        var carry_sp = chunk_sp;
        var carry_a = chunk_a;
        var carry_z = chunk_z;

        var b: usize = 0;
        while (b < max_roots) : (b += 1) {
            if (self.roots[b]) |existing| {
                carry_m += existing.m_r;
                carry_sp += existing.s_p;
                carry_a = @min(carry_a, existing.a);
                carry_z = @max(carry_z, existing.z);
                for (carry_u, existing.s_u) |*dst, src| dst.* += src;
                self.gpa.free(existing.s_u);
                self.roots[b] = null;
            } else {
                self.roots[b] = .{
                    .m_r = carry_m,
                    .s_p = carry_sp,
                    .a = carry_a,
                    .z = carry_z,
                    .s_u = carry_u,
                };
                self.n_chunks += 1;
                self.total_rows += chunk_count;
                return;
            }
        }
        return error.FenwickStackFull;
    }

    /// Build residual roots for `router == .dsa` (arbitrary individual selected rows `j`).
    /// Strictly enforces `m_causal <= self.n_chunks` (returns `error.CausalBoundViolation` if a root
    /// already absorbed chunks `>= m_causal`) and `m_rem > 0`.
    pub fn buildResidualsRows(
        self: *const FenwickStack,
        sink_tokens: usize,
        m_causal: usize,
        ratio: i64,
        selected_indices: []const i32,
        selected_u_pre_rope: []const f32,
        scratch_alloc: std.mem.Allocator,
        out_residuals: []FenwickResidual,
    ) !usize {
        if (m_causal < self.n_chunks) return error.CausalBoundViolation;
        std.debug.assert(selected_u_pre_rope.len == selected_indices.len * self.dim);

        const M = self.n_chunks;
        const limit_row: i64 = @as(i64, @intCast(sink_tokens + m_causal * self.chunk_size));
        const sink_i64: i64 = @intCast(sink_tokens);

        var work_m: [max_roots]i64 = @splat(0);
        var work_sp: [max_roots]i64 = @splat(0);
        var work_a: [max_roots]i64 = @splat(0);
        var work_z: [max_roots]i64 = @splat(0);
        var work_active: [max_roots]bool = @splat(false);
        const work_u = try scratch_alloc.alloc(f64, max_roots * self.dim);
        defer scratch_alloc.free(work_u);
        @memset(work_u, 0.0);

        for (0..max_roots) |b| {
            if (self.roots[b]) |rt| {
                work_m[b] = rt.m_r;
                work_sp[b] = rt.s_p;
                work_a[b] = rt.a;
                work_z[b] = rt.z;
                work_active[b] = true;
                const dst = work_u[b * self.dim ..][0..self.dim];
                for (dst, rt.s_u) |*d, s| d.* = s;
            }
        }

        // Deduplicate valid selected indices in `[sink_tokens, sink_tokens + m_causal * chunk_size)`.
        const Entry = struct { row: i32, pos: usize };
        const entries = try scratch_alloc.alloc(Entry, selected_indices.len);
        defer scratch_alloc.free(entries);
        var ne: usize = 0;
        for (selected_indices, 0..) |idx, pos| {
            if (idx < 0) continue;
            const r: i64 = idx;
            if (r < sink_i64 or r >= limit_row) continue;
            entries[ne] = .{ .row = idx, .pos = pos };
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

        for (entries[0..nu]) |e| {
            const r_i64: i64 = e.row;
            const chunk_i: usize = @intCast(@divTrunc(r_i64 - sink_i64, @as(i64, @intCast(self.chunk_size))));
            if (chunk_i >= M) continue;
            const root_b = rootBitFor(chunk_i, M);
            if (!work_active[root_b]) continue;
            work_m[root_b] -= 1;
            work_sp[root_b] -= r_i64 * ratio;
            const dst = work_u[root_b * self.dim ..][0..self.dim];
            const src = selected_u_pre_rope[e.pos * self.dim ..][0..self.dim];
            for (dst, src) |*d, x| d.* -= x;
        }

        var out_n: usize = 0;
        for (0..max_roots) |b| {
            if (!work_active[b] or work_m[b] <= 0) continue;
            if (out_n >= out_residuals.len) break;
            const dst = &out_residuals[out_n];
            const inv: f64 = 1.0 / @as(f64, @floatFromInt(work_m[b]));
            const src = work_u[b * self.dim ..][0..self.dim];
            for (dst.u_bar, src) |*o, s| o.* = @floatCast(s * inv);
            dst.m_rem = work_m[b];
            dst.p_bar = @floatCast(@as(f64, @floatFromInt(work_sp[b])) * inv);
            dst.a = work_a[b];
            dst.z = work_z[b];
            out_n += 1;
        }
        return out_n;
    }

    /// Build residual roots for `router == .qjl` (sub-block subtraction).
    /// Strictly enforces `m_causal <= self.n_chunks` and `m_rem > 0`.
    pub fn buildResidualsSubBlocks(
        self: *const FenwickStack,
        m_causal: usize,
        subs: []const SubBlockSubtract,
        scratch_alloc: std.mem.Allocator,
        out_residuals: []FenwickResidual,
    ) !usize {
        if (m_causal < self.n_chunks) return error.CausalBoundViolation;
        const M = self.n_chunks;
        var work_m: [max_roots]i64 = @splat(0);
        var work_sp: [max_roots]i64 = @splat(0);
        var work_a: [max_roots]i64 = @splat(0);
        var work_z: [max_roots]i64 = @splat(0);
        var work_active: [max_roots]bool = @splat(false);
        const work_u = try scratch_alloc.alloc(f64, max_roots * self.dim);
        defer scratch_alloc.free(work_u);
        @memset(work_u, 0.0);

        for (0..max_roots) |b| {
            if (self.roots[b]) |rt| {
                work_m[b] = rt.m_r;
                work_sp[b] = rt.s_p;
                work_a[b] = rt.a;
                work_z[b] = rt.z;
                work_active[b] = true;
                const dst = work_u[b * self.dim ..][0..self.dim];
                for (dst, rt.s_u) |*d, s| d.* = s;
            }
        }

        for (subs) |sb| {
            if (sb.chunk_idx >= M) continue;
            std.debug.assert(sb.sum_u.len == self.dim);
            const root_b = rootBitFor(sb.chunk_idx, M);
            if (!work_active[root_b]) continue;
            work_m[root_b] -= sb.m_sub;
            work_sp[root_b] -= sb.s_p_sub;
            const dst = work_u[root_b * self.dim ..][0..self.dim];
            for (dst, sb.sum_u) |*d, x| d.* -= x;
        }

        var out_n: usize = 0;
        for (0..max_roots) |b| {
            if (!work_active[b] or work_m[b] <= 0) continue;
            if (out_n >= out_residuals.len) break;
            const dst = &out_residuals[out_n];
            const inv: f64 = 1.0 / @as(f64, @floatFromInt(work_m[b]));
            const src = work_u[b * self.dim ..][0..self.dim];
            for (dst.u_bar, src) |*o, s| o.* = @floatCast(s * inv);
            dst.m_rem = work_m[b];
            dst.p_bar = @floatCast(@as(f64, @floatFromInt(work_sp[b])) * inv);
            dst.a = work_a[b];
            dst.z = work_z[b];
            out_n += 1;
        }
        return out_n;
    }
};

/// Complete per-KV-source host state combining `FenwickStack`, per-layer `RademacherFwht128`,
/// open partial chunk accumulator (with row retention for exact QJL routing over chunks),
/// and causal prefill staging buffer.
pub const SharedMlaState = struct {
    gpa: std.mem.Allocator,
    dim: usize,
    chunk_size: usize,
    stack: FenwickStack,
    rademacher: RademacherFwht128,
    subspace: ?MlaSubspace = null,
    // Open partial chunk (< chunk_size) so rows past the last full chunk remain conserved.
    open_m: i64 = 0,
    open_sp: i64 = 0,
    open_a: i64 = 0,
    open_z: i64 = 0,
    open_u: []f32,
    // Optional sink prefix rows (< sink_tokens) excluded from Fenwick chunks.
    sink_tokens: usize,
    sink_count: usize = 0,
    // Staged unmerged pre-RoPE rows for the active prefill chunk (causal isolation across consumers).
    staged_rows: []f32 = &.{},
    staged_cap: usize = 0,
    staged_count: usize = 0,
    staged_base: i64 = 0,
    staged_g0: i64 = 0,
    staged_ratio: i64 = 1,
    total_rows: i64 = 0,

    pub fn init(gpa: std.mem.Allocator, dim: usize, cfg: Config, layer_seed: u64) !SharedMlaState {
        const open_u = try gpa.alloc(f32, dim);
        @memset(open_u, 0.0);
        return .{
            .gpa = gpa,
            .dim = dim,
            .chunk_size = cfg.chunk_size,
            .stack = FenwickStack.init(gpa, dim, cfg.chunk_size),
            .rademacher = RademacherFwht128.init(layer_seed),
            .open_u = open_u,
            .sink_tokens = cfg.sink_tokens,
        };
    }

    pub fn deinit(self: *SharedMlaState) void {
        self.stack.deinit();
        if (self.subspace) |*sub| sub.deinit();
        self.subspace = null;
        self.gpa.free(self.open_u);
        if (self.staged_cap > 0) self.gpa.free(self.staged_rows);
        self.staged_rows = &.{};
        self.staged_cap = 0;
        self.staged_count = 0;
    }

    pub fn reset(self: *SharedMlaState) void {
        self.stack.reset();
        self.open_m = 0;
        self.open_sp = 0;
        self.open_a = 0;
        self.open_z = 0;
        @memset(self.open_u, 0.0);
        self.sink_count = 0;
        self.staged_count = 0;
        self.staged_base = 0;
        self.staged_g0 = 0;
        self.staged_ratio = 1;
        self.total_rows = 0;
    }

    pub fn ensureSubspace(self: *SharedMlaState, d_nope: usize, seed: u64) !void {
        if (self.subspace != null or d_nope == 0) return;
        const rank = @min(d_nope, sketch_dim / 2);
        self.subspace = try MlaSubspace.initDeterministic(self.gpa, d_nope, rank, seed, false);
    }

    /// Project `[0..rope_off)` (NoPE) via `subspace` (`V_64`) and `[rope_off..]` (RoPE) via
    /// `LowDriftMask` (`Pi_rot`) into a 128-dim sketch input for `RademacherFwht128`.
    pub fn projectSketchInput(
        self: *const SharedMlaState,
        vec: []const f32,
        rope_off: usize,
        low_drift: *const LowDriftMask,
        out: *[sketch_dim]f32,
    ) void {
        @memset(out, 0.0);
        const half_s = sketch_dim / 2;
        if (self.subspace) |*sub| {
            std.debug.assert(sub.d_nope == rope_off and sub.rank <= half_s);
            sub.project(vec[0..rope_off], out[0..sub.rank]);
        } else {
            const n = @min(rope_off, half_s);
            @memcpy(out[0..n], vec[0..n]);
        }
        const rope_len = @min(vec.len - rope_off, half_s);
        @memcpy(out[half_s .. half_s + rope_len], vec[rope_off .. rope_off + rope_len]);
        const n_pairs = @min(low_drift.n_pairs, rope_len / 2);
        for (0..n_pairs) |m| {
            if (!low_drift.isLowDrift(m)) {
                out[half_s + 2 * m] = 0.0;
                out[half_s + 2 * m + 1] = 0.0;
            }
        }
    }

    pub fn clone(self: *const SharedMlaState, gpa: std.mem.Allocator) !SharedMlaState {
        var st = try self.stack.clone(gpa);
        errdefer st.deinit();
        var sub_copy: ?MlaSubspace = null;
        errdefer if (sub_copy) |*sc| sc.deinit();
        if (self.subspace) |*sub| {
            const v_copy = try gpa.alloc(f32, sub.v_rows.len);
            @memcpy(v_copy, sub.v_rows);
            sub_copy = .{
                .gpa = gpa,
                .d_nope = sub.d_nope,
                .rank = sub.rank,
                .apply_h512 = sub.apply_h512,
                .v_rows = v_copy,
            };
        }
        const open_u = try gpa.alloc(f32, self.dim);
        errdefer gpa.free(open_u);
        @memcpy(open_u, self.open_u);
        var staged: []f32 = &.{};
        if (self.staged_count > 0) {
            staged = try gpa.alloc(f32, self.staged_count * self.dim);
            @memcpy(staged, self.staged_rows[0 .. self.staged_count * self.dim]);
        }
        return .{
            .gpa = gpa,
            .dim = self.dim,
            .chunk_size = self.chunk_size,
            .stack = st,
            .rademacher = self.rademacher,
            .subspace = sub_copy,
            .open_m = self.open_m,
            .open_sp = self.open_sp,
            .open_a = self.open_a,
            .open_z = self.open_z,
            .open_u = open_u,
            .sink_tokens = self.sink_tokens,
            .sink_count = self.sink_count,
            .staged_rows = staged,
            .staged_cap = self.staged_count,
            .staged_count = self.staged_count,
            .staged_base = self.staged_base,
            .staged_g0 = self.staged_g0,
            .staged_ratio = self.staged_ratio,
            .total_rows = self.total_rows,
        };
    }

    pub fn stageChunk(self: *SharedMlaState, pre_rope_rows: []const f32, base_row: i64, g0: i64, ratio: i64) !void {
        if (self.staged_count > 0) try self.commitStaged();
        std.debug.assert(pre_rope_rows.len % self.dim == 0);
        const n = pre_rope_rows.len / self.dim;
        if (n == 0) return;
        if (n > self.staged_cap) {
            const new_buf = try self.gpa.alloc(f32, n * self.dim);
            if (self.staged_cap > 0) self.gpa.free(self.staged_rows);
            self.staged_rows = new_buf;
            self.staged_cap = n;
        }
        @memcpy(self.staged_rows[0 .. n * self.dim], pre_rope_rows);
        self.staged_count = n;
        self.staged_base = base_row;
        self.staged_g0 = g0;
        self.staged_ratio = ratio;
    }

    pub fn commitStaged(self: *SharedMlaState) !void {
        const n = self.staged_count;
        if (n == 0) return;
        self.staged_count = 0;
        for (0..n) |i| {
            const r_idx = self.staged_base + @as(i64, @intCast(i));
            const tok_pos = (self.staged_g0 + @as(i64, @intCast(i))) * self.staged_ratio;
            try self.pushRow(self.staged_rows[i * self.dim ..][0..self.dim], r_idx, tok_pos);
        }
    }

    pub fn pushRow(self: *SharedMlaState, u_pre_rope: []const f32, row_idx: i64, tok_pos: i64) !void {
        std.debug.assert(u_pre_rope.len == self.dim);
        self.total_rows += 1;
        if (row_idx < @as(i64, @intCast(self.sink_tokens))) {
            self.sink_count += 1;
            return;
        }
        if (self.open_m == 0) {
            self.open_a = tok_pos;
            self.open_z = tok_pos;
        } else {
            self.open_a = @min(self.open_a, tok_pos);
            self.open_z = @max(self.open_z, tok_pos);
        }
        self.open_m += 1;
        self.open_sp += tok_pos;
        for (self.open_u, u_pre_rope) |*d, x| d.* += x;
        if (@as(usize, @intCast(self.open_m)) == self.chunk_size) {
            try self.stack.finalizeChunk(self.open_m, self.open_sp, self.open_a, self.open_z, self.open_u);
            self.open_m = 0;
            self.open_sp = 0;
            self.open_a = 0;
            self.open_z = 0;
            @memset(self.open_u, 0.0);
        }
    }

    /// Build residuals across finalized Fenwick roots, open partial chunk, and intra-chunk causal tail.
    pub fn buildResidualsCausal(
        self: *const SharedMlaState,
        ratio: i64,
        causal_limit: i64,
        selected_indices: []const i32,
        selected_u_pre_rope: []const f32,
        extra_rows: []const f32,
        extra_base: i64,
        scratch_alloc: std.mem.Allocator,
        out_residuals: []FenwickResidual,
    ) !usize {
        var out_n = try self.stack.buildResidualsRows(
            self.sink_tokens,
            self.stack.n_chunks,
            ratio,
            selected_indices,
            selected_u_pre_rope,
            scratch_alloc,
            out_residuals,
        );

        const open_start: i64 = @as(i64, @intCast(self.sink_tokens + self.stack.n_chunks * self.chunk_size));
        const extra_n: i64 = @intCast(extra_rows.len / self.dim);
        const upper = @min(causal_limit, self.total_rows + extra_n);

        // Deduplicate selected rows once for open chunk + intra-chunk tail.
        const Entry = struct { row: i32, pos: usize };
        const entries = try scratch_alloc.alloc(Entry, selected_indices.len);
        defer scratch_alloc.free(entries);
        var ne: usize = 0;
        for (selected_indices, 0..) |idx, pos| {
            if (idx < 0 or @as(i64, idx) >= upper) continue;
            entries[ne] = .{ .row = idx, .pos = pos };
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

        const acc_u = try scratch_alloc.alloc(f64, self.dim);
        defer scratch_alloc.free(acc_u);

        // Open partial chunk.
        if (self.open_m > 0 and open_start < causal_limit and out_n < out_residuals.len) {
            const open_end = open_start + self.open_m;
            var m_rem = self.open_m;
            var sp_rem = self.open_sp;
            for (acc_u, self.open_u) |*d, s| d.* = s;
            for (uniq) |e| {
                const r: i64 = e.row;
                if (r < open_start or r >= open_end) continue;
                m_rem -= 1;
                sp_rem -= r * ratio;
                const src = selected_u_pre_rope[e.pos * self.dim ..][0..self.dim];
                for (acc_u, src) |*d, x| d.* -= x;
            }
            if (m_rem > 0) {
                const dst = &out_residuals[out_n];
                const inv: f64 = 1.0 / @as(f64, @floatFromInt(m_rem));
                for (dst.u_bar, acc_u) |*o, s| o.* = @floatCast(s * inv);
                dst.m_rem = m_rem;
                dst.p_bar = @floatCast(@as(f64, @floatFromInt(sp_rem)) * inv);
                dst.a = self.open_a;
                dst.z = self.open_z;
                out_n += 1;
            }
        }

        // Intra-chunk causal tail.
        if (extra_n > 0 and extra_base < causal_limit and out_n < out_residuals.len) {
            const sink_i64: i64 = @intCast(self.sink_tokens);
            const end_row = @min(extra_base + extra_n, causal_limit);
            var m_rem: i64 = 0;
            var sp_rem: i64 = 0;
            var a_min: i64 = std.math.maxInt(i64);
            var z_max: i64 = 0;
            @memset(acc_u, 0.0);
            var ui: usize = 0;
            while (ui < uniq.len and @as(i64, uniq[ui].row) < @max(extra_base, sink_i64)) : (ui += 1) {}
            var r: i64 = @max(extra_base, sink_i64);
            while (r < end_row) : (r += 1) {
                while (ui < uniq.len and @as(i64, uniq[ui].row) < r) : (ui += 1) {}
                if (ui < uniq.len and @as(i64, uniq[ui].row) == r) continue;
                const local_i: usize = @intCast(r - extra_base);
                const src = extra_rows[local_i * self.dim ..][0..self.dim];
                for (acc_u, src) |*d, x| d.* += x;
                const tpos = r * ratio;
                if (m_rem == 0) {
                    a_min = tpos;
                    z_max = tpos;
                } else {
                    z_max = tpos;
                }
                m_rem += 1;
                sp_rem += tpos;
            }
            if (m_rem > 0) {
                const dst = &out_residuals[out_n];
                const inv: f64 = 1.0 / @as(f64, @floatFromInt(m_rem));
                for (dst.u_bar, acc_u) |*o, s| o.* = @floatCast(s * inv);
                dst.m_rem = m_rem;
                dst.p_bar = @floatCast(@as(f64, @floatFromInt(sp_rem)) * inv);
                dst.a = a_min;
                dst.z = z_max;
                out_n += 1;
            }
        }
        return out_n;
    }

    /// Reusable per-chunk scratch for causal Fenwick residual construction across many prefill rows.
    /// Eliminates per-row heap allocations, duplicate sorting, full-root copies, redundant root
    /// division/RoPE rotations for untouched roots, and O(L^2) intra-chunk tail rebuilds.
    pub const CausalResidualScratch = struct {
        gpa: std.mem.Allocator,
        dim: usize,
        chunk_size: usize,
        sink_tokens: usize,
        n_chunks: usize,
        open_m_init: i64,
        open_sp_init: i64,
        open_a: i64,
        open_z: i64,
        extra_base: i64,
        extra_n: i64,
        seen_gen: []u32,
        gen: u32 = 0,
        // Per-root scratch and cached unsubtracted post-RoPE values.
        base_active: [max_roots]bool = @splat(false),
        base_m: [max_roots]i64 = @splat(0),
        base_sp: [max_roots]i64 = @splat(0),
        base_a: [max_roots]i64 = @splat(0),
        base_z: [max_roots]i64 = @splat(0),
        base_u_post: []f32, // [max_roots * dim]
        work_u: []f64, // [max_roots * dim]
        work_m: [max_roots]i64 = @splat(0),
        work_sp: [max_roots]i64 = @splat(0),
        dirty_root: [max_roots]bool = @splat(false),
        dirty_list: [max_roots]u8 = undefined,
        dirty_count: usize = 0,
        // Open partial chunk scratch and cached unsubtracted post-RoPE vector.
        open_base_u_post: []f32, // [dim]
        open_work_u: []f64, // [dim]
        open_work_m: i64 = 0,
        open_work_sp: i64 = 0,
        open_dirty: bool = false,
        // Incremental intra-chunk causal tail prefix sum.
        tail_prefix_u: []f64, // [dim]
        tail_work_u: []f64, // [dim]
        tail_prefix_m: i64 = 0,
        tail_prefix_sp: i64 = 0,
        tail_prefix_a: i64 = std.math.maxInt(i64),
        tail_prefix_z: i64 = 0,
        tail_end_row: i64 = 0,
        tail_work_m: i64 = 0,
        tail_work_sp: i64 = 0,
        tail_dirty: bool = false,
        // Reusable scratch for dividing dirty roots before forward RoPE.
        tmp_u_bar: []f32, // [dim]

        pub fn init(
            gpa: std.mem.Allocator,
            qstate: *const SharedMlaState,
            max_causal_end: usize,
            extra_rows: []const f32,
            extra_base: i64,
            freqs: []const f32,
            rope_off: usize,
        ) !CausalResidualScratch {
            const d = qstate.dim;
            const seen_gen = try gpa.alloc(u32, @max(@as(usize, 1), max_causal_end));
            errdefer gpa.free(seen_gen);
            @memset(seen_gen, 0);

            const base_u_post = try gpa.alloc(f32, max_roots * d);
            errdefer gpa.free(base_u_post);
            const work_u = try gpa.alloc(f64, max_roots * d);
            errdefer gpa.free(work_u);
            const open_base_u_post = try gpa.alloc(f32, d);
            errdefer gpa.free(open_base_u_post);
            const open_work_u = try gpa.alloc(f64, d);
            errdefer gpa.free(open_work_u);
            const tail_prefix_u = try gpa.alloc(f64, d);
            errdefer gpa.free(tail_prefix_u);
            @memset(tail_prefix_u, 0.0);
            const tail_work_u = try gpa.alloc(f64, d);
            errdefer gpa.free(tail_work_u);
            const tmp_u_bar = try gpa.alloc(f32, d);
            errdefer gpa.free(tmp_u_bar);

            var self = CausalResidualScratch{
                .gpa = gpa,
                .dim = d,
                .chunk_size = qstate.chunk_size,
                .sink_tokens = qstate.sink_tokens,
                .n_chunks = qstate.stack.n_chunks,
                .open_m_init = qstate.open_m,
                .open_sp_init = qstate.open_sp,
                .open_a = qstate.open_a,
                .open_z = qstate.open_z,
                .extra_base = extra_base,
                .extra_n = @intCast(extra_rows.len / d),
                .seen_gen = seen_gen,
                .base_u_post = base_u_post,
                .work_u = work_u,
                .open_base_u_post = open_base_u_post,
                .open_work_u = open_work_u,
                .tail_prefix_u = tail_prefix_u,
                .tail_work_u = tail_work_u,
                .tmp_u_bar = tmp_u_bar,
                .tail_end_row = @max(extra_base, @as(i64, @intCast(qstate.sink_tokens))),
            };

            // Precompute immutable unsubtracted post-RoPE vectors for active roots and open chunk.
            for (0..max_roots) |b| {
                if (qstate.stack.roots[b]) |rt| {
                    self.base_active[b] = true;
                    self.base_m[b] = rt.m_r;
                    self.base_sp[b] = rt.s_p;
                    self.base_a[b] = rt.a;
                    self.base_z[b] = rt.z;
                    if (rt.m_r > 0) {
                        const inv: f64 = 1.0 / @as(f64, @floatFromInt(rt.m_r));
                        const dst = self.base_u_post[b * d ..][0..d];
                        for (dst, rt.s_u) |*o, s| o.* = @floatCast(@as(f64, s) * inv);
                        const p_bar: f32 = @floatCast(@as(f64, @floatFromInt(rt.s_p)) * inv);
                        dyadic.rotateTailInterleaved(dst, rope_off, freqs, p_bar, false);
                    }
                }
            }
            if (qstate.open_m > 0) {
                const inv: f64 = 1.0 / @as(f64, @floatFromInt(qstate.open_m));
                for (self.open_base_u_post, qstate.open_u) |*o, s| o.* = @floatCast(@as(f64, s) * inv);
                const p_bar: f32 = @floatCast(@as(f64, @floatFromInt(qstate.open_sp)) * inv);
                dyadic.rotateTailInterleaved(self.open_base_u_post, rope_off, freqs, p_bar, false);
            }
            return self;
        }

        pub fn deinit(self: *CausalResidualScratch) void {
            self.gpa.free(self.seen_gen);
            self.gpa.free(self.base_u_post);
            self.gpa.free(self.work_u);
            self.gpa.free(self.open_base_u_post);
            self.gpa.free(self.open_work_u);
            self.gpa.free(self.tail_prefix_u);
            self.gpa.free(self.tail_work_u);
            self.gpa.free(self.tmp_u_bar);
        }

        inline fn addF32IntoF64(dst: []f64, src: []const f32) void {
            const V = @Vector(4, f64);
            const Vf = @Vector(4, f32);
            var i: usize = 0;
            while (i + 4 <= dst.len) : (i += 4) {
                const d_v: V = dst[i..][0..4].*;
                const s_v: Vf = src[i..][0..4].*;
                dst[i..][0..4].* = d_v + @as(V, s_v);
            }
            while (i < dst.len) : (i += 1) dst[i] += src[i];
        }

        inline fn subF32IntoF64(dst: []f64, src: []const f32) void {
            const V = @Vector(4, f64);
            const Vf = @Vector(4, f32);
            var i: usize = 0;
            while (i + 4 <= dst.len) : (i += 4) {
                const d_v: V = dst[i..][0..4].*;
                const s_v: Vf = src[i..][0..4].*;
                dst[i..][0..4].* = d_v - @as(V, s_v);
            }
            while (i < dst.len) : (i += 1) dst[i] -= src[i];
        }

        inline fn copyF32IntoF64(dst: []f64, src: []const f32) void {
            const V = @Vector(4, f64);
            const Vf = @Vector(4, f32);
            var i: usize = 0;
            while (i + 4 <= dst.len) : (i += 4) {
                const s_v: Vf = src[i..][0..4].*;
                dst[i..][0..4].* = @as(V, s_v);
            }
            while (i < dst.len) : (i += 1) dst[i] = src[i];
        }

        inline fn scaleF64IntoF32(dst: []f32, src: []const f64, inv: f64) void {
            const V = @Vector(4, f64);
            const inv_v: V = @splat(inv);
            var i: usize = 0;
            while (i + 4 <= dst.len) : (i += 4) {
                const s_v: V = src[i..][0..4].*;
                const r_v: @Vector(4, f32) = @floatCast(s_v * inv_v);
                dst[i..][0..4].* = r_v;
            }
            while (i < dst.len) : (i += 1) dst[i] = @floatCast(src[i] * inv);
        }

        /// Advance the running intra-chunk causal tail prefix sum to `min(extra_base + extra_n, causal_limit)`.
        pub fn advanceTail(self: *CausalResidualScratch, ratio: i64, causal_limit: i64, extra_rows: []const f32) void {
            if (self.extra_n <= 0 or self.extra_base >= causal_limit) return;
            const end_row = @min(self.extra_base + self.extra_n, causal_limit);
            var r = self.tail_end_row;
            while (r < end_row) : (r += 1) {
                const local_i: usize = @intCast(r - self.extra_base);
                const src = extra_rows[local_i * self.dim ..][0..self.dim];
                addF32IntoF64(self.tail_prefix_u, src);
                const tpos = r * ratio;
                if (self.tail_prefix_m == 0) {
                    self.tail_prefix_a = tpos;
                    self.tail_prefix_z = tpos;
                } else {
                    self.tail_prefix_z = tpos;
                }
                self.tail_prefix_m += 1;
                self.tail_prefix_sp += tpos;
            }
            if (end_row > self.tail_end_row) self.tail_end_row = end_row;
        }

        /// Emit post-RoPE residual vectors and `log(m_rem) + log_eta` directly into GPU upload buffers.
        /// `get_pre_rope` returns the pre-RoPE `[dim]` f32 slice for entry index `ki` (called at most
        /// once per unique valid selected index in `[sink, upper)`).
        pub fn emitRow(
            self: *CausalResidualScratch,
            qstate: *const SharedMlaState,
            ratio: i64,
            causal_limit: i64,
            selected_indices: []const i32,
            extra_rows: []const f32,
            freqs: []const f32,
            rope_off: usize,
            log_eta: f32,
            max_res: usize,
            out_b_vals: []f32,
            out_log_m: []f32,
            ctx_ptr: anytype,
            comptime get_pre_rope: fn (@TypeOf(ctx_ptr), usize, i32) []const f32,
        ) usize {
            const d = self.dim;
            const M = self.n_chunks;
            const sink_i64: i64 = @intCast(self.sink_tokens);
            const open_start: i64 = @intCast(self.sink_tokens + M * self.chunk_size);
            const open_end: i64 = open_start + self.open_m_init;
            const tail_start: i64 = @max(self.extra_base, sink_i64);
            const upper: i64 = @min(causal_limit, qstate.total_rows + self.extra_n);

            // Keep the intra-chunk tail prefix sum monotonic across prefill rows.
            self.advanceTail(ratio, causal_limit, extra_rows);

            // Generation-stamp deduplication in O(K).
            self.gen +%= 1;
            if (self.gen == 0) {
                @memset(self.seen_gen, 0);
                self.gen = 1;
            }
            const cur_gen = self.gen;

            self.dirty_count = 0;
            self.open_dirty = false;
            self.tail_dirty = false;

            const has_open = self.open_m_init > 0 and open_start < causal_limit;
            const has_tail = self.extra_n > 0 and self.extra_base < causal_limit and self.tail_prefix_m > 0;
            const chunk_i64: i64 = @intCast(self.chunk_size);

            for (selected_indices, 0..) |idx, ki| {
                if (idx < 0) continue;
                const r: i64 = idx;
                if (r < sink_i64 or r >= upper) continue;
                const iu: usize = @intCast(idx);
                if (iu < self.seen_gen.len) {
                    if (self.seen_gen[iu] == cur_gen) continue;
                    self.seen_gen[iu] = cur_gen;
                }

                if (r < open_start) {
                    const chunk_i: usize = @intCast(@divTrunc(r - sink_i64, chunk_i64));
                    if (chunk_i < M) {
                        const root_b = FenwickStack.rootBitFor(chunk_i, M);
                        if (self.base_active[root_b]) {
                            if (!self.dirty_root[root_b]) {
                                self.dirty_root[root_b] = true;
                                self.dirty_list[self.dirty_count] = @intCast(root_b);
                                self.dirty_count += 1;
                                self.work_m[root_b] = self.base_m[root_b];
                                self.work_sp[root_b] = self.base_sp[root_b];
                                copyF32IntoF64(self.work_u[root_b * d ..][0..d], qstate.stack.roots[root_b].?.s_u);
                            }
                            self.work_m[root_b] -= 1;
                            self.work_sp[root_b] -= r * ratio;
                            subF32IntoF64(self.work_u[root_b * d ..][0..d], get_pre_rope(ctx_ptr, ki, idx));
                        }
                    }
                }
                if (has_open and r >= open_start and r < open_end) {
                    if (!self.open_dirty) {
                        self.open_dirty = true;
                        self.open_work_m = self.open_m_init;
                        self.open_work_sp = self.open_sp_init;
                        copyF32IntoF64(self.open_work_u, qstate.open_u);
                    }
                    self.open_work_m -= 1;
                    self.open_work_sp -= r * ratio;
                    subF32IntoF64(self.open_work_u, get_pre_rope(ctx_ptr, ki, idx));
                }
                if (has_tail and r >= tail_start and r < self.tail_end_row) {
                    if (!self.tail_dirty) {
                        self.tail_dirty = true;
                        self.tail_work_m = self.tail_prefix_m;
                        self.tail_work_sp = self.tail_prefix_sp;
                        @memcpy(self.tail_work_u, self.tail_prefix_u);
                    }
                    self.tail_work_m -= 1;
                    self.tail_work_sp -= r * ratio;
                    subF32IntoF64(self.tail_work_u, get_pre_rope(ctx_ptr, ki, idx));
                }
            }

            var out_bi: usize = 0;
            for (0..max_roots) |b| {
                if (!self.base_active[b] or out_bi >= max_res) continue;
                const u_dst = out_b_vals[out_bi * d ..][0..d];
                if (!self.dirty_root[b]) {
                    const m_rem = self.base_m[b];
                    if (m_rem <= 0) continue;
                    @memcpy(u_dst, self.base_u_post[b * d ..][0..d]);
                    out_log_m[out_bi] = @log(@as(f32, @floatFromInt(m_rem))) + log_eta;
                    out_bi += 1;
                } else {
                    const m_rem = self.work_m[b];
                    if (m_rem <= 0) continue;
                    const inv: f64 = 1.0 / @as(f64, @floatFromInt(m_rem));
                    scaleF64IntoF32(u_dst, self.work_u[b * d ..][0..d], inv);
                    const p_bar: f32 = @floatCast(@as(f64, @floatFromInt(self.work_sp[b])) * inv);
                    dyadic.rotateTailInterleaved(u_dst, rope_off, freqs, p_bar, false);
                    out_log_m[out_bi] = @log(@as(f32, @floatFromInt(m_rem))) + log_eta;
                    out_bi += 1;
                }
            }

            if (has_open and out_bi < max_res) {
                const u_dst = out_b_vals[out_bi * d ..][0..d];
                if (!self.open_dirty) {
                    @memcpy(u_dst, self.open_base_u_post);
                    out_log_m[out_bi] = @log(@as(f32, @floatFromInt(self.open_m_init))) + log_eta;
                    out_bi += 1;
                } else if (self.open_work_m > 0) {
                    const inv: f64 = 1.0 / @as(f64, @floatFromInt(self.open_work_m));
                    scaleF64IntoF32(u_dst, self.open_work_u, inv);
                    const p_bar: f32 = @floatCast(@as(f64, @floatFromInt(self.open_work_sp)) * inv);
                    dyadic.rotateTailInterleaved(u_dst, rope_off, freqs, p_bar, false);
                    out_log_m[out_bi] = @log(@as(f32, @floatFromInt(self.open_work_m))) + log_eta;
                    out_bi += 1;
                }
            }

            if (has_tail and out_bi < max_res) {
                const m_rem = if (self.tail_dirty) self.tail_work_m else self.tail_prefix_m;
                if (m_rem > 0) {
                    const u_dst = out_b_vals[out_bi * d ..][0..d];
                    const sp_rem = if (self.tail_dirty) self.tail_work_sp else self.tail_prefix_sp;
                    const src_u = if (self.tail_dirty) self.tail_work_u else self.tail_prefix_u;
                    const inv: f64 = 1.0 / @as(f64, @floatFromInt(m_rem));
                    scaleF64IntoF32(u_dst, src_u, inv);
                    const p_bar: f32 = @floatCast(@as(f64, @floatFromInt(sp_rem)) * inv);
                    dyadic.rotateTailInterleaved(u_dst, rope_off, freqs, p_bar, false);
                    out_log_m[out_bi] = @log(@as(f32, @floatFromInt(m_rem))) + log_eta;
                    out_bi += 1;
                }
            }

            for (self.dirty_list[0..self.dirty_count]) |bi| self.dirty_root[bi] = false;
            return out_bi;
        }
    };
};

// ── Step 3: 4-Bit Bit-Sliced QueryBitplanes & Shared+RoundRobin Selection ─

pub const QueryBitplanes = struct {
    planes: [4][2]u64,
    dq: f32,
    q_min: f32,
    bias: f32,

    pub fn fromQuery(q_proj: *const [sketch_dim]f32) QueryBitplanes {
        var q_min = q_proj[0];
        var q_max = q_proj[0];
        for (q_proj[1..]) |x| {
            q_min = @min(q_min, x);
            q_max = @max(q_max, x);
        }
        const dq: f32 = if (q_max == q_min) 0.0 else (q_max - q_min) / 15.0;
        const inv: f32 = if (dq == 0.0) 0.0 else 1.0 / dq;
        var planes: [4][2]u64 = @splat(.{ 0, 0 });
        for (q_proj, 0..) |x, i| {
            const q_int: u4 = if (dq == 0.0) 0 else @intFromFloat(std.math.clamp(@round((x - q_min) * inv), 0.0, 15.0));
            const w = i >> 6;
            const sh: u6 = @intCast(i & 63);
            inline for (0..4) |b| {
                if (((q_int >> @intCast(b)) & 1) == 1) {
                    planes[b][w] |= (@as(u64, 1) << sh);
                }
            }
        }
        var bias: f32 = -128.0 * q_min;
        inline for (0..4) |b| {
            const pc: f32 = @floatFromInt(@popCount(planes[b][0]) + @popCount(planes[b][1]));
            bias -= dq * @as(f32, @floatFromInt(@as(u32, 1) << @intCast(b))) * pc;
        }
        return .{ .planes = planes, .dq = dq, .q_min = q_min, .bias = bias };
    }

    pub fn scoreTile1(self: *const QueryBitplanes, tile: QjlTile1) f32 {
        const k0 = tile.k_bits[0];
        const k1 = tile.k_bits[1];
        const pc_k: f32 = @floatFromInt(@popCount(k0) + @popCount(k1));
        var dot_q_k: f32 = 0.0;
        inline for (0..4) |b| {
            const pc: f32 = @floatFromInt(@popCount(self.planes[b][0] & k0) + @popCount(self.planes[b][1] & k1));
            dot_q_k += @as(f32, @floatFromInt(@as(u32, 1) << @intCast(b))) * pc;
        }
        const sum_qs = self.bias + 2.0 * self.q_min * pc_k + 2.0 * self.dq * dot_q_k;
        return sum_qs * @as(f32, @floatCast(tile.gamma));
    }

    pub fn scoreTile2(self: *const QueryBitplanes, tile: QjlTile2) f32 {
        const s0 = tile.k_sign[0];
        const s1 = tile.k_sign[1];
        const m0 = tile.k_mag[0];
        const m1 = tile.k_mag[1];

        // Term 1: c_low * sum_i q_i * sign_i
        const pc_s: f32 = @floatFromInt(@popCount(s0) + @popCount(s1));
        var dot_q_s: f32 = 0.0;
        inline for (0..4) |b| {
            const pc: f32 = @floatFromInt(@popCount(self.planes[b][0] & s0) + @popCount(self.planes[b][1] & s1));
            dot_q_s += @as(f32, @floatFromInt(@as(u32, 1) << @intCast(b))) * pc;
        }
        const sum_qs = self.bias + 2.0 * self.q_min * pc_s + 2.0 * self.dq * dot_q_s;

        // Term 2: delta_c * sum_i q_i * sign_i * mag_i
        const sm0 = s0 & m0;
        const sm1 = s1 & m1;
        const pc_m: f32 = @floatFromInt(@popCount(m0) + @popCount(m1));
        const pc_sm: f32 = @floatFromInt(@popCount(sm0) + @popCount(sm1));
        var dot_q_m: f32 = 0.0;
        var dot_q_sm: f32 = 0.0;
        inline for (0..4) |b| {
            const wscale: f32 = @floatFromInt(@as(u32, 1) << @intCast(b));
            const pm: f32 = @floatFromInt(@popCount(self.planes[b][0] & m0) + @popCount(self.planes[b][1] & m1));
            const psm: f32 = @floatFromInt(@popCount(self.planes[b][0] & sm0) + @popCount(self.planes[b][1] & sm1));
            dot_q_m += wscale * pm;
            dot_q_sm += wscale * psm;
        }
        const sum_qsm = self.q_min * (2.0 * pc_sm - pc_m) + self.dq * (2.0 * dot_q_sm - dot_q_m);

        return (lloyd2_low * sum_qs + lloyd2_delta * sum_qsm) * @as(f32, @floatCast(tile.gamma));
    }
};

/// Select shared blocks `S_shared`, per-head picks `N_g`, and merge with rotating `order_RR^t`
/// and virtual-group union deduplication up to `top_p`.
pub fn selectSharedAndRoundRobin(
    gpa: std.mem.Allocator,
    scores: []const f32, // [num_heads * n_blocks]
    num_heads: usize,
    n_blocks: usize,
    k_shared: usize,
    k_per_head: usize,
    top_p: usize,
    round_step: usize,
    out_blocks: []usize,
) !usize {
    std.debug.assert(scores.len == num_heads * n_blocks);
    const budget = @min(top_p, @min(n_blocks, out_blocks.len));
    if (budget == 0 or num_heads == 0) return 0;
    if (n_blocks <= budget) {
        for (0..n_blocks) |b| out_blocks[b] = b;
        return n_blocks;
    }

    const picked = try gpa.alloc(bool, n_blocks);
    defer gpa.free(picked);
    @memset(picked, false);

    const IdxScore = struct { idx: usize, score: f32 };
    const shared_arr = try gpa.alloc(IdxScore, n_blocks);
    defer gpa.free(shared_arr);
    for (0..n_blocks) |b| {
        var best = -std.math.inf(f32);
        for (0..num_heads) |h| best = @max(best, scores[h * n_blocks + b]);
        shared_arr[b] = .{ .idx = b, .score = best };
    }
    std.sort.pdq(IdxScore, shared_arr, {}, struct {
        fn gt(_: void, a: IdxScore, b: IdxScore) bool {
            if (a.score != b.score) return a.score > b.score;
            return a.idx < b.idx;
        }
    }.gt);

    var n_out: usize = 0;
    const n_sh = @min(k_shared, budget);
    for (shared_arr[0..n_sh]) |it| {
        if (!picked[it.idx]) {
            picked[it.idx] = true;
            out_blocks[n_out] = it.idx;
            n_out += 1;
        }
    }
    if (n_out >= budget or k_per_head == 0) return n_out;

    // Pre-sort per-head candidate lists `N_g`.
    const per_head_k = @min(k_per_head, n_blocks);
    const head_lists = try gpa.alloc(usize, num_heads * per_head_k);
    defer gpa.free(head_lists);
    const tmp = try gpa.alloc(IdxScore, n_blocks);
    defer gpa.free(tmp);
    for (0..num_heads) |h| {
        for (0..n_blocks) |b| tmp[b] = .{ .idx = b, .score = scores[h * n_blocks + b] };
        std.sort.pdq(IdxScore, tmp, {}, struct {
            fn gt(_: void, a: IdxScore, b: IdxScore) bool {
                if (a.score != b.score) return a.score > b.score;
                return a.idx < b.idx;
            }
        }.gt);
        for (0..per_head_k) |k| head_lists[h * per_head_k + k] = tmp[k].idx;
    }

    // Merge virtual groups with rotating round-robin order `order_RR^t`.
    const n_groups = MlaSubspace.virtualGroupCount(num_heads);
    var rank_i: usize = 0;
    outer: while (rank_i < per_head_k and n_out < budget) : (rank_i += 1) {
        for (0..n_groups) |g| {
            const h_lo = g * virtual_group_size;
            const h_hi = @min(num_heads, h_lo + virtual_group_size);
            const g_len = h_hi - h_lo;
            const start = round_step % g_len;
            for (0..g_len) |off| {
                const h = h_lo + ((start + off) % g_len);
                const blk = head_lists[h * per_head_k + rank_i];
                if (!picked[blk]) {
                    picked[blk] = true;
                    out_blocks[n_out] = blk;
                    n_out += 1;
                    if (n_out >= budget) break :outer;
                }
            }
        }
    }
    return n_out;
}

// ── Step 4: Overflow-Proof Online Softmax with Fenwick Residuals ─────────

/// Compute post-RoPE-aligned attention output for one query position `t_pos` across:
/// - `exact_keys` (`[n_exact, dim]`, post-RoPE, with optional `exact_mask`)
/// - `residuals` (`FenwickResidual` roots, `Delta_D = 0`, weighted by `eta_g in {0, 1}`)
/// - optional `sink` (`[num_heads]`)
/// Residual tails are rotated by `p_bar` (`R(p_bar) u_bar_pre`) so `R(-t_pos) * R(p_bar) = R(-(t_pos - p_bar))`,
/// natively aligned with inverse-RoPE output epilogues.
pub fn attendFenwickMaxShifted(
    q_post: []const f32, // [num_heads * dim]
    num_heads: usize,
    dim: usize,
    rope_offset: usize,
    freqs: []const f32,
    exact_keys: []const f32, // [n_exact * dim]
    exact_mask: ?[]const bool, // [n_exact]
    n_exact: usize,
    residuals: []const FenwickResidual,
    eta_per_head: []const f32, // [num_heads] or empty (defaults to 1.0)
    sink: ?[]const f32, // [num_heads]
    scale: f32,
    k_bar_scratch: []f32, // [dim]
    out: []f32, // [num_heads * dim]
) void {
    std.debug.assert(q_post.len == num_heads * dim and out.len == num_heads * dim);
    std.debug.assert(exact_keys.len == n_exact * dim and k_bar_scratch.len == dim);
    if (exact_mask) |m| std.debug.assert(m.len == n_exact);
    if (eta_per_head.len != 0) std.debug.assert(eta_per_head.len == num_heads);
    if (sink) |s| std.debug.assert(s.len == num_heads);

    @memset(out, 0.0);
    for (0..num_heads) |h| {
        const qh = q_post[h * dim ..][0..dim];
        const oh = out[h * dim ..][0..dim];
        const eta_g: f32 = if (eta_per_head.len == 0) 1.0 else eta_per_head[h];

        var mx: f64 = -std.math.inf(f64);
        var den: f64 = 0.0;

        if (sink) |s| {
            mx = s[h];
            den = 1.0;
        }

        // Exact window + selected keys.
        for (0..n_exact) |j| {
            if (exact_mask) |m| if (!m[j]) continue;
            const kj = exact_keys[j * dim ..][0..dim];
            var dot: f64 = 0.0;
            for (qh, kj) |qv, kv| dot += @as(f64, qv) * @as(f64, kv);
            const logit: f64 = dot * @as(f64, scale);
            if (logit > mx) {
                const corr = if (den == 0.0) 0.0 else @exp(mx - logit);
                den = den * corr + 1.0;
                for (oh, kj) |*ov, kv| ov.* = @floatCast(@as(f64, ov.*) * corr + @as(f64, kv));
                mx = logit;
            } else {
                const w = @exp(logit - mx);
                den += w;
                for (oh, kj) |*ov, kv| ov.* = @floatCast(@as(f64, ov.*) + w * @as(f64, kv));
            }
        }

        // Residual Fenwick roots (`Delta_D = 0`).
        if (eta_g > 0.0) {
            for (residuals) |*res| {
                if (res.m_rem <= 0) continue;
                @memcpy(k_bar_scratch, res.u_bar);
                dyadic.rotateTailInterleaved(k_bar_scratch, rope_offset, freqs, res.p_bar, false);
                var dot: f64 = 0.0;
                for (qh, k_bar_scratch) |qv, kv| dot += @as(f64, qv) * @as(f64, kv);
                const logit: f64 = dot * @as(f64, scale) + @log(@as(f64, @floatFromInt(res.m_rem))) + @log(@as(f64, eta_g));
                if (logit > mx) {
                    const corr = if (den == 0.0) 0.0 else @exp(mx - logit);
                    den = den * corr + 1.0;
                    for (oh, k_bar_scratch) |*ov, kv| ov.* = @floatCast(@as(f64, ov.*) * corr + @as(f64, kv));
                    mx = logit;
                } else {
                    const w = @exp(logit - mx);
                    den += w;
                    for (oh, k_bar_scratch) |*ov, kv| ov.* = @floatCast(@as(f64, ov.*) + w * @as(f64, kv));
                }
            }
        }

        if (den > 0.0) {
            const inv = 1.0 / den;
            for (oh) |*ov| ov.* = @floatCast(@as(f64, ov.*) * inv);
        }
    }
}

// ── Unit Tests ───────────────────────────────────────────────────────────

test "qjl fenwick: RademacherFwht128 orthogonality and exact inverse" {
    const testing = std.testing;
    const rf = RademacherFwht128.init(42);
    var x: [sketch_dim]f32 = undefined;
    var y: [sketch_dim]f32 = undefined;
    var rec: [sketch_dim]f32 = undefined;
    var norm_x: f64 = 0.0;
    var norm_y: f64 = 0.0;
    for (&x, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.23) * 1.7;
        norm_x += @as(f64, v.*) * @as(f64, v.*);
    }
    rf.apply(&x, &y);
    for (y) |v| norm_y += @as(f64, v) * @as(f64, v);
    try testing.expectApproxEqAbs(norm_x, norm_y, 1e-3);
    rf.applyInverse(&y, &rec);
    for (x, rec) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
}

test "qjl fenwick: LowDriftMask zeroes fast pairs and preserves slow pairs" {
    const testing = std.testing;
    var freqs: [8]f32 = undefined;
    for (&freqs, 0..) |*f, m| {
        f.* = @floatCast(std.math.pow(f64, 10000.0, -2.0 * @as(f64, @floatFromInt(m)) / 16.0));
    }
    const mask = LowDriftMask.init(&freqs);
    try testing.expect(!mask.isLowDrift(0)); // 3 * 1.0 >= pi / 2
    try testing.expect(mask.isLowDrift(7));
    var vec: [20]f32 = undefined;
    for (&vec, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1));
    mask.piRotInterleaved(&vec, 4);
    try testing.expectEqual(@as(f32, 1.0), vec[0]);
    try testing.expectEqual(@as(f32, 0.0), vec[4]);
    try testing.expectEqual(@as(f32, 0.0), vec[5]);
    try testing.expectEqual(@as(f32, 19.0), vec[18]);
    try testing.expectEqual(@as(f32, 20.0), vec[19]);
}

test "qjl fenwick: MlaSubspace orthonormality and virtual groups" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const d_nope: usize = 32;
    const n_rows: usize = 24;
    const w = try gpa.alloc(f32, n_rows * d_nope);
    defer gpa.free(w);
    for (0..n_rows) |r| {
        for (0..d_nope) |c| w[r * d_nope + c] = @sin(@as(f32, @floatFromInt(r * 7 + c * 3)) * 0.19);
    }
    var sub = try MlaSubspace.fromStackedWeights(gpa, w, n_rows, d_nope, 8, 6, 99, false);
    defer sub.deinit();
    for (0..sub.rank) |i| {
        for (0..sub.rank) |j| {
            var dot: f64 = 0.0;
            for (0..d_nope) |c| dot += @as(f64, sub.v_rows[i * d_nope + c]) * @as(f64, sub.v_rows[j * d_nope + c]);
            const want: f64 = if (i == j) 1.0 else 0.0;
            try testing.expectApproxEqAbs(want, dot, 1e-5);
        }
    }
    try testing.expectEqual(@as(usize, 4), MlaSubspace.virtualGroupCount(64));
    try testing.expectEqual(@as(usize, 2), MlaSubspace.virtualGroupOf(35));
}

test "qjl fenwick: KIVI 3-bit packing round-trip and h == l guard" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const n_tok: usize = 64;
    const dim: usize = 64;
    const src = try gpa.alloc(f32, n_tok * dim);
    defer gpa.free(src);
    const dst = try gpa.alloc(f32, n_tok * dim);
    defer gpa.free(dst);
    for (0..n_tok) |t| {
        for (0..dim) |c| {
            src[t * dim + c] = if (c == 3) 42.5 else @sin(@as(f32, @floatFromInt(t * 5 + c)) * 0.13);
        }
    }
    const p_ch = try gpa.alloc(u8, dim * packed3BitBytes(n_tok));
    defer gpa.free(p_ch);
    var sc_ch: [dim]f32 = undefined;
    var zr_ch: [dim]f32 = undefined;
    quantize3BitPerChannel(src, n_tok, dim, p_ch, &sc_ch, &zr_ch);
    try testing.expectEqual(@as(f32, 0.0), sc_ch[3]);
    try testing.expectEqual(@as(f32, 42.5), zr_ch[3]);
    dequantize3BitPerChannel(p_ch, &sc_ch, &zr_ch, n_tok, dim, dst);
    for (0..n_tok) |t| try testing.expectEqual(@as(f32, 42.5), dst[t * dim + 3]);
    for (src, dst) |a, b| try testing.expectApproxEqAbs(a, b, 0.2);

    const n_grp = dim / 32;
    const p_g = try gpa.alloc(u8, n_tok * n_grp * packed3BitBytes(32));
    defer gpa.free(p_g);
    const sc_g = try gpa.alloc(f32, n_tok * n_grp);
    defer gpa.free(sc_g);
    const zr_g = try gpa.alloc(f32, n_tok * n_grp);
    defer gpa.free(zr_g);
    // Test h == l guard on a constant group (group 0 of token 0) and exact 0.5*scale error bound everywhere.
    for (0..32) |c| src[c] = 17.25;
    quantize3BitPerTokenG32(src, n_tok, dim, p_g, sc_g, zr_g);
    try testing.expectEqual(@as(f32, 0.0), sc_g[0]);
    try testing.expectEqual(@as(f32, 17.25), zr_g[0]);
    dequantize3BitPerTokenG32(p_g, sc_g, zr_g, n_tok, dim, dst);
    for (0..32) |c| try testing.expectEqual(@as(f32, 17.25), dst[c]);
    for (0..n_tok) |t| {
        for (0..n_grp) |g| {
            const sc = sc_g[t * n_grp + g];
            for (0..32) |i| {
                const idx = t * dim + g * 32 + i;
                try testing.expectApproxEqAbs(src[idx], dst[idx], 0.5 * sc + 1e-5);
            }
        }
    }
}

test "qjl fenwick: QjlTile1/2 logical sizes and QueryBitplanes popCount parity" {
    const testing = std.testing;
    try testing.expectEqual(@as(usize, 18), QjlTile1.logical_bytes);
    try testing.expectEqual(@as(usize, 34), QjlTile2.logical_bytes);

    var k_proj: [sketch_dim]f32 = undefined;
    var q_proj: [sketch_dim]f32 = undefined;
    var l2_sq: f32 = 0.0;
    for (0..sketch_dim) |i| {
        k_proj[i] = @sin(@as(f32, @floatFromInt(i + 1)) * 0.31);
        q_proj[i] = @cos(@as(f32, @floatFromInt(i + 2)) * 0.27);
        l2_sq += k_proj[i] * k_proj[i];
    }
    const t1 = QjlTile1.encode(&k_proj, @sqrt(l2_sq));
    const t2 = QjlTile2.encode(&k_proj, l2_sq);
    const bp = QueryBitplanes.fromQuery(&q_proj);

    // Reconstruct quantized q to verify exact algebraic popCount identity.
    var q_q: [sketch_dim]f32 = undefined;
    for (0..sketch_dim) |i| {
        const w = i >> 6;
        const sh: u6 = @intCast(i & 63);
        var iv: u32 = 0;
        inline for (0..4) |b| iv |= @as(u32, @intCast((bp.planes[b][w] >> sh) & 1)) << @intCast(b);
        q_q[i] = bp.q_min + bp.dq * @as(f32, @floatFromInt(iv));
    }
    try testing.expectApproxEqAbs(t1.decodeDot(&q_q), bp.scoreTile1(t1), 1e-3);
    try testing.expectApproxEqAbs(t2.decodeDot(&q_q), bp.scoreTile2(t2), 1e-3);
}

test "qjl fenwick: FenwickStack carry-merge, O(1) root lookup, and DSA/QJL residual parity" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dim: usize = 8;
    const chunk: usize = 4;
    const sink: usize = 2;
    const n_chunks: usize = 11; // 0b1011 -> roots at bits {3, 1, 0}

    // Verify O(1) rootBitFor across every chunk.
    for (0..n_chunks) |i| {
        const rb = FenwickStack.rootBitFor(i, n_chunks);
        const want: usize = if (i < 8) 3 else if (i < 10) 1 else 0;
        try testing.expectEqual(want, rb);
    }

    var stack = FenwickStack.init(gpa, dim, chunk);
    defer stack.deinit();
    const total_rows = sink + n_chunks * chunk;
    const rows = try gpa.alloc(f32, total_rows * dim);
    defer gpa.free(rows);
    for (0..total_rows) |r| {
        for (0..dim) |c| rows[r * dim + c] = @sin(@as(f32, @floatFromInt(r * 5 + c)) * 0.17);
    }
    var sum_u: [dim]f32 = undefined;
    for (0..n_chunks) |ci| {
        @memset(&sum_u, 0.0);
        var sp: i64 = 0;
        const base = sink + ci * chunk;
        for (0..chunk) |k| {
            sp += @intCast(base + k);
            for (0..dim) |c| sum_u[c] += rows[(base + k) * dim + c];
        }
        try stack.finalizeChunk(@intCast(chunk), sp, @intCast(base), @intCast(base + chunk - 1), &sum_u);
    }
    try testing.expectEqual(@as(usize, 3), stack.activeRootCount());
    try testing.expectEqual(@as(i64, @intCast(n_chunks * chunk)), stack.totalMass());

    // DSA row subtraction with duplicate + out-of-range + sink index.
    const sel = [_]i32{ 0, 3, 3, 15, 44, -1 };
    var sel_u = try gpa.alloc(f32, sel.len * dim);
    defer gpa.free(sel_u);
    @memset(sel_u, 0.0);
    for (sel, 0..) |idx, i| {
        if (idx >= 0) @memcpy(sel_u[i * dim ..][0..dim], rows[@as(usize, @intCast(idx)) * dim ..][0..dim]);
    }
    var res_bufs = try gpa.alloc(f32, max_roots * dim);
    defer gpa.free(res_bufs);
    var res: [max_roots]FenwickResidual = undefined;
    for (&res, 0..) |*r, i| r.* = .{ .u_bar = res_bufs[i * dim ..][0..dim] };

    // Causal bound violation must fail closed.
    try expectError(error.CausalBoundViolation, stack.buildResidualsRows(sink, n_chunks - 1, 1, &sel, sel_u, gpa, &res));

    const nr = try stack.buildResidualsRows(sink, n_chunks, 1, &sel, sel_u, gpa, &res);
    var mass: i64 = 0;
    var tot_u: [dim]f32 = @splat(0.0);
    for (res[0..nr]) |bk| {
        mass += bk.m_rem;
        for (0..dim) |c| tot_u[c] += bk.u_bar[c] * @as(f32, @floatFromInt(bk.m_rem));
    }
    try testing.expectEqual(@as(i64, @intCast(n_chunks * chunk - 3)), mass);

    var ref_u: [dim]f32 = @splat(0.0);
    for (sink..total_rows) |r| {
        if (r == 3 or r == 15 or r == 44) continue;
        for (0..dim) |c| ref_u[c] += rows[r * dim + c];
    }
    for (tot_u, ref_u) |a, b| try testing.expectApproxEqAbs(b, a, 1e-4);

    // QJL sub-block subtraction (subtract entire chunk 10 -> root 0 drops out with m_rem == 0!).
    var sub_u: [dim]f32 = @splat(0.0);
    var sub_sp: i64 = 0;
    const c10 = sink + 10 * chunk;
    for (0..chunk) |k| {
        sub_sp += @intCast(c10 + k);
        for (0..dim) |c| sub_u[c] += rows[(c10 + k) * dim + c];
    }
    const subs = [_]SubBlockSubtract{.{ .chunk_idx = 10, .m_sub = @intCast(chunk), .s_p_sub = sub_sp, .sum_u = &sub_u }};
    const nq = try stack.buildResidualsSubBlocks(n_chunks, &subs, gpa, &res);
    try testing.expectEqual(@as(usize, 2), nq);
    var qmass: i64 = 0;
    for (res[0..nq]) |bk| qmass += bk.m_rem;
    try testing.expectEqual(@as(i64, @intCast((n_chunks - 1) * chunk)), qmass);
}

test "qjl fenwick: selectSharedAndRoundRobin deduplicates and rotates" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const H: usize = 32;
    const B: usize = 10;
    var scores: [H * B]f32 = @splat(0.0);
    for (0..H) |h| {
        scores[h * B + 2] = 10.0; // shared winner
        scores[h * B + (h % B)] = 5.0 + @as(f32, @floatFromInt(h)) * 0.01;
    }
    var out0: [6]usize = undefined;
    const n0 = try selectSharedAndRoundRobin(gpa, &scores, H, B, 2, 2, 6, 0, &out0);
    try testing.expectEqual(@as(usize, 6), n0);
    for (0..n0) |i| {
        for (i + 1..n0) |j| try testing.expect(out0[i] != out0[j]);
    }
}

test "qjl fenwick: attendFenwickMaxShifted overflow-proof and eta=0 matches exact" {
    const testing = std.testing;
    const H: usize = 2;
    const dim: usize = 8;
    const rope_dim: usize = 4;
    const rope_off: usize = dim - rope_dim;
    var freqs: [2]f32 = .{ 0.1, 0.01 };
    var q: [H * dim]f32 = undefined;
    var keys: [2 * dim]f32 = undefined;
    for (&q, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.5) * 40.0;
    for (&keys, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i + 2)) * 0.4) * 40.0;
    var res_u: [dim]f32 = @splat(1.0);
    const res = [_]FenwickResidual{.{ .m_rem = 16, .p_bar = 5.0, .a = 0, .z = 15, .u_bar = &res_u }};
    var scratch: [dim]f32 = undefined;
    var out_eta0: [H * dim]f32 = undefined;
    var out_eta1: [H * dim]f32 = undefined;
    var out_exact: [H * dim]f32 = undefined;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));

    attendFenwickMaxShifted(&q, H, dim, rope_off, &freqs, &keys, null, 2, &res, &.{ 0.0, 0.0 }, null, scale, &scratch, &out_eta0);
    attendFenwickMaxShifted(&q, H, dim, rope_off, &freqs, &keys, null, 2, &.{}, &.{}, null, scale, &scratch, &out_exact);
    attendFenwickMaxShifted(&q, H, dim, rope_off, &freqs, &keys, null, 2, &res, &.{ 1.0, 1.0 }, null, scale, &scratch, &out_eta1);
    for (out_eta0, out_exact) |a, b| try testing.expectEqual(a, b);
    for (out_eta1) |v| try testing.expect(std.math.isFinite(v));
}

test "qjl fenwick: config digest zero when disabled and non-zero when enabled" {
    const testing = std.testing;
    const off = Config{};
    try testing.expectEqual(@as(u64, 0), off.digest());
    const on_dsa = Config{ .enabled = true, .router = .dsa };
    const on_qjl = Config{ .enabled = true, .router = .qjl };
    try testing.expect(on_dsa.digest() != 0);
    try testing.expect(on_qjl.digest() != 0);
    try testing.expect(on_dsa.digest() != on_qjl.digest());
}

test "qjl fenwick: SharedMlaState subspace projection covers full NoPE dims and Pi_rot" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const hd: usize = 512;
    const rd: usize = 64;
    const rope_off: usize = hd - rd;
    var qs = try SharedMlaState.init(gpa, hd, .{ .enabled = true, .router = .qjl }, 77);
    defer qs.deinit();
    try qs.ensureSubspace(rope_off, 77);

    var cloned = try qs.clone(gpa);
    defer cloned.deinit();
    try testing.expect(cloned.subspace != null);
    try testing.expectEqual(@as(usize, 64), cloned.subspace.?.rank);

    var freqs: [rd / 2]f32 = undefined;
    for (&freqs, 0..) |*f, m| f.* = if (m == 0) 1.0 else 0.01;
    const mask = LowDriftMask.init(&freqs);

    var v1: [hd]f32 = @splat(0.0);
    var v2: [hd]f32 = @splat(0.0);
    v1[300] = 2.0; // past index 128 in NoPE region
    v1[rope_off] = 5.0; // fast RoPE pair 0 -> must be zeroed
    v1[rope_off + 1] = -5.0;
    v1[rope_off + 2] = 3.0; // slow RoPE pair 1 -> must survive
    v2[rope_off + 2] = 3.0;

    var out1: [sketch_dim]f32 = undefined;
    var out2: [sketch_dim]f32 = undefined;
    qs.projectSketchInput(&v1, rope_off, &mask, &out1);
    qs.projectSketchInput(&v2, rope_off, &mask, &out2);

    var nope_energy: f64 = 0.0;
    for (0..64) |i| nope_energy += @as(f64, out1[i]) * @as(f64, out1[i]);
    try testing.expect(nope_energy > 1e-4);
    try testing.expectEqual(@as(f32, 0.0), out1[64]);
    try testing.expectEqual(@as(f32, 0.0), out1[65]);
    try testing.expectEqual(@as(f32, 3.0), out1[66]);
    try testing.expect(out1[0] != out2[0] or out1[1] != out2[1]);
}

test "qjl fenwick: continuous eta parses fractional values and interpolates logits" {
    const testing = std.testing;
    try testing.expectEqual(@as(?f32, 0.0), parseEta("0.0"));
    try testing.expectEqual(@as(?f32, 0.25), parseEta("0.25"));
    try testing.expectEqual(@as(?f32, 1.0), parseEta("1.0"));
    try testing.expectEqual(@as(?f32, 0.0), parseEta("-0.5"));
    try testing.expectEqual(@as(?f32, 1.0), parseEta("2.5"));
    try testing.expectEqual(@as(?f32, null), parseEta("nan"));

    const eta_mid = parseEta("0.25").?;
    const H: usize = 1;
    const dim: usize = 16;
    const rope_off: usize = 12;
    const freqs = [_]f32{ 0.1, 0.01 };
    var q: [H * dim]f32 = @splat(0.0);
    q[0] = 1.0;
    var keys: [1 * dim]f32 = @splat(0.0);
    keys[0] = 1.0;
    var u_bar: [dim]f32 = @splat(0.0);
    u_bar[0] = 1.0;
    u_bar[1] = 2.0; // orthogonal value signal carried only by the residual root
    const res = [_]FenwickResidual{.{ .m_rem = 4, .p_bar = 2.0, .a = 0, .z = 4, .u_bar = &u_bar }};
    var scratch: [dim]f32 = undefined;
    var out0: [H * dim]f32 = undefined;
    var out_mid: [H * dim]f32 = undefined;
    var out1: [H * dim]f32 = undefined;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));

    attendFenwickMaxShifted(&q, H, dim, rope_off, &freqs, &keys, null, 1, &res, &.{0.0}, null, scale, &scratch, &out0);
    attendFenwickMaxShifted(&q, H, dim, rope_off, &freqs, &keys, null, 1, &res, &.{eta_mid}, null, scale, &scratch, &out_mid);
    attendFenwickMaxShifted(&q, H, dim, rope_off, &freqs, &keys, null, 1, &res, &.{1.0}, null, scale, &scratch, &out1);

    try testing.expectEqual(@as(f32, 0.0), out0[1]);
    try testing.expect(out_mid[1] > out0[1] and out_mid[1] < out1[1]);
    // Also confirm digest separates distinct continuous eta values.
    const c0 = Config{ .enabled = true, .router = .dsa, .eta = 0.0 };
    const cm = Config{ .enabled = true, .router = .dsa, .eta = eta_mid };
    const c1 = Config{ .enabled = true, .router = .dsa, .eta = 1.0 };
    try testing.expect(c0.digest() != cm.digest() and cm.digest() != c1.digest());
}

test "qjl fenwick: CausalResidualScratch matches buildResidualsCausal across eta, duplicates, and m_rem=0" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const hd: usize = 16;
    const rope_off: usize = 12;
    const ratio: i64 = 4;
    const freqs = [_]f32{ 0.1, 0.01 };
    const cfg = Config{ .enabled = true, .chunk_size = 4, .sink_tokens = 2, .router = .dsa, .eta = 0.5 };
    var qstate = try SharedMlaState.init(gpa, hd, cfg, 77);
    defer qstate.deinit();

    // Commit 12 finalized+open rows: sink=[0,2), finalized chunks=[2,6),[6,10), open=[10,12).
    var all_rows: [20 * hd]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rand = rng.random();
    for (&all_rows) |*x| x.* = rand.floatNorm(f32);

    for (0..12) |r| {
        try qstate.pushRow(all_rows[r * hd ..][0..hd], @intCast(r), @intCast(@as(i64, @intCast(r)) * ratio));
    }
    // Stage 8 extra intra-chunk causal tail rows [12, 20).
    try qstate.stageChunk(all_rows[12 * hd ..][0 .. 8 * hd], 12, 12, ratio);
    const extra_rows = qstate.staged_rows[0 .. qstate.staged_count * hd];

    const max_res = max_roots + 2;
    var ref_bufs: [max_res * hd]f32 = undefined;
    var ref_res: [max_res]FenwickResidual = undefined;
    for (&ref_res, 0..) |*rk, bi| rk.* = .{ .u_bar = ref_bufs[bi * hd ..][0..hd] };

    var fast_b: [max_res * hd]f32 = undefined;
    var fast_log_m: [max_res]f32 = undefined;

    const eta_vals = [_]f32{ 0.0, 0.5, 1.0 };
    for (eta_vals) |eta| {
        const log_eta: f32 = if (eta > 0.0) @log(eta) else -std.math.inf(f32);
        var scratch = try SharedMlaState.CausalResidualScratch.init(gpa, &qstate, 20, extra_rows, qstate.staged_base, &freqs, rope_off);
        defer scratch.deinit();

        const RowCtx = struct {
            all: []const f32,
            fn get(self: *@This(), _: usize, orig_idx: i32) []const f32 {
                const iu: usize = @intCast(orig_idx);
                return self.all[iu * hd ..][0..hd];
            }
        };
        var rctx = RowCtx{ .all = &all_rows };

        // Cases: empty, duplicate picks, draining a chunk completely (m_rem == 0), open + tail subtractions.
        const cases = [_]struct { limit: i64, ids: []const i32 }{
            .{ .limit = 13, .ids = &.{} },
            .{ .limit = 14, .ids = &.{ 0, 1, 2, 2, 3, 3, 10, 10, 12, 12, 19, -1 } }, // duplicates + sink + out-of-range
            .{ .limit = 16, .ids = &.{ 2, 3, 4, 5, 4, 5 } }, // drains chunk [2,6) -> m_rem == 0
            .{ .limit = 18, .ids = &.{ 6, 7, 10, 11, 13, 14 } }, // drains open chunk [10,12) -> m_rem == 0
            .{ .limit = 20, .ids = &.{ 12, 13, 14, 15, 16, 17, 18, 19 } }, // drains tail -> m_rem == 0
            .{ .limit = 20, .ids = &.{ 5, 8, 14 } },
        };

        for (cases) |c| {
            var sel_pre_buf: [16 * hd]f32 = undefined;
            for (c.ids, 0..) |idx, ki| {
                const dst = sel_pre_buf[ki * hd ..][0..hd];
                if (idx >= 0 and idx < 20) {
                    @memcpy(dst, all_rows[@as(usize, @intCast(idx)) * hd ..][0..hd]);
                } else {
                    @memset(dst, 0.0);
                }
            }

            const nr_ref = try qstate.buildResidualsCausal(ratio, c.limit, c.ids, sel_pre_buf[0 .. c.ids.len * hd], extra_rows, qstate.staged_base, gpa, &ref_res);
            var ref_b: [max_res * hd]f32 = @splat(0.0);
            var ref_log_m: [max_res]f32 = @splat(-std.math.inf(f32));
            var ref_nb: usize = 0;
            for (ref_res[0..nr_ref]) |*rk| {
                if (rk.m_rem <= 0) continue;
                const dst = ref_b[ref_nb * hd ..][0..hd];
                @memcpy(dst, rk.u_bar);
                dyadic.rotateTailInterleaved(dst, rope_off, &freqs, rk.p_bar, false);
                ref_log_m[ref_nb] = @log(@as(f32, @floatFromInt(rk.m_rem))) + log_eta;
                ref_nb += 1;
            }

            @memset(&fast_b, 0.0);
            @memset(&fast_log_m, -std.math.inf(f32));
            const fast_nb = scratch.emitRow(&qstate, ratio, c.limit, c.ids, extra_rows, &freqs, rope_off, log_eta, max_res, &fast_b, &fast_log_m, &rctx, RowCtx.get);

            try testing.expectEqual(ref_nb, fast_nb);
            for (0..fast_nb) |bi| {
                if (eta == 0.0) {
                    try testing.expect(std.math.isInf(fast_log_m[bi]) and fast_log_m[bi] < 0);
                } else {
                    try testing.expectApproxEqAbs(ref_log_m[bi], fast_log_m[bi], 1e-6);
                }
                for (0..hd) |j| {
                    try testing.expectApproxEqAbs(ref_b[bi * hd + j], fast_b[bi * hd + j], 1e-5);
                }
            }
        }
    }
}
