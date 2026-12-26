//! Opt-in per-layer runtime ablation overlay and router/activation extraction helpers for DeepSeek-V4.1.
//! MLX-free and Metal-free: parses safetensors overlays (rank-R orthonormal bases `L{i}.B`, strengths
//! `L{i}.s_ffn` / `L{i}.s_attn`, `L{i}.gate_bias_delta`, and `L{i}.police_slots`), patches router bias rows
//! in place before derived host/non-BOS bias copies are built, and provides lightweight opt-in router
//! histogram / last-token activation dumpers for custom overlay extraction.
const std = @import("std");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const max_rank: usize = 8;
pub const max_layers: usize = 64;
const max_file_bytes: usize = 64 << 20;
const max_dim: usize = 1 << 16;
const max_experts: usize = 4096;
const route_flush_every: u32 = 32;

pub const extract_magic: u32 = 0x4F564C59;
pub const extract_version: u32 = 2;

pub const Config = struct {
    path: []const u8,
    gate_scale: f32 = 1.0,
    proj_scale: f32 = 1.0,
    police_k: u32 = 0,
    police_pen: f32 = 10.0,
};

fn trimEnv(raw: ?[*:0]const u8) ?[]const u8 {
    const p = raw orelse return null;
    const s = std.mem.trim(u8, std.mem.sliceTo(p, 0), " \t\r\n");
    return if (s.len == 0) null else s;
}

fn parseEnvF32String(s: []const u8, default_val: f32, allow_inf: bool) f32 {
    if (allow_inf and (std.ascii.eqlIgnoreCase(s, "inf") or std.ascii.eqlIgnoreCase(s, "+inf"))) {
        return std.math.inf(f32);
    }
    if (std.ascii.eqlIgnoreCase(s, "-inf")) return if (allow_inf) 0.0 else default_val;
    const v = std.fmt.parseFloat(f32, s) catch return default_val;
    if (std.math.isNan(v)) return default_val;
    if (!allow_inf and std.math.isInf(v)) return default_val;
    if (allow_inf and v < 0.0) return 0.0;
    return v;
}

fn parseEnvF32(name: [:0]const u8, default_val: f32, allow_inf: bool) f32 {
    const s = trimEnv(std.c.getenv(name)) orelse return default_val;
    return parseEnvF32String(s, default_val, allow_inf);
}

fn parseEnvU32(name: [:0]const u8, default_val: u32) u32 {
    const s = trimEnv(std.c.getenv(name)) orelse return default_val;
    return std.fmt.parseInt(u32, s, 10) catch default_val;
}

/// Reads overlay settings from `SUSHI_DSV41_OVERLAY*`. Returns null when unset or empty.
pub fn configFromEnv() ?Config {
    const path = trimEnv(std.c.getenv("SUSHI_DSV41_OVERLAY")) orelse return null;
    return .{
        .path = path,
        .gate_scale = parseEnvF32("SUSHI_DSV41_OVERLAY_GATE_SCALE", 1.0, false),
        .proj_scale = parseEnvF32("SUSHI_DSV41_OVERLAY_PROJ_SCALE", 1.0, false),
        .police_k = parseEnvU32("SUSHI_DSV41_OVERLAY_POLICE_K", 0),
        .police_pen = parseEnvF32("SUSHI_DSV41_OVERLAY_POLICE_PEN", 10.0, true),
    };
}

pub fn routeDumpPathFromEnv() ?[]const u8 {
    return trimEnv(std.c.getenv("SUSHI_DSV41_ROUTE_DUMP"));
}

pub fn extractDirFromEnv() ?[]const u8 {
    return trimEnv(std.c.getenv("SUSHI_DSV41_EXTRACT_DIR"));
}

pub const LayerOverlay = struct {
    gate_bias_delta: ?[]f32 = null,
    police_slots: ?[]i32 = null,
    ffn_dirs: ?[]f32 = null,
    ffn_strengths: [max_rank]f32 = @splat(0),
    ffn_rank: u8 = 0,
    attn_dirs: ?[]f32 = null,
    attn_strengths: [max_rank]f32 = @splat(0),
    attn_rank: u8 = 0,
};

fn computeDigest(cfg: Config, bytes: []const u8) u64 {
    var h = std.hash.Wyhash.init(0x5355_4F56_4C59_0002);
    const g_bits: u32 = @bitCast(if (cfg.gate_scale == 0.0) @as(f32, 0.0) else cfg.gate_scale);
    const p_bits: u32 = @bitCast(if (cfg.proj_scale == 0.0) @as(f32, 0.0) else cfg.proj_scale);
    const pen_bits: u32 = @bitCast(if (cfg.police_pen == 0.0) @as(f32, 0.0) else cfg.police_pen);
    h.update(std.mem.asBytes(&g_bits));
    h.update(std.mem.asBytes(&p_bits));
    h.update(std.mem.asBytes(&cfg.police_k));
    h.update(std.mem.asBytes(&pen_bits));
    h.update(bytes);
    const d = h.final();
    return if (d == 0) 1 else d;
}

fn isKnownOverlayKey(key: []const u8) bool {
    if (std.mem.eql(u8, key, "__metadata__")) return true;
    if (key.len < 4 or key[0] != 'L') return false;
    const dot = std.mem.indexOfScalar(u8, key, '.') orelse return false;
    if (dot <= 1) return false;
    for (key[1..dot]) |ch| if (!std.ascii.isDigit(ch)) return false;
    const suffix = key[dot + 1 ..];
    return std.mem.eql(u8, suffix, "B") or
        std.mem.eql(u8, suffix, "s_ffn") or
        std.mem.eql(u8, suffix, "s_attn") or
        std.mem.eql(u8, suffix, "gate_bias_delta") or
        std.mem.eql(u8, suffix, "police_slots");
}

pub const Overlay = struct {
    arena: std.heap.ArenaAllocator,
    layers: []LayerOverlay,
    cfg: Config,
    has_proj: bool,
    digest: u64 = 0,
    unknown_keys: usize = 0,

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        cfg: Config,
        num_layers: usize,
        dim: usize,
        experts: usize,
    ) !Overlay {
        if (num_layers == 0 or num_layers > max_layers) return error.OverlayConfigInvalid;
        if (dim == 0 or dim > max_dim) return error.OverlayConfigInvalid;
        if (experts == 0 or experts > max_experts) return error.OverlayConfigInvalid;

        var scratch = std.heap.ArenaAllocator.init(gpa);
        defer scratch.deinit();
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg.path, scratch.allocator(), .limited(max_file_bytes));
        const ov = try parseBytes(gpa, bytes, cfg, num_layers, dim, experts);
        if (ov.unknown_keys > 0) {
            log.warn("[dsv41-overlay] {s}: ignored {d} unrecognized tensor key(s)\n", .{ cfg.path, ov.unknown_keys });
        }
        return ov;
    }

    pub fn parseBytes(
        gpa: std.mem.Allocator,
        bytes: []const u8,
        cfg: Config,
        num_layers: usize,
        dim: usize,
        experts: usize,
    ) !Overlay {
        if (num_layers == 0 or num_layers > max_layers) return error.OverlayConfigInvalid;
        if (dim == 0 or dim > max_dim) return error.OverlayConfigInvalid;
        if (experts == 0 or experts > max_experts) return error.OverlayConfigInvalid;
        if (!std.math.isFinite(cfg.gate_scale) or !std.math.isFinite(cfg.proj_scale) or std.math.isNan(cfg.police_pen)) {
            return error.OverlayNonFinite;
        }
        if (bytes.len < 8) return error.OverlayMalformed;

        const hlen_u64 = std.mem.readInt(u64, bytes[0..8], .little);
        if (hlen_u64 > bytes.len - 8) return error.OverlayMalformed;
        const hlen: usize = @intCast(hlen_u64);
        const header = bytes[8..][0..hlen];
        const data = bytes[8 + hlen ..];

        var scratch = std.heap.ArenaAllocator.init(gpa);
        defer scratch.deinit();
        const sa = scratch.allocator();

        const parsed = std.json.parseFromSliceLeaky(std.json.Value, sa, header, .{}) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.OverlayMalformed,
        };
        if (parsed != .object) return error.OverlayMalformed;
        const root = parsed.object;

        var unknown: usize = 0;
        var it = root.iterator();
        while (it.next()) |kv| {
            if (!isKnownOverlayKey(kv.key_ptr.*)) unknown += 1;
        }

        var ov: Overlay = .{
            .arena = .init(gpa),
            .layers = &.{},
            .cfg = cfg,
            .has_proj = false,
            .digest = computeDigest(cfg, bytes),
            .unknown_keys = unknown,
        };
        errdefer ov.deinit();
        const a = ov.arena.allocator();
        ov.layers = try a.alloc(LayerOverlay, num_layers);
        @memset(ov.layers, .{});

        var key_buf: [96]u8 = undefined;
        for (0..num_layers) |li| {
            const lo = &ov.layers[li];

            const gb_key = try std.fmt.bufPrint(&key_buf, "L{d}.gate_bias_delta", .{li});
            if (root.get(gb_key)) |entry| {
                const raw = try readTensorBytes(entry, data, "F32", &.{experts});
                const dst = try a.alloc(f32, experts);
                readF32Slice(raw, dst);
                for (dst) |x| {
                    if (!std.math.isFinite(x)) return error.OverlayNonFinite;
                }
                lo.gate_bias_delta = dst;
            }

            const ps_key = try std.fmt.bufPrint(&key_buf, "L{d}.police_slots", .{li});
            if (root.get(ps_key)) |entry| {
                const parsed_t = try parseTensorMeta(entry, data, "I32");
                if (parsed_t.shape.len != 1 or parsed_t.shape[0] > experts) return error.OverlayShapeMismatch;
                const count = parsed_t.shape[0];
                const dst = try a.alloc(i32, count);
                for (dst, 0..) |*v, i| v.* = std.mem.readInt(i32, parsed_t.raw[i * 4 ..][0..4], .little);
                lo.police_slots = dst;
            }

            if (cfg.proj_scale == 0.0) continue;

            const b_key = try std.fmt.bufPrint(&key_buf, "L{d}.B", .{li});
            const b_entry = root.get(b_key) orelse continue;
            const b_meta = try parseTensorMeta(b_entry, data, "F32");
            if (b_meta.shape.len != 2 or b_meta.shape[1] != dim or b_meta.shape[0] == 0 or b_meta.shape[0] > max_rank) {
                return error.OverlayShapeMismatch;
            }
            const rank = b_meta.shape[0];
            const b_buf = try sa.alloc(f32, rank * dim);
            readF32Slice(b_meta.raw, b_buf);

            // Modified Gram-Schmidt in f64 -> f32 so sequential rank-1 projections match simultaneous rank-R projection.
            var row_valid: [max_rank]bool = @splat(false);
            const q64 = try sa.alloc(f64, rank * dim);
            for (0..rank) |r| {
                const src_row = b_buf[r * dim ..][0..dim];
                const dst_row = q64[r * dim ..][0..dim];
                for (src_row, dst_row) |x, *q| {
                    if (!std.math.isFinite(x)) return error.OverlayNonFinite;
                    q.* = x;
                }
                for (0..r) |prev| {
                    if (!row_valid[prev]) continue;
                    const p_row = q64[prev * dim ..][0..dim];
                    var dot: f64 = 0;
                    for (dst_row, p_row) |x, p| dot += x * p;
                    for (dst_row, p_row) |*x, p| x.* -= dot * p;
                }
                var norm_sq: f64 = 0;
                for (dst_row) |x| norm_sq += x * x;
                if (norm_sq > 1e-24) {
                    const inv_n: f64 = 1.0 / @sqrt(norm_sq);
                    const out_row = b_buf[r * dim ..][0..dim];
                    for (dst_row, out_row) |*q, *x| {
                        q.* *= inv_n;
                        x.* = @floatCast(q.*);
                    }
                    row_valid[r] = true;
                }
            }

            const sf_key = try std.fmt.bufPrint(&key_buf, "L{d}.s_ffn", .{li});
            if (root.get(sf_key)) |sf_entry| {
                try loadActiveComponent(a, b_buf, &row_valid, rank, dim, sf_entry, data, cfg.proj_scale, &lo.ffn_dirs, &lo.ffn_strengths, &lo.ffn_rank);
                if (lo.ffn_rank > 0) ov.has_proj = true;
            }

            const sa_key = try std.fmt.bufPrint(&key_buf, "L{d}.s_attn", .{li});
            if (root.get(sa_key)) |sa_entry| {
                try loadActiveComponent(a, b_buf, &row_valid, rank, dim, sa_entry, data, cfg.proj_scale, &lo.attn_dirs, &lo.attn_strengths, &lo.attn_rank);
                if (lo.attn_rank > 0) ov.has_proj = true;
            }
        }
        return ov;
    }

    /// Patches `bias` in place for `layer`, deduplicating `police_slots` and preserving existing `-inf` drops.
    pub fn applyGateBias(self: *const Overlay, layer: usize, bias: []f32) void {
        if (layer >= self.layers.len) return;
        const lo = &self.layers[layer];
        if (lo.gate_bias_delta) |delta| {
            if (self.cfg.gate_scale != 0.0) {
                const n = @min(bias.len, delta.len);
                for (0..n) |e| {
                    if (!std.math.isInf(bias[e])) bias[e] += delta[e] * self.cfg.gate_scale;
                }
            }
        }
        if (lo.police_slots) |slots| {
            if (self.cfg.police_k > 0 and self.cfg.police_pen > 0.0) {
                const k = @min(@as(usize, self.cfg.police_k), slots.len);
                const pen_inf = std.math.isInf(self.cfg.police_pen);
                for (slots[0..k], 0..) |s, pos| {
                    if (s < 0) continue;
                    const idx: usize = @intCast(s);
                    if (idx >= bias.len) continue;
                    var dup = false;
                    for (slots[0..pos]) |prev| {
                        if (prev == s) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    if (pen_inf) {
                        bias[idx] = -std.math.inf(f32);
                    } else if (!std.math.isInf(bias[idx])) {
                        bias[idx] -= self.cfg.police_pen;
                    }
                }
            }
        }
    }

    pub fn deinit(self: *Overlay) void {
        self.arena.deinit();
    }
};

fn loadActiveComponent(
    a: std.mem.Allocator,
    b_buf: []const f32,
    row_valid: *const [max_rank]bool,
    rank: usize,
    dim: usize,
    strength_entry: std.json.Value,
    data: []const u8,
    proj_scale: f32,
    out_dirs: *?[]f32,
    out_strengths: *[max_rank]f32,
    out_rank: *u8,
) !void {
    const raw = try readTensorBytes(strength_entry, data, "F32", &.{rank});
    var strengths: [max_rank]f32 = @splat(0);
    readF32Slice(raw, strengths[0..rank]);

    var active: usize = 0;
    for (0..rank) |r| {
        if (!std.math.isFinite(strengths[r])) return error.OverlayNonFinite;
        const scaled = strengths[r] * proj_scale;
        if (!std.math.isFinite(scaled)) return error.OverlayNonFinite;
        if (row_valid[r] and scaled != 0.0) active += 1;
    }
    if (active == 0) return;

    const dst = try a.alloc(f32, active * dim);
    var out_i: usize = 0;
    for (0..rank) |r| {
        const scaled = strengths[r] * proj_scale;
        if (!row_valid[r] or scaled == 0.0) continue;
        @memcpy(dst[out_i * dim ..][0..dim], b_buf[r * dim ..][0..dim]);
        out_strengths[out_i] = scaled;
        out_i += 1;
    }
    out_dirs.* = dst;
    out_rank.* = @intCast(out_i);
}

const ParsedMeta = struct {
    shape: []const usize,
    storage: [4]usize,
    raw: []const u8,
};

fn parseTensorMeta(entry: std.json.Value, data: []const u8, want_dtype: []const u8) !ParsedMeta {
    if (entry != .object) return error.OverlayMalformed;
    const obj = entry.object;
    const dt = obj.get("dtype") orelse return error.OverlayMalformed;
    if (dt != .string or !std.mem.eql(u8, dt.string, want_dtype)) return error.OverlayDtypeMismatch;

    const sh_v = obj.get("shape") orelse return error.OverlayMalformed;
    if (sh_v != .array or sh_v.array.items.len > 4) return error.OverlayShapeMismatch;
    var out_shape: [4]usize = @splat(0);
    var elems: usize = 1;
    for (sh_v.array.items, 0..) |item, i| {
        if (item != .integer or item.integer < 0) return error.OverlayShapeMismatch;
        const v: usize = @intCast(item.integer);
        out_shape[i] = v;
        elems = std.math.mul(usize, elems, v) catch return error.OverlayShapeMismatch;
    }

    const off_v = obj.get("data_offsets") orelse return error.OverlayMalformed;
    if (off_v != .array or off_v.array.items.len != 2) return error.OverlayMalformed;
    const lo_v = off_v.array.items[0];
    const hi_v = off_v.array.items[1];
    if (lo_v != .integer or hi_v != .integer or lo_v.integer < 0 or hi_v.integer < lo_v.integer) return error.OverlayMalformed;
    const lo: usize = @intCast(lo_v.integer);
    const hi: usize = @intCast(hi_v.integer);
    if (hi > data.len) return error.OverlayMalformed;
    const need_bytes = std.math.mul(usize, elems, 4) catch return error.OverlayShapeMismatch;
    if (hi - lo != need_bytes) return error.OverlayShapeMismatch;

    return .{
        .shape = out_shape[0..sh_v.array.items.len],
        .storage = out_shape,
        .raw = data[lo..hi],
    };
}

fn readTensorBytes(entry: std.json.Value, data: []const u8, want_dtype: []const u8, want_shape: []const usize) ![]const u8 {
    const meta = try parseTensorMeta(entry, data, want_dtype);
    if (meta.shape.len != want_shape.len) return error.OverlayShapeMismatch;
    for (0..want_shape.len) |i| {
        if (meta.storage[i] != want_shape[i]) return error.OverlayShapeMismatch;
    }
    return meta.raw;
}

fn readF32Slice(raw: []const u8, dst: []f32) void {
    for (dst, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
}

/// Opt-in per-layer router pick histogram + optional last-token post-MoE activation dump (format v2).
/// Activated via `SUSHI_DSV41_ROUTE_DUMP=<path.bin>` and/or `SUSHI_DSV41_EXTRACT_DIR=<dir>`.
pub const ExtractTap = struct {
    gpa: std.mem.Allocator,
    layers: usize,
    dim: usize,
    experts: usize,
    route_dump_path: ?[]u8 = null,
    extract_dir: ?[]u8 = null,
    total_counts: []u64 = &.{},
    pass_layer_rows: []u32 = &.{},
    pass_counts: []u32 = &.{},
    pass_hidden: []f32 = &.{},
    scratch: []u8 = &.{},
    pass_rows: u32 = 0,
    pass_is_prefill: bool = false,
    step_seq: u64 = 0,
    route_flush_counter: u32 = 0,
    initialized: bool = false,
    write_warned: bool = false,

    pub fn initFromEnv(gpa: std.mem.Allocator, layers: usize, dim: usize, experts: usize) !?*ExtractTap {
        const dump_p = routeDumpPathFromEnv();
        const ext_d = extractDirFromEnv();
        if (dump_p == null and ext_d == null) return null;

        const self = try gpa.create(ExtractTap);
        self.* = .{
            .gpa = gpa,
            .layers = layers,
            .dim = dim,
            .experts = experts,
        };
        errdefer self.deinit();

        if (dump_p) |p| {
            self.route_dump_path = try gpa.dupe(u8, p);
            self.total_counts = try gpa.alloc(u64, layers * experts);
            @memset(self.total_counts, 0);
        }
        if (ext_d) |d| {
            self.extract_dir = try gpa.dupe(u8, d);
            const io = std.Io.Threaded.global_single_threaded.io();
            io_util.makeDirPath(io, d) catch |e| {
                log.warn("[dsv41-overlay] could not create extract dir {s}: {s}\n", .{ d, @errorName(e) });
            };
            self.pass_layer_rows = try gpa.alloc(u32, layers);
            @memset(self.pass_layer_rows, 0);
            self.pass_counts = try gpa.alloc(u32, layers * experts);
            @memset(self.pass_counts, 0);
            self.pass_hidden = try gpa.alloc(f32, layers * dim);
            @memset(self.pass_hidden, 0);
            const total_bytes = (7 * @sizeOf(u32)) + (layers * @sizeOf(u32)) + (layers * experts * @sizeOf(u32)) + (layers * dim * @sizeOf(f32));
            self.scratch = try gpa.alloc(u8, total_bytes);
        }
        self.initialized = true;
        return self;
    }

    pub fn beginPass(self: *ExtractTap, li: usize, rows: usize) void {
        if (li != 0) return;
        if (self.extract_dir != null) {
            @memset(self.pass_layer_rows, 0);
            @memset(self.pass_counts, 0);
            @memset(self.pass_hidden, 0);
            self.pass_rows = @intCast(@min(rows, std.math.maxInt(u32)));
            self.pass_is_prefill = rows > 1;
        }
    }

    pub fn recordLayerRows(self: *ExtractTap, li: usize, rows: usize) void {
        if (self.pass_layer_rows.len == 0 or li >= self.layers) return;
        self.pass_layer_rows[li] = @intCast(@min(rows, std.math.maxInt(u32)));
    }

    pub fn recordRoutes(self: *ExtractTap, li: usize, ids: []const u32) void {
        if (li >= self.layers) return;
        const base = li * self.experts;
        if (self.total_counts.len != 0) {
            for (ids) |id| {
                if (id < self.experts) self.total_counts[base + id] +%= 1;
            }
        }
        if (self.pass_counts.len != 0) {
            for (ids) |id| {
                if (id < self.experts) self.pass_counts[base + id] +%= 1;
            }
        }
    }

    pub fn recordHiddenLast(self: *ExtractTap, li: usize, last_row: []const f32) void {
        if (self.pass_hidden.len == 0 or li >= self.layers or last_row.len != self.dim) return;
        @memcpy(self.pass_hidden[li * self.dim ..][0..self.dim], last_row);
    }

    pub fn endLayer(self: *ExtractTap, li: usize) void {
        if (li + 1 != self.layers) return;
        if (self.route_dump_path != null) {
            self.route_flush_counter +%= 1;
            if (self.route_flush_counter >= route_flush_every) {
                self.route_flush_counter = 0;
                self.flushRouteDump();
            }
        }
        if (self.extract_dir != null) self.flushExtractStep();
    }

    pub fn flushRouteDump(self: *ExtractTap) void {
        const path = self.route_dump_path orelse return;
        const io = std.Io.Threaded.global_single_threaded.io();
        const bytes = std.mem.sliceAsBytes(self.total_counts);
        writeAtomic(io, path, bytes) catch |e| self.warnWriteOnce(path, e);
    }

    fn warnWriteOnce(self: *ExtractTap, path: []const u8, err: anyerror) void {
        if (self.write_warned) return;
        self.write_warned = true;
        log.warn("[dsv41-overlay] extract write failed for {s}: {s}\n", .{ path, @errorName(err) });
    }

    fn flushExtractStep(self: *ExtractTap) void {
        const dir = self.extract_dir orelse return;
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const pid: u64 = @intCast(std.c.getpid());
        const path = std.fmt.bufPrint(&path_buf, "{s}/step_{d}_{d:0>6}.bin", .{ dir, pid, self.step_seq }) catch return;
        self.step_seq += 1;

        const hdr = [7]u32{
            extract_magic,
            extract_version,
            @intCast(self.layers),
            @intCast(self.dim),
            @intCast(self.experts),
            self.pass_rows,
            @intFromBool(self.pass_is_prefill),
        };
        const hdr_bytes = std.mem.sliceAsBytes(&hdr);
        const lrow_bytes = std.mem.sliceAsBytes(self.pass_layer_rows);
        const cnt_bytes = std.mem.sliceAsBytes(self.pass_counts);
        const hid_bytes = std.mem.sliceAsBytes(self.pass_hidden);
        const total = hdr_bytes.len + lrow_bytes.len + cnt_bytes.len + hid_bytes.len;
        if (self.scratch.len < total) return;
        var off: usize = 0;
        @memcpy(self.scratch[off..][0..hdr_bytes.len], hdr_bytes);
        off += hdr_bytes.len;
        @memcpy(self.scratch[off..][0..lrow_bytes.len], lrow_bytes);
        off += lrow_bytes.len;
        @memcpy(self.scratch[off..][0..cnt_bytes.len], cnt_bytes);
        off += cnt_bytes.len;
        @memcpy(self.scratch[off..][0..hid_bytes.len], hid_bytes);
        const io = std.Io.Threaded.global_single_threaded.io();
        writeAtomic(io, path, self.scratch[0..total]) catch |e| self.warnWriteOnce(path, e);
    }

    pub fn deinit(self: *ExtractTap) void {
        if (self.initialized and self.route_dump_path != null and self.total_counts.len != 0) {
            self.flushRouteDump();
        }
        if (self.route_dump_path) |p| self.gpa.free(p);
        if (self.extract_dir) |d| self.gpa.free(d);
        if (self.total_counts.len != 0) self.gpa.free(self.total_counts);
        if (self.pass_layer_rows.len != 0) self.gpa.free(self.pass_layer_rows);
        if (self.pass_counts.len != 0) self.gpa.free(self.pass_counts);
        if (self.pass_hidden.len != 0) self.gpa.free(self.pass_hidden);
        if (self.scratch.len != 0) self.gpa.free(self.scratch);
        self.gpa.destroy(self);
    }
};

fn writeAtomic(io: std.Io, path: []const u8, bytes: []const u8) !void {
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pid: u64 = @intCast(std.c.getpid());
    const tmp = try std.fmt.bufPrint(&tmp_buf, "{s}.{d}.tmp", .{ path, pid });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = bytes });
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), path, io);
}

// ── Tests ────────────────────────────────────────────────────────────────

fn appendF32LE(list: *std.ArrayList(u8), a: std.mem.Allocator, vals: []const f32) !void {
    for (vals) |v| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, @bitCast(v), .little);
        try list.appendSlice(a, &b);
    }
}

fn appendI32LE(list: *std.ArrayList(u8), a: std.mem.Allocator, vals: []const i32) !void {
    for (vals) |v| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(i32, &b, v, .little);
        try list.appendSlice(a, &b);
    }
}

fn buildCustomOverlayBytes(
    a: std.mem.Allocator,
    b_vals: []const f32,
    sf_vals: []const f32,
    sa_vals: []const f32,
    gb_vals: []const f32,
    ps_vals: []const i32,
) ![]u8 {
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(a);

    const b_off0 = data.items.len;
    try appendF32LE(&data, a, b_vals);
    const b_off1 = data.items.len;

    const sf_off0 = data.items.len;
    try appendF32LE(&data, a, sf_vals);
    const sf_off1 = data.items.len;

    const sa_off0 = data.items.len;
    try appendF32LE(&data, a, sa_vals);
    const sa_off1 = data.items.len;

    const gb_off0 = data.items.len;
    try appendF32LE(&data, a, gb_vals);
    const gb_off1 = data.items.len;

    const ps_off0 = data.items.len;
    try appendI32LE(&data, a, ps_vals);
    const ps_off1 = data.items.len;

    const hdr = try std.fmt.allocPrint(a,
        \\{{"L0.B":{{"dtype":"F32","shape":[{d},4],"data_offsets":[{d},{d}]}},"L0.s_ffn":{{"dtype":"F32","shape":[{d}],"data_offsets":[{d},{d}]}},"L0.s_attn":{{"dtype":"F32","shape":[{d}],"data_offsets":[{d},{d}]}},"L0.gate_bias_delta":{{"dtype":"F32","shape":[{d}],"data_offsets":[{d},{d}]}},"L0.police_slots":{{"dtype":"I32","shape":[{d}],"data_offsets":[{d},{d}]}}}}
    , .{ sf_vals.len, b_off0, b_off1, sf_vals.len, sf_off0, sf_off1, sa_vals.len, sa_off0, sa_off1, gb_vals.len, gb_off0, gb_off1, ps_vals.len, ps_off0, ps_off1 });
    defer a.free(hdr);

    const out = try a.alloc(u8, 8 + hdr.len + data.items.len);
    std.mem.writeInt(u64, out[0..8], hdr.len, .little);
    @memcpy(out[8..][0..hdr.len], hdr);
    @memcpy(out[8 + hdr.len ..], data.items);
    return out;
}

fn buildTestOverlayBytes(a: std.mem.Allocator) ![]u8 {
    return buildCustomOverlayBytes(
        a,
        &.{
            2.0, 0.0, 0.0, 0.0, // row 0 (norm 2 -> [1, 0, 0, 0])
            0.0, 3.0, 4.0, 0.0, // row 1 (norm 5 -> [0, 0.6, 0.8, 0])
            0.0, 0.0, 0.0, 1.0, // row 2 (strength 0 -> filtered out)
        },
        &.{ 0.5, 0.25, 0.0 },
        &.{ 0.0, 0.0, 0.0 },
        &.{ 0.1, -0.2, 0.3, -0.4, 0.5, -0.6 },
        &.{ 4, 1, 5 },
    );
}

test "dsv41 overlay: parses rank-3 basis, filters zero strengths, and orthonormalizes rows" {
    const t = std.testing;
    const raw = try buildTestOverlayBytes(t.allocator);
    defer t.allocator.free(raw);

    var ov = try Overlay.parseBytes(t.allocator, raw, .{
        .path = "mem",
        .gate_scale = 1.0,
        .proj_scale = 2.0,
        .police_k = 0,
        .police_pen = 10.0,
    }, 2, 4, 6);
    defer ov.deinit();

    try t.expect(ov.has_proj);
    try t.expect(ov.digest != 0);
    const l0 = &ov.layers[0];
    try t.expectEqual(@as(u8, 2), l0.ffn_rank);
    try t.expectEqual(@as(u8, 0), l0.attn_rank);
    try t.expectApproxEqAbs(@as(f32, 1.0), l0.ffn_strengths[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.5), l0.ffn_strengths[1], 1e-6);
    const dirs = l0.ffn_dirs orelse return error.TestUnexpectedResult;
    try t.expectApproxEqAbs(@as(f32, 1.0), dirs[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.6), dirs[5], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.8), dirs[6], 1e-6);
    try t.expectEqualSlices(i32, &.{ 4, 1, 5 }, l0.police_slots.?);
    try t.expectEqual(@as(u8, 0), ov.layers[1].ffn_rank);
}

test "dsv41 overlay: MGS orthonormalizes correlated basis rows" {
    const t = std.testing;
    const raw = try buildCustomOverlayBytes(
        t.allocator,
        &.{
            1.0, 1.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0,
        },
        &.{ 1.0, 1.0 },
        &.{ 0.0, 0.0 },
        &.{ 0.0, 0.0, 0.0, 0.0 },
        &.{},
    );
    defer t.allocator.free(raw);

    var ov = try Overlay.parseBytes(t.allocator, raw, .{ .path = "mem", .proj_scale = 1.0 }, 1, 4, 4);
    defer ov.deinit();

    const dirs = ov.layers[0].ffn_dirs orelse return error.TestUnexpectedResult;
    var dot: f32 = 0;
    var n0: f32 = 0;
    var n1: f32 = 0;
    for (0..4) |i| {
        dot += dirs[i] * dirs[4 + i];
        n0 += dirs[i] * dirs[i];
        n1 += dirs[4 + i] * dirs[4 + i];
    }
    try t.expectApproxEqAbs(@as(f32, 1.0), n0, 1e-5);
    try t.expectApproxEqAbs(@as(f32, 1.0), n1, 1e-5);
    try t.expectApproxEqAbs(@as(f32, 0.0), dot, 1e-5);
}

test "dsv41 overlay: applyGateBias scales deltas, deduplicates police_slots, and preserves -inf" {
    const t = std.testing;
    const raw = try buildCustomOverlayBytes(
        t.allocator,
        &.{
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
        },
        &.{ 0.5, 0.25, 0.0 },
        &.{ 0.0, 0.0, 0.0 },
        &.{ 0.1, -0.2, 0.3, -0.4, 0.5, -0.6 },
        &.{ 4, 4, 1, 5 }, // duplicate slot 4 must only be penalized once
    );
    defer t.allocator.free(raw);

    {
        var ov = try Overlay.parseBytes(t.allocator, raw, .{
            .path = "mem",
            .gate_scale = 2.0,
            .proj_scale = 1.0,
            .police_k = 3,
            .police_pen = 10.0,
        }, 1, 4, 6);
        defer ov.deinit();

        var bias = [_]f32{ 1.0, 2.0, 3.0, -std.math.inf(f32), 5.0, 6.0 };
        ov.applyGateBias(0, &bias);
        try t.expectApproxEqAbs(@as(f32, 1.2), bias[0], 1e-6);
        try t.expectApproxEqAbs(@as(f32, -8.4), bias[1], 1e-6);
        try t.expectApproxEqAbs(@as(f32, 3.6), bias[2], 1e-6);
        try t.expect(std.math.isInf(bias[3]) and bias[3] < 0);
        try t.expectApproxEqAbs(@as(f32, -4.0), bias[4], 1e-6); // penalized ONCE, not twice
        try t.expectApproxEqAbs(@as(f32, 4.8), bias[5], 1e-6);
    }

    {
        var ov = try Overlay.parseBytes(t.allocator, raw, .{
            .path = "mem",
            .gate_scale = 1.0,
            .proj_scale = 0.0,
            .police_k = 1,
            .police_pen = std.math.inf(f32),
        }, 1, 4, 6);
        defer ov.deinit();

        try t.expect(!ov.has_proj);
        try t.expectEqual(@as(u8, 0), ov.layers[0].ffn_rank);
        var bias = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
        ov.applyGateBias(0, &bias);
        try t.expect(std.math.isInf(bias[4]) and bias[4] < 0);
        try t.expectApproxEqAbs(@as(f32, 1.8), bias[1], 1e-6);
    }
}

test "dsv41 overlay: digest changes with config and -inf is rejected as positive ban" {
    const t = std.testing;
    const raw = try buildTestOverlayBytes(t.allocator);
    defer t.allocator.free(raw);

    var a = try Overlay.parseBytes(t.allocator, raw, .{ .path = "mem", .gate_scale = 1.0, .police_k = 8 }, 1, 4, 6);
    defer a.deinit();
    var b = try Overlay.parseBytes(t.allocator, raw, .{ .path = "mem", .gate_scale = 0.5, .police_k = 8 }, 1, 4, 6);
    defer b.deinit();
    var c = try Overlay.parseBytes(t.allocator, raw, .{ .path = "mem", .gate_scale = 1.0, .police_k = 16 }, 1, 4, 6);
    defer c.deinit();
    try t.expect(a.digest != b.digest);
    try t.expect(a.digest != c.digest);

    try t.expectEqual(@as(f32, 0.0), parseEnvF32String("-inf", 10.0, true));
    try t.expectEqual(@as(f32, 0.0), parseEnvF32String("-5.0", 10.0, true));
    try t.expect(std.math.isInf(parseEnvF32String("inf", 10.0, true)) and parseEnvF32String("inf", 10.0, true) > 0);
}

test "dsv41 overlay: rejects malformed header, shape mismatch, and non-finite deltas/strengths" {
    const t = std.testing;
    try expectError(error.OverlayMalformed, Overlay.parseBytes(t.allocator, "short", .{ .path = "mem" }, 1, 4, 6));
    const raw = try buildTestOverlayBytes(t.allocator);
    defer t.allocator.free(raw);
    try expectError(error.OverlayShapeMismatch, Overlay.parseBytes(t.allocator, raw, .{ .path = "mem" }, 1, 8, 6));

    const bad_gb = try buildCustomOverlayBytes(
        t.allocator,
        &.{ 1.0, 0.0, 0.0, 0.0 },
        &.{1.0},
        &.{0.0},
        &.{ 0.0, std.math.nan(f32), 0.0, 0.0 },
        &.{},
    );
    defer t.allocator.free(bad_gb);
    try expectError(error.OverlayNonFinite, Overlay.parseBytes(t.allocator, bad_gb, .{ .path = "mem" }, 1, 4, 4));

    const bad_s = try buildCustomOverlayBytes(
        t.allocator,
        &.{ 1.0, 0.0, 0.0, 0.0 },
        &.{1e38},
        &.{0.0},
        &.{ 0.0, 0.0, 0.0, 0.0 },
        &.{},
    );
    defer t.allocator.free(bad_s);
    try expectError(error.OverlayNonFinite, Overlay.parseBytes(t.allocator, bad_s, .{ .path = "mem", .proj_scale = 1e10 }, 1, 4, 4));
}
