//! Non-speculative decode HIT/MISS async `pread` overlap (`DecodeOverlap`, `canDecodeOverlap`,
//! `beginDecodeOverlap`, `finishDecodeOverlap`).
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only lower `expert_stream/`
//! leaves (`cache`, `metrics`, `slabs`, `txn`, `prefetch`) and shared low-level modules
//! (`expert_io`, `expert_quant`, `sushi_exl3`). Never imports `expert_stream.zig`,
//! runtime/server callers, or architecture modules.
const std = @import("std");
const mlx = @import("../mlx.zig");
const io_mod = @import("../expert_io.zig");
const io_util = @import("../io_util.zig");
const timeline = @import("../timeline_trace.zig");
const quant = @import("../expert_quant.zig");
const sushi_exl3 = @import("sushi_exl3");
const cache_mod = @import("cache.zig");
const metrics = @import("metrics.zig");
const slabs_mod = @import("slabs.zig");
const txn_mod = @import("txn.zig");
const prefetch_mod = @import("prefetch.zig");

const GroupResolution = cache_mod.GroupResolution;
const Clock = metrics.Clock;
const ScaleRead = slabs_mod.ScaleRead;
const GroupedLayer = slabs_mod.GroupedLayer;
const LayerState = slabs_mod.LayerState;
const SlabOperand = slabs_mod.SlabOperand;
const HeldLease = slabs_mod.HeldLease;
const HELD_MAX = slabs_mod.HELD_MAX;
const PENDING_READERS_MAX = slabs_mod.PENDING_READERS_MAX;
const FillTxn = txn_mod.FillTxn;
const PrefillTask = prefetch_mod.PrefillTask;
const Ragged = sushi_exl3.Ragged;

fn deferHeld(pending: *[PENDING_READERS_MAX]?HeldLease, held: [HELD_MAX]?HeldLease) void {
    for (held) |entry| {
        const lease = entry orelse continue;
        var deferred = false;
        for (pending) |*slot| {
            if (slot.* != null) continue;
            slot.* = lease;
            deferred = true;
            break;
        }
        if (!deferred) {
            lease.slab.release(lease.lease) catch {};
            lease.slab.retire() catch {};
        }
    }
}

/// In-flight non-speculative decode HIT/MISS overlap state (`beginDecodeOverlap` -> GPU HITs on `cache_ragged`
/// -> `joinUnion` -> GPU MISS+reduce on `union_ragged` -> `promoteAndDefer` copying misses to `layer.slabs`
/// behind GPU execution). Keeps `layer.slabs` completely unmarked while `FillPool` reads misses asynchronously
/// into disjoint `grouped_union` slabs (zero `ReadsFillingSlab` collision).
pub const DecodeOverlap = struct {
    pub const max_picks: usize = 256;

    const AdmittedMiss = struct {
        g: u8,
        cache_slot: u16,
        union_pos: u16,
    };

    layer_index: u16,
    layer: *LayerState,
    gl: *GroupedLayer,
    grouped_union: []SlabOperand,
    pending: *[PENDING_READERS_MAX]?HeldLease,
    engine_ctx: *anyopaque,
    keep_read_fn: *const fn (*anyopaque, u16, []const ScaleRead) anyerror!void,
    fill_ns_total: *u64,
    fill_experts_total: *u64,
    fill_bytes_total: *u64,
    copy_ns_total: *u64,
    copy_bytes_total: *u64,
    txn: FillTxn,
    union_set_idx: usize = 0,
    task: *PrefillTask,
    joined: bool = true,
    union_ready: bool = false,
    gpu_promote_encoded: bool = false,
    gpu_promote_bytes: u64 = 0,
    cache_promoted: bool = false,
    hit_slots: [max_picks]u16 = undefined,
    hit_positions: [max_picks]u32 = undefined,
    hit_slot_ids: [max_picks]u16 = undefined,
    union_slots: [max_picks]u16 = undefined,
    cache_slots: [max_picks]u16 = undefined,
    miss_positions: [max_picks]u32 = undefined,
    n_picks: usize = 0,
    n_hit_positions: usize = 0,
    n_miss_positions: usize = 0,
    admitted: [max_picks]AdmittedMiss = undefined,
    n_admitted: usize = 0,
    scale_reads: [max_picks]ScaleRead = undefined,
    n_scale_reads: usize = 0,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    total_evictions: u64 = 0,
    total_union_members: u64 = 0,
    fill_bytes: u64 = 0,

    pub fn cacheBank(self: *const DecodeOverlap) *const Ragged {
        return &self.gl.cache_ragged;
    }

    pub fn unionBank(self: *const DecodeOverlap) *const Ragged {
        return &self.gl.union_ragged;
    }

    pub fn hitSlots(self: *const DecodeOverlap) []const u16 {
        return self.hit_slots[0..self.n_picks];
    }

    pub fn hitPositions(self: *const DecodeOverlap) []const u32 {
        return self.hit_positions[0..self.n_hit_positions];
    }

    pub fn hitSlotIds(self: *const DecodeOverlap) []const u16 {
        return self.hit_slot_ids[0..self.n_hit_positions];
    }

    pub fn unionSlots(self: *const DecodeOverlap) []const u16 {
        return self.union_slots[0..self.n_picks];
    }

    pub fn cacheSlots(self: *const DecodeOverlap) []const u16 {
        return self.cache_slots[0..self.n_picks];
    }

    pub fn missPositions(self: *const DecodeOverlap) []const u32 {
        return self.miss_positions[0..self.n_miss_positions];
    }

    /// Joins the background miss `pread`, keeps newly read scales, and publishes+leases ONLY `grouped_union`
    /// (`union_ragged`) WITHOUT copying misses back to `layer.slabs` yet. Callers submit GPU MISS+reduce
    /// reading `union_ragged` immediately, then call `promoteAndDefer` so the `grouped_union -> layer.slabs`
    /// cache promotion overlaps behind GPU execution.
    pub fn joinUnion(self: *DecodeOverlap) !*const Ragged {
        if (self.union_ready) return &self.gl.union_ragged;
        var wait_clock = Clock.init();
        const res = self.task.waitAndTake();
        self.joined = true;
        const wait_wall = wait_clock.lap();
        self.fill_ns_total.* += res.elapsed_ns;
        self.layer.stats.fill_ns += res.elapsed_ns;
        self.layer.stats.fill_wait_ns += wait_wall;
        timeline.recordSlabWaitEx(@intCast(self.layer_index), wait_wall, self.fill_bytes, self.total_hits, self.total_misses, "overlap");
        if (res.err) |e| return e;

        try self.keep_read_fn(self.engine_ctx, self.layer_index, self.scale_reads[0..self.n_scale_reads]);
        try self.txn.publishAndLease(self.union_set_idx);
        self.union_ready = true;
        return &self.gl.union_ragged;
    }

    /// Encodes batched GPU compute copies (`sushi_copy_spans_u4`) for each component from immutable
    /// leased `grouped_union[ci]` into disjoint victim slots of `layer.slabs[ci]` inside the currently
    /// open Cooler pass. Call AFTER `joinUnion()` + MISS+reduce encoding and BEFORE `mlx.engine.submit()`.
    /// Leaves `gpu_promote_encoded == false` (so `promoteAndDefer()` runs the CPU `fastCopy` path) if
    /// any slab array is not Cooler-owned or if any span offset/length exceeds `u32`.
    pub fn encodeGpuPromote(self: *DecodeOverlap) !void {
        if (self.cache_promoted or self.gpu_promote_encoded) return;
        std.debug.assert(self.union_ready);
        if (self.n_admitted == 0) {
            self.gpu_promote_encoded = true;
            return;
        }
        const n = quant.component_count;
        // Pre-validate Cooler ownership and u32 bounds before encoding any dispatch or arming `io_started`.
        var bytes_total: u64 = 0;
        for (0..n) |ci| {
            if (!mlx.engine.isOurs(self.grouped_union[ci].array) or !mlx.engine.isOurs(self.layer.slabs[ci].array)) return;
            for (self.admitted[0..self.n_admitted]) |entry| {
                const src_off = self.gl.regionOffset(entry.g, ci, entry.union_pos, false);
                const dst_off = self.gl.regionOffset(entry.g, ci, entry.cache_slot, true);
                const byte_len = self.gl.pieceBytes(entry.g, ci);
                _ = std.math.cast(u32, src_off) orelse return;
                _ = std.math.cast(u32, dst_off) orelse return;
                _ = std.math.cast(u32, byte_len) orelse return;
                bytes_total += byte_len;
            }
        }

        // Write barrier: once the first GPU copy dispatch enters the open pass, an error unwind that
        // synchronizes the stream could overwrite victim slots, so rollback must `invalidateUnready()`.
        self.txn.markIoStarted();
        var spans: [max_picks]mlx.engine.CopySpan = undefined;
        for (0..n) |ci| {
            for (self.admitted[0..self.n_admitted], 0..) |entry, si| {
                spans[si] = .{
                    .src_off = @intCast(self.gl.regionOffset(entry.g, ci, entry.union_pos, false)),
                    .dst_off = @intCast(self.gl.regionOffset(entry.g, ci, entry.cache_slot, true)),
                    .byte_len = @intCast(self.gl.pieceBytes(entry.g, ci)),
                };
            }
            try mlx.engine.copySpans(
                self.grouped_union[ci].array,
                self.layer.slabs[ci].array,
                spans[0..self.n_admitted],
            );
        }
        self.gpu_promote_bytes = bytes_total;
        self.gpu_promote_encoded = true;
    }

    /// Promotes admitted misses into `layer.slabs`, marks those slots ready in `gl.caches`, leases
    /// `layer.slabs`, and records layer stats. When `encodeGpuPromote()` already encoded the GPU copy
    /// dispatches into the submitted Cooler pass, skips CPU `fastCopy` and acquires reader leases on
    /// `layer.slabs` via `leaseReadySlabs` without touching `fill_marks`.
    fn promoteCache(self: *DecodeOverlap) !void {
        if (self.cache_promoted) return;
        std.debug.assert(self.union_ready);
        const n = quant.component_count;
        var copy_clock = Clock.init();
        if (self.gpu_promote_encoded) {
            try self.txn.leaseReadySlabs(self.layer.slabs, .all);
            for (self.admitted[0..self.n_admitted]) |entry| {
                self.gl.caches[entry.g].markReady(entry.cache_slot);
            }
            self.copy_bytes_total.* += self.gpu_promote_bytes;
        } else {
            const cache_set_idx = try self.txn.beginSlabs(self.layer.slabs, .all);
            self.txn.markIoStarted();
            for (self.admitted[0..self.n_admitted]) |entry| {
                for (0..n) |ci| {
                    const dst = self.gl.cacheRegion(&self.layer.slabs[ci], entry.g, ci, entry.cache_slot);
                    io_util.fastCopy(dst, self.gl.unionRegion(&self.grouped_union[ci], entry.g, ci, entry.union_pos));
                    self.copy_bytes_total.* += dst.len;
                }
                self.gl.caches[entry.g].markReady(entry.cache_slot);
            }
            try self.txn.publishAndLease(cache_set_idx);
        }
        const back = copy_clock.lap();
        self.layer.stats.copy_ns += back;
        self.copy_ns_total.* += back;

        self.fill_experts_total.* += self.total_misses;
        self.fill_bytes_total.* += self.fill_bytes;
        self.layer.stats.union_members += self.total_union_members;
        self.layer.stats.hits += self.total_hits;
        self.layer.stats.misses += self.total_misses;
        self.layer.stats.groups += 1;
        self.layer.stats.fill_bytes += self.fill_bytes;
        self.cache_promoted = true;
    }

    /// Promotes admitted misses into `layer.slabs`, commits the transaction, and defers both `grouped_union`
    /// and `layer.slabs` reader leases onto `engine.pending` until the next router sync calls `drainPendingReaders()`.
    /// Call AFTER submitting the GPU MISS+reduce pass so copy-back overlaps GPU execution.
    pub fn promoteAndDefer(self: *DecodeOverlap) !void {
        if (!self.union_ready) _ = try self.joinUnion();
        try self.promoteCache();
        deferHeld(self.pending, self.txn.commit());
    }

    pub fn deinit(self: *DecodeOverlap) void {
        if (!self.joined) {
            _ = self.task.waitAndTake();
            self.joined = true;
        }
        self.txn.deinit();
    }
};

pub fn DecodeOverlapFor(comptime Deps: type) type {
    const Engine = Deps.Engine;
    const Prepared = Deps.Prepared;

    return struct {
        fn keepReadOpaque(ctx: *anyopaque, layer_index: u16, reads: []const ScaleRead) anyerror!void {
            const eng: *Engine = @ptrCast(@alignCast(ctx));
            return Deps.keepRead(eng, layer_index, reads);
        }

        /// Whether `layer_index` is eligible for non-speculative decode HIT/MISS async `pread` overlap using the
        /// pre-allocated `grouped_union` slabs (zero runtime Metal allocation, Cooler D97 static-bill safe).
        pub fn canDecodeOverlap(self: *const Engine, layer_index: u16) bool {
            if (self.plan.resident or self.warm_cache_only or self.geometry.union_within_cache) return false;
            if (layer_index >= self.layers.len) return false;
            const layer = &self.layers[layer_index];
            if (!layer.active or layer.borrowed or layer.resident_map.ctx != null) return false;
            if (layer.grouped == null) return false;
            const n = quant.component_count;
            return layer.slabs.len == n and self.grouped_union.len == n;
        }

        /// Starts an asynchronous `FillPool` read of ONLY the missed experts in `occurrences` into `self.grouped_union`
        /// when `0 < misses < occurrences.len` and no rate group overflows its pool. `layer.slabs` is neither locked
        /// nor marked in `fill_marks`, so the caller can immediately dispatch HITs on `ov.cacheBank()` (`cache_ragged`)
        /// without triggering `error.ReadsFillingSlab`. Harvests matching parked/in-flight prefetches via
        /// `prefetchClaimRoute` after `drainPendingReaders` before partitioning. Returns `null` (leaving caches
        /// untouched past any claimed prefetch) when all picks hit, all picks miss, any group overflows,
        /// `grouped_union` is absent, or the async coordinator is busy.
        pub fn beginDecodeOverlap(self: *Engine, layer_index: u16, occurrences: []const u16, min_hits: usize) !?DecodeOverlap {
            const tl_on = timeline.enabled();
            const tl_t0 = if (tl_on) timeline.nowNs() else 0;
            if (!canDecodeOverlap(self, layer_index)) return null;
            if (occurrences.len < 2 or occurrences.len > DecodeOverlap.max_picks) return null;
            if (self.io_pool == null or self.prefill_prep != null) return null;
            // Release prior layer deferred GPU leases BEFORE claiming parked prefetches so `commitStaged`
            // never hits `error.SlabLeased`, and harvest matching parked/Phase-1 prefetches instead of dropping them.
            self.drainPendingReaders();
            self.prefetchClaimRoute(layer_index, occurrences);

            const layer = &self.layers[layer_index];
            if (!layer.active or layer.borrowed or layer.resident_map.ctx != null) return null;
            const gl = layer.grouped orelse return null;
            const n = quant.component_count;
            const count: usize = gl.groups.count;
            if (layer.slabs.len != n or self.grouped_union.len != n or gl.union_ragged.meta.ctx == null) return null;
            for (layer.slabs) |op| {
                const slab = op.slab orelse return null;
                const st = slab.stateOf();
                if (st != .free and st != .reclaimable) return null;
            }
            for (self.grouped_union) |op| {
                const slab = op.slab orelse return null;
                const st = slab.stateOf();
                if (st != .free and st != .reclaimable) return null;
            }

            // Read-only pre-partition: bail out cleanly before mutating any cache when 0 misses, 0 hits,
            // dropped/out-of-range picks, or any rate group would overflow into `use_union`.
            var first_hit_slot: ?u16 = null;
            var n_hit_picks: usize = 0;
            var n_miss_picks: usize = 0;
            var distinct_per_group: [quant.rate_group_limit]usize = @splat(0);
            for (occurrences, 0..) |expert, i| {
                if (expert >= self.geometry.experts or self.isDropped(layer_index, expert)) return null;
                const g = gl.groups.groupOf(expert);
                const local = expert - gl.groups.base[g];
                const cache = &gl.caches[g];
                if (local >= cache.expert_to_slot.len) return null;
                const raw = cache.expert_to_slot[local];
                if (raw >= 0 and cache.ready[@intCast(raw)]) {
                    const slot: u16 = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
                    if (first_hit_slot == null) first_hit_slot = slot;
                    n_hit_picks += 1;
                } else {
                    n_miss_picks += 1;
                }
                if (std.mem.indexOfScalar(u16, occurrences[0..i], expert) == null) {
                    distinct_per_group[g] += 1;
                }
            }
            const req_hits = @max(min_hits, 1);
            if (n_hit_picks < req_hits or n_miss_picks == 0) return null;
            for (0..count) |g| {
                if (distinct_per_group[g] > gl.caches[g].slot_to_expert.len) return null;
            }

            const task = Deps.ensurePrefillTask(self) catch return null;
            var ov: DecodeOverlap = .{
                .layer_index = layer_index,
                .layer = layer,
                .gl = gl,
                .grouped_union = self.grouped_union,
                .pending = &self.pending,
                .engine_ctx = @ptrCast(self),
                .keep_read_fn = keepReadOpaque,
                .fill_ns_total = &self.fill_ns_total,
                .fill_experts_total = &self.fill_experts_total,
                .fill_bytes_total = &self.fill_bytes_total,
                .copy_ns_total = &self.copy_ns_total,
                .copy_bytes_total = &self.copy_bytes_total,
                .txn = FillTxn.init(self.allocator, &self.age_log),
                .task = task,
                .joined = true,
                .n_picks = occurrences.len,
            };
            errdefer ov.deinit();

            // Record `hit_slots` (using `fallback_hit` for miss positions so `.layer` GPU HIT dispatch NEVER reads
            // an evicted victim slot!), `hit_positions`/`hit_slot_ids` (for subset `.array`/`.array_expand` HIT
            // dispatch), and `miss_positions` before `resolveInto` assigns victim slots.
            const fallback_hit = first_hit_slot.?;
            for (occurrences, 0..) |expert, i| {
                const g = gl.groups.groupOf(expert);
                const local = expert - gl.groups.base[g];
                const cache = &gl.caches[g];
                const raw = cache.expert_to_slot[local];
                if (raw >= 0 and cache.ready[@intCast(raw)]) {
                    const slot: u16 = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
                    ov.hit_slots[i] = slot;
                    ov.hit_positions[ov.n_hit_positions] = @intCast(i);
                    ov.hit_slot_ids[ov.n_hit_positions] = slot;
                    ov.n_hit_positions += 1;
                } else {
                    ov.hit_slots[i] = fallback_hit;
                    ov.miss_positions[ov.n_miss_positions] = @intCast(i);
                    ov.n_miss_positions += 1;
                }
            }
            std.debug.assert(ov.n_hit_positions + ov.n_miss_positions == occurrences.len);

            self.age_log.clearRetainingCapacity();
            try self.route_scratch.begin(self.allocator, occurrences.len, self.geometry.experts);
            defer self.route_scratch.end();
            self.fill_scratch.clear();

            var resolutions: [quant.rate_group_limit]GroupResolution = undefined;
            var resolved: usize = 0;
            var use_union = false;
            while (resolved < count) {
                self.route_scratch.local.clearRetainingCapacity();
                for (occurrences) |expert| {
                    if (gl.groups.groupOf(expert) == resolved) {
                        self.route_scratch.local.appendAssumeCapacity(expert - gl.groups.base[resolved]);
                    }
                }
                try ov.txn.captureUndo(&gl.caches[resolved], self.route_scratch.local.items, &self.cache_snapshots);
                resolutions[resolved] = try gl.caches[resolved].resolveInto(&self.route_scratch, self.route_scratch.local.items, false);
                use_union = use_union or resolutions[resolved].workspace;
                resolved += 1;
            }
            std.debug.assert(!use_union);

            // Mark ONLY `grouped_union` as filling — `layer.slabs` stays unmarked and readable by GPU HIT kernels!
            ov.union_set_idx = try ov.txn.beginSlabs(self.grouped_union, .all);

            // Component index of `down.svh` (`slabs_mod.slabTriple(..., 2)[2]`, part 2 = svh, projection 2 = down).
            const down_svh_ci: usize = 6 + 2;
            const position = self.route_scratch.position[0..self.geometry.experts];
            var copy_clock = Clock.init();
            for (resolutions[0..count], 0..) |resolution, g| {
                ov.total_hits += resolution.hits;
                ov.total_misses += resolution.misses;
                ov.total_evictions += resolution.evictions;
                ov.total_union_members += resolution.union_ids.len;
                for (resolution.bindings, 0..) |binding, pos| {
                    const global = gl.groups.base[g] + binding.expert;
                    position[global] = @intCast(gl.union_base[g] + pos);
                    const cache_slot = binding.slot orelse return error.ExpertBindingMissing;
                    if (binding.hit) {
                        // `stqRoutedRedo` / `moeDecodeClampedOverlapFinish` read `union_ragged.svh[2]` for every
                        // pick (including HITs whose down-inner planes were computed on `cache_ragged`).
                        const dst = gl.unionRegion(&self.grouped_union[down_svh_ci], g, down_svh_ci, pos);
                        io_util.fastCopy(dst, gl.cacheRegion(&layer.slabs[down_svh_ci], g, down_svh_ci, cache_slot));
                        self.copy_bytes_total += dst.len;
                        continue;
                    }
                    ov.admitted[ov.n_admitted] = .{ .g = @intCast(g), .cache_slot = cache_slot, .union_pos = @intCast(pos) };
                    ov.n_admitted += 1;
                    var read: ScaleRead = .{ .expert = global };
                    for (0..n) |ci| {
                        const source = self.store.spanAt(layer_index, global, ci);
                        const dst = gl.unionRegion(&self.grouped_union[ci], g, ci, pos);
                        if (ci % 3 != 0) {
                            if (Deps.copyKeptScale(self, &ov.txn, false, layer_index, global, ci, dst[0..source.len])) continue;
                            read.dst[ci] = dst[0..source.len];
                        }
                        try self.fill_scratch.spans.append(self.allocator, gl.fillSpan(source, dst, g, ci));
                    }
                    if (self.kept != null and read.dst[1].len > 0) {
                        ov.scale_reads[ov.n_scale_reads] = read;
                        ov.n_scale_reads += 1;
                    }
                }
            }
            const copied = copy_clock.lap();
            layer.stats.copy_ns += copied;
            self.copy_ns_total += copied;

            // Structural race-safety proof: admitted victim slots MUST be strictly disjoint from GPU HIT slots
            // so deferred `grouped_union -> layer.slabs` copy-back never touches any byte read by an in-flight HIT pass.
            for (ov.admitted[0..ov.n_admitted]) |entry| {
                const admitted_global: u16 = @intCast(gl.slot_base[entry.g] + entry.cache_slot);
                for (ov.hit_slot_ids[0..ov.n_hit_positions]) |hit_slot| {
                    std.debug.assert(hit_slot != admitted_global);
                }
            }

            for (occurrences, 0..) |expert, i| {
                ov.union_slots[i] = @intCast(position[expert]);
                const g = gl.groups.groupOf(expert);
                const local = expert - gl.groups.base[g];
                const raw = gl.caches[g].expert_to_slot[local];
                if (raw < 0) return error.ExpertBindingMissing;
                ov.cache_slots[i] = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
            }
            for (self.fill_scratch.spans.items) |span_value| ov.fill_bytes += span_value.len;
            std.debug.assert(self.fill_scratch.spans.items.len > 0);

            const pool = self.io_pool orelse return error.MissingFillPool;
            var plan = try io_mod.FillPlan.init(self.allocator, self.fill_scratch.spans.items, pool.opts.coalesce_max, pool.opts.workers, false);
            plan.layer = @intCast(layer_index);
            if (!task.trySubmitIfIdle(plan)) {
                plan.deinit();
                ov.deinit();
                return null;
            }
            ov.joined = false;
            if (tl_on) {
                const tl_end = timeline.nowNs();
                const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
                const tr = layer.route_trace.take();
                const mean_dlogit: f64 = if (tr.flips > 0) tr.dlogit_sum / @as(f64, @floatFromInt(tr.flips)) else 0.0;
                timeline.recordExpertRoute(@intCast(layer_index), dur, ov.total_hits, ov.total_misses, tr.flips, mean_dlogit, tr.starved, ov.total_evictions, tr.pf_hit, tr.pf_wasted, tr.pf_late, "overlap");
            }
            return ov;
        }

        /// Joins the background miss `pread` started by `beginDecodeOverlap`, promotes admitted misses into
        /// `layer.slabs`, publishes and leases both `self.grouped_union` (`gl.union_ragged`) and `layer.slabs`
        /// (`gl.cache_ragged`), and returns a `Prepared` holding both slab-set leases until `prepared.deinit()` /
        /// `drainPendingReaders()`. Hot callers that want to overlap copy-back behind GPU MISS+reduce execution
        /// call `ov.joinUnion()`, submit GPU work on `union_ragged`, and then call `ov.promoteAndDefer()`.
        pub fn finishDecodeOverlap(self: *Engine, ov: *DecodeOverlap) !Prepared {
            if (!ov.union_ready) _ = try ov.joinUnion();
            try ov.promoteCache();

            const remapped = try self.allocator.alloc(u16, ov.n_picks);
            @memcpy(remapped, ov.union_slots[0..ov.n_picks]);
            return .{
                .allocator = self.allocator,
                .remapped = remapped,
                .quantized = true,
                .workspace = true,
                .ragged = &ov.gl.union_ragged,
                .held = ov.txn.commit(),
                .defer_to = self,
            };
        }
    };
}
