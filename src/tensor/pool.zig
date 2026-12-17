//! Cooler size-class Metal buffer pool allocator: free lists, budget/eviction/trim,
//! pool gate, cross-thread byte/peak counters, peak stack tracing, and test fault/poison hooks.
//!
//! Strictly acyclic leaf under `src/tensor/`: imports only `pool_class.zig`, `storage.zig`, and
//! `pass.zig` inside `src/tensor/` and never imports `core.zig`, `route.zig`, `arena.zig`,
//! `ops.zig`, `kernel.zig`, `matmul.zig`, `stock.zig`, or architecture folders.

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("../metal.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const mlx = @import("../mlx.zig");
const pool_class = @import("pool_class.zig");
const storage = @import("storage.zig");
const pass_mod = @import("pass.zig");

const classes = pool_class.classes;
const classOf = pool_class.classOf;
const classBytes = pool_class.classBytes;
const Error = storage.Error;
const Stats = storage.Stats;
const Store = storage.Store;
const gpa = storage.gpa;
const ExecEnv = pass_mod.ExecEnv;
const RdmaState = pass_mod.RdmaState;
const RdmaSync = pass_mod.RdmaSync;
const Scheduler = pass_mod.Scheduler;

/// Which high-water of the pool's bytes in use: the one the process's peak reading resets, or a forward phase's.
pub const Peak = enum { process, phase };

/// Past a load's seal its narrow phases run on the arena it planned (docs/bill_redesign.md, part 9): an ask of the
/// pool outside a wide phase is one the plan missed. `.refuse` fails it by name; `.census` counts it and serves it, a
/// diagnostic that lists what a plan still leaves on the pool.
pub const PoolGate = enum { open, census, refuse };

/// The cap as `uncapped` found it, and the pool buffers in use then.
pub const Uncapped = struct { limit: ?u64 = null, in_use: u64 = 0 };

/// What the pool refused last for its budget: the buffer wanted, what Metal held for the pool, what the tensors in use
/// asked for, and the limit on the first of those. For the refusal's message.
pub const RefusedBudget = struct {
    wanted: u64 = 0,
    held: u64 = 0,
    asked: u64 = 0,
    limit: u64 = 0,
};

/// A pool ask in use: its bytes and its caller's return addresses, innermost first, past the pool's own frames.
pub const PeakAsk = struct { len: usize, at: [8]usize };

/// TEST-ONLY fault injector state for pool allocations (`PoolOverBudget` sweeps).
pub const FaultInjector = struct {
    remaining: u64 = 0, // 0 = disarmed
    every: bool = false,
    asked: u64 = 0,

    pub fn arm(self: *FaultInjector, sites: *mlx.FaultSites, k: u64) void {
        self.remaining = k;
        self.every = false;
        sites.target = null;
        sites.armed();
    }

    pub fn armEvery(self: *FaultInjector, sites: *mlx.FaultSites) void {
        self.remaining = 0;
        self.every = true;
        sites.target = null;
        sites.armed();
    }

    pub fn disarm(self: *FaultInjector, sites: *mlx.FaultSites) void {
        self.remaining = 0;
        self.every = false;
        sites.disarmed();
    }

    pub fn armAt(self: *FaultInjector, sites: *mlx.FaultSites, p: mlx.FaultSites.SitePoint) void {
        self.remaining = 0;
        self.every = false;
        sites.armAt(p);
    }

    pub fn armed(self: *const FaultInjector, sites: *const mlx.FaultSites) bool {
        return self.remaining != 0 or self.every or sites.target != null;
    }

    pub fn count(self: *const FaultInjector) u64 {
        return self.asked;
    }

    pub fn hit(self: *FaultInjector, sites: *mlx.FaultSites) bool {
        self.asked += 1;
        switch (sites.take()) {
            .noted, .pass => return false,
            .fail => return true,
            .count => {},
        }
        if (self.every) return true;
        if (self.remaining == 0) return false;
        self.remaining -= 1;
        return self.remaining == 0;
    }
};

/// Cross-thread atomic mirrors of pool total/free/peak bytes plus optional stack-traced peak breakdown.
pub const PeakTracker = struct {
    /// `Stats.pool_bytes` and `pool_free` for a thread that is not the inference thread (`stats` is a plain read of
    /// state it writes): stored where they change, a relaxed store each, so a launch takes no lock for them.
    pool_total: std.atomic.Value(u64) = .init(0),
    pool_unused: std.atomic.Value(u64) = .init(0),
    pool_peaks: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) },
    held_peaks: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) },
    peak_trace_env: ?bool = null,
    peak_live: std.AutoHashMapUnmanaged(usize, PeakAsk) = .empty,
    peak_set: std.ArrayList(PeakAsk) = .empty,
    peak_set_in_use: u64 = 0,

    pub fn poolTotal(self: *const PeakTracker) u64 {
        return self.pool_total.load(.monotonic);
    }

    pub fn poolFree(self: *const PeakTracker) u64 {
        return self.pool_unused.load(.monotonic);
    }

    pub fn poolPeak(self: *const PeakTracker, which: Peak) u64 {
        return self.pool_peaks[@backingInt(which)].load(.monotonic);
    }

    /// The high-water of what the pool holds, its free buffers included: what Metal counts against the device.
    pub fn poolHeldPeak(self: *const PeakTracker, which: Peak) u64 {
        return self.held_peaks[@backingInt(which)].load(.monotonic);
    }

    /// Both high-waters start again from now: in use, and held.
    pub fn resetPoolPeak(self: *PeakTracker, which: Peak) void {
        self.pool_peaks[@backingInt(which)].store(self.poolTotal() - self.poolFree(), .monotonic);
        if (which == .process) {
            self.peak_set.clearRetainingCapacity();
            self.peak_set_in_use = self.poolTotal() - self.poolFree();
        }
        self.held_peaks[@backingInt(which)].store(self.poolTotal(), .monotonic);
    }

    pub fn publishPool(self: *PeakTracker, stats: *const Stats) void {
        self.pool_total.store(stats.pool_bytes, .monotonic);
        self.pool_unused.store(stats.pool_free, .monotonic);
        const in_use = stats.pool_bytes - stats.pool_free;
        for (&self.pool_peaks) |*peak| if (in_use > peak.load(.monotonic)) peak.store(in_use, .monotonic);
        for (&self.held_peaks) |*peak| if (stats.pool_bytes > peak.load(.monotonic)) peak.store(stats.pool_bytes, .monotonic);
    }

    pub fn peakTraceOn(self: *PeakTracker, hook: ?bool) bool {
        return hook orelse io_util.diagEnvOnCached(&self.peak_trace_env, "SUSHI_ENGINE_POOL_PEAK_TRACE");
    }

    /// The asks in use when the pool was fullest since the process peak's last reset.
    pub fn peakTrace(self: *const PeakTracker) []const PeakAsk {
        return self.peak_set.items;
    }

    pub fn removeLive(self: *PeakTracker, hook: ?bool, store: *const Store) void {
        if (self.peakTraceOn(hook)) _ = self.peak_live.remove(@intFromPtr(store));
    }

    pub noinline fn tracePoolAsk(self: *PeakTracker, store: *const Store, in_use: u64) void {
        var ask: PeakAsk = .{ .len = store.len, .at = @splat(0) };
        var addrs: [ask.at.len + 2]usize = undefined;
        const all = std.debug.captureCurrentStackTrace(.{}, &addrs).return_addresses;
        // This frame and `poolStore`'s.
        if (all.len > 2) for (all[2..], 0..) |r, i| {
            ask.at[i] = r;
        };
        self.peak_live.put(gpa, @intFromPtr(store), ask) catch return;
        if (in_use <= self.peak_set_in_use) return;
        self.peak_set_in_use = in_use;
        self.peak_set.clearRetainingCapacity();
        var it = self.peak_live.valueIterator();
        while (it.next()) |v| self.peak_set.append(gpa, v.*) catch return;
    }

    /// Debug lines for the trace: the asks in use at the pool's fullest, by call site, largest first; nothing while the
    /// switch is off.
    pub fn logPoolPeakTrace(self: *PeakTracker, hook: ?bool) void {
        if (!self.peakTraceOn(hook)) return;
        var sites: std.AutoArrayHashMapUnmanaged([8]usize, struct { bytes: u64, n: u64 }) = .empty;
        defer sites.deinit(gpa);
        var total: u64 = 0;
        for (self.peak_set.items) |ask| {
            const g = sites.getOrPut(gpa, ask.at) catch return;
            if (!g.found_existing) g.value_ptr.* = .{ .bytes = 0, .n = 0 };
            g.value_ptr.bytes += ask.len;
            g.value_ptr.n += 1;
            total += ask.len;
        }
        const Order = struct {
            v: []const @TypeOf(sites.values()[0]),
            pub fn lessThan(o: @This(), a: usize, b: usize) bool {
                return o.v[a].bytes > o.v[b].bytes;
            }
        };
        sites.sort(Order{ .v = sites.values() });
        log.debug("[engine-peak] {d} MB asked by {d} tensors at the pool's fullest ({d} MB in use), {d} call sites\n", .{ total >> 20, self.peak_set.items.len, self.peak_set_in_use >> 20, sites.count() });
        for (sites.keys(), sites.values()) |at, v| {
            log.debug("[engine-peak] {d} KB in {d} tensors from:\n", .{ v.bytes >> 10, v.n });
            var addrs = at;
            const n = std.mem.indexOfScalar(usize, &addrs, 0) orelse addrs.len;
            std.debug.dumpStackTrace(&.{ .return_addresses = addrs[0..n], .skipped = .unknown });
        }
    }
};

pub const Pool = struct {
    free: [classes]std.ArrayList(*Store) = @splat(.empty),
    /// Per-class in-place 2-region partition over `free[class]`: while `ready_seq[c] == sched.seq`
    /// and `sched.pass != null`, `free[c].items[0..ready_end[c]]` holds stores with `store.seq != sched.seq`
    /// (eligible for O(1) GPU checkout) and `free[c].items[ready_end[c]..len]` holds open-pass stores
    /// (`store.seq == sched.seq`). When `sched.seq` advances or `sched.pass == null`, all tail stores
    /// promote to ready in O(1) without copying.
    ready_end: [classes]usize = @splat(0),
    ready_seq: [classes]u64 = @splat(0),
    /// The most `pool_bytes` may be (`budget`); null before the first budget.
    pool_limit: ?u64 = null,
    /// Whether an ask outside a wide phase may reach the pool (`closePool`), and how many wide phases are open.
    pool_gate: PoolGate = .open,
    wide: u32 = 0,

    fn syncReadyPartition(self: *Pool, class: usize, sched: *const Scheduler) void {
        const list = &self.free[class];
        if (sched.pass == null or self.ready_seq[class] != sched.seq) {
            self.ready_seq[class] = sched.seq;
            self.ready_end[class] = list.items.len;
            return;
        }
        if (self.ready_end[class] > list.items.len) {
            self.ready_end[class] = list.items.len;
        }
        // Handle `discardOpenPass` rolling back `store.seq` from `sched.seq` to `sched.seq - 1`
        // while `sched.seq` stays unchanged and a new pass opens immediately at the same seq.
        if (self.ready_end[class] < list.items.len and list.items[self.ready_end[class]].seq != sched.seq) {
            var i = self.ready_end[class];
            while (i < list.items.len) : (i += 1) {
                if (list.items[i].seq != sched.seq) {
                    const tmp = list.items[self.ready_end[class]];
                    list.items[self.ready_end[class]] = list.items[i];
                    list.items[i] = tmp;
                    self.ready_end[class] += 1;
                }
            }
        }
    }

    fn pushFree(self: *Pool, class: usize, store: *Store, sched: *const Scheduler) !void {
        self.syncReadyPartition(class, sched);
        const list = &self.free[class];
        try list.append(gpa, store);
        if (!(store.seq == sched.seq and sched.pass != null)) {
            const idx = list.items.len - 1;
            const r = self.ready_end[class];
            if (r < idx) {
                list.items[idx] = list.items[r];
                list.items[r] = store;
            }
            self.ready_end[class] = r + 1;
        }
    }

    fn removeFreeAt(self: *Pool, class: usize, at: usize) void {
        const list = &self.free[class];
        if (at < self.ready_end[class]) {
            self.ready_end[class] -= 1;
            const last_ready = self.ready_end[class];
            list.items[at] = list.items[last_ready];
            _ = list.swapRemove(last_ready);
        } else {
            _ = list.swapRemove(at);
            if (self.ready_end[class] > list.items.len) self.ready_end[class] = list.items.len;
        }
    }

    pub fn gateAsk(self: *const Pool, len: usize, stats: *Stats) Error!void {
        if (self.pool_gate == .open or self.wide > 0) return;
        stats.closed_asks += 1;
        stats.closed_ask_bytes += len;
        if (self.pool_gate == .refuse) return error.PoolClosed;
    }

    /// Writes `b` over every free buffer, every pass having run. The bytes written.
    pub fn poisonFree(self: *Pool, b: u8, sched: *Scheduler, env: ExecEnv) usize {
        sched.syncState(env) catch return 0;
        env.take_back_fn();
        var n: usize = 0;
        for (&self.free, 0..) |*list, class| for (list.items) |store| {
            @memset(store.ptr[0..classBytes(class)], b);
            n += classBytes(class);
        };
        return n;
    }

    pub fn poisonHandOut(
        byte: ?u8,
        skipped: *u64,
        sched: *Scheduler,
        env: ExecEnv,
        store: *Store,
        bytes: usize,
    ) Error!void {
        const b = byte orelse return;
        if (store.seq > sched.done and store.seq < sched.seq) try sched.waitFor(store.seq, env);
        const rseq = store.rdma.get().last();
        if (rseq > 0) if (env.rdma_cfg) |rs| {
            try sched.commitOpenRdmaPass(env);
            try rs.wait_fn(rs.ctx, rseq);
        };
        if (store.seq <= sched.done) @memset(store.ptr[0..bytes], b) else skipped.* += 1;
    }

    /// A store of at least `len` bytes from the pool, never one the open pass binds. `for_host` asks for one no
    /// submitted pass still binds either, since the host is about to write it. A new buffer stays inside the budget:
    /// free buffers go to make room, and with none left the op is refused.
    pub fn poolStore(
        self: *Pool,
        len: usize,
        for_host: bool,
        sched: *Scheduler,
        env: ExecEnv,
        peaks: *PeakTracker,
        peak_trace_hook: ?bool,
        refused_budget: *RefusedBudget,
        pool_refusals: *u64,
        fault_inj: *FaultInjector,
        fault_sites: *mlx.FaultSites,
        poison_byte: ?u8,
        poison_skipped: *u64,
    ) Error!*Store {
        env.take_back_fn();
        if (comptime builtin.is_test) if (fault_inj.hit(fault_sites)) {
            pool_refusals.* += 1;
            return error.PoolOverBudget;
        };
        const class = classOf(len);
        if (class >= classes) return error.TensorShape;
        const bytes = classBytes(class);
        const list = &self.free[class];
        self.syncReadyPartition(class, sched);
        const found: ?usize = find: {
            const ready = self.ready_end[class];
            if (!for_host) {
                // O(1) GPU scratch fast path: `list.items[0..ready]` contains only stores not bound by
                // the currently open pass, so the tail of the ready prefix is immediately eligible.
                var at = ready;
                while (at > 0) {
                    at -= 1;
                    const store = list.items[at];
                    if (store.seq == sched.seq and sched.pass != null) continue;
                    break :find at;
                }
            } else {
                // Host-write checkout requires `store.seq <= sched.done`; every open-pass store in
                // `[ready..len]` has `store.seq == sched.seq > sched.done`, so scan only `[0..ready]`.
                var at = ready;
                while (at > 0) {
                    at -= 1;
                    const store = list.items[at];
                    const rseq = store.rdma.get().last();
                    if (store.seq > sched.done) continue;
                    if (rseq > 0 and rseq > RdmaState.doneCached(env.rdma_cfg)) continue;
                    if (store.seq == sched.seq and sched.pass != null) continue;
                    break :find at;
                }
            }
            var reuse: Reuse = .{ .class = class };
            if (self.pool_limit) |limit| {
                // A buffer larger than the cap fits under no trim: an empty pool would otherwise let it through.
                if (bytes > limit or !try self.trimFor(limit - bytes, sched, env, peaks, &reuse)) {
                    refused_budget.* = .{ .wanted = bytes, .held = env.stats.pool_bytes, .asked = env.stats.pool_asked, .limit = limit };
                    pool_refusals.* += 1;
                    return error.PoolOverBudget;
                }
            }
            break :find reuse.index;
        };
        if (found) |at| {
            const store = list.items[at];
            const rseq = store.rdma.get().last();
            // Remove from the free list BEFORE `poisonHandOut` waits: `waitFor` runs `takeBack`, which can
            // re-enter `dropPoolStore` -> `evict` and destroy any idle store still sitting in `self.free`.
            self.removeFreeAt(class, at);
            env.stats.pool_free -= bytes;
            if (comptime builtin.is_test) poisonHandOut(poison_byte, poison_skipped, sched, env, store, bytes) catch |e| {
                if (self.pushFree(class, store, sched)) |_| {
                    env.stats.pool_free += bytes;
                } else |_| {
                    _ = sched.writers.remove(store);
                    store.buffer.release();
                    env.stats.pool_bytes -= bytes;
                    gpa.destroy(store);
                }
                peaks.publishPool(env.stats);
                return e;
            };
            if (!for_host and rseq > sched.rdma.gpu_waited_rdma and rseq > RdmaState.doneCached(env.rdma_cfg)) {
                sched.rdma.pass_wait_rdma = @max(sched.rdma.pass_wait_rdma, rseq);
            }
            store.refs = 1;
            store.len = len;
            store.known_zero = false;
            store.rdma = .{};
            env.stats.pool_asked += len;
            if (peaks.peakTraceOn(peak_trace_hook)) peaks.tracePoolAsk(store, env.stats.pool_bytes - env.stats.pool_free);
            peaks.publishPool(env.stats);
            return store;
        }
        const buffer = try env.dev.alloc(bytes);
        errdefer buffer.release();
        const store = gpa.create(Store) catch return error.OutOfMemory;
        store.* = .{ .buffer = buffer, .at = 0, .ptr = buffer.bytes().ptr, .len = len, .origin = .{ .pool = @intCast(class) }, .known_zero = true };
        if (comptime builtin.is_test) if (poison_byte) |b| {
            @memset(store.ptr[0..bytes], b);
            store.known_zero = false;
        };
        env.stats.pool_bytes += bytes;
        env.stats.pool_asked += len;
        if (peaks.peakTraceOn(peak_trace_hook)) peaks.tracePoolAsk(store, env.stats.pool_bytes - env.stats.pool_free);
        peaks.publishPool(env.stats);
        return store;
    }

    /// Releases free buffers until the pool holds at most `bytes`, waiting for the passes that still bind some when
    /// the idle ones are not enough, the open one too where no dispatch is between its binds. False when the buffers in
    /// use hold more, or those a dispatch being bound still pins.
    pub fn trimTo(self: *Pool, bytes: u64, sched: *Scheduler, env: ExecEnv, peaks: *PeakTracker) Error!bool {
        return self.trimFor(bytes, sched, env, peaks, null);
    }

    const Reuse = struct { class: usize, index: ?usize = null };

    fn trimFor(self: *Pool, bytes: u64, sched: *Scheduler, env: ExecEnv, peaks: *PeakTracker, reuse: ?*Reuse) Error!bool {
        if (env.stats.pool_bytes <= bytes) return true;
        if (self.evictFor(bytes, sched, env.rdma_cfg, env.stats, peaks, reuse)) return true;
        // Only the passes that free enough: the ones after them keep the GPU busy while the host goes on.
        try sched.waitFor(try self.pendingFrees(bytes, sched, env.stats) orelse sched.seq - 1, env);
        if (self.evictFor(bytes, sched, env.rdma_cfg, env.stats, peaks, reuse)) return true;
        if (sched.pass != null and sched.next_in.count() == 0 and sched.next_out.count() == 0) {
            try sched.waitFor(sched.seq, env);
            if (self.evictFor(bytes, sched, env.rdma_cfg, env.stats, peaks, reuse)) return true;
        }
        if (env.rdma_cfg) |rs| {
            if (try self.pendingRdmaFrees(bytes, sched, env.rdma_cfg, env.stats)) |rseq| {
                // If an open pass still holds uncommitted RDMA fence signals (only possible here
                // when a dispatch is mid-bind with next_in/next_out != 0), refuse instead of deadlocking.
                if (sched.rdma.pass_rdma_ops > 0 and sched.pass != null) return false;
                try rs.wait_fn(rs.ctx, rseq);
                return self.evictFor(bytes, sched, env.rdma_cfg, env.stats, peaks, reuse);
            }
        }
        return false;
    }

    /// The committed pass whose end lets `evict` bring the pool to `bytes`, from the free buffers passes still bind.
    fn pendingFrees(self: *const Pool, bytes: u64, sched: *const Scheduler, stats: *const Stats) Error!?u64 {
        var pending: std.ArrayList([2]u64) = .empty;
        defer pending.deinit(gpa);
        for (self.free, 0..) |list, class| for (list.items) |store| {
            if (store.seq > sched.done and store.seq < sched.seq)
                pending.append(gpa, .{ store.seq, classBytes(class) }) catch return error.OutOfMemory;
        };
        return passFreeing(pending.items, stats.pool_bytes, bytes);
    }

    /// The oldest in-flight RDMA op whose completion lets `evict` bring the pool to `bytes`, from free buffers
    /// whose GPU pass has already ended (`store.seq <= sched.done`) and whose RDMA op is still running.
    fn pendingRdmaFrees(self: *const Pool, bytes: u64, sched: *const Scheduler, rdma_cfg: ?RdmaSync, stats: *const Stats) Error!?u64 {
        const rdma_done = RdmaState.doneCached(rdma_cfg);
        var pending: std.ArrayList([2]u64) = .empty;
        defer pending.deinit(gpa);
        for (self.free, 0..) |list, class| for (list.items) |store| {
            if (store.seq > sched.done) continue;
            const rseq = store.rdma.get().last();
            if (rseq > 0 and rseq > rdma_done)
                pending.append(gpa, .{ rseq, classBytes(class) }) catch return error.OutOfMemory;
        };
        return passFreeing(pending.items, stats.pool_bytes, bytes);
    }

    /// Of free buffers `pending` (the last pass that binds each, its bytes), the oldest pass after whose end releasing
    /// them brings `held` to `bytes`; null when all of them do not.
    pub fn passFreeing(pending: [][2]u64, held: u64, bytes: u64) ?u64 {
        std.mem.sort([2]u64, pending, {}, struct {
            fn lt(_: void, a: [2]u64, b: [2]u64) bool {
                return a[0] < b[0];
            }
        }.lt);
        var left = held;
        for (pending) |p| {
            left -|= p[1];
            if (left <= bytes) return p[0];
        }
        return null;
    }

    /// The largest first; a buffer a pass has yet to run over stays.
    pub fn evict(self: *Pool, bytes: u64, sched: *Scheduler, rdma_cfg: ?RdmaSync, stats: *Stats, peaks: *PeakTracker) bool {
        return self.evictFor(bytes, sched, rdma_cfg, stats, peaks, null);
    }

    fn evictFor(self: *Pool, bytes: u64, sched: *Scheduler, rdma_cfg: ?RdmaSync, stats: *Stats, peaks: *PeakTracker, reuse: ?*Reuse) bool {
        var class: usize = classes;
        scan: while (stats.pool_bytes > bytes and class > 0) {
            class -= 1;
            const list = &self.free[class];
            var at = list.items.len;
            while (at > 0 and stats.pool_bytes > bytes) {
                at -= 1;
                const store = list.items[at];
                if (store.seq > sched.done) continue;
                const rseq = store.rdma.get().last();
                if (rseq > 0 and rseq > RdmaState.doneCached(rdma_cfg)) continue;
                // A budget wait can make the very buffer we need idle. Keep it in
                // place for poolStore's normal checkout instead of replacing it.
                // The target already reserves one allocation of this class.
                if (reuse) |ask| {
                    if (class == ask.class and stats.pool_bytes - bytes <= classBytes(class)) {
                        ask.index = at;
                        break :scan;
                    }
                }
                self.removeFreeAt(class, at);
                _ = sched.writers.remove(store);
                store.buffer.release();
                gpa.destroy(store);
                stats.pool_bytes -= classBytes(class);
                stats.pool_free -= classBytes(class);
                stats.pool_evictions += 1;
            }
        }
        metal.commitResident();
        peaks.publishPool(stats);
        return stats.pool_bytes <= bytes or (reuse != null and reuse.?.index != null);
    }

    pub fn dropPoolStore(
        self: *Pool,
        store: *Store,
        class: u16,
        sched: *Scheduler,
        env: ExecEnv,
        peaks: *PeakTracker,
        peak_trace_hook: ?bool,
        free_cap: ?u64,
    ) void {
        peaks.removeLive(peak_trace_hook, store);
        env.stats.pool_asked -= store.len;
        if (self.pushFree(class, store, sched)) |_| {
            env.stats.pool_free += classBytes(class);
            if (store.seq == sched.seq and sched.pass != null) sched.pass_freed += classBytes(class);
            if (free_cap) |cap| if (env.stats.pool_free > cap) {
                _ = self.evict(env.stats.pool_bytes - (env.stats.pool_free - cap), sched, env.rdma_cfg, env.stats, peaks);
            };
        } else |_| {
            // No room to keep it: it goes once the passes that bind it have run.
            if (store.seq > sched.done) sched.waitFor(store.seq, env) catch {};
            const rseq = store.rdma.get().last();
            if (rseq > 0) if (env.rdma_cfg) |rs| {
                sched.commitOpenRdmaPass(env) catch {};
                rs.wait_fn(rs.ctx, rseq) catch {};
            };
            _ = sched.writers.remove(store);
            store.buffer.release();
            env.stats.pool_bytes -= classBytes(class);
            gpa.destroy(store);
        }
        peaks.publishPool(env.stats);
    }

    /// Releases every free buffer no pass still binds; the budget stays as it was.
    pub fn trim(self: *Pool, sched: *Scheduler, rdma_cfg: ?RdmaSync, stats: *Stats, peaks: *PeakTracker, take_back_fn: *const fn () void) void {
        take_back_fn();
        const limit = self.pool_limit;
        _ = self.evict(0, sched, rdma_cfg, stats, peaks);
        self.pool_limit = limit;
    }

    /// From here Metal holds at most `bytes` for the pool beyond the buffers of the tensors in use, free buffers and the
    /// size rounding of what is made from here included: a forward's cap, installed as it begins. Free buffers past it
    /// go now.
    pub fn budget(self: *Pool, bytes: u64, sched: *Scheduler, env: ExecEnv, peaks: *PeakTracker) Error!void {
        env.take_back_fn();
        self.pool_limit = (env.stats.pool_bytes - env.stats.pool_free) +| bytes;
        _ = try self.trimTo(self.pool_limit.?, sched, env, peaks);
    }

    /// The cap rises by the buffers that tensors of these `lens` bytes take from the pool.
    pub fn room(self: *Pool, lens: []const usize) void {
        const limit = self.pool_limit orelse return;
        var bytes: u64 = 0;
        for (lens) |len| {
            if (len > 0) {
                const class = classOf(len);
                if (class < classes) bytes += classBytes(class);
            }
        }
        self.pool_limit = limit +| bytes;
    }

    /// No cap from here until `capped`.
    pub fn uncapped(self: *Pool, stats: *const Stats, take_back_fn: *const fn () void) Uncapped {
        take_back_fn();
        const was: Uncapped = .{ .limit = self.pool_limit, .in_use = stats.pool_bytes - stats.pool_free };
        self.pool_limit = null;
        return was;
    }

    /// The cap `uncapped` lifted, raised by the buffers that came into use since; free buffers past it go.
    pub fn capped(self: *Pool, was: Uncapped, sched: *Scheduler, rdma_cfg: ?RdmaSync, stats: *Stats, peaks: *PeakTracker, take_back_fn: *const fn () void) void {
        const limit = was.limit orelse return;
        take_back_fn();
        self.pool_limit = limit +| ((stats.pool_bytes - stats.pool_free) -| was.in_use);
        _ = self.evict(self.pool_limit.?, sched, rdma_cfg, stats, peaks);
    }
};

test "a trim waits for the oldest pass whose end frees enough, not for every pass in flight" {
    const t = std.testing;
    // Free buffers as (the last pass that binds each, its bytes), in no order.
    var pending = [_][2]u64{ .{ 7, 200 }, .{ 3, 50 }, .{ 5, 100 }, .{ 3, 25 } };
    try t.expectEqual(@as(?u64, 3), Pool.passFreeing(&pending, 1000, 925));
    try t.expectEqual(@as(?u64, 5), Pool.passFreeing(&pending, 1000, 850));
    try t.expectEqual(@as(?u64, 7), Pool.passFreeing(&pending, 1000, 625));
    try t.expectEqual(@as(?u64, null), Pool.passFreeing(&pending, 1000, 600));
    try t.expectEqual(@as(?u64, null), Pool.passFreeing(pending[0..0], 1000, 900));
}

test "a pool buffer is whole pages and under a sixteenth larger than what was asked" {
    const t = std.testing;
    var len: usize = 1;
    var last: usize = 0;
    while (len < 1 << 34) : (len += len / 7 + 4097) {
        const bytes = classBytes(classOf(len));
        try t.expect(bytes >= len and bytes >= last);
        try t.expectEqual(@as(usize, 0), bytes % pool_class.page_bytes);
        try t.expect(bytes - len < pool_class.page_bytes or (bytes - len) * 16 < len);
        // The class of its own size: a returned buffer is found again.
        try t.expectEqual(classOf(len), classOf(bytes));
        last = bytes;
    }
    try t.expectEqual(@as(usize, pool_class.page_bytes), classBytes(classOf(1)));
    try t.expectEqual(@as(usize, 17 * pool_class.page_bytes), classBytes(classOf(16 * pool_class.page_bytes + 1)));
}

test "core: pool_class handles zero and near-max sizes without underflow or overflow" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), pool_class.classOf(0));
    try t.expectEqual(@as(usize, 0), pool_class.poolBytes(0));
    try t.expectEqual(@as(usize, 0), pool_class.classOf(1));
    try t.expectEqual(@as(usize, 0), pool_class.classOf(pool_class.page_bytes));
    try t.expectEqual(@as(usize, 1), pool_class.classOf(pool_class.page_bytes + 1));
    try t.expect(pool_class.classOf(std.math.maxInt(usize)) >= pool_class.classes);
    try t.expectEqual(std.math.maxInt(usize), pool_class.poolBytes(std.math.maxInt(usize)));
}

test "tensor budget eviction reuses only a completed matching store" {
    const bytes = classBytes(0);
    var pool: Pool = .{ .pool_limit = bytes };
    defer pool.free[0].deinit(gpa);
    var store: Store = .{ .buffer = undefined, .ptr = undefined, .at = 0, .len = 1, .origin = .{ .pool = 0 }, .seq = 1, .refs = 0 };
    try pool.free[0].append(gpa, &store);
    var sched: Scheduler = .{ .seq = 2 };
    var stats: Stats = .{ .pool_bytes = bytes, .pool_free = bytes };
    var peaks: PeakTracker = .{};
    var reuse: Pool.Reuse = .{ .class = 0 };
    try std.testing.expect(!pool.evictFor(0, &sched, null, &stats, &peaks, &reuse));
    try std.testing.expect(reuse.index == null);
    sched.done = 1;
    try std.testing.expect(pool.evictFor(0, &sched, null, &stats, &peaks, &reuse));
    try std.testing.expect(pool.free[0].items[reuse.index.?] == &store);
    try std.testing.expectEqual(bytes, stats.pool_bytes);
    try std.testing.expectEqual(bytes, stats.pool_free);
    try std.testing.expectEqual(0, stats.pool_evictions);
}

test "Pool.free ready partition gives O(1) pop behind open-pass stores, promotes on pass advance, and handles discard rollback" {
    const t = std.testing;
    var pool: Pool = .{};
    defer pool.free[0].deinit(gpa);

    const open_pass: metal.Pass = .{ .pool = null, .cmd = null, .encoder = null };
    var sched: Scheduler = .{ .seq = 10, .done = 8, .pass = open_pass };

    var ready_store: Store = .{ .buffer = undefined, .ptr = undefined, .at = 0, .len = 64, .origin = .{ .pool = 0 }, .seq = 9, .refs = 0 };
    var open_stores: [32]Store = undefined;
    for (&open_stores) |*s| {
        s.* = .{ .buffer = undefined, .ptr = undefined, .at = 0, .len = 64, .origin = .{ .pool = 0 }, .seq = 10, .refs = 0 };
    }

    // Push 16 open-pass stores first, then 1 ready store, then 16 more open-pass stores.
    for (open_stores[0..16]) |*s| try pool.pushFree(0, s, &sched);
    try t.expectEqual(@as(usize, 0), pool.ready_end[0]);
    try pool.pushFree(0, &ready_store, &sched);
    try t.expectEqual(@as(usize, 1), pool.ready_end[0]);
    for (open_stores[16..32]) |*s| try pool.pushFree(0, s, &sched);
    try t.expectEqual(@as(usize, 33), pool.free[0].items.len);
    try t.expectEqual(@as(usize, 1), pool.ready_end[0]);

    // Ready store sits directly at index `ready_end - 1` (0) for O(1) checkout without scanning the 32 open-pass stores.
    pool.syncReadyPartition(0, &sched);
    try t.expectEqual(@as(usize, 1), pool.ready_end[0]);
    try t.expect(pool.free[0].items[pool.ready_end[0] - 1] == &ready_store);

    // Removing the ready store shrinks ready_end to 0 while keeping all 32 open-pass stores intact.
    pool.removeFreeAt(0, 0);
    try t.expectEqual(@as(usize, 0), pool.ready_end[0]);
    try t.expectEqual(@as(usize, 32), pool.free[0].items.len);
    for (pool.free[0].items) |s| try t.expectEqual(@as(u64, 10), s.seq);

    // Discard rollback: stores have `seq` rolled back to 9 while `sched.seq` stays 10 and a new pass opens.
    for (pool.free[0].items) |s| s.seq = 9;
    pool.syncReadyPartition(0, &sched);
    try t.expectEqual(@as(usize, 32), pool.ready_end[0]);

    // Mark half open-pass again on seq=11, then advance to seq=12: instant O(1) full promotion.
    sched.seq = 11;
    pool.syncReadyPartition(0, &sched);
    try t.expectEqual(@as(usize, 32), pool.ready_end[0]);
    var s_new: Store = .{ .buffer = undefined, .ptr = undefined, .at = 0, .len = 64, .origin = .{ .pool = 0 }, .seq = 11, .refs = 0 };
    try pool.pushFree(0, &s_new, &sched);
    try t.expectEqual(@as(usize, 32), pool.ready_end[0]);
    try t.expectEqual(@as(usize, 33), pool.free[0].items.len);
    sched.seq = 12;
    pool.syncReadyPartition(0, &sched);
    try t.expectEqual(@as(usize, 33), pool.ready_end[0]);
}
