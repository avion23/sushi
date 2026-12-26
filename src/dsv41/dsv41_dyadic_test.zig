//! Pure-host unit tests for Dyadic-Compensated Sparse RoPE / shared-MQA KV cache (`src/dyadic_kv.zig`).
const std = @import("std");
const testing = std.testing;
const dk = @import("../dyadic_kv.zig");

test "dsv41 dyadic: partition invariant" {
    const s_tok: usize = 16;
    const blk: usize = 64;
    const wb: usize = 8;
    const ts = [_]usize{ 0, 1, 15, 16, 79, 80, 511, 527, 528, 591, 592, 4096 };
    for (ts) |t| {
        const p = dk.partitionStep(t, s_tok, blk, wb);
        const hot = if (t < s_tok) t + 1 else s_tok + (t - p.s_t + 1);
        try testing.expectEqual(t + 1, hot + p.b_t * blk);
    }
}

test "dsv41 dyadic: config disabled digest is zero" {
    const off = dk.Config{};
    try testing.expect(!off.enabled);
    try testing.expectEqual(@as(u64, 0), off.digest());
    const on = dk.Config.init(1_048_576, 64, 0.75, 1.0, 3.0);
    try testing.expect(on.enabled);
    try testing.expect(on.digest() != 0);
}

test "dsv41 dyadic: fwht32 self-inverse and affine quant" {
    var v: [64]f32 = undefined;
    var orig: [64]f32 = undefined;
    for (&v, &orig, 0..) |*x, *o, i| {
        const val: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.37) * 2.5;
        x.* = val;
        o.* = val;
    }
    dk.fwht32InPlace(&v);
    dk.fwht32InPlace(&v);
    for (v, orig) |a, b| try testing.expectApproxEqAbs(b, a, 1e-5);

    var q: [64]u8 = undefined;
    var sc: [2]f32 = undefined;
    var mn: [2]f32 = undefined;
    var deq: [64]f32 = undefined;
    dk.quantizeAffine(&orig, 8, 32, &q, &sc, &mn);
    dk.dequantizeAffine(&q, &sc, &mn, 32, &deq);
    for (deq, orig) |a, b| try testing.expectApproxEqAbs(b, a, 0.03);
}

test "dsv41 dyadic: psi C1 continuity and dirichlet positivity" {
    const knee: f32 = 1024.0;
    const cap: f32 = 4096.0;
    try testing.expectEqual(@as(f32, 0.0), dk.psiLag(0.0, knee, cap));
    try testing.expectEqual(knee, dk.psiLag(knee, knee, cap));
    const eps: f32 = 0.01;
    const d_left = (dk.psiLag(knee, knee, cap) - dk.psiLag(knee - eps, knee, cap)) / eps;
    const d_right = (dk.psiLag(knee + eps, knee, cap) - dk.psiLag(knee, knee, cap)) / eps;
    try testing.expectApproxEqAbs(@as(f32, 1.0), d_left, 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 1.0), d_right, 1e-2);
    try testing.expect(dk.psiLag(1e9, knee, cap) <= cap + 1e-3);

    var freqs: [16]f32 = undefined;
    for (&freqs, 0..) |*f, m| {
        f.* = @floatCast(std.math.pow(f64, 10000.0, -2.0 * @as(f64, @floatFromInt(m)) / 32.0));
    }
    const ws = [_]f32{ 1.0, 2.0, 16.0, 64.0, 512.0, 4096.0 };
    for (ws) |w| {
        for (freqs) |th| {
            const d = dk.dirichletDamping(w, th);
            try testing.expect(1.0 - d.beta >= -1e-6);
            try testing.expect(0.5 * (1.0 + d.beta) - d.alpha * d.alpha >= -1e-6);
        }
    }
    const cut = dk.dirichletDamping(@floatCast(dk.two_pi / freqs[0] + 1.0), freqs[0]);
    try testing.expectEqual(@as(f32, 0.0), cut.alpha);
    try testing.expectEqual(@as(f32, 0.0), cut.beta);
}

test "dsv41 dyadic: SO(2) variance limits and Pade saturation" {
    var freqs: [4]f32 = undefined;
    for (&freqs, 0..) |*f, m| f.* = @floatCast(std.math.pow(f64, 1000.0, -2.0 * @as(f64, @floatFromInt(m)) / 8.0));
    const k_bar = [_]f32{ 0.5, -0.3, 0.2, 0.4, -0.1, 0.7, 0.3, -0.2, 0.1, 0.6, -0.4, 0.2 };
    const d2 = [_]f32{ 0.9, 0.5, 0.4, 0.8, 0.6, 0.9, 0.5, 0.3, 0.7, 0.8, 0.6, 0.4 };
    var out1: [12]f32 = undefined;
    dk.so2VarianceInterleaved(&k_bar, &d2, &freqs, 4, 1.0, &out1);
    for (out1, k_bar, d2) |s, kb, dv| try testing.expectApproxEqAbs(dv - kb * kb, s, 1e-5);

    var out_iso: [12]f32 = undefined;
    dk.so2VarianceInterleaved(&k_bar, &d2, &freqs, 4, 1e9, &out_iso);
    for (0..4) |m| {
        const em = 0.5 * (d2[4 + 2 * m] + d2[4 + 2 * m + 1]);
        try testing.expectApproxEqAbs(em, out_iso[4 + 2 * m], 1e-5);
        try testing.expectApproxEqAbs(em, out_iso[4 + 2 * m + 1], 1e-5);
    }

    try testing.expectEqual(@as(f32, 0.0), dk.padeDelta(0.0, 1.0, 3.0));
    try testing.expect(dk.padeDelta(1e6, 1.0, 3.0) < 3.0);
    try testing.expect(dk.padeDelta(1e6, 1.0, 3.0) > 2.99);
}

test "dsv41 dyadic: SharedKvTree mass conservation, open leaf, and zero-DRAM subtraction" {
    const gpa = testing.allocator;
    const d: usize = 16;
    const blk: usize = 8;
    const ratio: i64 = 2;
    const n_rows: usize = 53; // 6 full blocks (48) + 5 open partial rows
    var tree = try dk.SharedKvTree.init(gpa, d, blk);
    defer tree.deinit();

    var all_rows = try gpa.alloc(f32, n_rows * d);
    defer gpa.free(all_rows);
    for (0..n_rows) |r| {
        for (0..d) |c| {
            all_rows[r * d + c] = @sin(@as(f32, @floatFromInt(r * 7 + c * 3)) * 0.13);
        }
        try tree.pushRow(all_rows[r * d ..][0..d], @intCast(r), @as(i64, @intCast(r)) * ratio);
    }
    try testing.expectEqual(@as(i64, @intCast(n_rows)), tree.totalMass());
    try testing.expectEqual(@as(usize, @popCount(n_rows / blk)), tree.n_nodes);
    try testing.expectEqual(@as(i64, @intCast(n_rows % blk)), tree.open_m);

    // Subtract picks including duplicates, padding (-1), and an open-leaf row (50).
    const sel = [_]i32{ 3, 17, 17, 50, -1, 47 };
    var sel_vecs = try gpa.alloc(f32, sel.len * d);
    defer gpa.free(sel_vecs);
    @memset(sel_vecs, 0.0);
    for (sel, 0..) |idx, i| {
        if (idx >= 0) @memcpy(sel_vecs[i * d ..][0..d], all_rows[@as(usize, @intCast(idx)) * d ..][0..d]);
    }

    var buckets: [dk.max_tree_nodes + 1]dk.ResidualBucket = undefined;
    var u_bufs = try gpa.alloc(f32, buckets.len * d);
    defer gpa.free(u_bufs);
    var d2_bufs = try gpa.alloc(f32, buckets.len * d);
    defer gpa.free(d2_bufs);
    for (&buckets, 0..) |*bk, i| {
        bk.* = .{ .u_bar = u_bufs[i * d ..][0..d], .d2 = d2_bufs[i * d ..][0..d] };
    }

    const nb = try tree.buildResiduals(&sel, sel_vecs, ratio, gpa, &buckets);
    var mass_rem: i64 = 0;
    var sum_u: [d]f32 = @splat(0.0);
    for (buckets[0..nb]) |bk| {
        mass_rem += bk.m_rem;
        for (0..d) |c| sum_u[c] += bk.u_bar[c] * @as(f32, @floatFromInt(bk.m_rem));
    }
    // 4 unique valid selected indices: {3, 17, 47, 50}.
    try testing.expectEqual(@as(i64, @intCast(n_rows - 4)), mass_rem);

    var ref_u: [d]f32 = @splat(0.0);
    for (0..n_rows) |r| {
        if (r == 3 or r == 17 or r == 47 or r == 50) continue;
        for (0..d) |c| ref_u[c] += all_rows[r * d + c];
    }
    for (sum_u, ref_u) |a, b| try testing.expectApproxEqAbs(b, a, 1e-4);

    // Clone snapshot independence.
    var snap = try tree.clone(gpa);
    defer snap.deinit();
    var extra: [d]f32 = @splat(1.0);
    try tree.pushRow(&extra, @intCast(n_rows), @as(i64, @intCast(n_rows)) * ratio);
    try testing.expectEqual(@as(i64, @intCast(n_rows)), snap.totalMass());
    try testing.expectEqual(@as(i64, @intCast(n_rows + 1)), tree.totalMass());
}

test "dsv41 dyadic: R(t - delta) alignment matches pre-RoPE dot product and R(-t) epilogue" {
    const dim: usize = 16;
    const rope_dim: usize = 8;
    const rope_off: usize = dim - rope_dim;
    var freqs: [4]f32 = undefined;
    for (&freqs, 0..) |*f, m| f.* = @floatCast(std.math.pow(f64, 160000.0, -2.0 * @as(f64, @floatFromInt(m)) / 8.0));

    var u_pre: [dim]f32 = undefined;
    var d2: [dim]f32 = undefined;
    var q0: [dim]f32 = undefined;
    for (0..dim) |i| {
        u_pre[i] = @sin(@as(f32, @floatFromInt(i + 1)) * 0.41);
        d2[i] = u_pre[i] * u_pre[i]; // zero variance -> padeDelta = 0
        q0[i] = @cos(@as(f32, @floatFromInt(i + 2)) * 0.29);
    }
    const t: f32 = 200.0;
    const p_bar: f32 = 50.0;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    const cfg = dk.Config.init(1048576, 64, 0.75, 1.0, 3.0);
    const delta = dk.psiLag(t - p_bar, @floatFromInt(cfg.l_knee), cfg.l_cap);

    var q_post = q0;
    dk.rotateTailInterleaved(&q_post, rope_off, &freqs, t, false);

    var u_eff: [dim]f32 = undefined;
    var sig2: [dim]f32 = undefined;
    var q_rot: [dim]f32 = undefined;
    var logits: [1]f32 = undefined;
    const bk = dk.ResidualBucket{ .m_rem = 10, .p_bar = p_bar, .a = 50, .z = 50, .u_bar = &u_pre, .d2 = &d2 };
    dk.computeAlignedBucket(&bk, &q_post, 1, dim, rope_off, &freqs, t, scale, cfg, &u_eff, &sig2, &q_rot, &logits);

    // Expected: scale * dot(R(+delta) q0, u_pre) + ln(10).
    var q_delta = q0;
    dk.rotateTailInterleaved(&q_delta, rope_off, &freqs, delta, false);
    var dot_ref: f32 = 0.0;
    for (q_delta, u_pre) |a, b| dot_ref += a * b;
    try testing.expectApproxEqAbs(scale * dot_ref + @as(f32, @floatCast(@log(10.0))), logits[0], 1e-4);

    // Applying R(-t) epilogue to u_eff must equal R(-delta) u_pre.
    var u_after_epi = u_eff;
    dk.rotateTailInterleaved(&u_after_epi, rope_off, &freqs, t, true);
    var u_expected = u_pre;
    dk.rotateTailInterleaved(&u_expected, rope_off, &freqs, delta, true);
    for (u_after_epi, u_expected) |a, b| try testing.expectApproxEqAbs(b, a, 1e-5);
}

test "dsv41 dyadic: Chan-Welford avoids high-DC cancellation and matches exact RoPE tail parity" {
    const gpa = testing.allocator;
    const dim: usize = 8;
    const rope_dim: usize = 4;
    const rope_off: usize = dim - rope_dim;
    var freqs: [2]f32 = .{ 0.05, 0.005 };

    var tree = try dk.SharedKvTree.init(gpa, dim, 8);
    defer tree.deinit();

    const n_rows: usize = 20;
    const dc: f32 = 1_000_000.0;
    var rows = try gpa.alloc(f32, n_rows * dim);
    defer gpa.free(rows);
    for (0..n_rows) |r| {
        for (0..dim) |c| {
            // Non-RoPE channel 0 has huge DC + unit-scale oscillation.
            const base: f32 = if (c == 0) dc else 0.0;
            rows[r * dim + c] = base + @as(f32, @floatFromInt(r % 2)) * 2.0 - 1.0;
        }
        // Push exact unrotated post-RoPE vector (simulating R(-j) * rot).
        var post: [dim]f32 = undefined;
        @memcpy(&post, rows[r * dim ..][0..dim]);
        dk.rotateTailInterleaved(&post, rope_off, &freqs, @floatFromInt(r), false);
        var unrot = post;
        dk.rotateTailInterleaved(&unrot, rope_off, &freqs, @floatFromInt(r), true);
        try tree.pushRow(&unrot, @intCast(r), @intCast(r));
    }

    const sel = [_]i32{ 1, 9 };
    var sel_vecs: [2 * dim]f32 = undefined;
    for (sel, 0..) |idx, ki| {
        var post: [dim]f32 = undefined;
        @memcpy(&post, rows[@as(usize, @intCast(idx)) * dim ..][0..dim]);
        dk.rotateTailInterleaved(&post, rope_off, &freqs, @floatFromInt(idx), false);
        var unrot = post;
        dk.rotateTailInterleaved(&unrot, rope_off, &freqs, @floatFromInt(idx), true);
        @memcpy(sel_vecs[ki * dim ..][0..dim], &unrot);
    }

    const max_b = dk.max_tree_nodes + 1;
    var u_bufs = try gpa.alloc(f32, max_b * dim);
    defer gpa.free(u_bufs);
    var d2_bufs = try gpa.alloc(f32, max_b * dim);
    defer gpa.free(d2_bufs);
    var var_bufs = try gpa.alloc(f32, max_b * dim);
    defer gpa.free(var_bufs);
    var buckets: [max_b]dk.ResidualBucket = undefined;
    for (&buckets, 0..) |*bk, i| {
        bk.* = .{ .u_bar = u_bufs[i * dim ..][0..dim], .d2 = d2_bufs[i * dim ..][0..dim], .var_vec = var_bufs[i * dim ..][0..dim] };
    }
    const nb = try tree.buildResiduals(&sel, &sel_vecs, 1, gpa, &buckets);
    try testing.expect(nb >= 1);

    // Non-RoPE channel 0 variance must remain ~1.0 (not obliterated by 1e12 DC^2).
    var sig2: [dim]f32 = undefined;
    for (buckets[0..nb]) |bk| {
        dk.so2VarianceFromVarInterleaved(bk.u_bar, bk.var_vec.?, &freqs, rope_off, 1.0, &sig2);
        try testing.expect(sig2[0] > 0.5 and sig2[0] < 1.5);
    }
}

test "dsv41 dyadic: L=16 prefill causality bit-identical when ri >= 8 perturbed" {
    const gpa = testing.allocator;
    const dim: usize = 16;
    const rope_dim: usize = 8;
    const rope_off: usize = dim - rope_dim;
    const pre_n: usize = 16;
    const chunk_len: usize = 16;
    const total_n = pre_n + chunk_len;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    const cfg = dk.Config.init(1_048_576, 8, 0.75, 1.0, 3.0);

    var freqs: [4]f32 = undefined;
    for (&freqs, 0..) |*f, m| f.* = @floatCast(std.math.pow(f64, 160000.0, -2.0 * @as(f64, @floatFromInt(m)) / 8.0));

    var tree_a = try dk.SharedKvTree.init(gpa, dim, cfg.block_size);
    defer tree_a.deinit();
    var tree_b = try dk.SharedKvTree.init(gpa, dim, cfg.block_size);
    defer tree_b.deinit();

    var all_a = try gpa.alloc(f32, total_n * dim);
    defer gpa.free(all_a);
    var all_b = try gpa.alloc(f32, total_n * dim);
    defer gpa.free(all_b);
    for (0..total_n) |r| {
        for (0..dim) |c| all_a[r * dim + c] = @sin(@as(f32, @floatFromInt(r * 7 + c * 3)) * 0.13);
    }
    @memcpy(all_b, all_a);
    // Heavily perturb rows ri >= 8 (positions pre_n + 8 .. pre_n + 15).
    for (pre_n + 8..total_n) |r| {
        for (0..dim) |c| all_b[r * dim + c] += 5.0 * @cos(@as(f32, @floatFromInt(r + c)));
    }

    for (0..pre_n) |r| {
        try tree_a.pushRow(all_a[r * dim ..][0..dim], @intCast(r), @intCast(r));
        try tree_b.pushRow(all_b[r * dim ..][0..dim], @intCast(r), @intCast(r));
    }
    try tree_a.stageChunk(all_a[pre_n * dim ..], @intCast(pre_n), @intCast(pre_n), 1);
    try tree_b.stageChunk(all_b[pre_n * dim ..], @intCast(pre_n), @intCast(pre_n), 1);

    const max_b = dk.max_tree_nodes + 2;
    var u_bufs_a = try gpa.alloc(f32, max_b * dim);
    defer gpa.free(u_bufs_a);
    var d2_bufs_a = try gpa.alloc(f32, max_b * dim);
    defer gpa.free(d2_bufs_a);
    var var_bufs_a = try gpa.alloc(f32, max_b * dim);
    defer gpa.free(var_bufs_a);
    var u_bufs_b = try gpa.alloc(f32, max_b * dim);
    defer gpa.free(u_bufs_b);
    var d2_bufs_b = try gpa.alloc(f32, max_b * dim);
    defer gpa.free(d2_bufs_b);
    var var_bufs_b = try gpa.alloc(f32, max_b * dim);
    defer gpa.free(var_bufs_b);

    var bks_a: [max_b]dk.ResidualBucket = undefined;
    var bks_b: [max_b]dk.ResidualBucket = undefined;
    for (0..max_b) |i| {
        bks_a[i] = .{ .u_bar = u_bufs_a[i * dim ..][0..dim], .d2 = d2_bufs_a[i * dim ..][0..dim], .var_vec = var_bufs_a[i * dim ..][0..dim] };
        bks_b[i] = .{ .u_bar = u_bufs_b[i * dim ..][0..dim], .d2 = d2_bufs_b[i * dim ..][0..dim], .var_vec = var_bufs_b[i * dim ..][0..dim] };
    }

    var q_row: [dim]f32 = undefined;
    for (&q_row, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i + 2)) * 0.29);
    var ue_a: [dim]f32 = undefined;
    var ue_b: [dim]f32 = undefined;
    var sig2: [dim]f32 = undefined;
    var qrot: [dim]f32 = undefined;
    var log_a: [1]f32 = undefined;
    var log_b: [1]f32 = undefined;

    for (0..8) |ri| {
        const causal_limit: i64 = @intCast(pre_n + ri + 1);
        const sel = [_]i32{ 2, @intCast(pre_n + ri) };
        var sel_a: [2 * dim]f32 = undefined;
        var sel_b: [2 * dim]f32 = undefined;
        for (sel, 0..) |idx, ki| {
            @memcpy(sel_a[ki * dim ..][0..dim], all_a[@as(usize, @intCast(idx)) * dim ..][0..dim]);
            @memcpy(sel_b[ki * dim ..][0..dim], all_b[@as(usize, @intCast(idx)) * dim ..][0..dim]);
        }
        const na = try tree_a.buildResidualsCausal(&sel, &sel_a, 1, causal_limit, tree_a.staged_rows[0 .. tree_a.staged_count * dim], tree_a.staged_base, gpa, &bks_a);
        const nb = try tree_b.buildResidualsCausal(&sel, &sel_b, 1, causal_limit, tree_b.staged_rows[0 .. tree_b.staged_count * dim], tree_b.staged_base, gpa, &bks_b);
        try testing.expectEqual(na, nb);
        const t_pos: f32 = @floatFromInt(pre_n + ri);
        for (0..na) |bi| {
            dk.computeAlignedBucket(&bks_a[bi], &q_row, 1, dim, rope_off, &freqs, t_pos, scale, cfg, &ue_a, &sig2, &qrot, &log_a);
            dk.computeAlignedBucket(&bks_b[bi], &q_row, 1, dim, rope_off, &freqs, t_pos, scale, cfg, &ue_b, &sig2, &qrot, &log_b);
            try testing.expectEqual(@as(u32, @bitCast(log_a[0])), @as(u32, @bitCast(log_b[0])));
            for (ue_a, ue_b) |va, vb| try testing.expectEqual(@as(u32, @bitCast(va)), @as(u32, @bitCast(vb)));
        }
    }
}
