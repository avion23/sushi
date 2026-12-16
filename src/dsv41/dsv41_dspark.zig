//! DeepSeek-V4.1's DSpark rounds: the shared round body (`drafter_round`) over DeepSeek's model, its stages drafting a
//! block and its trunk verifying and cutting back (`dsv41_serving`).
const drafter_round = @import("../drafter_round.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_drafter = @import("dsv41_drafter.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_serving = @import("dsv41_serving.zig");
const dsv41_state = @import("dsv41_state.zig");
const Trunk = @import("../trunk.zig").Trunk;

pub const Hooks = struct {
    pub const Draft = dsv41_forward.Draft;
    pub const row_grammar = @import("../text/row_grammar.zig");
    /// A ring slack's rows.
    pub const max_verify_rows: u8 = @intCast(dsv41_config.ring_slack);
    pub const diag_env = "SUSHI_DSV41_DSPARK_ROWS";
    pub const meter_env: [:0]const u8 = "SUSHI_DSV41_DSPARK_STAGE_TIMES";
    pub const meter_tag: []const u8 = "[dspark-stage]";
    /// Drafts of the widest pass that still queues its routed chains: a copy round past them pays a wait a layer.
    pub const copy_narrow: usize = dsv41_config.route_spec_rows - 1;
    pub const draft = dsv41_serving.dsv41DraftImpl;
    pub const draftMeasured = dsv41_serving.dsv41DraftMeasured;
    pub const draftMeasuredSampled = dsv41_serving.dsv41DraftMeasuredSampled;
    pub const stochasticDraftEnabled = dsv41_serving.stochasticDraftEnabled;
    pub const verify = dsv41_serving.dsv41VerifyImpl;
    pub const finish = dsv41_serving.dsv41FinishImpl;
    pub const verdictStream = dsv41_serving.verdictStream;
    pub const sampledDraws = dsv41_serving.sampledDraws;

    /// A row of this load is the same bytes at every verify width (`Model.widthExact`: trellis banks only), so a greedy or
    /// seeded request keeps the adaptive width.
    pub fn widthExact(xfm: *Trunk) bool {
        return if (dsv41_state.modelOf(xfm)) |m| m.widthExact() else false;
    }

    pub fn vocab(xfm: *Trunk) usize {
        return if (dsv41_state.modelOf(xfm)) |m| m.cfg.vocab else 0;
    }

    /// The policy's default where DeepSeek's model is not loaded.
    pub fn stageBlock(xfm: *Trunk) u32 {
        return dsv41_drafter.stageBlock(xfm);
    }

    /// Caps copy/extend verify width on tight streamed caches so multi-row PLD copies do not
    /// overflow per-rate-group expert cache pools into SSD-bound union thrashing.
    /// Bounds expected single-pass churn M(R) ~= 0.75 * R * K * (1 - S/E) <= 0.45 * S,
    /// yielding R_max = floor(3 * S * E / (5 * K * (E - S))).
    pub fn streamedCopyRowsCap(resident: bool, experts: u32, top_k: u32, slots: u32, exact_rows: usize) usize {
        if (resident or slots == 0 or experts == 0 or top_k == 0 or slots >= experts) return exact_rows;
        const num: u64 = 3 * @as(u64, slots) * @as(u64, experts);
        const den: u64 = 5 * @as(u64, top_k) * @as(u64, experts - slots);
        return @min(exact_rows, @as(usize, @intCast(num / den)));
    }

    pub fn copyArm(xfm: *Trunk) ?drafter_round.CopyArm {
        const m = dsv41_state.modelOf(xfm) orelse return null;
        if (!m.widthExact()) return null;
        const top_k: u32 = if (m.layers.len > 0) @intCast(m.layers[0].top_k) else @intCast(m.cfg.top_k);
        const cap = streamedCopyRowsCap(xfm.config.expert_resident, @intCast(m.cfg.experts), top_k, xfm.config.expert_cache_slots, m.exactVerifyRows());
        if (cap < 2) return null;
        return .{ .exact_rows = cap, .block = m.cfg.dspark.block };
    }

    pub fn narrowVerifyMax(xfm: *Trunk) ?usize {
        const m = dsv41_state.modelOf(xfm) orelse return null;
        if (m.plans == null) return null;
        return @import("dsv41_plan.zig").verifyMax(m);
    }

    pub fn drafterWindow(xfm: *Trunk) usize {
        if (dsv41_state.modelOf(xfm)) |m| if (m.cfg.window > 0) return m.cfg.window;
        return drafter_round.default_drafter_window;
    }
};

const R = drafter_round.Rounds(Hooks);
pub const drafterRowsForRoom = R.drafterRowsForRoom;
pub const drafterFixedRows = R.drafterFixedRows;
pub const dsv41_max_drafts = R.max_drafts;
pub const dsv41_max_verify_rows = R.max_verify_rows;
pub const DrafterDiag = R.DrafterDiag;
pub const parseDrafterDiag = R.parseDrafterDiag;
pub const drafterDiag = R.drafterDiag;
pub const stageBlock = R.stageBlock;
pub const drafterEligible = R.drafterEligible;
pub const nextDrafterRound = R.nextDrafterRound;
pub const measuredRound = R.measuredRound;
pub const RoundMeter = drafter_round.RoundMeter;
pub const ConstrainedEntry = R.ConstrainedEntry;
pub const Pending = R.Pending;
pub const rowView = R.rowView;
pub const drafterNoteSerial = R.drafterNoteSerial;
pub const drafterConstrainedEntry = R.drafterConstrainedEntry;
pub const drafterSamplePending = R.drafterSamplePending;
pub const drafterJudgePending = R.drafterJudgePending;
pub const drafterObserve = R.drafterObserve;
pub const drafterEmitPending = R.drafterEmitPending;
pub const DrafterResume = R.DrafterResume;
pub const drafterResumeAfterForced = R.drafterResumeAfterForced;
pub const roundRows = R.roundRows;
pub const Verdict = R.Verdict;
pub const VerdictIn = R.VerdictIn;
pub const LazyVerdict = R.LazyVerdict;
pub const verdictBegin = R.verdictBegin;
pub const verdictInFor = R.verdictInFor;
pub const verdictOf = R.verdictOf;
pub const GroupCommitOpts = R.GroupCommitOpts;
pub const commitVerdict = R.commitVerdict;
pub const commitGroupedVerdict = R.commitGroupedVerdict;
pub const settleDrafted = R.settleDrafted;

/// Whether a decoding slot can join a grouped DSpark speculative tick.
pub fn groupEligible(gen: *const @import("../generate.zig").Generator) bool {
    if (!gen.drafter_on or gen.done or gen.spec_disabled_runtime) return false;
    if (gen.sampling.constraint != null or @import("../sampler.zig").penaltyActive(gen.sampling)) return false;
    if (gen.sampling.think_bound != null or gen.sampling.call_force != null) return false;
    if (gen.max_tokens <= gen.completion_tokens + 1) return false;
    if (!@import("../mtp.zig").mtpCtxWithinLimit(gen.opts.max_mtp_ctx, gen.mtpKvLen())) return false;
    return !gen.samplesSync();
}

test "dsv41_dspark: streamedCopyRowsCap bounds tight streamed caches and preserves roomy/resident" {
    const t = @import("std").testing;
    try t.expectEqual(@as(usize, 8), Hooks.streamedCopyRowsCap(true, 384, 6, 35, 8));
    try t.expectEqual(@as(usize, 8), Hooks.streamedCopyRowsCap(false, 384, 6, 0, 8));
    try t.expectEqual(@as(usize, 8), Hooks.streamedCopyRowsCap(false, 384, 6, 120, 8));
    try t.expectEqual(@as(usize, 8), Hooks.streamedCopyRowsCap(false, 384, 6, 70, 8));
    try t.expectEqual(@as(usize, 7), Hooks.streamedCopyRowsCap(false, 384, 6, 65, 8));
    try t.expectEqual(@as(usize, 3), Hooks.streamedCopyRowsCap(false, 384, 6, 35, 8));
}
