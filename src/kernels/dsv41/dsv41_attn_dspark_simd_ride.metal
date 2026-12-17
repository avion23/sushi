if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
#pragma clang fp contract(off)
  if (simdgroup_index_in_threadgroup != 0u) return;
  const int l = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const int hc_mix = (2 + HC) * HC;
threadgroup float t_zr[64];
if (z_shape[1] == (hc_mix + 1) * (HC + 1)) {
  const device float* zp = z + size_t(l) * size_t(z_shape[1]);
  const device float* sp_row = zp + hc_mix * (HC + 1);
  float sq = 0.0f;
  for (int i = 0; i < HC; ++i) sq += sp_row[i];
  const float inv_rms = metal::precise::rsqrt(sq * sp_row[HC] + eps[0]);
  for (int m = int(lane); m < hc_mix; m += 32) {
    const device float* mp = zp + m * (HC + 1);
    float a = 0.0f;
    for (int i = 0; i < HC; ++i) a += mp[i];
    t_zr[m] = a * inv_rms + mp[HC];
  }
} else {
  const device float* zp = z + size_t(l) * hc_mix;
  for (int m = int(lane); m < hc_mix; m += 32) t_zr[m] = zp[m];
}
metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
const threadgroup float* zr = t_zr;
#define HC_SPLIT_PRE(i, v) pre[l * HC + (i)] = (v)
#define HC_SPLIT_POST(i, v) post[l * HC + (i)] = (v)
#define HC_SPLIT_COMB(i, v) comb[l * HC * HC + (i)] = (v)
const float e = eps[1];
if (lane < HC) {
  HC_SPLIT_PRE(lane, 1.0f / (1.0f + metal::precise::exp(-zr[lane])) + e);
  HC_SPLIT_POST(lane, 2.0f / (1.0f + metal::precise::exp(-zr[HC + lane])));
}
const bool act = lane < HC * HC;
const ushort a = act ? lane / HC : 0, b = act ? lane % HC : 0;
float v = zr[2 * HC + a * HC + b];
float mx = metal::simd_shuffle(v, a * HC);
for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
v = metal::precise::exp(v - mx);
float sm = 0.0f;
for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
v = v / sm + e;
for (int t = 0; t < 2 * ITERS - 1; ++t) {
  const bool rows = t % 2 == 1;
  sm = 0.0f;
  for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
  v = v / (sm + e);
}
if (act) HC_SPLIT_COMB(lane, v);  return;
}
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
const int p0 = meta[0], B = meta[1], nw = meta[2], total = nw + B;
const int H = q_shape[1];
const int pos = p0 + l;
constexpr int RT = HB / 8, KC = KT / 8, NT = NSG * 32, TPH = NT / HB;
constexpr int SP_STRIDE = KT, PH_STRIDE = KT;
const int DS = D / NSG, DT = DS / 8, KT_STRIDE = D;
#ifdef SUSHI_METALLIB
constexpr int D_CAP = 512, DT_CAP = D_CAP / (NSG * 8);
#else
constexpr int D_CAP = D, DT_CAP = DT;
#endif
const int d0 = int(sg) * DS;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4), fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
alignas(16) threadgroup T kt[KT * D_CAP];
threadgroup float sp[NSG * HB * SP_STRIDE];
threadgroup T ph[HB * PH_STRIDE], pl[HB * PH_STRIDE];
threadgroup float cr[HB], rl[HB];
const int hh = int(tid) / TPH, sub = int(tid) % TPH;
constexpr float LOG2E = 1.4426950408889634f;
#ifdef SUSHI_METALLIB
const float sink_val = float(sushi_fc_ld(sink, h0 + hh, ST_DT)) * LOG2E;
#else
const float sink_val = float(sink[h0 + hh]) * LOG2E;
#endif
const bool sink_fin = metal::isfinite(sink_val);
float m = sink_fin ? sink_val : -INFINITY, lsum = sink_fin ? 1.0f : 0.0f;
const float scale = scal[0] * LOG2E;
metal::simdgroup_matrix<T, 8, 8> qf[RT][DT_CAP];
metal::simdgroup_matrix<float, 8, 8> o[RT][DT_CAP];
#pragma clang loop unroll(full)
for (int r = 0; r < RT; ++r)
  #pragma clang loop unroll(full)
  for (int d = 0; d < DT_CAP; ++d) {
    if (d >= DT) break;
    metal::simdgroup_load(qf[r][d], q + (size_t(l) * H + h0 + r * 8) * D + d0 + d * 8, D);
    o[r][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
const int d8 = D / 8;
for (int t0 = 0; t0 < total; t0 += KT) {
  if (t0 > 0) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = int(tid); i < KT * d8; i += NT) {
    const int j = i / d8, cc = i % d8, t = t0 + j;
    metal::uint4 v = metal::uint4(0);
    if (t < nw) v = ((const device metal::uint4*)(win + size_t(t) * D))[cc];
    else if (t < total) v = ((const device metal::uint4*)(blk + size_t(t - nw) * D))[cc];
    ((threadgroup metal::uint4*)(kt + j * KT_STRIDE))[cc] = v;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  metal::simdgroup_matrix<float, 8, 8> s[RT][KC];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RT; ++r)
    #pragma clang loop unroll(full)
    for (int c = 0; c < KC; ++c) s[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  #pragma clang loop unroll(full)
  for (int d = 0; d < DT_CAP; ++d) {
    if (d >= DT) break;
    metal::simdgroup_matrix<T, 8, 8> b[KC];
    #pragma clang loop unroll(full)
    for (int c = 0; c < KC; ++c) metal::simdgroup_load(b[c], kt + c * 8 * KT_STRIDE + d0 + d * 8, KT_STRIDE, metal::ulong2(0, 0), true);
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r)
      #pragma clang loop unroll(full)
      for (int c = 0; c < KC; ++c) metal::simdgroup_multiply_accumulate(s[r][c], qf[r][d], b[c], s[r][c]);
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RT; ++r)
    #pragma clang loop unroll(full)
    for (int c = 0; c < KC; ++c) metal::simdgroup_store(s[r][c], sp + (int(sg) * HB + r * 8) * SP_STRIDE + c * 8, SP_STRIDE);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float v = -INFINITY;
  if (t0 + sub < total) {
    float a = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) a += sp[(g * HB + hh) * SP_STRIDE + sub];
    v = a * scale;
    if (!metal::isfinite(v)) v = -INFINITY;
  }
  float tmax = v;
  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
  const float mn = metal::max(m, tmax);
  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
  const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
  const T hi = T(p);
  float psum = p;
  ph[hh * PH_STRIDE + sub] = hi;
  pl[hh * PH_STRIDE + sub] = T(p - float(hi));
  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
  lsum = lsum * corr + psum;
  m = mn;
  if (sub == 0) cr[hh] = corr;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RT; ++r) {
    const float cf = cr[r * 8 + fm];
    if (metal::simd_any(cf != 1.0f)) {
      #pragma clang loop unroll(full)
      for (int d = 0; d < DT_CAP; ++d) {
        if (d >= DT) break;
        o[r][d].thread_elements()[0] *= cf;
        o[r][d].thread_elements()[1] *= cf;
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int c = 0; c < KC; ++c) {
    metal::simdgroup_matrix<T, 8, 8> a_hi[RT], a_lo[RT];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r) {
      metal::simdgroup_load(a_hi[r], ph + r * 8 * PH_STRIDE + c * 8, PH_STRIDE);
      metal::simdgroup_load(a_lo[r], pl + r * 8 * PH_STRIDE + c * 8, PH_STRIDE);
    }
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
      metal::simdgroup_matrix<T, 8, 8> vv;
      metal::simdgroup_load(vv, kt + c * 8 * KT_STRIDE + d0 + d * 8, KT_STRIDE);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RT; ++r) {
        metal::simdgroup_multiply_accumulate(o[r][d], a_lo[r], vv, o[r][d]);
        metal::simdgroup_multiply_accumulate(o[r][d], a_hi[r], vv, o[r][d]);
      }
    }
  }
}
if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
for (int r = 0; r < RT; ++r) {
  const float inv = rl[r * 8 + fm];
  const int head = h0 + r * 8 + fm;
  float v[DT_CAP][2];
  #pragma clang loop unroll(full)
  for (int d = 0; d < DT_CAP; ++d) {
    if (d >= DT) break;
    const auto e = o[r][d].thread_elements();
    v[d][0] = float(OT(e[0] * inv));
    v[d][1] = float(OT(e[1] * inv));
    const int c = d0 + d * 8 + fn;
    if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[d][0], v[d][1], pos, freqs[(c - (D - RD)) / 2]);
  }
  if (QAT) {
    #pragma clang loop unroll(full)
    for (int g = 0; g < DT_CAP / 4; ++g) {
      if (g >= DT / 4) break;
      float amax = 0.0f;
      #pragma clang loop unroll(full)
      for (int d = g * 4; d < g * 4 + 4; ++d) amax = metal::max(amax, metal::max(metal::abs(v[d][0]), metal::abs(v[d][1])));
      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
      float sc, inv_sc;
      dsv41_qat_scale0_pair(amax, sc, inv_sc);
      #pragma clang loop unroll(full)
      for (int d = g * 4; d < g * 4 + 4; d += 2) {
        const auto q4 = dsv41_qat_round0_vec4<OT>(float4(v[d][0], v[d][1], v[d + 1][0], v[d + 1][1]), sc, inv_sc);
        v[d][0] = float(q4[0]); v[d][1] = float(q4[1]);
        v[d + 1][0] = float(q4[2]); v[d + 1][1] = float(q4[3]);
      }
    }
  }
  device OT* dst = out + dsv41_head_at(l, head, H, B, OG) * D + d0 + fn;
  #pragma clang loop unroll(full)
  for (int d = 0; d < DT_CAP; ++d) {
    if (d >= DT) break;
    dst[d * 8] = OT(v[d][0]);
    dst[d * 8 + 1] = OT(v[d][1]);
  }
}
