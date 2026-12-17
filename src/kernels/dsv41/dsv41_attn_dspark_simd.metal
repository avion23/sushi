const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
const int p0 = meta[0], B = meta[1], nw = meta[2], total = nw + B;
const int H = q_shape[1];
const int pos = p0 + l;
constexpr int RT = HB / 8, KC = KT / 8, NT = NSG * 32, TPH = NT / HB;
constexpr int SP_STRIDE = HB + 4, PF_STRIDE = KT + 4;
const int DS = D / NSG, DT = DS / 8;
#ifdef SUSHI_METALLIB
constexpr int D_CAP = 512, DT_CAP = D_CAP / (NSG * 8);
#else
constexpr int D_CAP = D, DT_CAP = DT;
#endif
const int d0 = int(sg) * DS;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4), fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
alignas(16) threadgroup float sp[NSG * KT * SP_STRIDE];
alignas(16) threadgroup float pf[HB * PF_STRIDE];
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
metal::simdgroup_matrix<T, 8, 8> qt[RT][DT_CAP];
metal::simdgroup_matrix<float, 8, 8> o[RT][DT_CAP];
#pragma clang loop unroll(full)
for (int r = 0; r < RT; ++r)
  #pragma clang loop unroll(full)
  for (int d = 0; d < DT_CAP; ++d) {
    if (d >= DT) break;
    metal::simdgroup_load(qt[r][d], q + (size_t(l) * H + h0 + r * 8) * D + d0 + d * 8, D, metal::ulong2(0, 0), true);
    o[r][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
for (int t0 = 0; t0 < total; t0 += KT) {
  metal::simdgroup_matrix<T, 8, 8> kv[KC][DT_CAP];
  metal::simdgroup_matrix<float, 8, 8> s[KC][RT];
  #pragma clang loop unroll(full)
  for (int c = 0; c < KC; ++c) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r) s[c][r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int tk = t0 + c * 8 + int(fm);
    const device T* rp = (tk < nw) ? (win + size_t(tk) * D + d0) : ((tk < total) ? (blk + size_t(tk - nw) * D + d0) : nullptr);
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
      const metal::vec<T, 2> pair = rp ? *(const device metal::vec<T, 2>*)(rp + d * 8 + fn) : metal::vec<T, 2>(T(0));
      kv[c][d].thread_elements()[0] = pair[0];
      kv[c][d].thread_elements()[1] = pair[1];
      #pragma clang loop unroll(full)
      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(s[c][r], kv[c][d], qt[r][d], s[c][r]);
    }
  }
  #pragma clang loop unroll(full)
  for (int c = 0; c < KC; ++c)
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r) {
      const auto e = s[c][r].thread_elements();
      *(threadgroup float2*)(sp + (int(sg) * KT + c * 8 + fm) * SP_STRIDE + r * 8 + fn) = float2(e[0], e[1]);
    }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float v = -INFINITY;
  if (t0 + sub < total) {
    float a = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) a += sp[(g * KT + sub) * SP_STRIDE + hh];
    v = a * scale;
    if (!metal::isfinite(v)) v = -INFINITY;
  }
  float tmax = v;
  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
  const float mn = metal::max(m, tmax);
  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
  const float p = (v > -INFINITY) ? metal::exp2(v - mn) : 0.0f;
  pf[hh * PF_STRIDE + sub] = p;
  float psum = p;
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
    metal::simdgroup_matrix<float, 8, 8> af[RT];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r) metal::simdgroup_load(af[r], pf + r * 8 * PF_STRIDE + c * 8, PF_STRIDE);
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
      metal::simdgroup_matrix<float, 8, 8> vf;
      vf.thread_elements()[0] = float(kv[c][d].thread_elements()[0]);
      vf.thread_elements()[1] = float(kv[c][d].thread_elements()[1]);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RT; ++r) metal::simdgroup_multiply_accumulate(o[r][d], af[r], vf, o[r][d]);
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
