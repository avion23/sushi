constexpr int SP_STRIDE = HB + 4, PF_STRIDE = KT + 4;
alignas(16) threadgroup float sp[NSG * KT * SP_STRIDE];
if (threadgroup_position_in_grid.x == uint(q_shape[1] / HB)) {
#pragma clang fp contract(off)
  if (simdgroup_index_in_threadgroup != 0u || threadgroup_position_in_grid.z != 0u) return;
  const int l = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const int hc_mix = (2 + HC) * HC;
threadgroup float* t_zr = sp;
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
const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
const int H = q_shape[1];
const int pos = p0 + l;
const int lo = metal::max(0, pos - window + 1);
const int nw = pos - lo + 1;
const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
const int S = int(threadgroups_per_grid.z), sp_idx = int(threadgroup_position_in_grid.z);
const int chunk = (nw + Ki + S - 1) / S;
const int t_lo = sp_idx * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
constexpr int RT = HB / 8, KC = KT / 8, NT = NSG * 32, TPH = NT / HB;
const int DS = D / NSG, DT = DS / 8;
#ifdef SUSHI_METALLIB
constexpr int D_CAP = 512, DT_CAP = D_CAP / (NSG * 8);
#else
constexpr int D_CAP = D, DT_CAP = DT;
#endif
const int d0 = int(sg) * DS;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4), fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
alignas(16) threadgroup float pf[HB * PF_STRIDE];
threadgroup float cr[HB];
const int hh = int(tid) / TPH, sub = int(tid) % TPH;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
float m = -INFINITY, lsum = 0.0f;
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
for (int t0 = t_lo; t0 < t_hi; t0 += KT) {
  const int t = t0 + int(lane % KT);
  int row_source = -1;
  if (t < t_hi) {
    if (t < nw) row_source = (lo + t) % cap;
    else {
      const int c = topk[size_t(l) * K + t - nw];
      if (c >= 0 && c < nc) row_source = -2 - c;
    }
  }
  if (!metal::simd_any(row_source != -1)) continue;
  auto source_row = [&](int j) { return metal::simd_shuffle(row_source, ushort(j)); };
  metal::simdgroup_matrix<T, 8, 8> kv[KC][DT_CAP];
  metal::simdgroup_matrix<float, 8, 8> s[KC][RT];
  #pragma clang loop unroll(full)
  for (int c = 0; c < KC; ++c) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RT; ++r) s[c][r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int src = source_row(c * 8 + fm);
    if (src < -1) {
      const size_t row = size_t(-2 - src);
      const device uint8_t* code_row = ccodes + row * (D / 2);
      const device uint8_t* scale_row = cscales + row * (D / G);
      float sc = 0.0f;
      #pragma clang loop unroll(full)
      for (int d = 0; d < DT_CAP; ++d) {
        if (d >= DT) break;
        const int ch = d0 + d * 8 + fn;
        const uint b = uint(code_row[ch / 2]);
        if (G < 16 || (d & 1) == 0) sc = scale_of(uint(scale_row[ch / G]), MODE);
        const uint c0n = b & 15u, c1n = b >> 4;
        const float v0 = E2M1[c0n & 7u] * sc;
        const float v1 = E2M1[c1n & 7u] * sc;
        kv[c][d].thread_elements()[0] = static_cast<T>((c0n & 8u) ? -v0 : v0);
        kv[c][d].thread_elements()[1] = static_cast<T>((c1n & 8u) ? -v1 : v1);
      }
    } else {
      const device T* rp = (src >= 0) ? (ring + size_t(src) * D + d0) : nullptr;
      #pragma clang loop unroll(full)
      for (int d = 0; d < DT_CAP; ++d) {
        if (d >= DT) break;
        const metal::vec<T, 2> pair = rp ? *(const device metal::vec<T, 2>*)(rp + d * 8 + fn) : metal::vec<T, 2>(T(0));
        kv[c][d].thread_elements()[0] = pair[0];
        kv[c][d].thread_elements()[1] = pair[1];
      }
    }
    #pragma clang loop unroll(full)
    for (int d = 0; d < DT_CAP; ++d) {
      if (d >= DT) break;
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
  if (row_source != -1) {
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
if (sub == 0) {
  const size_t base = (size_t(l) * H + h0 + hh) * S + sp_idx;
  pm[base] = (lsum > 0.0f && metal::isfinite(m)) ? (m * LN2) : -INFINITY;
  pl[base] = lsum;
}
#pragma clang loop unroll(full)
for (int r = 0; r < RT; ++r) {
  const int head = h0 + r * 8 + fm;
  const size_t base = (size_t(l) * H + head) * S + sp_idx;
  device float* dst = pacc + base * D + d0 + fn;
  #pragma clang loop unroll(full)
  for (int d = 0; d < DT_CAP; ++d) {
    if (d >= DT) break;
    const auto e = o[r][d].thread_elements();
    *(device float2*)(dst + d * 8) = float2(e[0], e[1]);
  }
}
