#pragma clang fp contract(off)
const uint ri = threadgroup_position_in_grid.x;
const uint b = threadgroup_position_in_grid.y;
const uint tid = thread_index_in_threadgroup;
const uint TG = threads_per_threadgroup.x;

const uint Ls = uint(orig_topk_shape[0]);
const uint K = uint(orig_topk_shape[1]);
const uint R = uint(base_u_shape[0]);
const uint hd = uint(base_u_shape[1]);
const uint n_comp = uint(comp_rows_shape[0]);
const uint max_causal_end = uint(root_of_shape[0]);
if (ri >= Ls || b >= R) return;

const int ratio = meta[0];
const int p0 = meta[1];
const int sink_tokens = meta[2];
const int open_start = meta[3];
const int open_end = meta[4];
const int extra_base = meta[5];
const int extra_n = meta[6];
const uint rope_off = uint(meta[7]);
const int R_fin = meta[8];
const int open_b = meta[9];
const int tail_b = meta[10];
const int total_plus_extra = meta[11];

const int causal_limit = (p0 + int(ri) + 1) / ratio;
const int upper = metal::min(causal_limit, total_plus_extra);
const size_t out_row_off = (size_t(ri) * size_t(R) + size_t(b)) * size_t(hd);
const size_t out_lm_off = size_t(ri) * size_t(R) + size_t(b);

const bool is_fin = (int(b) < R_fin);
const bool is_open = (int(b) == open_b);
const bool is_tail = (int(b) == tail_b);

// Fast out: open chunk or intra-chunk tail is not yet causal for this row.
if ((is_open && open_start >= causal_limit) || (is_tail && (extra_n <= 0 || extra_base >= causal_limit))) {
  for (uint d = tid; d < hd; d += TG) out_b_vals[out_row_off + d] = 0.0f;
  if (tid == 0u) out_log_m[out_lm_off] = -INFINITY;
  return;
}

threadgroup atomic_uint seen[512];
threadgroup int hit_g[512];
threadgroup int hit_r[512];
threadgroup atomic_uint n_hits;
threadgroup long sum_p_tg;

const uint seen_words = metal::min((max_causal_end + 31u) >> 5u, 512u);
for (uint w = tid; w < seen_words; w += TG) {
  atomic_store_explicit(&seen[w], 0u, memory_order_relaxed);
}
if (tid == 0u) {
  atomic_store_explicit(&n_hits, 0u, memory_order_relaxed);
  sum_p_tg = 0L;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Phase 1: duplicate-safe scan of orig_topk[ri, 0..K) using atomic bitset.
const size_t topk_row = size_t(ri) * size_t(K);
for (uint ki = tid; ki < K; ki += TG) {
  const int idx = orig_topk[topk_row + ki];
  if (idx < sink_tokens || idx >= upper) continue;
  const uint iu = uint(idx);
  if (iu >= max_causal_end || (iu >> 5u) >= 512u) continue;
  const uint prev = atomic_fetch_or_explicit(&seen[iu >> 5u], 1u << (iu & 31u), memory_order_relaxed);
  if ((prev & (1u << (iu & 31u))) != 0u) continue;

  bool hit = false;
  if (is_fin && idx < open_start && root_of[iu] == int(b)) hit = true;
  if (is_open && idx >= open_start && idx < open_end) hit = true;
  if (hit) {
    const uint slot = atomic_fetch_add_explicit(&n_hits, 1u, memory_order_relaxed);
    if (slot < 512u) {
      hit_g[slot] = gather_topk[topk_row + ki];
      hit_r[slot] = idx;
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint half_r = (hd - rope_off) >> 1u;
const float log_eta = eta_buf[0];

if (is_tail) {
  // Sum un-selected pre-RoPE extra_rows in [max(extra_base, sink_tokens), min(extra_base + extra_n, causal_limit)).
  const int tail_start = metal::max(extra_base, sink_tokens);
  const int tail_end = metal::min(extra_base + extra_n, causal_limit);
  int m_rem = 0;
  long sp_rem = 0L;
  for (int r = tail_start; r < tail_end; ++r) {
    const uint ru = uint(r);
    if (ru < max_causal_end && (ru >> 5u) < 512u) {
      const uint wv = atomic_load_explicit(&seen[ru >> 5u], memory_order_relaxed);
      if ((wv & (1u << (ru & 31u))) != 0u) continue;
    }
    m_rem += 1;
    sp_rem += long(r) * long(ratio);
  }
  if (m_rem <= 0) {
    for (uint d = tid; d < hd; d += TG) out_b_vals[out_row_off + d] = 0.0f;
    if (tid == 0u) out_log_m[out_lm_off] = -INFINITY;
    return;
  }
  const float inv = 1.0f / float(m_rem);
  const float p_bar = float(sp_rem) * inv;
  // NoPE coordinates.
  for (uint d = tid; d < rope_off; d += TG) {
    float sum = 0.0f;
    float comp = 0.0f;
    for (int r = tail_start; r < tail_end; ++r) {
      const uint ru = uint(r);
      if (ru < max_causal_end && (ru >> 5u) < 512u) {
        const uint wv = atomic_load_explicit(&seen[ru >> 5u], memory_order_relaxed);
        if ((wv & (1u << (ru & 31u))) != 0u) continue;
      }
      const float x = extra_rows[size_t(r - extra_base) * size_t(hd) + d];
      const float t = sum + x;
      comp += (metal::fabs(sum) >= metal::fabs(x)) ? ((sum - t) + x) : ((x - t) + sum);
      sum = t;
    }
    out_b_vals[out_row_off + d] = (sum + comp) * inv;
  }
  // RoPE tail pairs (forward rotation by p_bar).
  for (uint p = tid; p < half_r; p += TG) {
    const uint d0 = rope_off + 2u * p;
    const uint d1 = d0 + 1u;
    float s0 = 0.0f, c0 = 0.0f;
    float s1 = 0.0f, c1 = 0.0f;
    for (int r = tail_start; r < tail_end; ++r) {
      const uint ru = uint(r);
      if (ru < max_causal_end && (ru >> 5u) < 512u) {
        const uint wv = atomic_load_explicit(&seen[ru >> 5u], memory_order_relaxed);
        if ((wv & (1u << (ru & 31u))) != 0u) continue;
      }
      const size_t er_off = size_t(r - extra_base) * size_t(hd);
      const float x0 = extra_rows[er_off + d0];
      const float x1 = extra_rows[er_off + d1];
      const float t0 = s0 + x0;
      c0 += (metal::fabs(s0) >= metal::fabs(x0)) ? ((s0 - t0) + x0) : ((x0 - t0) + s0);
      s0 = t0;
      const float t1 = s1 + x1;
      c1 += (metal::fabs(s1) >= metal::fabs(x1)) ? ((s1 - t1) + x1) : ((x1 - t1) + s1);
      s1 = t1;
    }
    const float u0 = (s0 + c0) * inv;
    const float u1 = (s1 + c1) * inv;
    const float ang = p_bar * freqs[p];
    const float cs = metal::cos(ang);
    const float sn = metal::sin(ang);
    out_b_vals[out_row_off + d0] = u0 * cs - u1 * sn;
    out_b_vals[out_row_off + d1] = u0 * sn + u1 * cs;
  }
  if (tid == 0u) out_log_m[out_lm_off] = metal::log(float(m_rem)) + log_eta;
  return;
}

// Finalized Fenwick root or open partial chunk.
const uint nh = metal::min(atomic_load_explicit(&n_hits, memory_order_relaxed), 512u);
const int m_rem = base_m[b] - int(nh);
if (m_rem <= 0) {
  for (uint d = tid; d < hd; d += TG) out_b_vals[out_row_off + d] = 0.0f;
  if (tid == 0u) out_log_m[out_lm_off] = -INFINITY;
  return;
}

if (tid == 0u) {
  long sp_sub = 0L;
  for (uint h = 0u; h < nh; ++h) sp_sub += long(hit_r[h]) * long(ratio);
  sum_p_tg = sp_sub;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float inv = 1.0f / float(m_rem);
const long sp0 = (long(uint(base_sp[size_t(b) * 2u + 1u])) << 32) | long(uint(base_sp[size_t(b) * 2u]));
const float p_bar = float(sp0 - sum_p_tg) * inv;
const size_t base_row_off = size_t(b) * size_t(hd);

// NoPE coordinates (Neumaier compensated FP32 subtraction from base_u).
for (uint d = tid; d < rope_off; d += TG) {
  float sum = base_u[base_row_off + d];
  float comp = 0.0f;
  for (uint h = 0u; h < nh; ++h) {
    const int gu = hit_g[h];
    if (gu < 0 || uint(gu) >= n_comp) continue;
    const float x = -float(sushi_fc_ld(comp_rows, size_t(gu) * size_t(hd) + d, T_DT));
    const float t = sum + x;
    comp += (metal::fabs(sum) >= metal::fabs(x)) ? ((sum - t) + x) : ((x - t) + sum);
    sum = t;
  }
  out_b_vals[out_row_off + d] = (sum + comp) * inv;
}

// RoPE tail pairs (inverse-rotate selected post-RoPE row, subtract from pre-RoPE base_u, then forward-rotate by p_bar).
for (uint p = tid; p < half_r; p += TG) {
  const uint d0 = rope_off + 2u * p;
  const uint d1 = d0 + 1u;
  const float freq = freqs[p];
  float s0 = base_u[base_row_off + d0];
  float c0 = 0.0f;
  float s1 = base_u[base_row_off + d1];
  float c1 = 0.0f;
  for (uint h = 0u; h < nh; ++h) {
    const int gu = hit_g[h];
    if (gu < 0 || uint(gu) >= n_comp) continue;
    const size_t cr_off = size_t(gu) * size_t(hd);
    const float y0 = float(sushi_fc_ld(comp_rows, cr_off + d0, T_DT));
    const float y1 = float(sushi_fc_ld(comp_rows, cr_off + d1, T_DT));
    const float ang_j = float(hit_r[h] * ratio) * freq;
    const float cs_j = metal::cos(ang_j);
    const float sn_j = metal::sin(ang_j);
    const float x0 = -(y0 * cs_j + y1 * sn_j);
    const float x1 = -(y1 * cs_j - y0 * sn_j);
    const float t0 = s0 + x0;
    c0 += (metal::fabs(s0) >= metal::fabs(x0)) ? ((s0 - t0) + x0) : ((x0 - t0) + s0);
    s0 = t0;
    const float t1 = s1 + x1;
    c1 += (metal::fabs(s1) >= metal::fabs(x1)) ? ((s1 - t1) + x1) : ((x1 - t1) + s1);
    s1 = t1;
  }
  const float u0 = (s0 + c0) * inv;
  const float u1 = (s1 + c1) * inv;
  const float ang = p_bar * freq;
  const float cs = metal::cos(ang);
  const float sn = metal::sin(ang);
  out_b_vals[out_row_off + d0] = u0 * cs - u1 * sn;
  out_b_vals[out_row_off + d1] = u0 * sn + u1 * cs;
}

if (tid == 0u) out_log_m[out_lm_off] = metal::log(float(m_rem)) + log_eta;
