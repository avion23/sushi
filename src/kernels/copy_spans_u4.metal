const uint s = threadgroup_position_in_grid.y;
if (s >= n_spans) return;
const uint src_off = spans[s * 3u + 0u];
const uint dst_off = spans[s * 3u + 1u];
const uint len = spans[s * 3u + 2u];
if (len == 0u) return;

const device uint8_t* sp = src + src_off;
device uint8_t* dp = dst + dst_off;
const uint tid = thread_position_in_grid.x;
const uint stride = threads_per_grid.x;
const ulong sa = reinterpret_cast<ulong>(sp);
const ulong da = reinterpret_cast<ulong>(dp);

if ((sa & 15ul) == (da & 15ul)) {
  const uint head = min(len, (16u - uint(sa & 15ul)) & 15u);
  for (uint j = tid; j < head; j += stride) {
    dp[j] = sp[j];
  }
  const uint body = len - head;
  uint tail_off = head;
  if (body >= 16u) {
    const uint n_vec = body >> 4;
    const device uint4* sv = reinterpret_cast<const device uint4*>(sp + head);
    device uint4* dv = reinterpret_cast<device uint4*>(dp + head);
    for (uint i = tid; i < n_vec; i += stride) {
      dv[i] = sv[i];
    }
    tail_off += (n_vec << 4);
  }
  const uint rem = len - tail_off;
  for (uint j = tid; j < rem; j += stride) {
    dp[tail_off + j] = sp[tail_off + j];
  }
} else if (((sa | da) & 3ul) == 0ul) {
  const uint n_u32 = len >> 2;
  const device uint* sv = reinterpret_cast<const device uint*>(sp);
  device uint* dv = reinterpret_cast<device uint*>(dp);
  for (uint i = tid; i < n_u32; i += stride) {
    dv[i] = sv[i];
  }
  const uint tail_off = n_u32 << 2;
  const uint rem = len - tail_off;
  for (uint j = tid; j < rem; j += stride) {
    dp[tail_off + j] = sp[tail_off + j];
  }
} else if (((sa | da) & 1ul) == 0ul) {
  const uint n_u16 = len >> 1;
  const device ushort* sv = reinterpret_cast<const device ushort*>(sp);
  device ushort* dv = reinterpret_cast<device ushort*>(dp);
  for (uint i = tid; i < n_u16; i += stride) {
    dv[i] = sv[i];
  }
  const uint tail_off = n_u16 << 1;
  if (tail_off < len && tid == 0u) {
    dp[tail_off] = sp[tail_off];
  }
} else {
  for (uint i = tid; i < len; i += stride) {
    dp[i] = sp[i];
  }
}
