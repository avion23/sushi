# Engine: Dyadic-Compensated Sparse RoPE & Absorbed-MLA KV Cache (v2)

Engine-neutral dyadic carry-tree and cumulant compensation (`src/dyadic_kv.zig`) plus its opt-in specialization for DeepSeek-V4.1-Flash-1214 (`deepseek_v41`).

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [engine-kv-cache](engine-kv-cache.md), [dsv41-arch](dsv41-arch.md), [dsv41-memory](dsv41-memory.md).

## 1. Specification (v2)

### Exact partition & token-mass invariant

For a layer/visit with softmax scale `tau > 0`, `H_kv` KV heads (`H_kv = 1` for MLA/shared MQA), RoPE dim `d` (even), sink prefix `S`, power-of-two block size `B`, exact local window blocks `W_B`, top-`k` retrieved blocks `k`, native horizon `L_ctx`, knee `L_knee = max(W_B * B, floor(0.75 * L_ctx))`, and ceiling `L_cap = L_ctx - 1`:

```text
N_t := floor((t - S) / B) + 1
b_t := max(0, N_t - W_B)
s_t := S + b_t * B

H_t := [0, S) U [s_t, t]
C_t := { c_n := [S + n*B, S + (n + 1)*B) : 0 <= n < b_t }
```

Invariant: `|H_t| + b_t * B = t + 1`.

### Pre-RoPE keys, lag compression, and Dirichlet damping

Store keys in the unrotated pre-RoPE frame `k^(0) := R(-j) k` and unrotate queries `q^(0) := R(-t) q`. Do not apply 32-wide Walsh-Hadamard `H_32` to RoPE keys because `[H_32, R(j)] != 0`. Offline Hadamard conjugation (`W_V <- H W_V`, `W_O <- W_O H^T`, or `W_UK <- H W_UK`, `W_UV <- W_UV H^T`) applies only to RoPE-free, dense/commuting weight spaces.

Relative lags compress smoothly (`C^1`) past `L_knee`:

```text
psi(Delta) := Delta                                                                  if 0 <= Delta <= L_knee
            | L_knee + (L_cap - L_knee) * tanh((Delta - L_knee) / (L_cap - L_knee))  if Delta > L_knee

w_tilde_t(a, z) := max(1.0, psi(t - a) - psi(t - z) + 1.0)
```

For phase spread `w >= 1` and plane frequency `theta_m >= 0`:

- `alpha_m(w) = sin(w * theta_m / 2) / (w * sin(theta_m / 2))` for `w > 1` and `w * theta_m < 2*pi`, `1` for `w <= 1` or `theta_m == 0`, `0` for `w * theta_m >= 2*pi`.
- `beta_m(w) = sin(w * theta_m) / (w * sin(theta_m))` on the same domain, with `1 - beta_m(w) >= 0` and `(1 + beta_m(w)) / 2 - alpha_m(w)^2 >= 0`.

### SO(2)-invariant variance, dyadic carry-tree, and Padé cumulant

For each 2D RoPE plane `m` with raw second moments `(d_{2,i}, d_{2,j})` and `e_m = (d_{2,i} + d_{2,j}) / 2`:

```text
sigma_i^2(k_bar, d_2, w) := max(0, (1 - beta_m(w)) * e_m + beta_m(w) * d_{2,i} - alpha_m(w)^2 * k_bar_i^2)
```

Maintain one FP32/INT64 dyadic carry-stack `M_t` per KV head (`<= floor(log_2 b_t) + 1 <= 24` nodes): integer counts/positions `(m_b, S_b^p, a_b, z_b)` in `i64` and vector sums `(S_b^u, S_b^(u2))` in `f32`. Binary-carry merge while top two entries share level `l`. Subtract every retrieved token/block in `P_t` from its unique containing tree node `b` (`a_b <= idx <= z_b`) to form residual buckets `M_t^*` with `m'_b > 0`.

For each residual bucket `b in M_t^*`:

```text
delta_(t,b) := psi(t - p_bar_b)
w_(t,b)     := w_tilde_t(a_b, z_b)
V_(b,g)     := tau^2 * <(q_tilde_(b,g))^(*2), sigma_b^2>
raw_Delta   := 0.5 * g * V_(b,g)
Delta_(b,g) := raw_Delta / (1.0 + raw_Delta / Delta_max)    # default g = 1.0, Delta_max = 3.0
logit_(b,g) := tau * <q_tilde_(b,g), D(w_(t,b)) u_bar_b^(0)> + Delta_(b,g) + ln(m'_b)
```

Stream hot tokens, retrieved tokens/blocks, and residual buckets through one FP32 online log-sum-exp accumulator.

## 2. DeepSeek-V4.1-Flash-1214 (`deepseek_v41`) Specialization & Constraints

DeepSeek-V4.1-Flash-1214 is **not** classic DeepSeek-V3 MLA:

- There is no `kv_b_proj`, `W_UK`, or `W_UV`. Attention uses a shared single-head MQA cache (`H_kv = 1, H_q = 64, head_dim = 512, d_nope = 448, d_R = 64`) on 4 KV source layers (`2, 8, 14, 20`; 2:1 pooling on `2, 8, 14`, 1:1 on `20`).
- RoPE uses **interleaved adjacent pairs** `(2m, 2m + 1)` on the **last 64 channels** (`[448..512)`), with YaRN ×16 (`compress_rope_theta = 160000`, `orig = 65536`) and plain softmax scale `tau = 1 / sqrt(512)` (no `mscale`).
- Trunk weights are STQ (`spec1-w15`) trellis-encoded and compressed latents are FP4-QAT calibrated (`288 B/row` NVFP4 default, `576 B/row` with `--kv-quant 8`). Step 2a offline Hadamard conjugation does not apply.
- **Native DSA Lightning Indexer:** keeps DSA's top-512 compressed row selection `P_t`.
- **Shared-KV carry-tree (`SharedKvTree`):** one `< 8 KB` FP32/INT64 tree per KV source (`< 32 KB` total) built in `compress()` from pre-RoPE quantized latents `u_hat^(0)` (including an open partial leaf `< B` so **100%** of unselected compressed rows `[0, nb) \ P_t` are conserved: `|P_t| + sum m'_b == nb`).
- **Zero-DRAM subtraction `M_t (-) P_t`:** when `nb > kk`, unrotate the already-unpacked picked `<= 512` rows by `R(-j * r)` on `[448..512)` and subtract unique valid row indices from their containing node or open leaf.
- **Exact `R(-t)` epilogue alignment:** because `deepseek_v41` applies inverse RoPE `R(-t)` to attention output on `[448..512)`, each residual bucket `b` uses post-RoPE-aligned key and value `(u_bar_b^nope, R(t - delta_(t,b)) D(w_(t,b)) u_bar_b^(R,0))`. Dotting with post-RoPE `q_g` equals `<R(+delta) q^(R,0), D(w) u_bar^(R,0)>`, and after the `R(-t)` epilogue the value tail equals `R(-delta_(t,b)) D(w_(t,b)) u_bar_b^(R,0)`.
- **Opt-in by default:** because DeepSeek-V4.1 was pretrained with DSA dropping non-top-512 rows (with `attn_sink` calibrated for dropped tails), `SUSHI_DSV41_DYADIC_KV` defaults to **off (`0`)**. Enabling it:
  - Bypasses the D97 static arena (`dsv41_plan.zig`) and forces `.lease` in `wideLeaseFor`.
  - Salts prefix-cache namespaces with `-dyadic<16-hex>` (`dsv41_prefix.zig`); returns digest `0` when off.
  - Snapshots/restores `ls.dyadic` across DSpark verify rollback.
  - Rebuilds `ls.dyadic` from restored `ls.comp` on prefix-cache restore.

## 3. Environment knobs (default off)

| Env var | Default | Meaning |
|---|---|---|
| `SUSHI_DSV41_DYADIC_KV` | `0` | Enable dyadic residual compensation on `deepseek_v41` (`1`/`on`/`true`) |
| `SUSHI_DSV41_DYADIC_BLOCK` | `64` | Power-of-two carry-tree leaf block size `B` |
| `SUSHI_DSV41_DYADIC_GAIN` | `1.0` | Padé cumulant gain `g` |
| `SUSHI_DSV41_DYADIC_DELTA_MAX` | `3.0` | Padé saturation ceiling `Delta_max` |
| `SUSHI_DSV41_DYADIC_L_KNEE_FRAC` | `0.75` | Linear RoPE knee fraction of `max_position_embeddings` |

## 4. Fixes & Chan's Parallel Welford (v2)

- **Strict prefill causality:** `compress()` stages each chunk's finalized rows (`stageChunk`) instead of merging them into `ls.dyadic` / `ls.qjl` before the attention span loop. Both the KV source layer and consumer layers sharing that source run `buildResidualsCausal` with `causal_limit = (p0 + ri + 1) / ratio`, and the last consumer layer calls `commitStaged()` after its attention spans finish.
- **Exact push/subtract parity:** trees receive the exact unrotated post-RoPE stored vector `R(-j * ratio) * rot` (read back from `ls.comp` when packed), matching the vectors subtracted during residual construction bit-for-bit on RoPE tail dims.
- **Chan's parallel Welford:** `SharedKvTree` stores `(m, mean, m2)` instead of raw `(s_u, s_u2)` and performs merges and inverse downdates in `f64`, eliminating FP32 catastrophic cancellation on high-DC channels. `so2VarianceFromVarInterleaved` computes SO(2)-invariant variance directly from non-negative Dirichlet terms.

## 5. QJL-Fenwick (`src/qjl_fenwick.zig`)

Engine-neutral QJL-Fenwick sparse KV cache (zero arch imports):

- **Step 0:** `RademacherFwht128` (deterministic SplitMix64 `eps in {-1, +1}^128` + 7-stage normalized FWHT), `LowDriftMask` (`J_sig = {m : 3 * theta_m < pi / 2}`), and `MlaSubspace` (orthonormal `V_64` via subspace iteration SVD + optional `H_512`).
- **Step 1-2:** KIVI asymmetric 3-bit per-channel and per-token G32 packing (`h == l` guard), `QjlTile1` (18 B logical), `QjlTile2` (34 B logical, `tau_2 = 0.9816 * sqrt(L2_sq / 128)`), and `FenwickStack` (`<= 24` bit-indexed FP32 first-moment roots `(m_r, s_u)`, O(1) root lookup `31 - @clz(i ^ M)`).
- **Step 3-4:** `QueryBitplanes` (4-bit bit-sliced `@popCount(u64)` scoring), `selectSharedAndRoundRobin` (`S_shared` + `N_g` + rotating `order_RR^t` virtual-group union dedup), and `attendFenwickMaxShifted` (`Delta_D = 0`, `eta_g in {0, 1}`, post-RoPE `R(p_bar)` aligned tail).

| Env var | Default | Meaning |
|---|---|---|
| `SUSHI_DSV41_QJL_FENWICK` | `0` | Enable QJL-Fenwick residual attention on `deepseek_v41` |
| `SUSHI_DSV41_QJL_ROUTER` | `dsa` | Block/row router: `dsa` or `qjl` |
| `SUSHI_DSV41_QJL_SKETCH_BITS` | `1` | QJL sketch width: `1` or `2` |
| `SUSHI_DSV41_QJL_ETA` | `1` | Fenwick residual weight `eta_g` (`0` or `1`) |
| `SUSHI_DSV41_QJL_TOPK_BLOCKS` | `32` | Maximum QJL-selected block union size `P` |
| `SUSHI_DSV41_QJL_WINDOW` | `8` | Exact local window chunks `W` |

Prefix-cache namespaces append `-qjl<16-hex>` when enabled (`0` digest when off).

## 6. Verification

- Host unit tests (`src/dsv41/dsv41_dyadic_test.zig` & `src/qjl_fenwick.zig`): `zig build test-host -Doptimize=ReleaseSafe -Dtest-filter="dyadic"` and `-Dtest-filter="qjl"`
- Cooler GPU differential tests (`src/dsv41/dsv41_mla.zig`): `zig build test -Doptimize=ReleaseFast -Dtest-filter="dsv41 dyadic"`
