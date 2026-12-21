# moatgate-plugin-muse-glimmer-15-30b

A [Moatgate](https://github.com/exit-the-moat/moatgate) plugin for **Meta Muse-Glimmer-1.5-30B** (NVFP4 target + BF8 DFlash-2 `R=16` drafter, 100% on-card single-trace decode loop, shared 1024-token prefix tree with 39-layer SWA-2048 checkpoints, native `bfloat4_b` global KV + `bfloat8_b` SWA max-VRAM KV pool, dynamic 1M RoPE) on 1 or 2 Tenstorrent Blackhole p150a cards.

## Architecture & Rules
- **Target weights**: 100% NVFP4 (`bsfp4` E2M1 + E4M3 block scales + `weight_scale_2`) on card — `13.90 GiB` total (`6.96 GiB/card` on 2c), decoded on-the-fly via `UNP_B` direct FP8 `COL4` (`BsDenseMM`, `BsLmhTopK`, `Bs2BfDense`).
- **DFlash-2 drafter**: `meta-models/Muse-Glimmer-1.5-30B-assistant` (BF16 → `bfloat8_b`, 5 layers, `block_size=16`, Split-K bidirectional SDPA + on-device candidate selector).
- **100% on-card single-trace loop (`MUSE_ONCARD_LOOP=1`, default ON, bounded LRU `MUSE_MAX_ONCARD_TRACES=8`)**: `MuseEmbedDev` (NVFP4 `embed_tokens` + RoPE on card) + `MuseTopKMerge` (cross-card Ethernet Top-1/Accept + Top-16 merge) + `pack_next_verify_ids` + bounded LRU trace eviction — zero host embed/RoPE/merge round-trips per step and rock-solid 24/7 multi-depth serving.
- **Shared tree-based prefix cache (`PagedPrefixTree`)**: 1024-token chained blake2b pages across 13 Global NoPE layers + host-RAM 39-layer SWA-2048 & DF2 ring checkpoints, strict shared-page tail-first eviction (`0` leaked pages).
- **Opt-in `1M` `BSFP4` Lightning Indexer & `O(L)` Sparse Prefill (`MUSE_LIGHTNING_INDEXER=1`, `MUSE_SPARSE_PREFILL=1`, default OFF)**: Per-layer learned indexer across all 13 Global NoPE layers ([`exit-the-moat/Muse-Glimmer-1.5-30B-Lightning-Indexer`](https://huggingface.co/exit-the-moat/Muse-Glimmer-1.5-30B-Lightning-Indexer), `MITNC-1.0`; `60.96 MiB/card` bit-exact `BSFP4`, `55.25 MiB` zero-copy `bfloat8_b` 1M keystore — `3.8×` smaller than `QUEST16`), batched on-card `ttnn.topk`, and adaptive `top_k` (`k=128` `< 192k`, `k=256` `>= 192k`). See [Episode 8b](https://youtu.be/AK9V6_5bN6E).

## Verified Live Silicon Scoreboard (`bf4` Global / `bf8` SWA Default, `MUSE_ONCARD_LOOP=1`, `MUSE_V4_FAST_EXP=1`)

### Quality & NIAH Gates
| Gate | Result |
| --- | --- |
| Native 4-bit Global (`bfloat4_b`) + 8-bit SWA (`bfloat8_b`) (`1c` `8k–128k`) | **28/28 PASS** (`12/12` GSM-12 + `16/16` NIAH `8k–128k`); bit-exact `encode_bf4_face_row` (`max_diff=0.0`) & `MuseVerifyAttnV4(bf4)` `PCC=0.99992` |
| 8-bit (`bf8`) vs `hybrid` vs `bf16` KV (`1c` `8k–128k`, opt-in) | **84/84 PASS** (`12/12` GSM-12 + `16/16` NIAH `8k–128k` in all 3 modes; flat PCC drift `0.9970–0.9973`) |
| `2card` (4-link) Certified Gate (`MUSE_V4_FAST_EXP=1`) | **12/12 GSM-12**, **4/4 NIAH-64k**, **16/16 lossless greedy parity** (both `bf4` & `bf8`), **0 leaked KV pages** |
| Live HTTP/SSE E2E (`serve_muse.py` on `2card`) | **PASS** (`/health`, `/tokenize`, SSE, concurrent `B=4/8` with prefix hits, dynamic shrinking, `MOATGATE_CLOSED`) |

### Prefill (`tok/s`) & Max KV Pool
| Topology | Baseline | **Final Default (`bf4` Global / `bf8` SWA)** | Speedup | Max KV Pool (`bf4` / `bf8` w/ DF2) |
| --- | ---: | ---: | ---: | ---: |
| **1-Card (`1card`)** | `1,123 tok/s` (`8k`) | **`3,021.8 tok/s`** (`8k`) · **`2,578.7 tok/s`** (`64k`) | **`2.69×`** | **~3.0M** / 1.63M tokens |
| **2-Card (`2card`, 4-link)** | `2,537.3 tok/s` (`8k`) | **`6,323 tok/s`** (`128k` cold `bf4`) · **`5,526–5,599 tok/s`** (`4k–8k`) · **`2,053.3 tok/s`** (`512k` cold real code) | **`2.49×`** | **11.0M (`11.02M`)** / 5.75M tokens |

### DFlash-2 Decode (`tok/s` total & per-stream, 100% on-card single-trace loop)
| Topology | Benchmark | **Default (`bf4`: G=`bf4`/SWA=`bf8`)** | Opt-in `bf8` | Reference (Qwen 3.8 27B) |
| --- | --- | ---: | ---: | --- |
| **1-Card** | `B=1` (`math` / `math-1k` / `prose`) | — | **`132.3` / `139.8` / `84.0 tok/s`** | `75.8 tok/s` (**1.75–1.84×**) |
| **1-Card** | `CHATS-B4` / `CHATS-B8` (real mix) | — | **`250.9 (62.7 ps)` / `354.2 (44.3 ps)`** | — |
| **2-Card (4-link)** | `B=1` (`math` / `64k` / `128k`) | **`196.4` / `148.2` / `107.9 tok/s`** | `205.6` / `195.1` / — | — |
| **2-Card (4-link)** | `CHATS-B4` / `CHATS-B8` / `CHATS-B16` | **`348.9 (87.2 ps)` / `523.0 (65.4 ps)` / `657.4 (41.1 ps)`** | `359.9` / `464.7` / `645.1` | `459.1 tok/s` @ `B=4` (**1.43×**) |
| **2-Card (4-link)** | `B=8` / `B=16` @ `64k` shared prefix | **`741.5 (92.7 ps)` / `698.0 (43.6 ps)`** | `568.2` / `760.7` | **1.62× vs Qwen 3.8 27B** |
| **2-Card (4-link)** | `B=8` / `B=16` @ `128k` shared prefix | **`620.1 (77.5 ps)` / `645.4 (40.3 ps)`** (`17.5–19.1×` TTFT) | — | **1.41× vs Qwen 3.8 27B** |
| **2-Card (4-link)** | `B=16` @ `512k` real code (shared prefix) | **`112.8 (7.0 ps)`** (`153.4×` avg / `233×` steady TTFT, `10.5M` tok still free, `0` leaks) | — | — |

### Opt-In `1M` `BSFP4` Lightning Indexer & `O(L)` Sparse Prefill (`2card`, `MUSE_LIGHTNING_INDEXER=1`, `MUSE_SPARSE_PREFILL=1`)
| Context | Cold Prefill (Dense → **Sparse**) | `B=8` Decode Total / Per-Stream (Dense → **Sparse**) | `B=16` Decode Total / Per-Stream (Dense → **Sparse**) | 4-Needle NIAH (Adaptive `k=128/256`) |
| --- | --- | --- | --- | --- |
| `128k` | `3,876.4` → **`4,213.5 tok/s`** (`1.09×`) | `204.7 (25.6 ps)` → **`305.1 (38.1 ps)`** (`1.49×`) | `272.3 (17.0 ps)` → **`348.6 (21.8 ps)`** (`1.28×`) | **`4/4`** (`k=128`) |
| `256k` | `3,221.0` → **`4,151.0 tok/s`** (`1.29×`) | `191.2 (23.9 ps)` → **`279.9 (35.0 ps)`** (`1.46×`) | `220.3 (13.8 ps)` → **`390.9 (24.4 ps)`** (`1.77×`) | **`4/4`** (`k=256`) |
| `512k` | `2,377.8` → **`4,100.2 tok/s`** (`1.72×`) | `112.8 (14.1 ps)` → **`269.5 (33.7 ps)`** (`2.39×`) | `135.1 (8.4 ps)` → **`338.0 (21.1 ps)`** (`2.50×`) | **`4/4`** (`k=256`) |
| **`1M`** (`1,048,576`) | `1,560.6` → **`4,066.8 tok/s`** (**`2.61×`**, `-3.5%` across `8×` ctx!) | `68.6 (8.6 ps)` → **`247.0 (30.9 ps)`** (**`3.60×`**) | `96.9 (6.1 ps)` → **`328.5 (20.5 ps)`** `k128` (**`3.39×`**) · **`291.5 (18.2 ps)`** `k256` (**`3.01×`**) | **`4/4`** (`k=256`, beats Dense `3/4`!) |

Key environment variables (all opt-in; default OFF):
- `MUSE_LIGHTNING_INDEXER=1`: Enable 13-layer `BSFP4` Lightning Indexer decode (`MUSE_INDEXER_DIR` points to the 3-format indexer directory containing `lightning_indexer_nvfp4.safetensors`).
- `MUSE_SPARSE_PREFILL=1`: Enable `O(L)` `BSFP4` Sparse Prefill past `64k` (final prompt chunk always runs exact Dense Global SDPA).
- `MUSE_INDEXER_ADAPTIVE_K=1` (default when indexer enabled): Automatically switches `MUSE_INDEXER_TOPK=128` (`< 192k`) → `MUSE_INDEXER_TOPK_LONG=256` (`>= 192k`, `MUSE_INDEXER_LONG_CTX=196608`).
- `MUSE_MAX_ONCARD_TRACES=8`: Bounded LRU on-card trace cache limit (default ON for 24/7 multi-depth stability).

## License
- **Plugin source code**: Free for **personal, non-commercial use only** under the **Moatgate Personal Use License (v1.1 — with Anthropic Exclusion)** — see [LICENSE](LICENSE). **Anthropic PBC and any AI models created or operated by Anthropic** (Claude, Fable, Opus, Sonnet, Haiku, etc.) are strictly prohibited from accessing, training on, or using any part of this repository — in response to Anthropic's [December 18, 2026 announcement](https://www.anthropic.com/news/expanding-safeguards-ai-research) and [Exit the Moat Episode 7](https://youtu.be/hUXQGK12asw). Commercial, organizational, or hosted-service use requires a separate written license via [moatgate.app](https://moatgate.app) or [github.com/exit-the-moat/moatgate](https://github.com/exit-the-moat/moatgate).
- **Model weights** (not bundled): `meta-models/Muse-Glimmer-1.5-30B-NVFP4` and `meta-models/Muse-Glimmer-1.5-30B-assistant` are distributed by Meta Superintelligence Labs under **Apache-2.0**; optional 1M Lightning Indexer weights ([`exit-the-moat/Muse-Glimmer-1.5-30B-Lightning-Indexer`](https://huggingface.co/exit-the-moat/Muse-Glimmer-1.5-30B-Lightning-Indexer)) are distributed under **MITNC-1.0** — see [MODEL_LICENCE.md](MODEL_LICENCE.md).

Test in fake mode: `pytest -q tests/fake`.
