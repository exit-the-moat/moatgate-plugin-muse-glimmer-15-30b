# Changelog

## 1.1.0 — 2026-12-19
- Promoted **native `bfloat4_b` global KV + `bfloat8_b` SWA (`MUSE_KV_MODE=bf4`)** as the default KV mode (`bf8` remains opt-in):
  - **28/28 1-card quality gate** (`16/16` NIAH `8k–128k` + `12/12` GSM-12), bit-exact `encode_bf4_face_row` (`0.0` max diff), `MuseVerifyAttnV4(bf4)` `PCC=0.99992`, `16/16` lossless greedy parity on `2card`.
  - **1.92× KV capacity** (`~3.0M` tok on `1card`, `11.0M` [`11.02M`] tok on `2card` w/ DF2), `6,323 tok/s` 128k cold prefill, `741.5 agg / 92.7 ps tok/s` @ `B8-64k`, `620.1 agg / 77.5 ps tok/s` @ `B8-128k`, `645.4 agg / 40.3 ps tok/s` @ `B16-128k`, `523.0 agg / 65.4 ps tok/s` @ `CHATS-B8`, `657.4 agg / 41.1 ps tok/s` @ `CHATS-B16`, `112.8 agg / 7.0 ps tok/s` @ `B16-512k` real code (`2,053.3 tok/s` cold prefill, `153.4×` avg / `233×` steady TTFT, `10.5M` tok still free, `0` leaks).
- Added **dynamic `1M`-token RoPE & page-table support**: `MuseRopeCache.slice_prefill` computes RoPE dynamically past `136k` (0 extra static DRAM), `MuseEmbedDev.ensure_max_pos` auto-grows decode RoPE tables up to `1M+` on demand, and `max_glob_pages_trace` defaults to `1040` (`1M+` tokens).

## 1.0.0 — 2026-12-19
- Initial certified release for `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-assistant` (BF8) on `1card` and `2card` (2-cable 4-link) Blackhole p150a.
- Promoted all verified optimizations auto-ON on `main`:
  - Strictly NVFP4 (`bsfp4`) target weights with `UNP_B` direct FP8 `COL4` (`BsDenseMM`, single-read `MT=6,8`, `BsLmhTopK` cooperative `MT=6,8`, `Bs2BfDense` Option A).
  - Strictly BF8 DFlash-2 drafter (`R=16`, Split-K bidirectional SDPA, on-device selector).
  - 100% on-card single-trace decode loop (`MuseEmbedDev` NVFP4 embed+RoPE, Ethernet `MuseTopKMerge` Top-1/Accept + Top-16 merge, `pack_next_verify_ids`).
  - Certified 8-bit (`bf8`) max-VRAM KV pool (`1.63M` tok `1card`, `5.75M` tok `2card`), 1024-token `PagedPrefixTree` + 39-layer SWA-2048 checkpoints, 4-link `RingAR2Fast`, `MuseVerifyAttnV4` (`MUSE_V4_FAST_EXP=1` gated `12/12` GSM-12 & `4/4` NIAH-64k).
  - Continuous-batching OpenAI HTTP/SSE server (`serve_muse.py`) with H2-04 validation and live E2E verification.
