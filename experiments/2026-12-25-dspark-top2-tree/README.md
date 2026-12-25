# Budget-Neutral DSpark Top-2 Tree Verification (`candidate-89`)

Strictly lossless (`0-ULP`) 1-token-leaf top-2 speculative tree verification stacked on top of `candidate-89` (`r9e`, `c815a3bfd`).

## Architecture

- **Zero extra DSpark / Markov passes & zero scheduler changes:** packs runner-up leaves (`draft_runner_up_tokens`) into unused or low-EV trailing draft slots inside the existing `<= num_speculative_steps` verification block.
- **CUDA-graph-safe on-device packing & fused post-verify kernels:** `pack_top2_tree_kernel`, `mask_tree_sink_flags`, `tree_greedy_rejection_sample_fused`, `compact_post_verify`, and `compact_all_caches_by_row` execute entirely on GPU with zero host syncs.
- **Exact per-tile top-2 runner-up (standalone first commit):** `vllm_vocab_tile_top2` in `tilelang/vocab.py` tracks exact `(top1, top2)` per 64-column tile in `drafter_mxfp8_markov_partials_kernel` (fed to `drafter_dual_exact_select_top16_kernel(2 * num_tiles)`), eliminating the partition-discard approximation (`TODO.md` P2 #3).
  - GPU microbenchmark (`N_pad=43136, K=256, block_M=16`, 100 timed iters): **`+3.29` to `+3.72 µs/call` (`+0.016` to `+0.019 ms/step` for `5×`)** across `M=1..16`.
- **Per-request uncertainty-gated `extra_slots`:** `adaptive_verification.py` donates extra verification slots only for requests whose upper-bound leaf EV clears `tau_leaf_batched` (donates `0` on high-confidence `code`-like steps).

## Recommended `tp3-triangle` Settings (`v3b`, balanced best net sum)

```json
{
  "SPARK3_DSPARK_TOP2_TREE": "1",
  "SPARK3_DSPARK_TOP2_EXTRA_SLOTS": "1",
  "SPARK3_DSPARK_TOP2_TAU_C1": "0.15",
  "SPARK3_DSPARK_TOP2_TAU_FREE_C1": "0.32",
  "SPARK3_DSPARK_TOP2_TAU_BATCHED": "0.18",
  "SPARK3_DSPARK_TOP2_SWAP_MARGIN": "0.06",
  "SPARK3_DSPARK_TOP2_MAX_LEAVES": "2",
  "SPARK3_DSPARK_TOP2_P_HIT": "0.52,0.40,0.35,0.10",
  "SPARK3_DSPARK_TOP2_STATS_EVERY": "0"
}
```

For maximum batched prose throughput, empirical `p_hit` (`0.57,0.45,0.41,0.41`) pushes `prose-c8` to `438.7 tok/s` (`+2.0%` faster) and `prose-c16` to `689.7 tok/s` (`+3.5%` faster), at a small additional cost on `code` (`-3.27%` vs `-2.39%` sum).

## Cold-Start Decode Results (`tp3-triangle`, vs `candidate-89 r9e`)

Aggregate tok/s (`%` vs `c89-r9e` baseline, `min-samples=2 max-samples=3`, zero prior decode traffic):

| Point | `c89-r9e` | `v2` | `v3` | **`v3b`** | `v3c` | `v3b / base` | `v3c / base` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prose-c1` | `70.8` | `71.5` | `71.4` | **`71.6`** | `71.5` | `+1.1%` | `+0.9%` |
| `prose-c4` | `246.4` | `254.1` | `252.4` | **`250.3`** | `249.1` | **`+1.6%`** (faster) | `+1.1%` |
| `prose-c8` | `430.0` | `434.2` | `435.0` | **`437.1`** | **`438.7`** | `+1.7%` | **`+2.0%`** (faster) |
| `prose-c16` | `666.4` | `676.0` | `687.3` | **`683.0`** | **`689.7`** | `+2.5%` (`step_ms -3.2%` faster) | **`+3.5%`** (faster) |
| `code-c1` | `100.7` | `100.0` | `99.7` | `99.8` | `99.6` | `-0.9%` | `-1.1%` |
| `code-c4` | `336.1` | `334.2` | `332.4` | `334.9` | `333.7` | `-0.3%` | `-0.7%` |
| `code-c8` | `583.9` | `577.3` | `581.7` | `580.9` | `582.7` | `-0.5%` | `-0.2%` |
| `code-c16` | `897.4` | `896.7` | `882.2` | `892.0` | `886.4` | `-0.6%` | `-1.2%` |
| **Sum** | — | **`+3.92%`** | `+3.31%` | **`+4.46%`** | `+4.25%` | `prose +6.85% / code -2.39%` | `prose +7.52% / code -3.27%` |

- `v2`: pre-exact-top-2 runner-up, `tau_b=0.15, tau_free_c1=0.28, swap_margin=0.02, p_hit=0.52,0.40,0.35,0.10`.
- `v3`: exact per-tile top-2 + uncertainty-gated `extra_slots`, `tau_b=0.15, tau_free_c1=0.28, swap_margin=0.06`.
- `v3b`: `v3` tuned to `tau_b=0.18, tau_free_c1=0.32, swap_margin=0.06` (selected default).
- `v3c`: `v3b` with combined empirical `p_hit=0.57,0.45,0.41,0.41`.

## Empirical Runner-Up Hit Rates (`DSPARK_TOP2_STATS`, `v3b`, 1,700 steps / 12,470 reqs)

Measured separately on `prose` (1,050 steps) and `code` (650 steps) with `c1,4,16`:

| Margin Bucket | `prose` `p_hit` | `code` `p_hit` | Combined `p_hit` | Placed → Won (`win_rate`) |
|---|---:|---:|---:|---:|
| `b0` (`m < 0.5`) | `0.578` (`513/887`) | `0.545` (`218/400`) | **`0.568`** (`731/1287`) | `764 → 195` (**`25.5%`**, prose `27.8%`) |
| `b1` (`0.5 ≤ m < 1.5`) | `0.351` (`396/1128`) | `0.595` (`480/807`) | **`0.453`** (`876/1935`) | `454 → 38` (`8.4%`, code `7.1%`) |
| `b2` (`1.5 ≤ m < 2.5`) | `0.436` (`309/708`) | `0.338` (`76/225`) | **`0.413`** (`385/933`) | `9 → 0` (`0.0%`) |
| `b3` (`m ≥ 2.5`) | `0.482` (`137/284`) | `0.536` (`170/317`) | **`0.511`** (`307/601`) | `0 → 0` |

**Follow-up lead:** Realized leaf win rate is **`3×` higher in `b0` (`25.5%`) than in `b1` (`8.4%`)** because `b1` leaves are placed on higher-confidence trunk steps where rejection is less likely. Suppressing or raising the threshold for `b1` leaves is the clearest next win to move `code` to `>= 0%`.

## Qualification & Losslessness (`v3b`)

- **Unit & GPU tests:** `155 passed, 1 skipped, 0 failed` (`test_top2_tree_kernels.py`, `test_drafter_mxfp8_tile_top2.py`, `test_saved_ends.py`, `test_prompt_rows.py`, `test_adaptive_verification.py`, `test_prepare_memory_awareness.py`).
- **`bin/spark sonar determinism --no-logprobs`:** `identical: true`, 0 diffs across all 5 scenarios on both stock `deepseek-v4.1-flash` and `TinyERC3` (`reference_sha256 = a46fc37088167b513b388736415590a61361b6020cab271080b14fd2e1d6e941`, `long_sha256 = 1d8fc6ceb1f94c6326d6d5483d258fcb2e179e9869325b245d105c2219bf69fd`).
- **`SavedEnds check.py`:** `24/24` passed, `0` wrong (`32K` cold `2.4300 s` → repeat `0.0390 s`, `62.3×` faster).
