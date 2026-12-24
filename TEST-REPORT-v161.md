# TensorFold v1.6.1 build test results (custom spill fork)

Date: 2026-12-24
Repository: `0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`, branch `main-0rand-custom`
Merge commit under test: `2d5d61c0717995f93fea25fc2f589a38c1b564c0` (parents `44adddd31a41a58f3e86d9d4bd26e81728fa5e54` + `1035d447827b390a0c5e188dbb744d1b74265940`)
Follow-ups: `7b1ac91` (patch `9007` helper fix), `1411f10` (README), `0404ad0` (README build result)
Image: `tensorfold-dsv41:dsv41-mul1-tp2-7bc1131d96d3` (ID `d9001b2fe687`, 25.2 GB)
Engine pin: `TF_REF=83b5b7f186570f74066f31454b43f499d54a8628`

## Configuration under test

- Two DGX Sparks, TP=2, `KV_SPLIT=0` (replicated), `PARALLEL=8`.
- Active pool: `POOL_TOKENS=4194304` (4M).
- Session tier: `SESSION_DISK=1`, `SESSION_DISK_GIB=256`, `SESSION_DISK_MIN=8192`,
  `SESSION_RAM_MIB=1024`, `SESSION_MARKS=1`, `SESSION_DELTA=1`, `SESSION_PERSIST=1`,
  `SESSION_HIGHWATER=0.25`, `SESSION_MIN_FREE_GIB=50`, `SESSION_INFLIGHT_GIB=4`,
  `SESSION_KEEP_BUILDS=1`, `SESSION_FLUSH_S=20`, `SESSION_SKIP_COVERED=1`.
- Vision sidecar on the worker: `VISION_ON_WORKER=1`, `VISION_WARMUP=1`,
  `VISION_IDLE_UNLOAD_S` default 60 → `VISION_PRELOAD=0` (warmup skipped; upstream
  prints the expected warning).
- Rollback branch: `backup/pre-v161-merge-44adddd`; old image
  `tensorfold-dsv41:dsv41-mul1-tp2-d54d8a739103` retained on disk.

## Build and patch verification

| Check | Result |
| --- | --- |
| Upstream patch layer | 134 upstream (`0001`–`0135`) + `9001`–`9007` = **141 total** |
| Fresh `TF_REF` replay | **141/141 applied, 0 rejects** |
| New `0119`–`0135` patches | Applied in `LC_ALL=C` glob order, `9001`–`9007` last |
| Env rule tuple | **`{133, 78, 48, 57}`** (upstream base `{132, 75, 45, 55}`; pre-merge fork `{126, 78, 48, 56}`) |
| Fresh-cache env test | **4/4 steps, 32/32 tests passed** |
| Negative control | Planted `134` failed **31/32**; restored passed **32/32** |
| `test_scripts.py` | **208/208** (two `SessionDiskToggle` tests adapted to fork defaults) |
| `test-sessions` | **65/65** |
| `test-dsv41-state` | **5/5** |
| `test-dsv41-serve-host` | **19 pass, 5 skip** (24) |
| `test-dsv41-telemetry-host` | **5/5** |
| `test-dsv41-metrics-host` | **1/1** |
| `test-dsv41-prepared-host` | **58/58** |
| `test-dsv41-prepared-admission-host` | **5/5** |
| `test-dsv41-startup-env-host` | **54/54** |
| `test-dsv41-wait-reasons-host` | **4/4** |
| `test-dsv41-round-prof-host` | **10/10** |
| `test-dsv41-stall-host` | **34/34** |
| `test-dsv41-serve-line-host` | **3/3** |
| `test-sessions-writes-host` | **3/3** (after `7b1ac91`) |
| `test-lane-admit-host` | **48/48** |
| `test-lanes-host` | **673/674** (1 skipped) |
| `compile-dsv41-device-host` | **7/7 steps** |
| `test-lane-api-host` | **1186/1188** — 2 `load_ledger_test`; same two on pre-merge tip (1185/1187); pristine upstream 1177/1177 → pre-existing |
| `test-dsv41-cuda-host` | **688/690** — `catalog_test` + `launch_bounds_test`; same two on pristine upstream (687/689); pre-merge tip 686/686 → upstream-introduced |
| Systemd / vision / fleet / dsml / pool tests | 6 OK (3 skipped) / 12 OK / 7 OK / 10 OK / 5 OK; `test_vision_warmup.py` 8 OK; `test_vision_cache.py` 12 OK; `test_vision_load.py` 6 OK; `test_vision_metrics.py` 4 OK; `test_stage_vision_weights.py` 5 OK |

## Build and boot

- `prepare.sh`: **141/141 patches, 0 rejects**; AOT census **158,753 prefill programs
  (130 variants) / 205,470 image programs (131 variants)**; assets 529 MiB;
  "Preparation complete!" in **~33 min**; image identical on both Sparks.
- Boot: server answered after **145 s**; smoke test OK (`391`, 2 tokens);
  memory after load **4.6 GiB head / 4.8 GiB worker**.
- Census gate: `DRY_RUN=1 ./start.sh` → `Ready:`; restart with no config change →
  `Ready:`; recovery boot → `Ready:`; fingerprint stable across three evaluations.

## Live verification

- `/health` → 200 (`status ok`, `vision ok`); `/v1/models` lists `deepseek-v41-flash`.
- Chat completion → 200, exact reply, **82.5 tok/s** decode reported in-response.
- Telemetry contract live: full `session_*`/`spill_*` family + `memory_headroom_bytes`
  5.05 GiB; all failure counters 0; spill budget 256 GiB, disk free 1.40 TB.
- Spill tier (patch `9007`): small session (~1.2k tok) →
  `spill_unwritten_total{reason="below_floor"}=1` (correct, `SESSION_DISK_MIN=8192`),
  `session_resumes_total{tier="ram"}=1`. >8k-token session, 2 turns →
  `spill_persist_parks_total=2`, `spill_entries=2`, `spill_written_total=2`,
  `spill_stored_bytes=66,678,784`, `spill_charged_bytes=57,827,760`,
  **`session_evictions_total=0`** — persist-on-keep mirrors to NVMe.
- Independent post-boot check (Canglong): container Up on `…tp2-7bc1131d96d3`,
  health 200, `session_ram_entries=18`, `session_evictions_total=0`,
  `spill_entries=13`, `spill_persist_parks_total=13`,
  `spill_charged_bytes=1,406,008,120`, `memory_headroom_bytes=3.5 GiB`.

## Performance (caveated)

`llama-benchy` c1, pp8192/tg1024 @ d8192, 3 runs: **tg1024 = 64.65 ± 9.90 tok/s**.
The `pp8192` figure printed (460,862 t/s) is **prefix-cache contamination** (runs 2–3
hit cache; `est_ppt` 33 ms vs `e2e_ttft` 6.15 s ⇒ cold prefill ≈ 1.33k t/s on first
touch). Decode is below the v1.5.2 baseline 76.99 tok/s, but the baseline's depth and
cache conditions were not recorded and drafts were warm — **not a verdict**; a clean
cold-cache A/B is needed.

## Issues

1. **`./start.sh restart` hit `AddressInUse` on rank 1** (`tf-dsv41 follow:
   AddressInUse`, "rank 1 … exited before the server was ready") — the known race the
   restart path does not cool down for (only `sleep 5` between ranks). Recovered via
   `stop.sh` → `sleep 60` → `./start.sh` → LIVE. Not a merge regression; the restart
   path needs a cooldown or a "never use `restart`" doc line.
2. Benchy `pp` number unusable as-is (cache contamination); no clean cold-cache
   prefill A/B against v1.5.2 was attempted.

## Open items

1. Add a cooldown to the `restart` path (or document stop → 60 s → start).
2. Cold-cache A/B protocol if a v1.5.2-vs-v1.6.1 throughput comparison is wanted.
3. The two `load_ledger_test` failures (fork telemetry layer) and the two
   `catalog_test` / `launch_bounds_test` failures (upstream 1.6.0 CUDA patches) remain
   open; neither is a merge regression.
