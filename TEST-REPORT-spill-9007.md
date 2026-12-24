# Test report — custom SSD spill service (patch `9007`)

> **Branch note (2026-12-24):** the branch tip has since moved to the v1.6.1 merge
> (`2d5d61c`, 141 patches). This report describes the `44adddd` (v1.5.2 + 9007, 124-patch)
> build it measured; the numbers below are that build's numbers.

**Stack:** `dsv41-1214-micachi-spill`, branch `main-0rand-custom`, commit `44adddd`
**Base:** v1.5.2 (`192a23e`, 123 patches) + `9007` = **124 patches**
**Image:** `tensorfold-dsv41:dsv41-mul1-tp2-d54d8a739103`
**Engine:** ashhart/TensorFold @ `83b5b7f18657`
**Date:** 2026-12-22
**Hardware:** 2× DGX Spark (GB10), head + worker over RoCE

## Why

The native session disk tier churned the NVMe without ever restoring the session that
mattered. Measured on the working stack before the change:

```
spill_entries              395
spill_charged_bytes   137,134,262,024   (127.7 GiB of the 128 GiB budget)
spill_written_bytes_total 268,851,400,704  (250 GiB written lifetime)
```

The tier is write-through-on-eviction with LRU trim: a session from hours ago is evicted
from the 256 MiB RAM tier, parked, then trimmed as the oldest — exactly the entry you
want back. `delta` and `min_tokens` did not change that; the churn is entry-count
driven, not byte driven.

## The finding that reframed it: `SESSION_RAM_MIB`, not the disk

The disk tier was the wrong suspect. The same boot, read from the metrics:

```
kv_pool_capacity_tokens    8,388,608
kv_pool_promised_tokens      525,056   ← 6.3 % — the pool is 94 % EMPTY

session_bounded_bytes    263,750,256   ← 251.5 MiB of a 256 MiB budget — 98 % FULL
session_ram_entries               21
session_evictions_total          217
```

**The KV pool is not the session cache — `SESSION_RAM_MIB` is.** Bounded snapshots cost
~12.5 MiB each, so the stock 256 MiB tier holds ~21 entries and a 400k-token conversation
is one of them. 217 evictions is a 21-slot cache thrashing, and each eviction is a full
NVMe write — that is where the 250 GiB of churn came from.

We grew the pool 2M → 4M → 8M over three releases and never moved this default, so the
memory that should have gone to the tier went to a pool that sat 94 % idle. The fix is a
reallocation: `SESSION_RAM_MIB` 256 → **2048** (~21 → ~160 entries) and
`POOL_TOKENS` 8,388,608 → **6,230,016**, which freed enough that headroom after boot went
from ~1.5 GiB to ~5.0 GiB per Spark. **Both numbers improved.** The spill service below
then makes the eviction path rare instead of constant.

## What `9007` does

| piece | behaviour |
|---|---|
| **P4 persist-on-keep** | `Store.persist(id)` mirrors a published entry to NVMe **without** `leaveRam` and without `evictions++`. Hooked in `store_ram.save` before `trimRam`, so a later eviction of a mirrored entry takes the existing fast path and writes nothing. Dedup is a touch. Whole-state only; old delta chains stay readable |
| **P1 highwater pre-park** | `Store.persistPass()` — past `SESSION_HIGHWATER × ram_bytes`, mirrors the LRU tail until unpersisted bounded ≤ (1−hw)×ram. Never evicts |
| **P2 min_free floor** | `Disk.trimForFree` — statfs before every persist; trims LRU (refs==0), then refuses `no_space` |
| **P5 shutdown flush** | new lockstep op `op_sess_flush=61`, `Sess.flush` vtable, `Sessions.flushShutdown/flushNow`, wired into `Served.close` **before** `f.stop()` so both ranks flush. Deadline `SESSION_FLUSH_S` |
| **P6 keep_builds** | `Disk.pruneBuilds` at open — other compat dirs by mtime, newest N kept; each rank deletes only its own `rankN` subdir |
| **P10 counters** | `spill_unwritten_total{reason}`, `spill_trim_total{reason}`, `spill_persist_parks_total`, `spill_highwater_parks_total`, `spill_delta_parks_total`, `spill_shutdown_parked_total`, `spill_shutdown_unflushed_total` |
| **P11 INFLIGHT** | per-save-pass queued-charge cap → `deferred` |

**Env tuple moved `{125, 76, 45, 56}` → `{126, 78, 48, 56}`** — six new rules
(`TF_DSV41_SESSION_PERSIST/_HIGHWATER/_MIN_FREE_GIB/_KEEP_BUILDS/_FLUSH_S/_INFLIGHT_GIB`).

## Offline verification (engine never touched)

| check | result |
|---|---|
| reference tree = TF_REF + all 123 patches replayed | clean |
| `zig build test-sessions` (Linux, capped container) | **63/63 pass**, incl. 4 new `persist_test.zig` tests |
| `zig build test-dsv41-serve-host` | pass (19/24, 5 skipped) |
| `zig build compile-dsv41-device-host` (x86_64 cross) | exit 0 |
| clean-room: fresh clone + 0001..9006 + 9007 | all apply clean |

## Live test

Config: `POOL_TOKENS=6230016 KV_SPLIT=1 RAM_MIB=2048 DISK=1 DISK_GIB=256 DISK_MIN=8192
DELTA=0 PERSIST=1 HIGHWATER=0.70 MIN_FREE_GIB=50 INFLIGHT_GIB=4 KEEP_BUILDS=1 FLUSH_S=20
SKIP_COVERED=1`.

**Build** — `prepare.sh` complete: 124 patches applied clean, image built, assets
129/129 (0 failed, reused from the shared cache), LIVE on :8100, health 200.

**P4 persist-on-keep** — one 15,283-token request:

```
spill_entries                  1
spill_persist_parks_total      1
session_evictions_total        0      ← the entry stayed in RAM
spill_charged_bytes    24,590,104
```

**Append** — a 3-turn conversation: entries 4→5→6→7, each mirrored, evictions stay 0.

**RAM resume** — turn 2/3: **0.6 s** vs 6.4 s cold prefill (18k tokens).

**Restart** — stop: 7 entries, 213.8 MB on disk; the shutdown flush had nothing to do
because persist-on-keep had already mirrored everything. Start:

```
sessions: reconciled 7 saved conversations from NVMe
```

**NVMe resume — the thing the native tier never gave us.** Same conversation, RAM empty:

```
sessions: slot 0 resumed 18048 of 18055 prompt tokens from NVMe
sessions: slot 0 resumed 18064 of 18073 prompt tokens from NVMe
sessions: slot 0 resumed 18080 of 18091 prompt tokens from NVMe

session_resumes_total{tier="nvme"}   3
spill_loaded_total                   3
spill_loaded_bytes_total     96,952,320
spill_written_total                  0     ← no re-writes
session_evictions_total              0
```

**0.5 s per turn after a full restart, zero re-writes.**

## Not exercised (honest limits)

- **`highwater`** — the tier never approached 2 GiB (7 entries × ~28 MB).
- **The eviction path and `trimDisk`** — no evictions occurred, so LRU trim is untested
  under this build.
- **The shutdown flush under load** — the counter stayed 0 (correct: nothing
  unmirrored), but the flush itself was not proven with unmirrored entries.
- **`min_free` is per-rank local statfs**, not the spec's worst-rank gather. Divergence
  is safe (restore is lockstep-agreed; worst case a wasted prefill) but flag it for
  production.

## Where it lives

| | |
|---|---|
| Branch | `main-0rand-custom` |
| GitHub | `0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` |
| Patch | `zig/patches-upstream/9007-ssd-spill-service-persist-mirror-and-shutdown-flush.patch` |
| Sample config | `config/micachi1214-spill-service.env.example` |

The two stacks share container name, port, weights, assets and sessions dir — they
**cannot run at the same time**. The only isolation is `STATE_DIR` (the `prepared`
marker). A swap is `./stop.sh` → wait ~60 s (the `AddressInUse` race) → `./start.sh` in
the other repo.
