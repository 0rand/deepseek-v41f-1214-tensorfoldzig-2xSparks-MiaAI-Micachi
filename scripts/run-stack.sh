#!/usr/bin/env bash
# Two-rank DGX Spark serving launcher for DeepSeek-V4.1-Flash-1214 (micachi pack).
#
# Thin and engine-agnostic: it loads config/micachi1214.env, exports the profile, and
# delegates the actual pair lifecycle to the engine lineage's own launcher. Nothing
# here is specific to which TensorFold fork you are running.
#
# usage: ./scripts/run-stack.sh start|stop|restart|status|logs [n]
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_FILE=${ENV_FILE:-$ROOT/config/micachi1214.env}

[[ -f "$ENV_FILE" ]] || {
  echo "missing $ENV_FILE — copy config/micachi1214.env.example and fill in the placeholders" >&2
  exit 2
}

# Fail early and specifically: a missing pack or an unverified worker is the two most
# common reasons a pair boots asymmetrically or not at all.
# shellcheck disable=SC1090
set -a; . "$ENV_FILE"; set +a

for var in MODEL_DIR ENGRAM_DIR ASSETS_DIR WORKER_SSH WORKER_REPO ENGINE_LAUNCHER; do
  [[ -n "${!var:-}" ]] || { echo "$var must be set in $ENV_FILE" >&2; exit 2; }
done
[[ -d "$MODEL_DIR" ]] || { echo "MODEL_DIR not found: $MODEL_DIR" >&2; exit 2; }

for f in rope.bin sigs.json engram-host.bin engram-token-map.bin; do
  [[ -s "$ASSETS_DIR/$f" ]] || {
    echo "missing asset: $ASSETS_DIR/$f  (see README §3 — engram-token-map is per-pack)" >&2
    exit 2
  }
done

# Rank 1 must serve the SAME pack. We have seen a stale WORKER_CONFIG boot a different
# pack on rank 1 than rank 0, which fails obscurely deep inside the load.
if ! ssh -o ConnectTimeout=10 -o BatchMode=yes "$WORKER_SSH" "[ -d '$MODEL_DIR' ]"; then
  echo "MODEL_DIR '$MODEL_DIR' not present on $WORKER_SSH — mirror the pack before booting" >&2
  exit 2
fi

# One signature generator, used locally and remotely, so the two sides cannot drift.
# `du -sk` and `wc -l` are portable across GNU and BSD (unlike `du -sb`); KB plus file
# count is ample to catch a partially copied 200 GB pack without nested-quoting traps.
sig_cmd=$(printf 'echo "$(du -sk %s | cut -f1)/$(find %s -type f | wc -l | tr -d " ")"' \
          "'$MODEL_DIR'" "'$MODEL_DIR'")
head_sig=$(bash -c "$sig_cmd")
worker_sig=$(ssh -o ConnectTimeout=10 "$WORKER_SSH" "$sig_cmd" 2>/dev/null | tail -1)
[[ -n "$worker_sig" && "$worker_sig" == "$head_sig" ]] || {
  echo "pack differs between nodes (head=${head_sig}KB/files worker=${worker_sig}KB/files)" >&2
  echo "both ranks need byte-identical copies — mirror the pack before booting" >&2
  exit 2
}

# Stale Exited containers hold the rank names AND answer `docker logs`, so a new boot
# fails on the name while you read the old container's clean shutdown and chase a ghost.
stale=$(docker ps -aq -f "name=^${CONTAINER_PREFIX:-tensorfold-zig}-r0$" -f status=exited 2>/dev/null || true)
if [[ -n "$stale" ]]; then
  echo "note: removing stale exited rank containers holding the rank names: $stale"
  docker rm $stale >/dev/null 2>&1 || true
fi

echo "[stack] pack=$MODEL_DIR"
echo "[stack] pool=${POOL_TOKENS:-?} ctx=${CONTEXT:-?} slots=${SLOTS:-?} session_tier=${SESSION_DISK_GIB:-?}GiB"

cd "$ROOT"
case "${1:-}" in
  start)   exec bash "$ENGINE_LAUNCHER" start ;;
  restart) exec bash "$ENGINE_LAUNCHER" restart ;;
  stop)    exec bash "$ENGINE_LAUNCHER" stop ;;
  status)  exec bash "$ENGINE_LAUNCHER" status ;;
  logs)    shift; exec bash "$ENGINE_LAUNCHER" logs "$@" ;;
  *) echo "usage: ${0##*/} start|stop|restart|status|logs [0|1]" >&2; exit 2 ;;
esac
