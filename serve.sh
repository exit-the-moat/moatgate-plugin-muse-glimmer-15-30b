#!/bin/bash
set -euo pipefail

# Unified launcher for Muse-Glimmer-1.5-30B (NVFP4 target + BF8 DFlash2 drafter, 100% on-card loop).
# Supports 1card and 2card (4-link 2-cable or 1-cable) topologies.
# Runs natively inside the Moatgate TT container or via sibling podman on bare-metal hosts.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN_CONTAINER=0
if [[ -f /run/.containerenv || -f /.dockerenv ]]; then
  IN_CONTAINER=1
fi

CARDS="${MOATGATE_CARDS:-${TT_VISIBLE_DEVICES:-0,1}}"
PORT="${MOATGATE_BACKEND_PORT:-8092}"
IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
CNAME="moatgate-muse15-${PORT}"

IFS=',' read -r -a RAW_CARDS <<< "$CARDS"
CARD_ARR=()
for c in "${RAW_CARDS[@]}"; do
  c_trim="${c// /}"
  [[ -n "$c_trim" ]] && CARD_ARR+=("$c_trim")
done
NCARDS="${#CARD_ARR[@]}"

if [[ "$NCARDS" -ne 1 && "$NCARDS" -ne 2 ]]; then
  echo "Muse-Glimmer-1.5-30B supports 1 or 2 Blackhole cards (got $NCARDS in CARDS='$CARDS')" >&2
  exit 2
fi

MGD_PATH="${MUSE_MGD_PATH:-${TT_MESH_GRAPH_DESC_PATH:-}}"
if [[ "$NCARDS" -eq 2 && -z "$MGD_PATH" ]]; then
  # Dynamically select 2-cable (4-link) vs 1-cable (2-link) MGD based on actual pair link count.
  PAIR_LINKS=""
  if [[ -n "${MUSE_PAIR_LINKS:-}" && "${MUSE_PAIR_LINKS}" =~ ^[0-9]+$ ]]; then
    PAIR_LINKS="${MUSE_PAIR_LINKS}"
  elif [[ -n "${MUSE_CABLES:-}" && "${MUSE_CABLES}" =~ ^[0-9]+$ ]]; then
    PAIR_LINKS=$(( MUSE_CABLES * 2 ))
  elif [[ -n "${MOATGATE_CARD_LINKS:-}" ]]; then
    PAIR_LINKS="$(python3 - "${CARD_ARR[0]}" "${CARD_ARR[1]}" "${MOATGATE_CARD_LINKS}" <<'PY' 2>/dev/null || true
import sys
c0, c1, spec = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3].strip()
low = spec.lower()
if low in ("ring", "pair", "pairs", "auto"):
    print(2)
    raise SystemExit(0)
target = {c0, c1}
total = 0
for tok in spec.split(","):
    t = tok.strip()
    if not t or "-" not in t:
        continue
    mult = 2
    for sep in (":", "="):
        if sep in t:
            t, suf = t.split(sep, 1)
            suf = suf.strip().lower()
            if suf.endswith("c") and suf[:-1].isdigit():
                mult = int(suf[:-1]) * 2
            elif suf.isdigit():
                mult = int(suf)
            break
    a_s, b_s = t.split("-", 1)
    try:
        if {int(a_s.strip()), int(b_s.strip())} == target:
            total += mult
    except ValueError:
        pass
if total > 0:
    print(total)
PY
)"
  fi
  if [[ -z "$PAIR_LINKS" ]] && command -v tt-smi >/dev/null 2>&1; then
    PAIR_LINKS="$(tt-smi -s 2>/dev/null | python3 - "${CARD_ARR[0]}" "${CARD_ARR[1]}" <<'PY' 2>/dev/null || true
import json, sys
c0, c1 = int(sys.argv[1]), int(sys.argv[2])
try:
    data = json.load(sys.stdin)
except Exception:
    raise SystemExit(0)
conns = data.get("eth_connections") or data.get("connections") or []
target = {c0, c1}
total = 0
for item in conns if isinstance(conns, list) else []:
    if isinstance(item, dict):
        a = item.get("chip_a", item.get("src_chip", item.get("a")))
        b = item.get("chip_b", item.get("dst_chip", item.get("b")))
        try:
            if {int(a), int(b)} == target:
                total += int(item.get("links", item.get("channels", 1)))
        except (TypeError, ValueError):
            pass
    elif isinstance(item, (list, tuple)) and len(item) >= 2:
        try:
            if {int(item[0]), int(item[1])} == target:
                total += 1
        except (TypeError, ValueError):
            pass
if total > 0:
    print(total)
PY
)"
  fi
  if [[ -n "$PAIR_LINKS" && "$PAIR_LINKS" -ge 4 && -f "${SCRIPT_DIR}/mgd/mgd_1x2_2cable.textproto" ]]; then
    MGD_PATH="${SCRIPT_DIR}/mgd/mgd_1x2_2cable.textproto"
  elif [[ -f "${SCRIPT_DIR}/mgd/mgd_1x2_1cable.textproto" ]]; then
    MGD_PATH="${SCRIPT_DIR}/mgd/mgd_1x2_1cable.textproto"
  fi
fi

KV_MODE="${MUSE_KV_MODE:-bf4}"
ONCARD_LOOP="${MUSE_ONCARD_LOOP:-1}"
FAST_EXP="${MUSE_V4_FAST_EXP:-1}"
if [[ "$NCARDS" -eq 2 ]]; then
  MAX_STREAMS="${MUSE_MAX_STREAMS:-16}"
else
  MAX_STREAMS="${MUSE_MAX_STREAMS:-8}"
fi
MAX_CTX="${SERVE_MAX_CTX:-auto}"
DRAM_HEADROOM_GB="${SERVE_DRAM_HEADROOM_GB:-3.5}"
MAX_ONCARD_TRACES="${MUSE_MAX_ONCARD_TRACES:-8}"
LIGHTNING_INDEXER="${MUSE_LIGHTNING_INDEXER:-0}"
SPARSE_PREFILL="${MUSE_SPARSE_PREFILL:-0}"
INDEXER_ADAPTIVE_K="${MUSE_INDEXER_ADAPTIVE_K:-1}"
INDEXER_TOPK="${MUSE_INDEXER_TOPK:-128}"
INDEXER_TOPK_LONG="${MUSE_INDEXER_TOPK_LONG:-256}"
INDEXER_LONG_CTX="${MUSE_INDEXER_LONG_CTX:-196608}"
INDEXER_MIN_CTX="${MUSE_INDEXER_MIN_CTX:-16384}"
INDEXER_REFRESH="${MUSE_INDEXER_REFRESH:-1}"
SPARSE_PREFILL_GROUP="${MUSE_SPARSE_PREFILL_GROUP:-1}"

# Resolve Target NVFP4, Assistant BF16, and optional Lightning Indexer NVFP4 directories from MOATGATE_MODEL_PATHS first.
TARGET_DIR=""
DF2_DIR=""
INDEXER_DIR="${MUSE_INDEXER_DIR:-}"
if [[ -n "${MOATGATE_MODEL_PATHS:-}" ]]; then
  IFS=':' read -r -a MPATHS <<< "$MOATGATE_MODEL_PATHS"
  for p in "${MPATHS[@]}"; do
    [[ -d "$p" ]] || continue
    low="${p,,}"
    if [[ -f "$p/lightning_indexer_nvfp4.safetensors" || "$low" == *"lightning_indexer"* || "$low" == *"lightning-indexer"* ]]; then
      INDEXER_DIR="$p"
    elif [[ "$low" == *"assistant"* || "$low" == *"dflash"* ]]; then
      DF2_DIR="$p"
    elif [[ -f "$p/config.json" ]]; then
      TARGET_DIR="$p"
    fi
  done
fi

if [[ -z "$TARGET_DIR" ]]; then
  for cand in \
    "${MOATGATE_WEIGHTS_DIR:-}" \
    "${MUSE_MODEL_DIR:-}" \
    "${MOATGATE_MODELS_DIR:-/mnt/nvme/moatgate/data/models/hf}/meta-models/Muse-Glimmer-1.5-30B-NVFP4@main"; do
    if [[ -n "$cand" && -f "$cand/config.json" ]]; then
      TARGET_DIR="$cand"
      break
    fi
  done
fi
if [[ -z "$DF2_DIR" ]]; then
  for cand in \
    "${MUSE_DF2_DIR:-}" \
    "${MOATGATE_MODELS_DIR:-/mnt/nvme/moatgate/data/models/hf}/meta-models/Muse-Glimmer-1.5-30B-assistant@main"; do
    if [[ -n "$cand" && -f "$cand/model.safetensors" ]]; then
      DF2_DIR="$cand"
      break
    fi
  done
fi

if [[ ! -f "${TARGET_DIR}/config.json" ]]; then
  echo "Muse-Glimmer-1.5-30B NVFP4 model directory not found: ${TARGET_DIR:-unset}" >&2
  exit 3
fi
if [[ ! -f "${DF2_DIR}/model.safetensors" ]]; then
  echo "Muse-Glimmer-1.5-30B assistant draft model not found: ${DF2_DIR:-unset}" >&2
  exit 3
fi

DEFAULT_CACHE_DIR="${HOME:-/tmp}/.cache/moatgate/muse15"
if [[ -d /mnt/nvme/muse15-cache ]]; then
  DEFAULT_CACHE_DIR="/mnt/nvme/muse15-cache"
fi
CACHE_DIR="${MUSE_CACHE_DIR:-${MOATGATE_CACHE_DIR:-${DEFAULT_CACHE_DIR}}}"
mkdir -p "$CACHE_DIR"
if [[ -z "$INDEXER_DIR" && -f "${CACHE_DIR}/lightning_indexer_nvfp4/lightning_indexer_nvfp4.safetensors" ]]; then
  INDEXER_DIR="${CACHE_DIR}/lightning_indexer_nvfp4"
fi

PY_INNER="
import os, signal, sys
for p in (os.environ.get('MUSE_CODE_DIR', ''), os.environ.get('ADAPTER_DIR', ''), '/opt/muse15'):
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
import serve_muse as s

def _stop(signum, frame):
    br = getattr(s, 'BRIDGE', None)
    if br is not None:
        br.stop()
    else:
        req_stop = getattr(s, 'REQUEST_STOP', None)
        if req_stop is not None:
            req_stop.set()
        raise SystemExit(128 + signum)

signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
s.main()
print('muse-glimmer-15-30b: mesh closed', flush=True)
"

# ------------------------------------------------------------------ In-container native path
if [[ "$IN_CONTAINER" -eq 1 ]]; then
  CODE_DIR="${MUSE_CODE_DIR:-${SCRIPT_DIR}/engine}"
  TT_HOME="${TT_METAL_HOME:-/home/container_app_user/tt-metal}"

  CHILD_PID=""
  CHILD_RC=1
  STOP_SIGNALLED=0
  CLEANED=0
  on_signal_container() {
    STOP_SIGNALLED=1
    cleanup_container 0
    exit "$CHILD_RC"
  }
  cleanup_container() {
    local exit_rc="${1:-$?}"
    [[ "$CLEANED" -eq 1 ]] && return
    CLEANED=1
    trap - TERM INT EXIT
    local clean=0
    if [[ "$STOP_SIGNALLED" -eq 1 ]]; then
      if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        CHILD_RC=0
        wait "$CHILD_PID" 2>/dev/null || CHILD_RC=$?
        [[ "$CHILD_RC" -eq 0 ]] && clean=1
      elif [[ "$CHILD_RC" -eq 0 ]]; then
        clean=1
      fi
    elif [[ "$exit_rc" -eq 0 && "$CHILD_RC" -eq 0 ]]; then
      clean=1
    fi
    [[ "$clean" -eq 1 ]] && echo "MOATGATE_CLOSED"
  }
  trap on_signal_container TERM INT
  trap 'cleanup_container $?' EXIT

  unset LD_LIBRARY_PATH || true
  if [[ -f "${TT_HOME}/python_env/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${TT_HOME}/python_env/bin/activate"
  fi

  export MUSE_CODE_DIR="${CODE_DIR}"
  export ADAPTER_DIR="${SCRIPT_DIR}/adapter"
  export MUSE_MODEL_DIR="${TARGET_DIR}"
  export MUSE_DF2_DIR="${DF2_DIR}"
  export MUSE_CACHE_DIR="${CACHE_DIR}"
  export MOATGATE_CACHE_DIR="${CACHE_DIR}"
  export MUSE_ND="${NCARDS}"
  export MUSE_KV_MODE="${KV_MODE}"
  export MUSE_ONCARD_LOOP="${ONCARD_LOOP}"
  export MUSE_V4_FAST_EXP="${FAST_EXP}"
  export MUSE_MAX_STREAMS="${MAX_STREAMS}"
  export MUSE_MAX_ONCARD_TRACES="${MAX_ONCARD_TRACES}"
  export MUSE_LIGHTNING_INDEXER="${LIGHTNING_INDEXER}"
  export MUSE_SPARSE_PREFILL="${SPARSE_PREFILL}"
  export MUSE_INDEXER_ADAPTIVE_K="${INDEXER_ADAPTIVE_K}"
  export MUSE_INDEXER_TOPK="${INDEXER_TOPK}"
  export MUSE_INDEXER_TOPK_LONG="${INDEXER_TOPK_LONG}"
  export MUSE_INDEXER_LONG_CTX="${INDEXER_LONG_CTX}"
  export MUSE_INDEXER_MIN_CTX="${INDEXER_MIN_CTX}"
  export MUSE_INDEXER_REFRESH="${INDEXER_REFRESH}"
  export MUSE_SPARSE_PREFILL_GROUP="${SPARSE_PREFILL_GROUP}"
  if [[ -n "$INDEXER_DIR" && -d "$INDEXER_DIR" ]]; then
    export MUSE_INDEXER_DIR="${INDEXER_DIR}"
  fi
  if [[ -n "$MGD_PATH" ]]; then
    export MUSE_MGD_PATH="$MGD_PATH"
    export TT_MESH_GRAPH_DESC_PATH="$MGD_PATH"
  fi
  export SERVE_MODEL_ID="muse-glimmer-15-30b"
  export SERVE_TOK_PATH="${TARGET_DIR}/tokenizer.json"
  export SERVE_CHAT_TEMPLATE="${TARGET_DIR}/chat_template.jinja"
  export SERVE_HOST="127.0.0.1"
  export SERVE_PORT="${PORT}"
  export SERVE_MAX_CTX="${MAX_CTX}"
  export SERVE_DRAM_HEADROOM_GB="${DRAM_HEADROOM_GB}"
  export TT_LOGGER_LEVEL="${TT_LOGGER_LEVEL:-Error}"
  export TT_METAL_HOME="${TT_HOME}"
  export TT_METAL_CACHE="${CACHE_DIR}/ttjit_muse15_${CARDS//,/_}"
  export TT_METAL_LOGS_PATH="${CACHE_DIR}/ttlogs_muse15_${PORT}"
  export TT_METAL_INSPECTOR=0
  export PYTHONPATH="${TT_HOME}:${TT_HOME}/ttnn:${CODE_DIR}:${SCRIPT_DIR}/adapter"
  export PYTHONDONTWRITEBYTECODE=1
  export ARCH_NAME=blackhole
  export TT_VISIBLE_DEVICES="${CARDS}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
  export OMP_WAIT_POLICY=PASSIVE

  mkdir -p "$TT_METAL_CACHE" "$TT_METAL_LOGS_PATH"
  python3 -u -c "$PY_INNER" &
  CHILD_PID=$!
  CHILD_RC=0
  wait "$CHILD_PID" || CHILD_RC=$?
  CHILD_PID=""
  exit "$CHILD_RC"
fi

# ------------------------------------------------------------------ Host bare-metal sibling podman path
CODE_HOST="${MUSE_CODE_DIR:-${SCRIPT_DIR}/engine}"
TT_HOME_HOST="${TT_METAL_HOME:-/home/container_app_user/tt-metal}"
ACQUIRED_LOCKS=()
POD_PID=""
POD_RC=1
STOP_SIGNALLED=0
CLEANED=0

on_signal() {
  STOP_SIGNALLED=1
  cleanup 0
  exit "$POD_RC"
}

cleanup() {
  local exit_rc="${1:-$?}"
  [[ "$CLEANED" -eq 1 ]] && return
  CLEANED=1
  trap - TERM INT EXIT
  local clean=0
  if [[ "$STOP_SIGNALLED" -eq 1 ]]; then
    echo "Closing muse-glimmer-15-30b container ${CNAME}..."
    podman stop -t 20 "$CNAME" >/dev/null 2>&1 || true
    if [[ -n "$POD_PID" ]]; then
      POD_RC=0
      wait "$POD_PID" 2>/dev/null || POD_RC=$?
      [[ "$POD_RC" -eq 0 ]] && clean=1
    elif [[ "$POD_RC" -eq 0 ]]; then
      clean=1
    fi
  elif [[ "$exit_rc" -eq 0 && "$POD_RC" -eq 0 ]]; then
    clean=1
  fi
  podman rm -f "$CNAME" >/dev/null 2>&1 || true
  for lk in "${ACQUIRED_LOCKS[@]}"; do
    rm -f "$lk/owner" 2>/dev/null || true
    rmdir "$lk" 2>/dev/null || true
  done
  [[ "$clean" -eq 1 ]] && echo "MOATGATE_CLOSED"
}
trap on_signal TERM INT
trap 'cleanup $?' EXIT

LOCK_DIR="${MOATGATE_LOCK_DIR:-/var/run/moatgate}"
mkdir -p "$LOCK_DIR"
for c in "${CARD_ARR[@]}"; do
  lk="${LOCK_DIR}/card${c}.lock"
  if ! mkdir "$lk" 2>/dev/null; then
    echo "LOCK_BUSY $lk: $(cat "$lk/owner" 2>/dev/null || echo unknown)" >&2
    exit 98
  fi
  printf 'moatgate-muse15 cards=%s port=%s kv_mode=%s %s\n' \
    "$CARDS" "$PORT" "$KV_MODE" "$(date -Iseconds)" > "$lk/owner"
  ACQUIRED_LOCKS+=("$lk")
done

podman rm -f "$CNAME" >/dev/null 2>&1 || true

EXTRA_POD_ARGS=()
if [[ -n "$MGD_PATH" && -f "$MGD_PATH" ]]; then
  MGD_CONT="/opt/muse15/$(basename "$MGD_PATH")"
  EXTRA_POD_ARGS+=(-v "${MGD_PATH}:${MGD_CONT}:ro" -e "MUSE_MGD_PATH=${MGD_CONT}" -e "TT_MESH_GRAPH_DESC_PATH=${MGD_CONT}")
fi
if [[ -n "$INDEXER_DIR" && -d "$INDEXER_DIR" ]]; then
  EXTRA_POD_ARGS+=(-v "${INDEXER_DIR}:/models/muse15_indexer:ro" -e "MUSE_INDEXER_DIR=/models/muse15_indexer")
fi

podman run --rm --name "$CNAME" --network=host \
  --ulimit memlock=-1:-1 --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v "${CODE_HOST}:/opt/muse15" \
  -v "${SCRIPT_DIR}/adapter/serve_muse.py:/opt/muse15/serve_muse.py:ro" \
  -v "${SCRIPT_DIR}/mgd:/opt/muse15/mgd:ro" \
  -v "${CACHE_DIR}:/cache/muse15" \
  -v "${TARGET_DIR}:/models/muse15:ro" \
  -v "${DF2_DIR}:/models/muse15_df2:ro" \
  "${EXTRA_POD_ARGS[@]}" \
  -e "MUSE_CODE_DIR=/opt/muse15" \
  -e "ADAPTER_DIR=/opt/muse15" \
  -e "MUSE_MODEL_DIR=/models/muse15" \
  -e "MUSE_DF2_DIR=/models/muse15_df2" \
  -e "MUSE_CACHE_DIR=/cache/muse15" \
  -e "MOATGATE_CACHE_DIR=/cache/muse15" \
  -e "MUSE_ND=${NCARDS}" \
  -e "MUSE_KV_MODE=${KV_MODE}" \
  -e "MUSE_ONCARD_LOOP=${ONCARD_LOOP}" \
  -e "MUSE_V4_FAST_EXP=${FAST_EXP}" \
  -e "MUSE_MAX_STREAMS=${MAX_STREAMS}" \
  -e "MUSE_MAX_ONCARD_TRACES=${MAX_ONCARD_TRACES}" \
  -e "MUSE_LIGHTNING_INDEXER=${LIGHTNING_INDEXER}" \
  -e "MUSE_SPARSE_PREFILL=${SPARSE_PREFILL}" \
  -e "MUSE_INDEXER_ADAPTIVE_K=${INDEXER_ADAPTIVE_K}" \
  -e "MUSE_INDEXER_TOPK=${INDEXER_TOPK}" \
  -e "MUSE_INDEXER_TOPK_LONG=${INDEXER_TOPK_LONG}" \
  -e "MUSE_INDEXER_LONG_CTX=${INDEXER_LONG_CTX}" \
  -e "MUSE_INDEXER_MIN_CTX=${INDEXER_MIN_CTX}" \
  -e "MUSE_INDEXER_REFRESH=${INDEXER_REFRESH}" \
  -e "MUSE_SPARSE_PREFILL_GROUP=${SPARSE_PREFILL_GROUP}" \
  -e "SERVE_MODEL_ID=muse-glimmer-15-30b" \
  -e "SERVE_TOK_PATH=/models/muse15/tokenizer.json" \
  -e "SERVE_CHAT_TEMPLATE=/models/muse15/chat_template.jinja" \
  -e "SERVE_HOST=127.0.0.1" \
  -e "SERVE_PORT=${PORT}" \
  -e "SERVE_MAX_CTX=${MAX_CTX}" \
  -e "SERVE_DRAM_HEADROOM_GB=${DRAM_HEADROOM_GB}" \
  -e "TT_LOGGER_LEVEL=Error" \
  -e "TT_METAL_HOME=${TT_HOME_HOST}" \
  -e "TT_METAL_CACHE=/cache/muse15/ttjit_muse15_${CARDS//,/_}" \
  -e "TT_METAL_LOGS_PATH=/cache/muse15/ttlogs_muse15_${PORT}" \
  -e "TT_METAL_INSPECTOR=0" \
  -e "PYTHONPATH=${TT_HOME_HOST}:${TT_HOME_HOST}/ttnn:/opt/muse15" \
  -e "PYTHONDONTWRITEBYTECODE=1" \
  -e "ARCH_NAME=blackhole" \
  -e "TT_VISIBLE_DEVICES=${CARDS}" \
  -e "OMP_NUM_THREADS=2" \
  -e "OMP_WAIT_POLICY=PASSIVE" \
  -e "SERVE_PY_INNER=${PY_INNER}" \
  -w /opt/muse15 --user root --entrypoint bash "$IMG" -c \
  "unset LD_LIBRARY_PATH; source /home/container_app_user/tt-metal/python_env/bin/activate; exec python3 -u -c \"\$SERVE_PY_INNER\"" &

POD_PID=$!
POD_RC=0
wait "$POD_PID" || POD_RC=$?
POD_PID=""
exit "$POD_RC"
