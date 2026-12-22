#!/usr/bin/env bash
# train_8x.sh - orchestrate dsv41-train across an 8-node or 4-node DGX Spark cluster (run on rank 0).
# Refuses to start if any live container or bare-metal GPU workload exists on any rank.
# Copy cluster.env.example to cluster.env (gitignored) to configure your node IPs and SSH user.
#
# Usage:
#   scripts/train_8x.sh status
#   scripts/train_8x.sh gate0 [--skip-load]
#   scripts/train_8x.sh gate1 --tokens-jsonl /runs/val.tokens.jsonl [options...]
#   scripts/train_8x.sh gate2 [options...]
#   scripts/train_8x.sh gate3 [--seq-len 243042] [options...]
#   scripts/train_8x.sh train --output-dir /runs/run1 --train-tokens-jsonl /runs/train.tokens.jsonl [options...]
#   scripts/train_8x.sh stop
#   scripts/train_8x.sh logs [rank]
set -euo pipefail

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
CLUSTER_ENV=${CLUSTER_ENV:-$REPO_DIR/cluster.env}
if [ -f "$CLUSTER_ENV" ]; then
  # shellcheck source=/dev/null
  source "$CLUSTER_ENV"
fi

# Default RFC5737 documentation placeholders; override ALL, NODE_NUM, MASTER_ADDR, SSH_USER in cluster.env.
if [ -z "${ALL+x}" ] || [ "${#ALL[@]}" -eq 0 ]; then
  ALL=(
    192.0.2.1  # rank 0 (head)
    192.0.2.2  # rank 1
    192.0.2.3  # rank 2
    192.0.2.4  # rank 3
    192.0.2.5  # rank 4
    192.0.2.6  # rank 5
    192.0.2.7  # rank 6
    192.0.2.8  # rank 7
  )
fi
# Spark fabric node number per rank (verifies dual-rail RoCE v2 GID 3: 10.30.0.N / 10.30.1.N).
if [ -z "${NODE_NUM+x}" ] || [ "${#NODE_NUM[@]}" -eq 0 ]; then
  NODE_NUM=(1 2 3 4 5 6 7 8)
fi

SSH_USER=${SSH_USER:-admin}
WORLD_SIZE=${WORLD_SIZE:-8}
MASTER_ADDR=${MASTER_ADDR:-10.30.0.${NODE_NUM[0]}}
MASTER_PORT=${MASTER_PORT:-29500}
NAME=${NAME:-dsv41-train}
IMAGE=${IMAGE:-spark-ds41f:1214}
MODEL_DIR=${MODEL_DIR:-/var/tmp/models/DeepSeek-V4.1-Flash-1214}
RUNS_DIR=${RUNS_DIR:-$HOME/dsv41-train-runs}
CACHE_DIR=${CACHE_DIR:-$HOME/dsv41-train-cache-1214}
SSH_CTL="/tmp/dsv41-ssh-%r@%h:%p"
SSH_OPTS="-n -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 -o ControlMaster=auto -o ControlPersist=120 -o ControlPath=$SSH_CTL"
POLL_INTERVAL_S=${POLL_INTERVAL_S:-6}
MAX_UNREACHABLE_POLLS=${MAX_UNREACHABLE_POLLS:-5}
PROBE_TIMEOUT_S=${PROBE_TIMEOUT_S:-20}
STOP_TIMEOUT_S=${STOP_TIMEOUT_S:-45}

validate_world_size() {
  case "$WORLD_SIZE" in
    1|2|4|8) ;;
    *) echo "WORLD_SIZE must be 1, 2, 4, or 8 (got $WORLD_SIZE)" >&2; exit 2 ;;
  esac
  if [ "${#ALL[@]}" -lt "$WORLD_SIZE" ] || [ "${#NODE_NUM[@]}" -lt "$WORLD_SIZE" ]; then
    echo "ALL (${#ALL[@]}) and NODE_NUM (${#NODE_NUM[@]}) must each have >= WORLD_SIZE ($WORLD_SIZE) entries" >&2
    exit 2
  fi
  if [ "${DSV41_RING_EXCHANGE:-0}" = "1" ] && [ "$WORLD_SIZE" -ne 4 ]; then
    echo "DSV41_RING_EXCHANGE=1 requires WORLD_SIZE=4 (got $WORLD_SIZE)" >&2
    exit 2
  fi
}

require_head_host() {
  local ips
  ips=$(ip -4 -o addr show 2>/dev/null | awk '{print $4}' | cut -d/ -f1 || true)
  if ! echo "$ips" | grep -Fxq "${ALL[0]}" && ! echo "$ips" | grep -Fxq "$MASTER_ADDR"; then
    echo "run this script on rank 0 head (${ALL[0]} / $MASTER_ADDR); configure cluster.env if needed" >&2
    exit 2
  fi
}

require_repo_dir() {
  if [ "$REPO_DIR" != "$HOME/dsv41-train" ]; then
    echo "run from \$HOME/dsv41-train (got $REPO_DIR)" >&2
    exit 2
  fi
}

on() {
  local r=$1
  shift
  if [ "$r" -eq 0 ]; then
    bash -c "$*"
  else
    ssh $SSH_OPTS "${SSH_USER}@${ALL[$r]}" "$*"
  fi
}

on_timeout() {
  local sec=$1
  local r=$2
  shift 2
  if command -v timeout >/dev/null 2>&1; then
    if [ "$r" -eq 0 ]; then
      timeout -k 5 "$sec" bash -c "$*"
    else
      timeout -k 5 "$sec" ssh $SSH_OPTS "${SSH_USER}@${ALL[$r]}" "$*"
    fi
  else
    on "$r" "$*"
  fi
}

stop_all() {
  local r name_q rc=0 pids=()
  local tmp_dir
  tmp_dir=$(mktemp -d)
  printf -v name_q '%q' "$NAME"
  for r in $(seq 0 $((WORLD_SIZE - 1))); do
    (
      out=$(on_timeout "$STOP_TIMEOUT_S" "$r" "docker stop -t 15 $name_q >/dev/null 2>&1 || true; docker rm -f $name_q >/dev/null 2>&1 || true; names=\$(docker ps -a --format '{{.Names}}' 2>/dev/null) || { echo docker_error; exit 0; }; if printf '%s\n' \"\$names\" | grep -Fxq $name_q; then echo 'still there'; else echo stopped; fi" 2>/dev/null || true)
      printf '%s\n' "${out:-unreachable}" > "$tmp_dir/$r"
    ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || true; done
  for r in $(seq 0 $((WORLD_SIZE - 1))); do
    local out
    out=$(cat "$tmp_dir/$r" 2>/dev/null || echo unreachable)
    echo "rank $r ${ALL[$r]}: $out"
    if [ "$out" != "stopped" ]; then rc=1; fi
  done
  rm -rf "$tmp_dir"
  return "$rc"
}

preflight() {
  local r name_q img_q model_q c avail g want n gpu_list gpu_procs
  printf -v name_q '%q' "$NAME"
  printf -v img_q '%q' "$IMAGE"
  printf -v model_q '%q' "$MODEL_DIR"

  for r in $(seq 0 $((WORLD_SIZE - 1))); do
    c=$(on "$r" "docker ps -a --format '{{.Names}} {{.State}}'") || { echo "rank $r ${ALL[$r]}: unreachable" >&2; exit 3; }
    if echo "$c" | awk '{print $1}' | grep -Fxq "$NAME"; then
      echo "rank $r ${ALL[$r]}: $NAME exists; run '$0 stop' first" >&2
      exit 3
    fi
    if echo "$c" | grep -Eq ' (running|paused|restarting)$'; then
      echo "rank $r ${ALL[$r]}: active containers ($(echo "$c" | awk '$2 ~ /^(running|paused|restarting)$/{print $1 ":" $2}' | tr '\n' ' ')); stop serving first" >&2
      exit 3
    fi
    gpu_list=$(on "$r" "nvidia-smi -L 2>/dev/null" || true)
    if [ -z "$gpu_list" ]; then
      echo "rank $r ${ALL[$r]}: nvidia-smi reports no GPU (possible post-boot Xid 169; reboot)" >&2
      exit 3
    fi
    gpu_procs=$(on "$r" "nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]'" || true)
    if [ -n "$gpu_procs" ]; then
      echo "rank $r ${ALL[$r]}: bare-metal GPU compute processes running ($gpu_procs); stop them first" >&2
      exit 3
    fi
    on "$r" "docker image inspect $img_q >/dev/null 2>&1" || { echo "rank $r ${ALL[$r]}: missing image $IMAGE" >&2; exit 3; }
    on "$r" "test -f $model_q/model.safetensors.index.json" || { echo "rank $r ${ALL[$r]}: missing model $MODEL_DIR" >&2; exit 3; }

    # Dual-rail switched RoCE v2 GID index 3 check via sysfs (skipped on switchless rings or when SKIP_ROCE_GID_CHECK=1).
    if [ "${SKIP_ROCE_GID_CHECK:-0}" != "1" ] && [ "${DSV41_RING_EXCHANGE:-0}" != "1" ]; then
      g=$(on "$r" 'for d in rocep1s0f0 roceP2p1s0f0; do echo "$(cat /sys/class/infiniband/$d/ports/1/gid_attrs/types/3 2>/dev/null) $(cut -c31- /sys/class/infiniband/$d/ports/1/gids/3 2>/dev/null)"; done' | tr '\n' ' ')
      n=${NODE_NUM[$r]}
      want=$(printf 'RoCE v2 0a1e:00%02x RoCE v2 0a1e:01%02x ' "$n" "$n")
      if [ "$g" != "$want" ]; then
        echo "rank $r ${ALL[$r]} (node $n): RoCE GID 3 is [$g], want [$want] (check dual-rail fabric IPv4 configuration)" >&2
        exit 3
      fi
    fi
  done

  # Sync repo to workers before starting (excluding local secrets, venvs, datasets, weights).
  for r in $(seq 1 $((WORLD_SIZE - 1))); do
    rsync -az --delete \
      -e "ssh -o BatchMode=yes -o ConnectTimeout=5" \
      --exclude '.git' \
      --exclude '__pycache__' \
      --exclude '.pytest_cache' \
      --exclude '.venv' \
      --exclude '.env' \
      --exclude 'cluster.env' \
      --exclude 'nodes.json' \
      --exclude 'runs' \
      --exclude 'data' \
      --exclude 'checkpoints' \
      --exclude '*.safetensors' \
      --exclude '*.jsonl' \
      --exclude '*.bundle' \
      --exclude '*.pt' \
      "$REPO_DIR/" "${SSH_USER}@${ALL[$r]}:dsv41-train/"
  done

  # Drop caches and confirm >= 108 GiB MemAvailable on every rank (leaves room for 112 GiB cap).
  for r in $(seq 0 $((WORLD_SIZE - 1))); do
    avail=$(on "$r" "sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null; awk '/MemAvailable/{print \$2}' /proc/meminfo")
    echo "rank $r ${ALL[$r]}: $((avail / 1048576)) GiB available"
    if [ "$avail" -lt $((108 * 1048576)) ]; then
      echo "rank $r ${ALL[$r]}: under 108 GiB available; refusing to start" >&2
      exit 4
    fi
  done
}

run_distributed() {
  require_repo_dir
  preflight

  local r env_str cmd_q name_q
  local ws_q ma_q mp_q img_q md_q rd_q cd_q eod_q rex_q spb_q spd_q
  local hca_q cnic_q pfx_q nsock_q gsock_q
  printf -v ws_q '%q' "$WORLD_SIZE"
  printf -v ma_q '%q' "$MASTER_ADDR"
  printf -v mp_q '%q' "$MASTER_PORT"
  printf -v name_q '%q' "$NAME"
  printf -v img_q '%q' "$IMAGE"
  printf -v md_q '%q' "$MODEL_DIR"
  printf -v rd_q '%q' "$RUNS_DIR"
  printf -v cd_q '%q' "$CACHE_DIR"
  printf -v eod_q '%q' "${DSV41_ENGRAM_ON_DISK:-0}"
  printf -v rex_q '%q' "${DSV41_RING_EXCHANGE:-0}"
  printf -v spb_q '%q' "${DSV41_SPILL_BOUNDARIES:-auto}"
  printf -v spd_q '%q' "${DSV41_SPILL_DIR:-}"
  printf -v hca_q '%q' "${NCCL_IB_HCA:-rocep1s0f0,roceP2p1s0f0}"
  printf -v cnic_q '%q' "${NCCL_CROSS_NIC:-0}"
  printf -v pfx_q '%q' "${NCCL_IB_SUBNET_PREFIX_LEN:-24}"
  printf -v nsock_q '%q' "${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
  printf -v gsock_q '%q' "${GLOO_SOCKET_IFNAME:-enp1s0f0np0}"
  printf -v cmd_q '%q ' "$@"
  env_str="WORLD_SIZE=$ws_q MASTER_ADDR=$ma_q MASTER_PORT=$mp_q NAME=$name_q IMAGE=$img_q MODEL_DIR=$md_q RUNS_DIR=$rd_q CACHE_DIR=$cd_q DSV41_ENGRAM_ON_DISK=$eod_q DSV41_RING_EXCHANGE=$rex_q DSV41_SPILL_BOUNDARIES=$spb_q DSV41_SPILL_DIR=$spd_q NCCL_IB_HCA=$hca_q NCCL_CROSS_NIC=$cnic_q NCCL_IB_SUBNET_PREFIX_LEN=$pfx_q NCCL_SOCKET_IFNAME=$nsock_q GLOO_SOCKET_IFNAME=$gsock_q TRAIN_DIR=\$HOME/dsv41-train"

  local cleanup_needed=1
  cleanup() {
    if [ "$cleanup_needed" -eq 1 ]; then
      cleanup_needed=0
      echo "cleaning up containers on $WORLD_SIZE ranks..." >&2
      stop_all >&2 || true
    fi
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  # Start workers highest rank first, rank 0 last.
  for r in $(seq $((WORLD_SIZE - 1)) -1 0); do
    on "$r" "$env_str bash \$HOME/dsv41-train/scripts/launch-rank.sh $r -- $cmd_q" >/dev/null
  done
  echo "launched $WORLD_SIZE ranks ($*); polling for completion..."

  # Poll all ranks so a real container failure aborts fast while transient SSH hiccups retry.
  local rc=0 all_done state exit_code
  local unreach=(0 0 0 0 0 0 0 0)
  while true; do
    all_done=1
    for r in $(seq 0 $((WORLD_SIZE - 1))); do
      state=$(on_timeout "$PROBE_TIMEOUT_S" "$r" "docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' $name_q 2>/dev/null || echo 'gone 1'" || echo "unreachable 1")
      case "$state" in
        running*|created*)
          unreach[$r]=0
          all_done=0
          ;;
        "exited 0")
          unreach[$r]=0
          ;;
        "unreachable 1")
          unreach[$r]=$(( ${unreach[$r]} + 1 ))
          echo "warn: rank $r (${ALL[$r]}) SSH probe unreachable (${unreach[$r]}/$MAX_UNREACHABLE_POLLS)" >&2
          if [ "${unreach[$r]}" -ge "$MAX_UNREACHABLE_POLLS" ]; then
            echo "rank $r (${ALL[$r]}) unreachable for $MAX_UNREACHABLE_POLLS consecutive polls; aborting" >&2
            rc=1
            break 2
          fi
          all_done=0
          ;;
        *)
          echo "rank $r (${ALL[$r]}) failed early: $state" >&2
          on_timeout "$PROBE_TIMEOUT_S" "$r" "docker logs --tail 60 $name_q 2>&1" >&2 || true
          rc=1
          break 2
          ;;
      esac
    done
    if [ "$all_done" -eq 1 ]; then
      break
    fi
    sleep "$POLL_INTERVAL_S"
  done

  for r in $(seq 0 $((WORLD_SIZE - 1))); do
    exit_code=$(on_timeout "$PROBE_TIMEOUT_S" "$r" "docker inspect -f '{{.State.ExitCode}}' $name_q 2>/dev/null || echo 1" || echo 1)
    echo "=== rank $r (${ALL[$r]}) exit=$exit_code ==="
    on_timeout "$PROBE_TIMEOUT_S" "$r" "docker logs --tail 40 $name_q 2>&1" || true
    if [ "$exit_code" != "0" ]; then rc=1; fi
  done

  stop_all || rc=1
  cleanup_needed=0
  trap - EXIT INT TERM
  return "$rc"
}

validate_world_size
require_head_host

case "${1:-status}" in
  status)
    for r in $(seq 0 $((WORLD_SIZE - 1))); do
      s=$(on "$r" "docker ps -a --format '{{.Names}}:{{.State}}' | tr '\n' ' '; awk '/MemAvailable/{printf \"avail=%.1fGiB\", \$2/1048576}' /proc/meminfo" 2>/dev/null || echo "unreachable")
      echo "rank $r ${ALL[$r]}: $s"
    done
    ;;
  gate0)
    shift
    run_distributed gate0 --model-dir /model "$@"
    ;;
  gate1)
    shift
    run_distributed gate1 --model-dir /model "$@"
    ;;
  gate2)
    shift
    run_distributed gate2 --model-dir /model "$@"
    ;;
  gate3)
    shift
    run_distributed gate3 --model-dir /model "$@"
    ;;
  train)
    shift
    run_distributed train --model-dir /model "$@"
    ;;
  stop)
    stop_all
    ;;
  logs)
    r=${2:-0}
    if ! [[ "$r" =~ ^[0-9]+$ ]] || [ "$r" -ge "$WORLD_SIZE" ]; then
      echo "rank must be in 0..$((WORLD_SIZE - 1)), got $r" >&2
      exit 2
    fi
    printf -v name_q '%q' "$NAME"
    on "$r" "docker logs --tail 200 $name_q 2>&1"
    ;;
  *)
    echo "usage: $0 {status|gate0 [--skip-load]|gate1 --tokens-jsonl <path>|gate2|gate3|train <args>|stop|logs [rank]}" >&2
    exit 2
    ;;
esac
