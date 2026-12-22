#!/usr/bin/env bash
# launch-rank.sh - launch one dsv41-train rank inside spark-ds41f:1214 on a DGX Spark
# using the dual-rail ConnectX-7 RoCE v2 (GID 3) NCCL profile.
#
# Usage:
#   WORLD_SIZE=8 MASTER_ADDR=10.30.0.1 MASTER_PORT=29500 bash launch-rank.sh <rank> -- <cli args...>
set -euo pipefail

RANK=${1:?usage: launch-rank.sh <rank> -- <dsv41-train args...>}
shift
if [ "${1:-}" = "--" ]; then
  shift
fi
[ "$#" -gt 0 ] || { echo "missing dsv41-train command arguments" >&2; exit 2; }

WORLD_SIZE=${WORLD_SIZE:-8}
MASTER_ADDR=${MASTER_ADDR:-10.30.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
NAME=${NAME:-dsv41-train}
IMAGE=${IMAGE:-spark-ds41f:1214}
MODEL_DIR=${MODEL_DIR:-/var/tmp/models/DeepSeek-V4.1-Flash-1214}
TRAIN_DIR=${TRAIN_DIR:-$HOME/dsv41-train}
CACHE_DIR=${CACHE_DIR:-$HOME/dsv41-train-cache-1214}
RUNS_DIR=${RUNS_DIR:-$HOME/dsv41-train-runs}

mkdir -p "$CACHE_DIR" "$RUNS_DIR"

docker run -d \
  --name "$NAME" \
  --restart=no \
  --network=host \
  --ipc=host \
  --gpus=all \
  --device=/dev/infiniband:/dev/infiniband:rwm \
  --cap-add=IPC_LOCK \
  --ulimit=memlock=-1:-1 \
  --ulimit=stack=67108864:67108864 \
  --ulimit=core=0 \
  --security-opt=seccomp=unconfined \
  --security-opt=label=disable \
  --shm-size=16g \
  --memory=112g \
  --memory-swap=112g \
  --cpuset-cpus=5-9,15-19 \
  --env CUDA_CACHE_MAXSIZE=4294967296 \
  --env CUDA_CACHE_PATH=/cache/spark-ds41f/jit/nv-compute \
  --env CUDA_DEVICE_MAX_CONNECTIONS=32 \
  --env DSV41_ENGRAM_ON_DISK="${DSV41_ENGRAM_ON_DISK:-0}" \
  --env DSV41_MODEL_NAME="$(basename "$MODEL_DIR")" \
  --env DSV41_RING_EXCHANGE="${DSV41_RING_EXCHANGE:-0}" \
  --env DSV41_SPILL_BOUNDARIES="${DSV41_SPILL_BOUNDARIES:-auto}" \
  --env DSV41_SPILL_DIR="${DSV41_SPILL_DIR:-}" \
  --env DO_NOT_TRACK=1 \
  --env GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-enp1s0f0np0}" \
  --env HF_HOME=/cache/huggingface \
  --env HF_HUB_OFFLINE=1 \
  --env MALLOC_ARENA_MAX=2 \
  --env MALLOC_MMAP_THRESHOLD_=1048576 \
  --env MAX_JOBS=2 \
  --env NCCL_ALGO=Ring \
  --env NCCL_BUFFSIZE=4194304 \
  --env NCCL_COLLNET_ENABLE=0 \
  --env NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-0}" \
  --env NCCL_CUMEM_ENABLE=1 \
  --env NCCL_CUMEM_HOST_ENABLE=0 \
  --env NCCL_DEBUG=WARN \
  --env NCCL_DEBUG_SUBSYS=INIT \
  --env NCCL_GIN_ENABLE=0 \
  --env NCCL_IB_ADDR_FAMILY=AF_INET \
  --env NCCL_IB_DISABLE=0 \
  --env NCCL_IB_GID_INDEX=3 \
  --env NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f0,roceP2p1s0f0}" \
  --env NCCL_IB_MERGE_NICS=0 \
  --env NCCL_IB_ROCE_VERSION_NUM=2 \
  --env NCCL_IB_SUBNET_AWARE_ROUTING=1 \
  --env NCCL_IB_SUBNET_PREFIX_LEN="${NCCL_IB_SUBNET_PREFIX_LEN:-24}" \
  --env NCCL_IGNORE_CPU_AFFINITY=1 \
  --env NCCL_LL128_BUFFSIZE=262144 \
  --env NCCL_MAX_NCHANNELS=4 \
  --env NCCL_MIN_NCHANNELS=4 \
  --env NCCL_MIN_TRAFFIC_PER_CHANNEL=512 \
  --env NCCL_MNNVL_ENABLE=0 \
  --env NCCL_NET=IB \
  --env NCCL_NET_PLUGIN=none \
  --env NCCL_NVLS_ENABLE=0 \
  --env NCCL_P2P_DISABLE=1 \
  --env NCCL_PAT_ENABLE=0 \
  --env 'NCCL_PROTO=^LL128' \
  --env NCCL_RMA_DISABLE=1 \
  --env NCCL_RUNTIME_CONNECT=1 \
  --env NCCL_SHM_DISABLE=1 \
  --env NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}" \
  --env 'NCCL_THREAD_THRESHOLDS=-2 -2 -2 1 1 1' \
  --env OMP_NUM_THREADS=8 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6 \
  --env PYTHONPATH=/opt/dsv41-train:/opt/spark-ds41f/candidate/vllm \
  --env TILELANG_CACHE_DIR=/cache/spark-ds41f/jit/tilelang \
  --env TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
  --env TRANSFORMERS_OFFLINE=1 \
  --env TRITON_CACHE_DIR=/cache/spark-ds41f/jit/triton \
  --env RANK="$RANK" \
  --env LOCAL_RANK=0 \
  --env WORLD_SIZE="$WORLD_SIZE" \
  --env MASTER_ADDR="$MASTER_ADDR" \
  --env MASTER_PORT="$MASTER_PORT" \
  --volume "$MODEL_DIR:/model:ro" \
  --volume "$TRAIN_DIR:/opt/dsv41-train:ro" \
  --volume "$CACHE_DIR:/cache:rw" \
  --volume "$RUNS_DIR:/runs:rw" \
  --entrypoint python3 \
  "$IMAGE" \
  -m dsv41_train.cli "$@"
