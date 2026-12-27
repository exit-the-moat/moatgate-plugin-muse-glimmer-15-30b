#!/usr/bin/env bash
set -euo pipefail
LOCK=/opt/ep0/card1.lock
if ! mkdir "$LOCK" 2>/dev/null; then
    echo "ERROR: $LOCK already held by: $(cat $LOCK/owner 2>/dev/null || echo unknown)"
    exit 1
fi
echo "bsfp4-kern $(date -Is)" > "$LOCK/owner"
cleanup() {
    rm -f "$LOCK/owner"
    rmdir "$LOCK" 2>/dev/null || true
}
trap cleanup EXIT

mkdir -p /mnt/nvme/muse15-cache/jit_c1
podman run --rm --name muse_bsfp4_kern --user root --network=host --ulimit memlock=-1:-1 \
    --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
    -v /dev/hugepages-1G:/dev/hugepages-1G \
    -v /opt/muse15:/opt/muse15 \
    -v /mnt/nvme:/mnt/nvme \
    -v /opt/qwen4/flash_next:/ref/flash_next:ro \
    -e ARCH_NAME=blackhole \
    -e TT_VISIBLE_DEVICES=1 \
    -e TT_METAL_HOME=/home/container_app_user/tt-metal \
    -e TT_METAL_CACHE=/mnt/nvme/muse15-cache/jit_c1 \
    -e TT_LOGGER_LEVEL=Error \
    -e PYTHONPATH=/home/container_app_user/tt-metal:/home/container_app_user/tt-metal/ttnn:/opt/muse15 \
    --entrypoint /home/container_app_user/tt-metal/python_env/bin/python3 \
    ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af \
    /opt/muse15/kernels/bsfp4_dense/test_bsfp4_dense.py "$@"
