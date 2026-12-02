#!/bin/sh
# Waits until FedOptima main + extend_vt7524 are finished (status completed/failed AND no fedoptima_vt process),
# then launches HASFL on GPU0 inside na-sfl-aaaaa. Touches no other process.
cd "$(dirname "$0")"
F=/home/imes-server4/sunmin/aaaaa/hsfl_results_store/20261202_fedoptima_vt_gpu0
until grep -q '"status": "\(completed\|failed\)"' $F/main/status.json 2>/dev/null \
   && grep -q '"status": "\(completed\|failed\)"' $F/extend_vt7524/status.json 2>/dev/null \
   && ! pgrep -f 'fedoptima_vt_20261202/train.py' >/dev/null; do sleep 60; done
echo "fedoptima finished $(date)"; grep -o '"status": "[a-z]*"' $F/extend_vt7524/status.json
nvidia-smi --query-compute-apps=pid,used_memory --format=csv > gpu_apps_at_launch.csv
docker exec -d -e CUDA_VISIBLE_DEVICES=0 -w /workspace/HSFL/src na-sfl-aaaaa sh -c 'python -u hasfl_vt_20261202/train.py --output /workspace/HSFL/hsfl_results_store/20261202_hasfl_vt_gpu0/main --device cuda --stop-virtual-time 7523.538623849436 --tta 65 > /workspace/HSFL/hsfl_results_store/20261202_hasfl_vt_gpu0/main.log 2>&1'
sleep 20; echo "hasfl launched $(date) host_pid=$(pgrep -f 'hasfl_vt_20261202/train.py --output' | tr '\n' ' ')"
