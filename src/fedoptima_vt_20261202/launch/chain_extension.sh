#!/bin/sh
# Waits for the 100R main run, then launches the virtual-time extension (fresh deterministic run, eval every 10 rounds).
cd "$(dirname "$0")"
until grep -q '"status": "\(completed\|failed\)"' main/status.json 2>/dev/null; do sleep 60; done
echo "main finished $(date)"; grep -o '"status": "[a-z]*"' main/status.json
docker exec -d -w /workspace/HSFL/src na-sfl-aaaaa sh -c 'python -u fedoptima_vt_20261202/train.py --output /workspace/HSFL/hsfl_results_store/20261202_fedoptima_vt_gpu0/extend_vt7524 --rounds 100000 --eval-every 10 --dense-eval-above 60 --stop-accuracy 65 --stop-virtual-time 7523.538623849436 > /workspace/HSFL/hsfl_results_store/20261202_fedoptima_vt_gpu0/extend_vt7524.log 2>&1'
echo "extension launched $(date)"
