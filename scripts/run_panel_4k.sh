#!/usr/bin/env bash
# Run 3-seed panel (11/22/33) at 4k steps with live KEYLINE output.
set -u

CFG_BASE="${1:-configs/poc_twohop_sched2_ramp_braid.yaml}"
if [ ! -f "$CFG_BASE" ]; then
  echo "missing config: $CFG_BASE" >&2
  exit 2
fi

SEEDS="${SEEDS:-11 22 33}"
for SEED in $SEEDS; do
  CFG="/tmp/poc_twohop_s${SEED}_sched2_ramp_braid_4k.yaml"
  cp -f "$CFG_BASE" "$CFG"

  python - <<PY
import yaml
p="$CFG"
seed=int("$SEED")
cfg=yaml.safe_load(open(p))
cfg["run"]["seed"]=seed
cfg["run"]["tag"]=str(cfg["run"].get("tag","twohop"))+f"_s{seed}_4k"
cfg["train"]["steps"]=4000
cfg["train"]["eval_every"]=400
open(p,"w").write(yaml.safe_dump(cfg, sort_keys=False))
print("wrote", p)
PY

  LOG="/tmp/bihmoe_s${SEED}_4k_$(date +%s).log"
  echo ""
  echo "=== seed=$SEED LOG=$LOG ==="
  uv run python scripts/train_poc_side_by_side.py --config "$CFG" 2>&1 | tee "$LOG" | grep --line-buffered '^KEYLINE '
  grep '^KEYLINE step=4000 ' "$LOG" | tail -n 1
done
