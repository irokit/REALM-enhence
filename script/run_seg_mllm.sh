#!/usr/bin/env bash
# Run the REALM MLLM-agent pipeline on the LERF figurines scene.
#
# Prerequisites
#   1. A trained model under output/lerf/figurines  (bash script/train.sh lerf/figurines 1)
#   2. A DashScope (百炼) API key, either
#        export DASHSCOPE_API_KEY='sk-xxxx'
#      or stored once via
#        python tools/dashscope_probe.py --api-key sk-xxxx --save-key
#
# Usage
#   bash script/run_seg.sh                    # all prompts of the scene
#   bash script/run_seg.sh "a red apple" "red apple"   # explicit prompt/object pairs

set -euo pipefail

cd "$(dirname "$0")/.."

export PATH="/data/conda_envs/gaussian_grouping/bin:$PATH"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

if [[ -z "${DASHSCOPE_API_KEY:-}" && ! -f "$HOME/.dashscope/api_key" ]]; then
  echo "[ERROR] No DashScope key found."
  echo "        export DASHSCOPE_API_KEY='sk-xxxx'"
  echo "     or python tools/dashscope_probe.py --api-key sk-xxxx --save-key"
  exit 1
fi

DATA_FOLDER="data/lerf/figurines"
MODEL_DIR="output/lerf/figurines"
JSON_PATH="$DATA_FOLDER/object_dict.json"
OUT_REPO="test"
# Number of 3D-mask optimisation steps of the local-refinement stage.
# The paper uses 50.
ITR_FINETUNE=50

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-repo) OUT_REPO="$2"; shift 2 ;;
    --itr-finetune) ITR_FINETUNE="$2"; shift 2 ;;
    *) break ;;
  esac
done

if [[ $# -ge 2 ]]; then
  # Explicit prompt / object pairs given on the command line.
  pairs=()
  while [[ $# -ge 2 ]]; do
    pairs+=("$1"$'\t'"$2")
    shift 2
  done
else
  # Every prompt of the scene.
  mapfile -t pairs < <(jq -r 'to_entries[] | "\(.key)\t\(.value)"' "$JSON_PATH")
fi

for pair in "${pairs[@]}"; do
  name=${pair%%$'\t'*}
  prompt=${pair#*$'\t'}
  name=${name#\"}; name=${name%\"}
  prompt=${prompt#\"}; prompt=${prompt%\"}

  echo "[SCENE] figurines -- object: $name -- prompt: $prompt"

  python reason_seg.py \
    -m "$MODEL_DIR" \
    --prompt "$prompt" \
    --object "$name" \
    --out_repo "$OUT_REPO" \
    --itr_finetune "$ITR_FINETUNE" || {
      echo "[WARN] reason_seg.py failed on $name"
      continue
    }
done

echo "[DONE] Agent masks written to $MODEL_DIR/$OUT_REPO/reason_mask/"
echo "[NEXT] Evaluate with:"
echo "  python eval_agent_outputs.py --data_folder $DATA_FOLDER --model_dir $MODEL_DIR --out_repo $OUT_REPO"
