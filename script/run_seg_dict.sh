#!/usr/bin/env bash
# Run the REALM agent on a custom prompt file and evaluate the result.
#
# Usage
#   bash script/run_seg_dict.sh data/lerf/figurines/implicit_dict_zh.json test_implicit_zh
#
# The prompt file maps "<object name>" -> "<query>".  The object name is used
# as the output file name and must match the GT mask file name in
# ``<data_folder>/test_mask/<view>/<object name>.png``.

set -euo pipefail

cd "$(dirname "$0")/.."

export PATH="/data/conda_envs/gaussian_grouping/bin:$PATH"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

JSON_PATH="${1:?usage: run_seg_dict.sh <prompt.json> <out_repo> [itr_finetune]}"
OUT_REPO="${2:?usage: run_seg_dict.sh <prompt.json> <out_repo> [itr_finetune]}"
ITR_FINETUNE="${3:-50}"

DATA_FOLDER="data/lerf/figurines"
MODEL_DIR="output/lerf/figurines"

export DASHSCOPE_MODEL="${DASHSCOPE_MODEL:-qwen3-vl-plus}"

while IFS=$'\t' read -r name prompt; do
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
done < <(jq -r 'to_entries[] | "\(.key)\t\(.value)"' "$JSON_PATH")

echo "[DONE] masks in $MODEL_DIR/$OUT_REPO/reason_mask/"
python eval_agent_outputs.py \
  --data_folder "$DATA_FOLDER" \
  --model_dir  "$MODEL_DIR" \
  --out_repo   "$OUT_REPO"
