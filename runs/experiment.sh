#!/bin/bash
runs/experiment.sh: rebuilds our submitted model from scratch. Run: NPROC=4 bash runs/experiment.sh
set -e                                             # stop at the first error
uv sync --extra gpu && source .venv/bin/activate
NPROC="${NPROC:-1}"                                # number of GPUs
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"
else LAUNCH="python -m"; SEP=""; fi

# Step 1: data
python -m scripts.prepare_data --config configs/data/filters.json
#python -m scripts.prepare_data --rl
# Step 2: tokenizer (fixed)
python -m scripts.tok_train
# Step 3: pretraining
$LAUNCH scripts.base_train $SEP --depth 14 --mixture configs/mixtures/math_code_2_4_4_edu1.json \
    --num-iterations 4521 --model-tag d14_sft500
# Step 4: SFT
$LAUNCH scripts.chat_sft $SEP --model-tag d14_sft500 --output-tag d14_sft500_sft \
    --mixture "gsm8k:4,mbpp:8,tinygsm_full:0.793,metamathqa_full:1.76,magicoder_full:2.038,smoltalk_full:0.219" --save-every 25
#Step 5: RL
#$LAUNCH scripts.chat_rl $SEP --model-tag d14_sft500 --math-tokens 5e7 --code-tokens 5e7
# Step 6: evaluation on the validation suite
$LAUNCH scripts.evaluate $SEP --model sft:d14_sft500_sft
# Step 7: packaging
python -m scripts.make_submission --model sft:d14_sft500_sft --runner runs/experiment.sh --out submission/