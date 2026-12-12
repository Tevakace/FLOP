#!/bin/bash
#SBATCH --job-name=full_pipeline
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:4
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out

# =============================================================================
# Full pipeline, with a gate in front:
#
#   GATE  (1) GPUs / environment   (2) budget plan   (3) smoke test
#   ----- nothing below runs unless every gate passes -----
#   RUN   data build -> tokenizer -> pretraining -> SFT -> evaluation
#
# Submit from the repository root (the venv must already exist: uv sync --extra gpu):
#     mkdir -p logs results
#     sbatch full_pipeline.sbatch
#
# Overrides (set them in the shell before sbatch; do NOT use --export with commas):
#     MIXTURE="fineweb:1.0" TAG=d12_base sbatch full_pipeline.sbatch     # control run
#     NUM_ITERS=2520 TAG=d12_short sbatch full_pipeline.sbatch           # shorter run
# =============================================================================

set -euo pipefail
export PYTHONUNBUFFERED=1

# ---------------------------- settings (edit here) ---------------------------
DEPTH="${DEPTH:-12}"
NUM_ITERS="${NUM_ITERS:-7309}"      # from: python -m scripts.plan_budget --depth 12 --fill
BATCH_SIZE="${BATCH_SIZE:-512}"     # sequences per step
DEVICE_BATCH="${DEVICE_BATCH:-32}"  # per GPU; lower it (16, 8) if you run out of memory
SFT_ITERS="${SFT_ITERS:-85}"
# SFT mixture copied from runs/baseline.sh. The "3% of TinyGSM / 10% of SmolTalk" of the README
# comes from the DATA CONFIG (the sft section of configs/data/baseline.json caps those two sources
# with max_docs), so here they are used whole ("1"). The sft section of $DATA_CONFIG must be the
# same as in configs/data/baseline.json, otherwise this mixture is not the baseline's.
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1}"
# Pretraining mixture: a JSON file {"sources": {...}} or an inline string "fineweb:0.6,finemath:0.2,..."
MIXTURE="${MIXTURE:-configs/mixtures/math_code_a.json}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/math_code.json}"
NGPU=4
JOB="${SLURM_JOB_ID:-local}"
TAG="${TAG:-d${DEPTH}_mc_${JOB}}"   # unique per job, so checkpoints are never overwritten
SFT_TAG="${SFT_TAG:-${TAG}_sft}"    # output tag of the SFT stage (as in runs/baseline.sh)
REAL_DIR="/scratch/$USER/nanochat"
SMOKE_DIR="/scratch/$USER/nanochat_smoke_${JOB}"
LOG_DIR="logs/${JOB}"
RES_DIR="results/${JOB}"
# -----------------------------------------------------------------------------

log()  { echo; echo "=== [$(date '+%F %T')] $* ==="; }
fail() {
    echo >&2
    echo "!!!!! GATE FAILED: $* !!!!!" >&2
    echo "Nothing after this point was run. No real training was started." >&2
    exit 1
}

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs results "$LOG_DIR" "$RES_DIR"

# Slurm creates logs/<jobname>_<jobid>.out before this script starts and cannot create the job
# folder itself, so move that file into the job folder when the script ends (also after a failure).
move_slurm_log() {
    local f="logs/${SLURM_JOB_NAME:-full_pipeline}_${JOB}.out"
    if [ -f "$f" ]; then mv "$f" "$LOG_DIR/slurm.out" || true; fi
}
trap move_slurm_log EXIT

source .venv/bin/activate

log "Job $JOB on $(hostname) | tag=$TAG | mixture=$MIXTURE | iters=$NUM_ITERS"
echo "git commit: $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
git status --short 2>/dev/null | head -20 || true

# =============================== GATE 1: GPUs ================================
log "GATE 1/3: environment and GPUs"
# runs/smoke_cpu.sh picks the CUDA or the CPU build of PyTorch with "command -v nvidia-smi".
# Without nvidia-smi on this node it would install the CPU build over your CUDA one, so fail early.
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv
else
    fail "nvidia-smi not found on this node (smoke_cpu.sh would then install the CPU build of PyTorch)"
fi
NGPU="$NGPU" python - <<'PY' || fail "need $NGPU CUDA GPUs with bf16 support (check the venv: uv sync --extra gpu)"
import os, sys, torch
want = int(os.environ["NGPU"])
n = torch.cuda.device_count()
ok = torch.cuda.is_available() and n == want and torch.cuda.is_bf16_supported()
print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()} | gpus: {n} (want {want}) | bf16: {torch.cuda.is_bf16_supported() if n else 'n/a'}")
sys.exit(0 if ok else 1)
PY

# =============================== GATE 2: budget ==============================
log "GATE 2/3: mixture file and budget plan"
if [[ "$MIXTURE" == *.json ]]; then
    [ -f "$MIXTURE" ] || fail "mixture file $MIXTURE does not exist"
    echo "Pretraining mixture file $MIXTURE:"
    cat "$MIXTURE"
    echo
fi
PRETRAIN_TOKENS=$(( NUM_ITERS * BATCH_SIZE * 1024 ))
BUDGET_TXT="$LOG_DIR/budget.txt"
python -m scripts.plan_budget --depth "$DEPTH" --pretrain-tokens "$PRETRAIN_TOKENS" \
    --sft-steps "$SFT_ITERS" --sft-batch-size "$BATCH_SIZE" | tee "$BUDGET_TXT"
grep -q "within budget" "$BUDGET_TXT" || fail "plan_budget does not say 'within budget' (see $BUDGET_TXT)"

# =============================== GATE 3: smoke test ==========================
log "GATE 3/3: smoke test, isolated in $SMOKE_DIR (your real data and checkpoints are not touched)"
# runs/smoke_cpu.sh uses ${NANOCHAT_BASE_DIR:-...}, so the override below isolates it. This matters:
# the smoke test trains its OWN tiny tokenizer (8K vocab) and data there, which must never
# overwrite the real 32K tokenizer. It also runs "uv sync --extra gpu", so it needs network access.
mkdir -p "$SMOKE_DIR"
SMOKE_LOG="$LOG_DIR/smoke.log"

set +e
(
    export NANOCHAT_BASE_DIR="$SMOKE_DIR"
    bash runs/smoke_cpu.sh
) 2>&1 | tee "$SMOKE_LOG"
SMOKE_RC=${PIPESTATUS[0]}
set -e

# smoke_cpu.sh runs with "set -e", so any real failure gives a non-zero exit code.
if [ "$SMOKE_RC" -ne 0 ]; then
    fail "smoke_cpu.sh exited with code $SMOKE_RC (see $SMOKE_LOG)"
fi
# Only a warning: a tiny untrained model writes broken code, and some tracebacks can be benign.
N_TB=$(grep -c "Traceback" "$SMOKE_LOG" || true)
if [ "${N_TB:-0}" -gt 0 ]; then
    echo "WARNING: $N_TB 'Traceback' line(s) in $SMOKE_LOG (exit code was 0, so continuing; check them)."
fi
if ! grep -q "FINAL SCORE" "$SMOKE_LOG"; then
    fail "the smoke test never reached the evaluation stage (no 'FINAL SCORE' in $SMOKE_LOG)"
fi
if ! grep -q "status: OK" "$SMOKE_LOG"; then
    fail "the smoke test did not report 'status: OK' (see $SMOKE_LOG)"
fi

log "ALL GATES PASSED. (Smoke scores near 0 are expected: only the pipeline was tested.)"
if [[ "$SMOKE_DIR" == /scratch/"$USER"/nanochat_smoke_* ]]; then
    rm -rf "$SMOKE_DIR"
fi

# =============================== REAL RUN ====================================
export NANOCHAT_BASE_DIR="$REAL_DIR"
mkdir -p "$NANOCHAT_BASE_DIR"
echo "NANOCHAT_BASE_DIR=$NANOCHAT_BASE_DIR"
df -h "$NANOCHAT_BASE_DIR" | tail -1

log "STEP 1/6: build data ($DATA_CONFIG)  [unchanged sources are not rebuilt]"
python -m scripts.prepare_data --config "$DATA_CONFIG"
python -m scripts.prepare_data --list

log "STEP 2/6: tokenizer (fixed, no options)"
python -m scripts.tok_train

log "STEP 3/6: pretraining on $NGPU GPUs ($NUM_ITERS steps)"
# --max-seq-len and --window-pattern are passed explicitly because runs/baseline.sh does so
# (full attention in every layer). Do not rely on the defaults.
torchrun --standalone --nproc_per_node="$NGPU" -m scripts.base_train -- \
    --depth "$DEPTH" --max-seq-len 1024 --window-pattern L \
    --mixture "$MIXTURE" \
    --num-iterations "$NUM_ITERS" \
    --batch-size "$BATCH_SIZE" \
    --device-batch-size "$DEVICE_BATCH" \
    --model-tag "$TAG" \
    --save-every 1000

log "STEP 4/6: SFT on $NGPU GPUs (at most $SFT_ITERS steps; it stops earlier if the mixture runs out)"
# runs/baseline.sh passes no --num-iterations (SFT ends when the mixture is used up, ~85 steps);
# here it is only an upper bound, so the run cannot exceed the planned SFT budget.
torchrun --standalone --nproc_per_node="$NGPU" -m scripts.chat_sft -- \
    --model-tag "$TAG" --output-tag "$SFT_TAG" \
    --num-iterations "$SFT_ITERS" \
    --batch-size "$BATCH_SIZE" \
    --device-batch-size "$DEVICE_BATCH" \
    --mixture "$SFT_MIXTURE" \
    --save-every 25

log "STEP 5/6: evaluation on the validation suite"
python -m scripts.evaluate --model "sft:$SFT_TAG" \
    --output "$RES_DIR/eval.json" \
    --save-outputs "$RES_DIR/outputs.jsonl" | tee "$RES_DIR/eval.txt"

log "STEP 6/6: summary"
grep -E "family|FINAL SCORE|C_pretrain|C_SFT|C_total|status" "$RES_DIR/eval.txt" || true
echo
echo "Base tag: $TAG | SFT tag: $SFT_TAG | results: $RES_DIR/ | logs: $LOG_DIR/"
echo "Done."
