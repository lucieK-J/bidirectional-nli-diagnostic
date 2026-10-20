#!/bin/bash
#SBATCH --job-name=nli_eval
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err

# Run run_qa2d_precompute.sh FIRST (and wait for it to finish, or submit
# this script with --dependency=afterok:<jobid>) so that
# qa2d_declarative_cache.json already contains every
# declarative statement needed. Each array task below then only has to
# load the NLI classifier (deberta or roberta) and run inference; the
# heavy QA2D model is never (re)loaded here as long as the cache is
# complete.


set -e
set -o pipefail

echo "Node : $(hostname)"
echo "Date : $(date)"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"
nvidia-smi

source ~/.bashrc
source ~/venvs/bi-nli-diag/bin/activate

mkdir -p outputs


shopt -s nullglob
all_json_files=(../predictions/*.json)

if [ ${#all_json_files[@]} -eq 0 ]; then
    echo "No file found"
    exit 1
fi

echo "Files found   : ${#all_json_files[@]}"
printf '  - %s\n' "${all_json_files[@]}"


MODELS=(
    "microsoft/deberta-large-mnli"
    "FacebookAI/roberta-large-mnli"
    # "gpt-4o-mini"
)

model="${MODELS[$SLURM_ARRAY_TASK_ID]}"

echo "========================================"
echo "Model (array task $SLURM_ARRAY_TASK_ID) : $model"
echo "========================================"

python3 ../scripts/run_nli_eval.py \
    --predictions "${all_json_files[@]}" \
    --nli_model "$model" \
    --output_dir outputs/ \
    --qa2d_cache_file outputs/qa2d_declarative_cache.json \
    --batch_size 64

echo "Finished at : $(date)"

# run with: sbatch run_nli_eval.sh