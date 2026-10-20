#!/bin/bash
#SBATCH --job-name=qa2d_precompute
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

# This job runs ONCE, before run_nli_eval.sh. It converts every unique
# (question, answer) pair across all prediction files into a declarative
# statement using the QA2D model (T5-3B), and writes the result to a
# shared cache file. Because the declarative statements do not depend on
# which NLI model is used afterward, this step must only run once in
# total, not once per NLI model.


set -e
set -o pipefail

echo "Node : $(hostname)"
echo "Date : $(date)"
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



python3 ../scripts/run_nli_eval.py \
    --predictions "${all_json_files[@]}" \
    --qa2d_only \
    --qa2d_cache_file outputs/qa2d_declarative_cache.json \
    --qa2d_batch_size 64 \
    --qa2d_dtype float16 \
    --qa2d_log_every 10


echo "Finished at : $(date)"

# run with: sbatch run_qa2d_precompute.sh
