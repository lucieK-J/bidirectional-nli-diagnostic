#!/bin/bash
#SBATCH --job-name=baselines
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=45:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

set -e
set -o pipefail

echo "Node        : $(hostname)"
echo "Date        : $(date)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"

nvidia-smi

source ~/.bashrc
source ~/venvs/bi-nli-diag/bin/activate
python3 -c "import transformers, huggingface_hub; print('env OK')"


python - << 'EOF'
import torch
print(torch.cuda.is_available())
EOF

# OPENAI_API_KEY=....
# export OPENAI_API_KEY


shopt -s nullglob
all_json_files=(../predictions/*.json)


if [ ${#all_json_files[@]} -eq 0 ]; then
    echo "No file found"
    exit 1
fi

echo "Files found   : ${#all_json_files[@]}"
printf '  - %s\n' "${all_json_files[@]}"



for pred_file in "${all_json_files[@]}"; do
    base_name=$(basename "$pred_file" .json)
    out_file="/outputs/baselines_metrics_${base_name}.json"

    echo "----------------------------------------"
    echo "Treatment : $pred_file"
    echo "Output     : $out_file"
    echo "start      : $(date)"

    set +e 

    python3 ../scripts/eval_qa_metrics_multiple_references.py \
        -p "$pred_file" \
        -o "$out_file" \
        --compute_bertscore \
        # --compute_llm_judge \
        # --judge_model gpt-4o-mini

    echo "Finished for : $pred_file"
    echo "Time        : $(date)"
done

echo "Finished at : $(date)"


# run with: sbatch all_jobs_baselines.sh