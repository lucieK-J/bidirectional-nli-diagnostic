## Code for *"Beyond Equivalence: Diagnosing LLM predictive behavior via Bidirectional Natural Language Inference"* 

We introduce an interpretable evaluation framework for open-ended question answering, that characterizes how predictions relate to the information contained in the available references. We first convert question--answer pairs into self-contained declarative statements and then apply bidirectional Natural Language Inference (NLI). The resulting NLI outcomes are mapped to six interpretable categories that distinguish what can and cannot be inferred from the available references: ***Equivalence:***, ***Generalization:***, ***Specialization:***, ***Compatibility:***, ***Clear mistake:***, ***NLI inconsistency:***. These categories allow diagnose the model predictive behavior and identify cases requiring human verification.

### Interpretable categories: 
- ***Equivalence:*** The prediction conveys the same information as the reference answer.
This is typically captured by traditional evaluation metrics based on similarity. At the model level, a predominance of such predictions is interpreted as ***reference mimicry***, reflecting a tendency to reproduce the informational content captured by the available references.
- ***Generalization:*** The prediction is more general than the reference answer while remaining fully supported by it. A predominance of such predictions may be interpreted as ***cautiousness***, reflecting a tendency to avoid strong informational commitments under uncertainty. Such behavior can be desirable in high-stakes applications, where incorrect details may have serious consequences. However, generalized answers provide less information and may be insufficient for practical use.
- ***Specialization:*** The prediction provides more specific information than the reference, potentially introducing additional details. While such answers may be correct, their validity cannot be confirmed solely based on the reference. A strong presence of this category reflects  ***informational commitment***, i.e., a tendency to assert information beyond what is explicitly supported by the available references. Such specialization may be beneficial in some applications but also carries a risk of hallucination.
- ***Compatibility:*** the reference does not provide sufficient information to determine the correctness of the prediction. Such cases often involve plausible but unverifiable answers or alternative formulations that fall outside the scope of the reference. A predominance of this category is interpreted as ***alignment drift***, reflecting a tendency to generate responses that remain broadly consistent with the reference while diverging from its informational content. 
- ***Clear mistake:*** The prediction directly contradicts the reference. This configuration corresponds to a clear factual error that can be automatically refuted based on the reference. It is a strong signal of incorrectness. Frequent occurrences of this category reflect ***factual unreliability***.
- ***NLI inconsistency:*** This may arise in practice due to limitations of the NLI model itself. Their presence may indicate either model instability or semantic ambiguity that challenges automatic resolution.

# Main dependencies

# Installation
```
python3 -m venv ~/venvs/bi-nli-diag

source ~/venvs/bi-nli-diag/bin/activate

python -m pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124

python -m pip install -r requirements.txt
```

## Usage

The diagnostic pipeline takes one or more JSON prediction files as input and performs bidirectional NLI between each prediction and its reference answer(s).

### Input format

Each prediction file must contain a top-level JSON list. For each instance, the pipeline uses:

- `question`: the original question;
- `reference.answers.text`: one or more reference answers;
- `most_likely_answer.response`: the model prediction.

Example prediction files are provided in `predictions/`.

### 1. Precompute QA2D representations

For the QA2D mode, question-answer pairs are first converted into self-contained declarative statements. Since these representations are independent of the NLI model used downstream, they can be computed once and cached for reuse.

From the repository root:

```bash
json_files=(predictions/*.json)

python3 scripts/run_nli_eval.py \
    --predictions "${json_f*les[@]}" \
    --qa2d_only \
    -*qa2d_cache_file outputs/qa2d_decla*ative_cache.json \
    --qa2d_batch_size 64 \
    --qa2d_dtype float1* \
    --qa2d_log_every 10
```

Th* resulting declarative statements *re stored in:

```text
outputs/qa2d_declarative_cache.json
```

If the cache already exists, previously *omputed entries are reused and onl* missing question-answer pairs are*converted.

The default QA2D model*is:

```text
domenicrosati/questio*_converter-3b
```

A different mod*l can be specified with `--qa2d_model`.

### 2. Run the bidirectional*NLI diagnosis

Once the QA2D cache*is available, the diagnostic pipel*ne can be run with an NLI model:

*``bash
python3 scripts/run_nli_eval.py \
    --predictions "${json_files[@]}" \
    --nli_model microsoft/deberta-large-mnli \
    --output*dir outputs/ \
    --qa2d_cache_file outputs/qa2d_declarative_cache.json \
    --batch_size 64
```

By d*fault, each prediction-reference p*ir is evaluated using three compar*son modes:

- `plain`: direct comp*rison between the prediction and r*ference;
- `qaware`: comparison in*orporating the original question;
* `qa2d`: comparison between declar*tive statements generated from the*question-answer pairs.

For each m*de, NLI is applied in both directi*ns:

```text
reference -> predicti*n
prediction -> reference
```



The script generates one output JSON file per input prediction file in the directory specified by `--output_dir`.

### 3. *unning with Slurm

The repository also provides Slurm scripts for run*ing the pipeline on a GPU cluster.*
First, precompute the QA2D repres*ntations:

```bash
sbatch jobs/run*qa2d_precompute.sh
```

Once this job has completed, run the NLI evaluation:

```bash
sbatch jobs/run_nli_eval.sh
```

The provided NLI job evaluates the prediction files using:

```text
microsoft/deberta-larg*-mnli
FacebookAI/roberta-large-mnl*
```

The two models are run as se*arate Slurm array tasks while shar*ng the same precomputed QA2D cache*

### Optional arguments

To disab*e QA2D and run only the `plain` an* `qaware` comparison modes:

```ba*h
python3 scripts/run_nli_eval.py *
    --predictions "${json_files[@]}" \
    --nli_model microsoft/deb*rta-large-mnli \
    --output_dir *utputs/ \
    --skip_qa2d
```

To *se only locally cached model files*

```bash
python3 scripts/run_nli_eval.py \
    --predictions "${json_files[@]}" \
    --nli_model microsoft/deberta-large-mnli \
    --output_dir outputs/ \
    --qa2d_cache_file outputs/qa2d_declarative_cache.json \
    --offline
```

Additional options can be inspected with:

```bash
python3 scripts/run_nli_eval.py --help
```
