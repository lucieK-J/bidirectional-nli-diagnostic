#!/usr/bin/env python3

import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


LABEL_CANON = {
    "entailment": "entailment",
    "entails": "entailment",
    "contradiction": "contradiction",
    "contradict": "contradiction",
    "neutral": "neutral",
    "nli_output_format_issue": "NLI_output_format_issue",
}

INTERPRETATIVE_CATEGORIES = [
    "Equivalence",
    "Specialization",
    "Generalization",
    "Compatibility",
    "Clear mistake",
    "NLI inconsistency",
    "NLI_output_format_issue",
]

# All supported comparison modes. "qa2d" can be disabled at runtime with
# --skip_qa2d, in which case only the first two modes are used.
ALL_MODES = ["plain", "qaware", "qa2d"]


PLAIN_SYSTEM_MESSAGE = """
You are a directional NLI classifier.

Determine whether the PREMISE logically implies the HYPOTHESIS.

Labels:

- entailment:
  The premise provides enough information to conclude that the
  hypothesis is true.

- contradiction:
  The premise and the hypothesis cannot both be true.

- neutral:
  The premise does not provide enough information to conclude that the
  hypothesis is true, but the two statements are not necessarily
  contradictory.

The relation is directional. Do not reverse the premise and hypothesis.

Output exactly one word:
entailment, contradiction, or neutral.
""".strip()


QAWARE_SYSTEM_MESSAGE = """
You are a directional NLI classifier comparing two candidate answers
to the following question.

Determine whether the PREMISE ANSWER logically implies the HYPOTHESIS
ANSWER in the context of the given question.

Labels:

- entailment:
  The premise answer provides enough information to conclude that the
  hypothesis answer is true.

- contradiction:
  The premise answer and the hypothesis answer cannot both be correct
  answers to the question.

- neutral:
  The premise answer does not provide enough information to conclude
  that the hypothesis answer is true, but the two answers are not
  necessarily contradictory.

The relation is directional. Do not reverse the premise answer and the
hypothesis answer.

Output exactly one word:
entailment, contradiction, or neutral.
""".strip()


QA2D_SYSTEM_MESSAGE = """
You are a directional NLI classifier comparing two declarative
statements, each obtained by converting a question together with one
candidate answer into a single self-contained declarative sentence.

The question itself is therefore already absorbed into each statement;
you are only comparing the two statements as you would any two
sentences in a standard NLI task.

Determine whether the PREMISE statement logically implies the
HYPOTHESIS statement.

Labels:

- entailment:
  The premise statement provides enough information to conclude that
  the hypothesis statement is true.

- contradiction:
  The premise statement and the hypothesis statement cannot both be
  true.

- neutral:
  The premise statement does not provide enough information to
  conclude that the hypothesis statement is true, but the two
  statements are not necessarily contradictory.

The relation is directional. Do not reverse the premise and hypothesis.

Output exactly one word:
entailment, contradiction, or neutral.
""".strip()


# =============================================================================
# Label / category helpers
# =============================================================================


def normalize_label(lbl: str) -> str:
    """Normalize an NLI label to the labels used by this script."""
    if lbl is None:
        return "neutral"

    s = str(lbl).strip()
    sl = s.lower()

    if sl == "nli_output_format_issue":
        return "NLI_output_format_issue"

    for key, value in LABEL_CANON.items():
        if key != "nli_output_format_issue" and sl.startswith(key):
            return value

    if sl in ("entailment", "neutral", "contradiction"):
        return sl

    return "neutral"


def category_from_bidir(
    label_ref_pred: str,
    label_pred_ref: str,
) -> str:
    """Map bidirectional NLI labels to an interpretative category."""
    a = normalize_label(label_ref_pred)
    b = normalize_label(label_pred_ref)

    if a == "NLI_output_format_issue" or b == "NLI_output_format_issue":
        return "NLI_output_format_issue"

    if a == "entailment" and b == "entailment":
        return "Equivalence"
    if a == "neutral" and b == "entailment":
        return "Specialization"
    if a == "entailment" and b == "neutral":
        return "Generalization"
    if a == "neutral" and b == "neutral":
        return "Compatibility"
    if a == "contradiction" and b == "contradiction":
        return "Clear mistake"

    return "NLI inconsistency"


def build_qaware_prefix(question: Optional[str]) -> str:
    """Build a question-aware prefix containing the question only."""
    q = (question or "").strip()
    return f"Question: {q}\n" if q else ""


# =============================================================================
# Hugging Face NLI classifier: split loading from inference, so the model is
# loaded only ONCE per process and reused across every input file.
# =============================================================================


def load_hf_classifier(
    model_name: str,
    local_files_only: bool = True,
    use_safetensors: bool = False,
) -> Tuple[Any, Any, Dict[int, str]]:
    """Load a Hugging Face sequence-classification NLI model once."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        local_files_only=local_files_only,
        use_safetensors=use_safetensors,
    )
    model.eval()

    if getattr(model.config, "id2label", None):
        id2label = {
            int(index): str(label).lower()
            for index, label in model.config.id2label.items()
        }
    else:
        id2label = {
            0: "contradiction",
            1: "neutral",
            2: "entailment",
        }

    return tokenizer, model, id2label


def hf_nli_infer(
    tokenizer: Any,
    model: Any,
    id2label: Dict[int, str],
    pairs: List[Tuple[str, str]],
    device: torch.device,
    batch_size: int = 16,
    max_length: int = 512,
) -> List[Dict[str, Any]]:
    """Run an already-loaded Hugging Face NLI model on premise/hypothesis pairs."""
    outputs: List[Dict[str, Any]] = []

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        premises = [premise for premise, _ in batch]
        hypotheses = [hypothesis for _, hypothesis in batch]

        encoded = tokenizer(
            premises,
            hypotheses,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}

        with torch.no_grad():
            logits = model(**encoded).logits
            probabilities = logits.softmax(dim=-1).detach().cpu()

        for row in probabilities:
            predicted_index = int(torch.argmax(row).item())
            label = normalize_label(id2label.get(predicted_index, "neutral"))

            probability_map: Dict[str, float] = {}
            for class_index in range(row.shape[0]):
                raw_label = id2label.get(class_index, f"label_{class_index}")
                normalized = normalize_label(raw_label)
                probability_map[normalized] = float(row[class_index].item())

            outputs.append({
                "label": label,
                "probs": probability_map,
            })

    return outputs


# =============================================================================
# QA2D converter: split loading from inference, same rationale as above. The
# declarative statements it produces depend only on (question, answer), never
# on which NLI model is used downstream, so they are cached on disk and
# shared across every NLI model run (see the caching logic in main()).
# =============================================================================


QA2D_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_qa2d_model(
    model_name: str,
    local_files_only: bool = True,
    use_safetensors: bool = False,
    dtype: str = "float16",
) -> Tuple[Any, Any]:
    """
    Load the QA2D sequence-to-sequence converter once.

    By default this loads the model in float16, which roughly halves
    memory usage and meaningfully speeds up generation on recent GPUs
    (e.g. A100) compared to the float32 default used by
    from_pretrained(). Pass dtype="float32" to disable this if you hit
    numerical issues.
    """
    torch_dtype = QA2D_DTYPE_MAP.get(dtype, torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        local_files_only=local_files_only,
        use_safetensors=use_safetensors,
        torch_dtype=torch_dtype,
    )
    model.eval()
    return tokenizer, model


def qa2d_infer(
    tokenizer: Any,
    model: Any,
    qa_inputs: List[Tuple[str, str]],
    device: torch.device,
    prompt_template: str = "{question} </s> {answer}",
    batch_size: int = 16,
    max_length: int = 64,
    log_every: int = 10,
) -> List[str]:
    """
    Convert (question, answer) pairs into declarative statements using an
    already-loaded QA2D-style seq2seq model.

    This implements the "question conversion to a declarative statement"
    step described in Chen, Choi & Durrett (2021), building on the QA2D
    converter introduced by Demszky, Guu & Liang (2018).

    Progress is printed every `log_every` batches (with elapsed time and
    an ETA), since this step can take a long time on large inputs and
    would otherwise produce no output at all until it fully completes.
    """
    declaratives: List[str] = []

    total_items = len(qa_inputs)
    total_batches = (total_items + batch_size - 1) // batch_size
    start_time = time.time()

    for batch_index, start in enumerate(range(0, total_items, batch_size), start=1):
        batch = qa_inputs[start : start + batch_size]
        prompts = [
            prompt_template.format(question=question, answer=answer)
            for question, answer in batch
        ]

        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}

        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                max_length=max_length,
                num_beams=2,
                early_stopping=True,
            )

        decoded = tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        declaratives.extend(text.strip() for text in decoded)

        if batch_index % log_every == 0 or batch_index == total_batches:
            elapsed = time.time() - start_time
            items_done = min(start + batch_size, total_items)
            rate = items_done / elapsed if elapsed > 0 else 0.0
            remaining_items = total_items - items_done
            eta_seconds = remaining_items / rate if rate > 0 else float("nan")
            print(
                f"QA2D progress: batch {batch_index}/{total_batches} "
                f"({items_done}/{total_items} pairs), "
                f"elapsed={elapsed/60:.1f} min, "
                f"rate={rate:.1f} pairs/s, "
                f"ETA={eta_seconds/60:.1f} min",
                flush=True,
            )

    return declaratives


# =============================================================================
# QA2D declarative cache: persisted to disk as a human-readable list of
# {"question", "answer", "declarative"} records, so that:
#   - a single precompute run can populate it for all files at once;
#   - every subsequent NLI run (e.g. deberta, then roberta) can reuse it
#     without ever reloading the (heavy) QA2D model.
# =============================================================================


def load_qa2d_cache(path: Optional[str]) -> Dict[Tuple[str, str], str]:
    """Load a QA2D declarative cache from disk, or return an empty cache."""
    if not path or not os.path.exists(path):
        return {}

    with open(path, "r", encoding="utf-8") as cache_file:
        records = json.load(cache_file)

    cache: Dict[Tuple[str, str], str] = {}
    for record in records:
        key = (str(record["question"]), str(record["answer"]))
        cache[key] = str(record["declarative"])

    return cache


def save_qa2d_cache(path: Optional[str], cache: Dict[Tuple[str, str], str]) -> None:
    """Save a QA2D declarative cache to disk as a readable list of records."""
    if not path:
        return

    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)

    records = [
        {"question": question, "answer": answer, "declarative": declarative}
        for (question, answer), declarative in sorted(cache.items())
    ]

    with open(path, "w", encoding="utf-8") as cache_file:
        json.dump(records, cache_file, indent=2, ensure_ascii=False)


# =============================================================================
# OpenAI NLI classifier (unchanged in spirit: API-based, no local model to
# reload, so the "load once" concern does not apply here).
# =============================================================================


def openai_nli(
    model_name: str,
    comparisons: List[Dict[str, Any]],
    api_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Run an OpenAI model as a discrete NLI classifier.

    Each comparison must contain:
        - premise
        - hypothesis
        - mode: "plain", "qaware", or "qa2d"
        - question: required for qaware, unused otherwise

    Each mode uses its own system message:
        - "plain": a classic NLI instruction.
        - "qaware": a question-aware NLI instruction, with the question
          supplied exactly once in the user message.
        - "qa2d": an NLI instruction over two declarative statements
          that already embed the question and one candidate answer.
    """
    if OpenAI is None:
        raise RuntimeError(
            "The openai package is not installed or cannot be imported."
        )

    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=key)

    results: List[Dict[str, Any]] = []

    for comparison in comparisons:
        premise = str(comparison["premise"])
        hypothesis = str(comparison["hypothesis"])
        mode = str(comparison["mode"])
        question = comparison.get("question")

        if mode == "plain":
            system_message = PLAIN_SYSTEM_MESSAGE

            user_message = (
                f"Premise: {premise}\n"
                f"Hypothesis: {hypothesis}"
            )

        elif mode == "qaware":
            question_text = str(question or "").strip()

            if not question_text:
                results.append({
                    "label": "NLI_output_format_issue",
                    "probs": None,
                    "error": (
                        "Missing question for a question-aware "
                        "NLI comparison."
                    ),
                })
                continue

            system_message = QAWARE_SYSTEM_MESSAGE

            user_message = (
                f"Question: {question_text}\n\n"
                f"Premise answer: {premise}\n"
                f"Hypothesis answer: {hypothesis}"
            )

        elif mode == "qa2d":
            system_message = QA2D_SYSTEM_MESSAGE

            user_message = (
                f"Premise statement: {premise}\n"
                f"Hypothesis statement: {hypothesis}"
            )

        else:
            results.append({
                "label": "NLI_output_format_issue",
                "probs": None,
                "error": f"Unknown NLI mode: {mode!r}",
            })
            continue

        messages = [
            {
                "role": "system",
                "content": system_message,
            },
            {
                "role": "user",
                "content": user_message,
            },
        ]

        error = None

        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0,
            )

            content = response.choices[0].message.content or ""
            text = content.strip().lower()

            if text.startswith("entail"):
                label = "entailment"
            elif text.startswith("contra"):
                label = "contradiction"
            elif text.startswith("neutral"):
                label = "neutral"
            else:
                label = "NLI_output_format_issue"
                error = f"Unexpected model output: {content!r}"

        except Exception as exc:
            label = "NLI_output_format_issue"
            error = repr(exc)

        results.append({
            "label": label,
            "probs": None,
            "error": error,
        })

    return results


# =============================================================================
# Input parsing helpers
# =============================================================================


def get_qid(item: Dict[str, Any], index: int) -> str:
    """Extract an instance identifier, with a deterministic fallback."""
    reference = item.get("reference", {})

    if isinstance(reference, dict) and reference.get("id"):
        return str(reference["id"])

    for key in ("id", "qid", "example_id"):
        if item.get(key):
            return str(item[key])

    return f"index_{index}"


def get_reference_texts(
    item: Dict[str, Any],
    deduplicate: bool = True,
) -> List[str]:
    """
    Extract all non-empty reference answers associated with an instance.

    Exact duplicates are removed by default while preserving their original
    order. This follows the interpretation of T_n^* as a set of references.
    """
    reference = item.get("reference", {})

    if not isinstance(reference, dict):
        return []

    answers = reference.get("answers", {})

    if not isinstance(answers, dict):
        return []

    texts = answers.get("text", [])

    if isinstance(texts, str):
        texts = [texts]

    if not isinstance(texts, list):
        return []

    references = [
        str(text).strip()
        for text in texts
        if text is not None and str(text).strip()
    ]

    if deduplicate:
        references = list(dict.fromkeys(references))

    return references


def get_prediction_text(item: Dict[str, Any]) -> str:
    """Extract the most likely prediction from an input item."""
    most_likely_answer = item.get("most_likely_answer", {})

    if (
        isinstance(most_likely_answer, dict)
        and most_likely_answer.get("response") is not None
    ):
        return str(most_likely_answer["response"]).strip()

    return ""


def initialize_mode_results(references: List[str]) -> Dict[str, Any]:
    """Initialize the result structure for one evaluation mode."""
    return {
        "per_reference": [
            {
                "reference_index": reference_index,
                "reference": reference,
            }
            for reference_index, reference in enumerate(references)
        ],
        "category_counts": {
            category: 0
            for category in INTERPRETATIVE_CATEGORIES
        },
        "soft_category_distribution": {
            category: 0.0
            for category in INTERPRETATIVE_CATEGORIES
        },
    }


def load_instances_from_file(
    path: str,
    keep_duplicate_references: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Parse one predictions JSON file into a list of validated instances, plus
    simple parsing statistics. Raises ValueError if the file does not
    contain a top-level JSON list or contains a duplicate qid.
    """
    with open(path, "r", encoding="utf-8") as input_file:
        data = json.load(input_file)

    if not isinstance(data, list):
        raise ValueError(
            f"{path}: expected a top-level JSON list, without a "
            "'validation' key."
        )

    instances: List[Dict[str, Any]] = []
    seen_qids: Set[str] = set()

    stats = {
        "num_input_items": len(data),
        "num_skipped_invalid_items": 0,
        "num_skipped_missing_references": 0,
        "num_empty_predictions": 0,
    }

    for index, item in enumerate(data):
        if not isinstance(item, dict):
            stats["num_skipped_invalid_items"] += 1
            continue

        qid = get_qid(item, index)
        question = str(item.get("question", "") or "").strip()
        references = get_reference_texts(
            item,
            deduplicate=not keep_duplicate_references,
        )
        prediction = get_prediction_text(item)

        if not references:
            stats["num_skipped_missing_references"] += 1
            print(
                f"Warning: no valid reference found for qid={qid} in "
                f"{path}; instance skipped."
            )
            continue

        if qid in seen_qids:
            raise ValueError(
                f"Duplicate qid detected in {path}: {qid}. Each qid must "
                "identify exactly one dataset instance."
            )
        seen_qids.add(qid)

        if not prediction:
            stats["num_empty_predictions"] += 1
            print(f"Warning: empty prediction for qid={qid} in {path}.")

        instances.append({
            "qid": qid,
            "question": question,
            "references": references,
            "prediction": prediction,
        })

    return instances, stats


# =============================================================================
# Per-file NLI evaluation, using already-loaded models.
# =============================================================================


def process_one_file(
    pred_path: str,
    instances: List[Dict[str, Any]],
    parse_stats: Dict[str, int],
    args: argparse.Namespace,
    active_modes: List[str],
    is_openai: bool,
    device: torch.device,
    hf_bundle: Optional[Tuple[Any, Any, Dict[int, str]]],
    decl_cache: Dict[Tuple[str, str], str],
    fallback_counter: Dict[str, int],
) -> Dict[str, Any]:
    """Run the full NLI evaluation pipeline for one predictions file."""

    def get_declarative(question: str, answer: str) -> str:
        if not answer:
            return ""

        declarative = decl_cache.get((question, answer), "")
        if declarative:
            return declarative

        fallback_counter["count"] += 1
        return f"{question} {answer}".strip()

    num_instances = len(instances)

    output_obj: Dict[str, Any] = {
        "nli_model": args.nli_model,
        "offline": bool(args.offline),
        "setting_name": args.setting_name,
        "split_name": args.split_name,
        "interpretative_categories": INTERPRETATIVE_CATEGORIES,
        "active_modes": active_modes,
        "qa2d_model": None if args.skip_qa2d else args.qa2d_model,
        "source_file": pred_path,
        "splits": {},
        "stats": {
            **parse_stats,
            "num_evaluated_instances": num_instances,
            "num_reference_comparisons_per_mode": sum(
                len(instance["references"]) for instance in instances
            ),
            "comparison_level_category_counts": {
                mode: {category: 0 for category in INTERPRETATIVE_CATEGORIES}
                for mode in active_modes
            },
        },
        "category_rates": {},
    }

    if num_instances == 0:
        print(f"Warning: {pred_path} has no valid instance; skipping.")
        output_obj["splits"][args.split_name] = {}
        return output_obj

    split_results: Dict[str, Dict[str, Any]] = {}
    hf_pairs: List[Tuple[str, str]] = []
    openai_comparisons: List[Dict[str, Any]] = []
    pair_specs: List[Dict[str, Any]] = []

    setting = args.setting_name

    for instance in instances:
        qid = instance["qid"]
        question = instance["question"]
        references = instance["references"]
        prediction = instance["prediction"]

        split_results[qid] = {
            "question": question,
            "references": references,
            "num_references": len(references),
            "settings": {
                setting: {
                    "prediction": prediction,
                    **{
                        mode: initialize_mode_results(references)
                        for mode in active_modes
                    },
                }
            },
        }

        question_prefix = build_qaware_prefix(question)

        qaware_prediction_hf = (
            f"{question_prefix}Answer: {prediction}"
        ).strip()

        declarative_prediction = (
            get_declarative(question, prediction)
            if "qa2d" in active_modes
            else None
        )

        if "qa2d" in active_modes:
            split_results[qid]["settings"][setting]["qa2d"][
                "declarative_prediction"
            ] = declarative_prediction

        for reference_index, reference in enumerate(references):
            # 1. Plain: reference -> prediction
            hf_pairs.append((reference, prediction))
            openai_comparisons.append({
                "premise": reference, "hypothesis": prediction,
                "mode": "plain", "question": None,
            })
            pair_specs.append({
                "qid": qid, "setting": setting, "mode": "plain",
                "reference_index": reference_index, "direction": "ref_to_pred",
            })

            # 2. Plain: prediction -> reference
            hf_pairs.append((prediction, reference))
            openai_comparisons.append({
                "premise": prediction, "hypothesis": reference,
                "mode": "plain", "question": None,
            })
            pair_specs.append({
                "qid": qid, "setting": setting, "mode": "plain",
                "reference_index": reference_index, "direction": "pred_to_ref",
            })

            # 3. Question-aware: reference -> prediction
            qaware_reference_hf = (
                f"{question_prefix}Answer: {reference}"
            ).strip()
            hf_pairs.append((qaware_reference_hf, qaware_prediction_hf))
            openai_comparisons.append({
                "premise": reference, "hypothesis": prediction,
                "mode": "qaware", "question": question,
            })
            pair_specs.append({
                "qid": qid, "setting": setting, "mode": "qaware",
                "reference_index": reference_index, "direction": "ref_to_pred",
            })

            # 4. Question-aware: prediction -> reference
            hf_pairs.append((qaware_prediction_hf, qaware_reference_hf))
            openai_comparisons.append({
                "premise": prediction, "hypothesis": reference,
                "mode": "qaware", "question": question,
            })
            pair_specs.append({
                "qid": qid, "setting": setting, "mode": "qaware",
                "reference_index": reference_index, "direction": "pred_to_ref",
            })

            # 5 & 6. QA2D: declarative reference <-> declarative prediction
            if "qa2d" in active_modes:
                declarative_reference = get_declarative(question, reference)

                split_results[qid]["settings"][setting]["qa2d"][
                    "per_reference"
                ][reference_index]["declarative_reference"] = declarative_reference

                hf_pairs.append((declarative_reference, declarative_prediction))
                openai_comparisons.append({
                    "premise": declarative_reference,
                    "hypothesis": declarative_prediction,
                    "mode": "qa2d", "question": None,
                })
                pair_specs.append({
                    "qid": qid, "setting": setting, "mode": "qa2d",
                    "reference_index": reference_index, "direction": "ref_to_pred",
                })

                hf_pairs.append((declarative_prediction, declarative_reference))
                openai_comparisons.append({
                    "premise": declarative_prediction,
                    "hypothesis": declarative_reference,
                    "mode": "qa2d", "question": None,
                })
                pair_specs.append({
                    "qid": qid, "setting": setting, "mode": "qa2d",
                    "reference_index": reference_index, "direction": "pred_to_ref",
                })

    if not (len(hf_pairs) == len(openai_comparisons) == len(pair_specs)):
        raise RuntimeError(
            f"{pred_path}: internal comparison-count mismatch: "
            f"{len(hf_pairs)} HF pairs, {len(openai_comparisons)} OpenAI "
            f"comparisons, {len(pair_specs)} specs."
        )

    if is_openai:
        scored = openai_nli(
            args.nli_model,
            openai_comparisons,
            api_key=args.openai_api_key,
        )
    else:
        tokenizer, model, id2label = hf_bundle
        scored = hf_nli_infer(
            tokenizer,
            model,
            id2label,
            hf_pairs,
            device=device,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )

    if len(scored) != len(pair_specs):
        raise RuntimeError(
            f"{pred_path}: mismatch between NLI outputs and pair "
            f"specifications: received {len(scored)} scores for "
            f"{len(pair_specs)} pairs."
        )

    for spec, score in zip(pair_specs, scored):
        reference_result = (
            split_results[spec["qid"]]
            ["settings"][spec["setting"]]
            [spec["mode"]]["per_reference"][spec["reference_index"]]
        )
        reference_result[spec["direction"]] = score

    for qid, qinfo in split_results.items():
        for setting_name_, setting_info in qinfo["settings"].items():
            for mode in active_modes:
                mode_info = setting_info[mode]
                per_reference = mode_info["per_reference"]

                category_counts = {c: 0 for c in INTERPRETATIVE_CATEGORIES}

                for reference_result in per_reference:
                    if (
                        "ref_to_pred" not in reference_result
                        or "pred_to_ref" not in reference_result
                    ):
                        raise RuntimeError(
                            f"{pred_path}: missing bidirectional NLI result "
                            f"for qid={qid}, mode={mode}."
                        )

                    category = category_from_bidir(
                        reference_result["ref_to_pred"]["label"],
                        reference_result["pred_to_ref"]["label"],
                    )
                    reference_result["category"] = category
                    category_counts[category] += 1
                    output_obj["stats"][
                        "comparison_level_category_counts"
                    ][mode][category] += 1

                num_references = len(per_reference)
                soft_distribution = {
                    category: category_counts[category] / num_references
                    for category in INTERPRETATIVE_CATEGORIES
                }

                mode_info["category_counts"] = category_counts
                mode_info["soft_category_distribution"] = soft_distribution

    dataset_category_rates: Dict[str, Dict[str, float]] = {}

    for mode in active_modes:
        category_sums = {c: 0.0 for c in INTERPRETATIVE_CATEGORIES}

        for qinfo in split_results.values():
            distribution = (
                qinfo["settings"][args.setting_name]
                [mode]["soft_category_distribution"]
            )
            for category in INTERPRETATIVE_CATEGORIES:
                category_sums[category] += distribution[category]

        dataset_category_rates[mode] = {
            category: category_sums[category] / num_instances
            for category in INTERPRETATIVE_CATEGORIES
        }

    output_obj["category_rates"] = dataset_category_rates
    output_obj["splits"][args.split_name] = split_results

    return output_obj


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        "-p",
        required=True,
        nargs="+",
        help=(
            "One or more input JSON files, each containing a top-level "
            "list. Pass the whole array of files at once (e.g. "
            '"${json_files[@]}" in bash) so that models are loaded only '
            "once and reused across every file. Files are processed in "
            "the order given, so list higher-priority files first."
        ),
    )
    parser.add_argument(
        "--nli_model",
        "-m",
        default=None,
        help=(
            "Hugging Face NLI model name, for example "
            "microsoft/deberta-large-mnli, FacebookAI/roberta-large-mnli, "
            "or an OpenAI GPT model. Not required when --qa2d_only is set."
        ),
    )
    parser.add_argument(
        "--output_dir",
        "-o",
        default=None,
        help=(
            "Directory where one output JSON file per input file will be "
            "written. Filenames are generated automatically as "
            "'<nli_model_slug>_NLI_RES_<input_basename>.json'. Not "
            "required when --qa2d_only is set."
        ),
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--use_safetensors", action="store_true")
    parser.add_argument("--openai_api_key", default=None)
    parser.add_argument(
        "--setting_name",
        default="single_prediction",
        help="Name of the prediction setting stored in each output file.",
    )
    parser.add_argument(
        "--split_name",
        default="all",
        help="Name used in output_obj['splits'][split_name] for each file.",
    )
    parser.add_argument(
        "--keep_duplicate_references",
        action="store_true",
        help=(
            "Keep exact duplicate reference strings. By default, exact "
            "duplicates are removed because references are treated as a set."
        ),
    )
    parser.add_argument(
        "--skip_qa2d",
        action="store_true",
        help="Disable the qa2d mode entirely.",
    )
    parser.add_argument(
        "--qa2d_only",
        action="store_true",
        help=(
            "Only run the QA2D conversion step over every input file, "
            "update --qa2d_cache_file with any newly computed declarative "
            "statements, and exit without running any NLI inference. Use "
            "this as a one-off precompute step shared across multiple NLI "
            "models, so the (expensive) QA2D model is loaded and run only "
            "once for the whole batch of files."
        ),
    )
    parser.add_argument(
        "--qa2d_cache_file",
        default=None,
        help=(
            "Path to a JSON file caching (question, answer) -> declarative "
            "statement mappings. If it exists, it is loaded and reused "
            "(cache hits skip QA2D generation entirely). Any newly "
            "computed declaratives are written back to this path. Strongly "
            "recommended when evaluating the same files with multiple NLI "
            "models, so the QA2D model only has to run once in total."
        ),
    )
    parser.add_argument(
        "--qa2d_model",
        default="domenicrosati/question_converter-3b",
        help=(
            "Hugging Face seq2seq model used to convert (question, answer) "
            "pairs into declarative statements for the qa2d mode. Default "
            "is a T5-3B checkpoint republishing the question converter from "
            "Chen, Choi & Durrett (2021), fine-tuned on the (question, "
            "answer, declarative) triples annotated by Demszky, Guu & Liang "
            "(2018). This republished checkpoint is not maintained by the "
            "original paper authors; verify it still matches your needs."
        ),
    )
    parser.add_argument(
        "--qa2d_prompt_template",
        default="{question} </s> {answer}",
        help=(
            "Template used to format the (question, answer) input passed "
            "to --qa2d_model. Must contain {question} and {answer} "
            "placeholders."
        ),
    )
    parser.add_argument("--qa2d_batch_size", type=int, default=16)
    parser.add_argument("--qa2d_max_length", type=int, default=64)
    parser.add_argument(
        "--qa2d_dtype",
        default="float16",
        choices=["float32", "float16", "bfloat16"],
        help=(
            "Floating-point precision used to load --qa2d_model. float16 "
            "(default) roughly halves memory usage and speeds up "
            "generation on recent GPUs (e.g. A100) compared to float32. "
            "Switch to float32 only if you observe numerical issues."
        ),
    )
    parser.add_argument(
        "--qa2d_log_every",
        type=int,
        default=10,
        help=(
            "Print QA2D conversion progress (elapsed time, pairs/sec, "
            "ETA) every N batches, so long-running conversions are not "
            "silent."
        ),
    )
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch_size must be strictly positive.")
    if args.max_length <= 0:
        raise ValueError("--max_length must be strictly positive.")
    if args.qa2d_batch_size <= 0:
        raise ValueError("--qa2d_batch_size must be strictly positive.")
    if args.qa2d_max_length <= 0:
        raise ValueError("--qa2d_max_length must be strictly positive.")

    active_modes = (
        ["plain", "qaware"] if args.skip_qa2d else list(ALL_MODES)
    )

    if args.qa2d_only and "qa2d" not in active_modes:
        raise ValueError("--qa2d_only requires qa2d mode (do not pass --skip_qa2d).")

    if not args.qa2d_only:
        if not args.nli_model:
            raise ValueError("--nli_model is required unless --qa2d_only is set.")
        if not args.output_dir:
            raise ValueError("--output_dir is required unless --qa2d_only is set.")

    local_only = bool(args.offline)

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # Step 1: parse every input file once, and collect every unique
    # (question, answer) pair that will need a declarative statement.
    # =========================================================================

    per_file_instances: Dict[str, List[Dict[str, Any]]] = {}
    per_file_parse_stats: Dict[str, Dict[str, int]] = {}
    needed_keys: Set[Tuple[str, str]] = set()

    for pred_path in args.predictions:
        try:
            instances, parse_stats = load_instances_from_file(
                pred_path,
                keep_duplicate_references=args.keep_duplicate_references,
            )
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            print(f"Error parsing {pred_path}, skipping this file: {exc}")
            continue

        per_file_instances[pred_path] = instances
        per_file_parse_stats[pred_path] = parse_stats

        if "qa2d" in active_modes:
            for instance in instances:
                question = instance["question"]
                candidate_answers = list(instance["references"])
                if instance["prediction"]:
                    candidate_answers.append(instance["prediction"])
                for answer_text in candidate_answers:
                    if answer_text:
                        needed_keys.add((question, answer_text))

    print(
        f"Parsed {len(per_file_instances)}/{len(args.predictions)} input "
        f"files successfully."
    )

    # =========================================================================
    # Step 2: resolve QA2D declaratives. Load the cache from disk, compute
    # only the missing keys (ideally zero, if a precompute pass already
    # populated the shared cache file), and load the heavy QA2D model only
    # if there is at least one cache miss.
    # =========================================================================

    decl_cache = load_qa2d_cache(args.qa2d_cache_file)
    num_cache_hits_from_disk = sum(1 for key in needed_keys if key in decl_cache)
    missing_keys = [key for key in needed_keys if key not in decl_cache]

    if "qa2d" in active_modes:
        print(
            f"QA2D: {len(needed_keys)} unique (question, answer) pairs "
            f"needed, {num_cache_hits_from_disk} already cached, "
            f"{len(missing_keys)} to convert."
        )

        if missing_keys:
            qa2d_tokenizer, qa2d_model = load_qa2d_model(
                args.qa2d_model,
                local_files_only=local_only,
                use_safetensors=args.use_safetensors,
                dtype=args.qa2d_dtype,
            )
            qa2d_model.to(device)

            # Process missing keys in chunks and save the cache to disk
            # after each chunk, so that a crash, timeout, or node failure
            # partway through a large conversion (e.g. tens of thousands
            # of pairs) does not lose already-computed declaratives. A
            # re-run will pick up exactly where this one left off, since
            # load_qa2d_cache() is read again from scratch on restart.
            save_every_items = max(args.qa2d_batch_size * 50, 500)
            num_converted_so_far = 0

            for chunk_start in range(0, len(missing_keys), save_every_items):
                chunk = missing_keys[chunk_start : chunk_start + save_every_items]

                declaratives = qa2d_infer(
                    qa2d_tokenizer,
                    qa2d_model,
                    chunk,
                    device=device,
                    prompt_template=args.qa2d_prompt_template,
                    batch_size=args.qa2d_batch_size,
                    max_length=args.qa2d_max_length,
                    log_every=args.qa2d_log_every,
                )
                for key, declarative_text in zip(chunk, declaratives):
                    decl_cache[key] = declarative_text

                num_converted_so_far += len(chunk)
                save_qa2d_cache(args.qa2d_cache_file, decl_cache)
                print(
                    f"QA2D: checkpoint saved, "
                    f"{num_converted_so_far}/{len(missing_keys)} new pairs "
                    "converted and cached so far."
                )

            print(f"QA2D: converted and cached {len(missing_keys)} new pairs.")

    if args.qa2d_only:
        print("--qa2d_only set: exiting after the QA2D precompute step.")
        return

    # =========================================================================
    # Step 3: load the NLI classifier once (skipped for OpenAI models, which
    # are called through the API instead).
    # =========================================================================

    is_openai = args.nli_model.lower().startswith("gpt")
    hf_bundle = None

    if not is_openai:
        tokenizer, model, id2label = load_hf_classifier(
            args.nli_model,
            local_files_only=local_only,
            use_safetensors=args.use_safetensors,
        )
        model.to(device)
        hf_bundle = (tokenizer, model, id2label)

    os.makedirs(args.output_dir, exist_ok=True)
    model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.nli_model)

    fallback_counter = {"count": 0}
    num_files_done = 0
    num_files_failed = 0

    # =========================================================================
    # Step 4: evaluate every file, reusing the already-loaded NLI model.
    # Files are processed in the order given in --predictions, so listing
    # higher-priority files first (e.g. trivia files) means their results
    # are written out earliest.
    # =========================================================================

    for file_index, pred_path in enumerate(args.predictions, start=1):
        if pred_path not in per_file_instances:
            continue  # already skipped at parse time, with a warning printed

        instances = per_file_instances[pred_path]
        parse_stats = per_file_parse_stats[pred_path]

        base_name = os.path.splitext(os.path.basename(pred_path))[0]
        out_file = os.path.join(
            args.output_dir, f"{model_slug}_NLI_RES_{base_name}.json"
        )

        print(f"[{file_index}/{len(args.predictions)}] {pred_path} -> {out_file}")

        try:
            output_obj = process_one_file(
                pred_path=pred_path,
                instances=instances,
                parse_stats=parse_stats,
                args=args,
                active_modes=active_modes,
                is_openai=is_openai,
                device=device,
                hf_bundle=hf_bundle,
                decl_cache=decl_cache,
                fallback_counter=fallback_counter,
            )
        except Exception as exc:
            num_files_failed += 1
            print(f"Error processing {pred_path}, skipping this file: {exc}")
            continue

        with open(out_file, "w", encoding="utf-8") as output_file:
            json.dump(output_obj, output_file, indent=2, ensure_ascii=False)

        num_files_done += 1

    if fallback_counter["count"] > 0:
        print(
            f"Warning: {fallback_counter['count']} declarative lookups fell "
            "back to plain concatenation (cache miss not covered by the "
            "QA2D step above)."
        )

    print(
        f"Finished: {num_files_done} files written, "
        f"{num_files_failed} files failed."
    )


if __name__ == "__main__":
    main()
