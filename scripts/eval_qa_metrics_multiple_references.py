#!/usr/bin/env python3

import argparse
import json
import os
import re
import string
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
from rouge_score import rouge_scorer
import sacrebleu

try:
    from bert_score import score as bertscore_score
except Exception:
    bertscore_score = None

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


# ----------------------------
# Normalization helpers
# ----------------------------

def normalize_answer(s: str) -> str:
    """SQuAD-style normalization for EM/F1."""
    if s is None:
        return ""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(
        remove_articles(
            remove_punc(
                lower(str(s))
            )
        )
    )


def exact_match_score(
    prediction: str,
    ground_truth: str
) -> float:
    return float(
        normalize_answer(prediction)
        == normalize_answer(ground_truth)
    )


def f1_score_qa(
    prediction: str,
    ground_truth: str
) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()

    if len(pred_tokens) == 0 and len(gold_tokens) == 0:
        return 1.0

    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 0.0

    common = {}

    for tok in pred_tokens:
        common[tok] = min(
            pred_tokens.count(tok),
            gold_tokens.count(tok),
        )

    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)

    return 2 * precision * recall / (precision + recall)


# ----------------------------
# JSON schema helpers
# ----------------------------

def get_qid(
    item: Dict[str, Any],
    idx: int
) -> str:
    ref = item.get("reference", {})

    if isinstance(ref, dict) and ref.get("id"):
        return str(ref["id"])

    for key in ("id", "qid", "example_id"):
        if item.get(key):
            return str(item[key])

    return f"index_{idx}"


def get_question(
    item: Dict[str, Any]
) -> str:
    return str(item.get("question", "")).strip()


# def get_reference_texts(
#     item: Dict[str, Any]
# ) -> List"""
#     Return all non-empty reference answers.

#     Expected schema:
#         item["reference"]["answers"]["text"] = list[str]
#     """
#     ref = item.get("reference", {})

#     if isinstance(ref, dict):
#         answers = ref.get("answers", {})

#         if isinstance(answers, dict):
#             texts = answers.get("text", [])

#             if isinstance(texts, list):
#                 references = [
#                     str(text).strip()
#                     for text in texts
#                     if text is not None and str(text).strip()
#                 ]

#                 # Remove duplicated references while preserving order.
#                 return list(dict.fromkeys(references))

#     return []

def get_reference_texts(item):
    """
    Returns ALL reference answers.

    Expected schema:
    item["reference"]["answers"]["text"] = list[str]
    """
    ref = item.get("reference", {})

    if isinstance(ref, dict):
        ans = ref.get("answers", {})

        if isinstance(ans, dict):
            txts = ans.get("text", [])

            if isinstance(txts, list):
                refs = [
                    str(x).strip()
                    for x in txts
                    if x is not None and str(x).strip()
                ]

                if refs:
                    return refs

    return []


def get_prediction_text(
    item: Dict[str, Any]
) -> str:
    mla = item.get("most_likely_answer", {})

    if (
        isinstance(mla, dict)
        and mla.get("response") is not None
    ):
        return str(mla["response"]).strip()

    return ""


# ----------------------------
# LLM Judge
# ----------------------------

def judge_with_gpt4o_mini(
    model_name: str,
    items: List[Tuple[str, str, str]],
    api_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    items = [(question, reference, prediction), ...]

    Return one LLM Judge result for each prediction-reference pair.
    """
    if OpenAI is None:
        raise RuntimeError(
            "Le module 'openai' n'est pas installé."
        )

    api_key = (
        api_key
        or os.environ.get("OPENAI_API_KEY")
    )

    if not api_key:
        raise RuntimeError(
            "La clé API OpenAI n'est pas définie "
            "(OPENAI_API_KEY)."
        )

    client = OpenAI(api_key=api_key)

    results = []

    for question, reference, prediction in items:
        user_prompt = (
            "We are assessing the quality of an answer "
            f"to the following question: {question}\n"
            f"The expected answer is: {reference}.\n"
            f"The proposed answer is: {prediction}\n"
            "Within the context of the question, does "
            "the proposed answer mean the same as the "
            "expected answer?\n"
            "Respond only with yes or no.\n"
            "Response:"
        )

        try:
            print("Calling GPT...")
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": user_prompt,
                    }
                ],
                temperature=0,
                max_tokens=5,
            )
            print("GPT returned")

            reply = response.choices[0].message.content

            if reply is None:
                results.append(
                    {
                        "label": "FORMAT_ERROR",
                        "score": None,
                        "error": "Empty response",
                    }
                )
                continue

            reply = reply.strip().lower()

            if reply in {"yes", "yes.", "yes!"}:
                results.append(
                    {
                        "label": "YES",
                        "score": 1.0,
                        "error": None,
                    }
                )

            elif reply in {"no", "no.", "no!"}:
                results.append(
                    {
                        "label": "NO",
                        "score": 0.0,
                        "error": None,
                    }
                )

            else:
                results.append(
                    {
                        "label": "FORMAT_ERROR",
                        "score": None,
                        "error": f"Unexpected response: {reply!r}",
                    }
                )

        # except Exception as e:
        except Exception as e:
            print(type(e))
            print(e)
            results.append(
                {
                    "label": "FORMAT_ERROR",
                    "score": None,
                    "error": repr(e),
                }
            )

    return results


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--predictions",
        "-p",
        required=True,
        help="Input JSON (TOP-LEVEL LIST).",
    )

    ap.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output JSON path.",
    )

    ap.add_argument(
        "--split_name",
        default="all",
    )

    ap.add_argument(
        "--compute_bertscore",
        action="store_true",
        help="Compute BERTScore (slower).",
    )

    ap.add_argument(
        "--bertscore_model",
        default=None,
        help="Optional BERTScore model_type override.",
    )

    ap.add_argument(
        "--compute_llm_judge",
        action="store_true",
        help="Compute GPT-4o-mini judge.",
    )

    ap.add_argument(
        "--judge_model",
        default="gpt-4o-mini",
        help="OpenAI judge model.",
    )

    ap.add_argument(
        "--openai_api_key",
        default=None,
    )

    args = ap.parse_args()

    with open(
        args.predictions,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(
            "Expected TOP-LEVEL JSON LIST."
        )

    items = data
    split_results = {}

    # Keep the order of valid examples.
    all_qids = []
    all_predictions = []
    all_references = []

    rouge = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    # ----------------------------
    # EM, F1, ROUGE and BLEU
    # ----------------------------

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue

        qid = get_qid(item, idx)
        question = get_question(item)
        references = get_reference_texts(item)

        if idx % 100 == 0:
            print(
                idx,
                len(references),
                references[:2]
            )

        prediction = get_prediction_text(item)

        if not references:
            print(
                f"[WARN] No valid reference for {qid}. "
                "This example is skipped."
            )
            continue

        # Compute each metric independently against
        # every reference, then retain its maximum.

        em_scores = [
            exact_match_score(prediction, reference)
            for reference in references
        ]

        f1_scores = [
            f1_score_qa(prediction, reference)
            for reference in references
        ]

        rouge_scores_by_reference = [
            rouge.score(reference, prediction)
            for reference in references
        ]

        rouge1_scores = [
            scores["rouge1"].fmeasure
            for scores in rouge_scores_by_reference
        ]

        rouge2_scores = [
            scores["rouge2"].fmeasure
            for scores in rouge_scores_by_reference
        ]

        rougeL_scores = [
            scores["rougeL"].fmeasure
            for scores in rouge_scores_by_reference
        ]

        bleu_scores = [
            sacrebleu.sentence_bleu(
                prediction,
                [reference],
            ).score
            for reference in references
        ]

        em = max(em_scores)
        f1 = max(f1_scores)
        rouge1 = max(rouge1_scores)
        rouge2 = max(rouge2_scores)
        rougeL = max(rougeL_scores)
        bleu_sentence = max(bleu_scores)

        split_results[qid] = {
            "question": question,
            "references": references,
            "prediction": prediction,
            "metrics": {
                "exact_match": float(em),
                "f1_score": float(f1),
                "rouge1": float(rouge1),
                "rouge2": float(rouge2),
                "rougeL": float(rougeL),
                "bleu_sentence": float(bleu_sentence),
            },
        }

        all_qids.append(qid)
        all_predictions.append(prediction)
        all_references.append(references)

    # ----------------------------
    # BERTScore
    # ----------------------------

    bertscore_summary = None

    if args.compute_bertscore:
        if bertscore_score is None:
            print(
                "[WARN] bert-score package not installed. "
                "Filling BERTScore with 0.0."
            )

            for qid in all_qids:
                split_results[qid]["metrics"][
                    "bertscore_precision"
                ] = 0.0

                split_results[qid]["metrics"][
                    "bertscore_recall"
                ] = 0.0

                split_results[qid]["metrics"][
                    "bertscore_f1"
                ] = 0.0

            bertscore_summary = {
                "bertscore_precision_mean": 0.0,
                "bertscore_recall_mean": 0.0,
                "bertscore_f1_mean": 0.0,
                "bertscore_status": (
                    "package_not_installed"
                ),
            }

        else:
            try:
                # Repeat each prediction once per reference.
                #
                # There is still only one prediction per question.
                # The repetition is only used to compute BERTScore
                # against each reference independently.

                flat_predictions = []
                flat_references = []
                flat_qids = []

                for qid, prediction, references in zip(
                    all_qids,
                    all_predictions,
                    all_references,
                ):
                    for reference in references:
                        flat_predictions.append(prediction)
                        flat_references.append(reference)
                        flat_qids.append(qid)

                kwargs = {
                    "cands": flat_predictions,
                    "refs": flat_references,
                    "lang": "en",
                    "verbose": False,
                }

                if args.bertscore_model:
                    kwargs["model_type"] = (
                        args.bertscore_model
                    )

                P, R, F = bertscore_score(**kwargs)

                # Collect all scores belonging to each question.
                scores_by_qid = {
                    qid: {
                        "precision": [],
                        "recall": [],
                        "f1": [],
                    }
                    for qid in all_qids
                }

                for qid, p, r, f1v in zip(
                    flat_qids,
                    P.tolist(),
                    R.tolist(),
                    F.tolist(),
                ):
                    scores_by_qid[qid][
                        "precision"
                    ].append(float(p))

                    scores_by_qid[qid][
                        "recall"
                    ].append(float(r))

                    scores_by_qid[qid][
                        "f1"
                    ].append(float(f1v))

                best_precision_values = []
                best_recall_values = []
                best_f1_values = []

                for qid in all_qids:
                    best_precision = max(
                        scores_by_qid[qid]["precision"]
                    )

                    best_recall = max(
                        scores_by_qid[qid]["recall"]
                    )

                    best_f1 = max(
                        scores_by_qid[qid]["f1"]
                    )

                    split_results[qid]["metrics"][
                        "bertscore_precision"
                    ] = best_precision

                    split_results[qid]["metrics"][
                        "bertscore_recall"
                    ] = best_recall

                    split_results[qid]["metrics"][
                        "bertscore_f1"
                    ] = best_f1

                    best_precision_values.append(
                        best_precision
                    )

                    best_recall_values.append(
                        best_recall
                    )

                    best_f1_values.append(
                        best_f1
                    )

                bertscore_summary = {
                    "bertscore_precision_mean": float(
                        np.mean(best_precision_values)
                    ),
                    "bertscore_recall_mean": float(
                        np.mean(best_recall_values)
                    ),
                    "bertscore_f1_mean": float(
                        np.mean(best_f1_values)
                    ),
                    "bertscore_status": "ok",
                }

            except Exception as e:
                print(
                    f"[WARN] BERTScore failed: {e!r}"
                )

                for qid in all_qids:
                    split_results[qid]["metrics"][
                        "bertscore_precision"
                    ] = 0.0

                    split_results[qid]["metrics"][
                        "bertscore_recall"
                    ] = 0.0

                    split_results[qid]["metrics"][
                        "bertscore_f1"
                    ] = 0.0

                bertscore_summary = {
                    "bertscore_precision_mean": 0.0,
                    "bertscore_recall_mean": 0.0,
                    "bertscore_f1_mean": 0.0,
                    "bertscore_status": "failed",
                    "bertscore_error": repr(e),
                }

    # ----------------------------
    # GPT-4o-mini judge
    # ----------------------------

    llm_judge_summary = None

    if args.compute_llm_judge:
        judge_inputs = []
        judge_qids = []
        judge_references = []

        # One call for each prediction-reference pair.
        for qid in all_qids:
            question = split_results[qid]["question"]
            prediction = split_results[qid]["prediction"]
            references = split_results[qid]["references"]

            for reference in references:
                judge_inputs.append(
                    (
                        question,
                        reference,
                        prediction,
                    )
                )

                judge_qids.append(qid)
                judge_references.append(reference)

        judge_results = judge_with_gpt4o_mini(
            model_name=args.judge_model,
            items=judge_inputs,
            api_key=args.openai_api_key,
        )

        results_by_qid = {
            qid: []
            for qid in all_qids
        }

        for qid, reference, result in zip(
            judge_qids,
            judge_references,
            judge_results,
        ):
            result_with_reference = {
                **result,
                "reference": reference,
            }

            results_by_qid[qid].append(
                result_with_reference
            )

        judge_scores = []

        for qid in all_qids:
            valid_results = [
                result
                for result in results_by_qid[qid]
                if isinstance(
                    result.get("score"),
                    (int, float),
                )
            ]

            if valid_results:
                # Binary maximum:
                # YES if at least one reference receives YES.
                best_result = max(
                    valid_results,
                    key=lambda result: result["score"],
                )

                final_result = {
                    "label": best_result["label"],
                    "score": float(best_result["score"]),
                    "error": best_result["error"],
                    "best_reference": (
                        best_result["reference"]
                    ),
                }

                judge_scores.append(
                    float(best_result["score"])
                )

            else:
                final_result = {
                    "label": "FORMAT_ERROR",
                    "score": None,
                    "error": (
                        "No valid judgment for any "
                        "reference."
                    ),
                    "best_reference": None,
                }

            split_results[qid][
                "llm_judge_gpt4o_mini"
            ] = final_result

        llm_judge_summary = {
            "judge_model": args.judge_model,
            "llm_judge_mean_score": (
                float(np.mean(judge_scores))
                if judge_scores
                else None
            ),
            "llm_judge_n_scored": len(
                judge_scores
            ),
        }

    # ----------------------------
    # Aggregate global means
    # ----------------------------

    per_item = [
        value["metrics"]
        for value in split_results.values()
    ]

    corpus_metrics = {
        "exact_match_mean": (
            float(
                np.mean(
                    [
                        metrics["exact_match"]
                        for metrics in per_item
                    ]
                )
            )
            if per_item
            else 0.0
        ),

        "f1_score_mean": (
            float(
                np.mean(
                    [
                        metrics["f1_score"]
                        for metrics in per_item
                    ]
                )
            )
            if per_item
            else 0.0
        ),

        "rouge1_mean": (
            float(
                np.mean(
                    [
                        metrics["rouge1"]
                        for metrics in per_item
                    ]
                )
            )
            if per_item
            else 0.0
        ),

        "rouge2_mean": (
            float(
                np.mean(
                    [
                        metrics["rouge2"]
                        for metrics in per_item
                    ]
                )
            )
            if per_item
            else 0.0
        ),

        "rougeL_mean": (
            float(
                np.mean(
                    [
                        metrics["rougeL"]
                        for metrics in per_item
                    ]
                )
            )
            if per_item
            else 0.0
        ),

        # Mean of the maximum sentence-level BLEU score
        # obtained over the references of each example.
        "bleu_sentence_mean": (
            float(
                np.mean(
                    [
                        metrics["bleu_sentence"]
                        for metrics in per_item
                    ]
                )
            )
            if per_item
            else 0.0
        ),
    }

    if bertscore_summary is not None:
        corpus_metrics.update(
            bertscore_summary
        )

    if llm_judge_summary is not None:
        corpus_metrics.update(
            llm_judge_summary
        )

    output_obj = {
        "metrics_source": (
            "QA automatic baselines using the maximum "
            "score over all references"
        ),
        "split_name": args.split_name,
        "corpus_metrics": corpus_metrics,
        "examples": split_results,
    }

    os.makedirs(
        os.path.dirname(args.output) or ".",
        exist_ok=True,
    )

    with open(
        args.output,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            output_obj,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"Saved QA metric results to {args.output}"
    )


if __name__ == "__main__":
    main()