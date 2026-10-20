Code for *"Beyond Equivalence: Diagnosing LLM predictive behavior via Bidirectional Natural Language Inference"* 

An interpretable evaluation framework for open-ended question answering based on bidirectional natural language inference, designed to diagnose predictive behavior and identify cases requiring human verification.

**Research Area Keywords:** question answering, evaluation, natural language inference, textual entailment, interpretability, human evaluation


We introduce an interpretable evaluation framework that characterizes how predictions relate to the information contained in the available references. We first convert question--answer pairs into self-contained declarative statements and then apply bidirectional Natural Language Inference (NLI). The resulting NLI outcomes are mapped to six interpretable categories that distinguish what can and cannot be inferred from the available references:



Each interpretative category captures a distinct semantic relationship between the information conveyed by the prediction and that contained in the reference answer, as described bellow:
- *Equivalence:* The prediction conveys the same information as the reference answer.
This is typically captured by traditional evaluation metrics based on similarity. At the model level, a predominance of such predictions is interpreted as *reference mimicry*, reflecting a tendency to reproduce the informational content captured by the available references.
- *Generalization:* The prediction is more general than the reference answer while remaining fully supported by it. A predominance of such predictions may be interpreted as *cautiousness*, reflecting a tendency to avoid strong informational commitments under uncertainty. Such behavior can be desirable in high-stakes applications, where incorrect details may have serious consequences. However, generalized answers provide less information and may be insufficient for practical use.
- *Specialization:* The prediction provides more specific information than the reference, potentially introducing additional details. While such answers may be correct, their validity cannot be confirmed solely based on the reference. A strong presence of this category reflects  *informational commitment*, i.e., a tendency to assert information beyond what is explicitly supported by the available references. Such specialization may be beneficial in some applications but also carries a risk of hallucination.
- *Compatibility:* the reference does not provide sufficient information to determine the correctness of the prediction. Such cases often involve plausible but unverifiable answers or alternative formulations that fall outside the scope of the reference. A predominance of this category is interpreted as *alignment drift*, reflecting a tendency to generate responses that remain broadly consistent with the reference while diverging from its informational content. 
- *Clear mistake:* The prediction directly contradicts the reference. This configuration corresponds to a clear factual error that can be automatically refuted based on the reference. It is a strong signal of incorrectness. Frequent occurrences of this category reflect *factual unreliability*.
- *NLI inconsistency:* This may arise in practice due to limitations of the NLI model itself. Their presence may indicate either model instability or semantic ambiguity that challenges automatic resolution.


# Installation

python3 -m venv ~/venvs/bi-nli-diag
source ~/venvs/bi-nli-diag/bin/activate
python -m pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124

python -m pip install -r requirements.txt
