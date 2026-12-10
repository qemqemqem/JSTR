import os
import re
import string
import sys

sys.path.append(os.getcwd())


def score_answer(question, answer):
    """Score an LLM response to a sequential-depth state tracking problem."""
    if isinstance(answer, dict):
        answer_text = answer.get("text", "")
    elif isinstance(answer, list) and len(answer) > 0:
        answer_text = str(answer[0])
    else:
        answer_text = str(answer)

    match = re.search(r'Answer:\s*([^"\n]+)', answer_text)
    if match:
        extracted = match.group(1).strip()
    else:
        lines = [line.strip() for line in answer_text.split("\n") if line.strip()]
        extracted = lines[-1] if lines else ""

    extracted = re.sub(r"\s*Done\.?\s*$", "", extracted).strip()

    guide = question["scoring_guide"]
    group_size = int(guide["group_size"])
    valid_syms = set(string.ascii_uppercase[:group_size])
    target_sym = guide["final_symbol"]

    sym_matches = re.findall(r"\b([A-Z])\b", extracted.upper())
    predicted = sym_matches[0] if sym_matches else ""

    is_valid_sym = predicted in valid_syms
    is_exact = predicted == target_sym

    return {
        "exact_match": float(is_exact),
        "valid_symbol": float(is_valid_sym),
        "len_response": len(answer_text),
    }
