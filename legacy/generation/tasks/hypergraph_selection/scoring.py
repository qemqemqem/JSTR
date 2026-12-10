import os
import re
import sys

sys.path.append(os.getcwd())

from generation.tasks.hypergraph_selection.hypergraph_selection import HypergraphSelectionTask


def score_answer(question, answer):
    """Score an LLM response to an exact hypergraph subset selection problem."""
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

    task = HypergraphSelectionTask.from_guide_dict(question["scoring_guide"])

    valid_items = sorted(task.items, key=len, reverse=True)
    if valid_items:
        pattern = re.compile(r"\b(?:" + "|".join(re.escape(it) for it in valid_items) + r")\b")
        seen = set()
        selected = []
        for item in pattern.findall(extracted):
            if item not in seen:
                seen.add(item)
                selected.append(item)
    else:
        selected = []

    metrics = task.evaluate_selection(selected[: task.set_size])
    metrics["len_response"] = len(answer_text)
    return metrics
