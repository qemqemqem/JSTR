import os
import re
import sys

sys.path.append(os.getcwd())

from generation.tasks.match_k.match_k import MatchKCard, MatchKGame


def score_answer(question, answer):
    """Score an LLM response to a Match-k problem."""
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
    k = int(guide["k"])
    modulus = int(guide["modulus"])
    dim = int(guide["dim"])
    style = guide.get("style", "vector")
    board = [MatchKCard.from_dict(c) for c in guide["board"]]
    board_set = set(board)

    try:
        tokens = [t.strip().rstrip(".") for t in extracted.split(",") if t.strip()]
        selected_cards = [
            MatchKCard.from_code(tok, modulus=modulus, dim=dim, style=style)
            for tok in tokens
        ]
    except Exception:
        selected_cards = []

    has_k_distinct = len(selected_cards) == k and len(set(selected_cards)) == k
    is_valid_tuple = has_k_distinct and MatchKGame.is_valid_match(
        selected_cards, k=k, modulus=modulus, dim=dim
    )
    is_in_board = has_k_distinct and all(c in board_set for c in selected_cards)
    is_near = (
        is_in_board
        and not is_valid_tuple
        and MatchKGame.is_near_set(selected_cards, k=k, modulus=modulus, dim=dim)
    )

    return {
        "exact_match": float(is_valid_tuple and is_in_board),
        "valid_but_not_present": float(is_valid_tuple and not is_in_board),
        "present_but_invalid": float(is_in_board and not is_valid_tuple),
        "fell_for_near_set": float(is_near),
        "len_response": len(answer_text),
    }
