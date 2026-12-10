import re
import os
import sys

# This is necessary because of the way that lm_eval runs this file
sys.path.append(os.getcwd())

from generation.tasks.dinner_party.dinner_party import DinnerParty

def score_answer(question, answer):
    """
    Score the given answer based on the scoring guide using the DinnerParty class.

    Args:
    scoring_guide (dict): A dictionary containing the scoring guide information.
    answer (str or dict): The model's response to the dinner party question.

    Returns:
    dict: A dictionary containing the score and other relevant information.
    """
    # Extract answer text
    print()
    print(f"Raw Answer: {answer[:100]}...")
    if isinstance(answer, dict):
        answer_text = answer.get('text', '')
    elif isinstance(answer, list) and len(answer) > 0:
        answer_text = str(answer[0])
    else:
        answer_text = str(answer)

    # Find the "Answer:" part in the response
    match = re.search(r'Answer:\s*([^"\n]+)', answer_text)
    if match:
        answer_text = match.group(1).strip()
    else:
        # If no "Answer:" found, try to find names at the end of the response
        lines = [line.strip() for line in answer_text.split('\n') if line.strip()]
        answer_text = lines[-1] if lines else ""

    scoring_guide = question['scoring_guide']

    # Create the DinnerParty object from the scoring guide
    # print(f"SCORING GUIDE: {scoring_guide}")
    print(f"ANSWER: {answer_text}")
    dinner_party = DinnerParty.from_dict(scoring_guide)
    # print(f"DINNER PARTY: {dinner_party.random_scoring_rules}")

    # Extract valid unique guest names in order of appearance, ignoring prose words like "I" or "Done"
    valid_names = sorted(dinner_party.options, key=len, reverse=True)
    if valid_names:
        name_pattern = re.compile(r'\b(?:' + '|'.join(re.escape(name) for name in valid_names) + r')\b')
        seen = set()
        names = []
        for name in name_pattern.findall(answer_text):
            if name not in seen:
                seen.add(name)
                names.append(name)
    else:
        names = []
    selected_set = names[:dinner_party.set_size]  # Take only the required number of unique valid names

    # Score the selected set
    score = dinner_party.score_set(selected_set, debug=False)
    print(f"Score: {score}, compared to {dinner_party.target_score} target score")

    # Get the score statistics
    score_stats = dinner_party.get_score_statistics(score)

    return {
        "dinner_score": score,
        "percentile": score_stats['percentile'],
        "ranking": score_stats['ranking'],
        "normalized_score": score_stats['normalized_score'],
        "rank_normalized_score": score_stats['rank_normalized_score'],
        "percent_of_max": score_stats['percent_of_max'],
        "len_response": len(str(answer)),
    }
