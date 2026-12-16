from jstr.tasks.hypergraph_selection import HypergraphSelectionTask, score_hypergraph_response
from jstr.tasks.match_k import MatchKCard, MatchKGame, score_match_k_response
from jstr.tasks.python_binary import (
    BinaryExactStats,
    PythonBinaryTask,
    eval_python_binary_tool,
    score_python_binary_eval_response,
    score_python_binary_response,
)
from jstr.tasks.python_subset import (
    GeneratedFunc,
    PythonSubsetTask,
    SubsetExactStats,
    eval_python_subset_tool,
    score_python_subset_response,
)
from jstr.tasks.sequential_depth import SequentialDepthTask, score_sequential_depth_response
from jstr.tasks.transform_portfolio import (
    TransformPortfolioTask,
    TransformSpec,
    eval_candidate_tool,
    score_transform_portfolio_response,
)
from jstr.tasks.zebra import Clue, SolverTrace, ZebraTask, score_zebra_response, solve_zebra

TASK_SCORERS = {
    "match_k": score_match_k_response,
    "sequential_depth": score_sequential_depth_response,
    "zebra": score_zebra_response,
    "transform_portfolio": score_transform_portfolio_response,
    "python_subset": score_python_subset_response,
    "python_binary": score_python_binary_response,
    "python_binary_eval": score_python_binary_eval_response,
    "hypergraph_selection": score_hypergraph_response,
}

__all__ = [
    "MatchKCard",
    "MatchKGame",
    "SequentialDepthTask",
    "Clue",
    "SolverTrace",
    "ZebraTask",
    "solve_zebra",
    "TransformSpec",
    "TransformPortfolioTask",
    "eval_candidate_tool",
    "GeneratedFunc",
    "SubsetExactStats",
    "PythonSubsetTask",
    "eval_python_subset_tool",
    "score_python_subset_response",
    "BinaryExactStats",
    "PythonBinaryTask",
    "eval_python_binary_tool",
    "score_python_binary_response",
    "score_python_binary_eval_response",
    "HypergraphSelectionTask",
    "TASK_SCORERS",
]
