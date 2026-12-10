#!/bin/bash
set -euo pipefail

# Run the unified JSTR dissociation suite via lm-evaluation-harness.
# Supports OpenAI, Anthropic, local HuggingFace/vLLM, or custom parallel/diffusion
# model backends registered with lm_eval.

MODEL_BACKEND="openai-chat-completions"
MODEL_ARGS="model=gpt-4o"
INCLUDE_PATH="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT_PATH="lm_eval/tasks/jstr_suite/results"
TASKS="jstr_match_k,jstr_hypergraph_selection,jstr_sequential_depth"
LIMIT=""

show_help() {
    cat <<EOF
Usage: $0 [OPTIONS]
Run the unified JSTR dissociation suite (Match-k, Hypergraph Selection, Sequential Depth).

Options:
  -b, --backend BACKEND     lm_eval --model backend (default: openai-chat-completions;
                            e.g., anthropic-chat-completions, hf, vllm, local-completions)
  -a, --model-args ARGS     lm_eval --model_args string (default: model=gpt-4o)
  -t, --tasks TASKS         Comma-separated task list (default: $TASKS)
  -o, --output PATH         Output directory (default: $OUTPUT_PATH)
  -l, --limit N             Optional sample limit per task
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -b|--backend) MODEL_BACKEND="$2"; shift 2 ;;
        -a|--model-args) MODEL_ARGS="$2"; shift 2 ;;
        -t|--tasks) TASKS="$2"; shift 2 ;;
        -o|--output) OUTPUT_PATH="$2"; shift 2 ;;
        -l|--limit) LIMIT="$2"; shift 2 ;;
        -h|--help) show_help; exit 0 ;;
        *) echo "Unknown option: $1"; show_help; exit 1 ;;
    esac
done

CMD=(
    lm_eval
    --model "$MODEL_BACKEND"
    --model_args "$MODEL_ARGS"
    --include_path "$INCLUDE_PATH"
    --tasks "$TASKS"
    --num_fewshot 0
    --batch_size 1
    --output_path "$OUTPUT_PATH"
    --log_samples
)

if [[ -n "$LIMIT" ]]; then
    CMD+=(--limit "$LIMIT")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
