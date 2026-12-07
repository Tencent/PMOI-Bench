#!/bin/bash
# ============================================================
# Run All Experiments — One-click launcher
# ============================================================
# Usage:
#   ./run_all.sh                          # Default: gpt-4o
#   ./run_all.sh gpt-5.4-nano             # GPT-5.4 Nano
#   ./run_all.sh claude-sonnet-4-6        # Claude Sonnet 4.6
#   ./run_all.sh deepseek-v4-pro          # DeepSeek V4 Pro
#   ./run_all.sh Qwen3-8B-Instruct --api-base http://localhost:8000/v1  # Local vLLM
#
# Cloud models use OPENAI_BASE_URL and OPENAI_API_KEY.
# For local models, pass --api-base to specify an OpenAI-compatible endpoint.
#
# Results will be saved to: results/{model_name}/
# ============================================================

set -e

MODEL="${1:-gpt-4o}"
shift 2>/dev/null || true

EXTRA_ARGS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_SAFE=$(echo "$MODEL" | tr '/' '_' | tr ' ' '_')

echo "============================================================"
echo "  Inference Provenance — Full Experiment Suite"
echo "============================================================"
echo "  Model:      $MODEL"
echo "  Output dir: results/${MODEL_SAFE}/"
echo "  Extra args: ${EXTRA_ARGS[*]:-none}"
echo "============================================================"
echo ""

run_exp() {
    local exp_num=$1
    echo ""
    echo ">>> Starting Experiment $exp_num ..."
    echo "------------------------------------------------------------"
    python run_pilot.py --exp "$exp_num" --model "$MODEL" "${EXTRA_ARGS[@]}"
    echo ""
    echo ">>> Experiment $exp_num DONE."
    echo ""
}

run_exp 1
run_exp 2
run_exp 3
run_exp 4
run_exp 5

echo ""
echo "============================================================"
echo "  ALL EXPERIMENTS COMPLETE"
echo "  Results saved to: results/${MODEL_SAFE}/"
echo "============================================================"
echo ""
echo "To aggregate results across models, run:"
echo "  python aggregate_results.py"
