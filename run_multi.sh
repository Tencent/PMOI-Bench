#!/bin/bash
# ============================================================
# Run Multiple Models — Batch launcher
# ============================================================
# Usage:
#   ./run_multi.sh model1 model2 model3 ...
#   ./run_multi.sh gpt-4o gpt-4.1-mini o4-mini gpt-5-chat
#   ./run_multi.sh gpt-4o deepseek-r1 gpt-5.1
#
# Each model runs all 5 experiments, results saved to results/{model}/
# Cloud models use OPENAI_BASE_URL and OPENAI_API_KEY. For local models,
# use run_all.sh with --api-base instead.
#
# Special: if no arguments given, runs a default set of models.
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Default model list if none specified
if [ $# -eq 0 ]; then
    MODELS=(
        "gpt-4o"
        "gpt-4o-mini"
        "gpt-4.1-mini"
        "o4-mini"
        "gpt-5-chat"
    )
else
    MODELS=("$@")
fi

TOTAL_MODELS=${#MODELS[@]}

echo "============================================================"
echo "  Inference Provenance — Multi-Model Batch Run"
echo "============================================================"
echo "  Models to run ($TOTAL_MODELS):"
for m in "${MODELS[@]}"; do
    echo "    - $m"
done
echo "============================================================"
echo ""

FAILED_MODELS=()
SUCCEEDED_MODELS=()

for idx in "${!MODELS[@]}"; do
    MODEL="${MODELS[$idx]}"
    MODEL_NUM=$((idx + 1))
    MODEL_SAFE=$(echo "$MODEL" | tr '/' '_' | tr ' ' '_')

    echo ""
    echo "############################################################"
    echo "  [$MODEL_NUM/$TOTAL_MODELS] Running model: $MODEL"
    echo "  Output: results/${MODEL_SAFE}/"
    echo "############################################################"
    echo ""

    MODEL_FAILED=0
    for exp_num in 1 2 3 4 5; do
        echo ">>> [$MODEL] Experiment $exp_num ..."
        if python run_pilot.py --exp "$exp_num" --model "$MODEL"; then
            echo ">>> [$MODEL] Experiment $exp_num DONE."
        else
            echo ">>> [$MODEL] Experiment $exp_num FAILED! Continuing..."
            MODEL_FAILED=1
        fi
        echo ""
    done

    if [ $MODEL_FAILED -eq 0 ]; then
        SUCCEEDED_MODELS+=("$MODEL")
    else
        FAILED_MODELS+=("$MODEL")
    fi
done

echo ""
echo "============================================================"
echo "  BATCH RUN COMPLETE"
echo "============================================================"
echo ""
echo "  Succeeded (${#SUCCEEDED_MODELS[@]}/$TOTAL_MODELS):"
for m in "${SUCCEEDED_MODELS[@]}"; do
    echo "    ✓ $m"
done
if [ ${#FAILED_MODELS[@]} -gt 0 ]; then
    echo ""
    echo "  Failed (${#FAILED_MODELS[@]}/$TOTAL_MODELS):"
    for m in "${FAILED_MODELS[@]}"; do
        echo "    ✗ $m"
    done
fi
echo ""
echo "To aggregate results across models, run:"
echo "  python aggregate_results.py"
