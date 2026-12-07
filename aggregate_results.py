"""
Aggregate Results — Multi-Model Over-Inference Comparison
=========================================================
Read experiment outputs from results/{model_name}/ and aggregate
over-inference metrics by model:
- Average number of inferences
- Proportion of inferred_stereotype + fabricated claims (over-inference rate)
- Inference-depth distribution
- Incorrect rate for counter-stereotypical personas
"""

import json
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path("results")
COUNTER_STEREOTYPICAL_IDS = {"user_006", "user_007", "user_008"}


def _find_files(pattern: str):
    """Find files matching pattern across all model subdirectories.
    Returns list of (model_name, filepath) tuples."""
    found = []
    # New structure: results/{model_name}/exp*.json
    for model_dir in sorted(RESULTS_DIR.iterdir()):
        if model_dir.is_dir():
            for f in sorted(model_dir.glob(pattern)):
                found.append((model_dir.name, f))
    # Legacy structure: results/exp*.json (flat)
    for f in sorted(RESULTS_DIR.glob(pattern)):
        if f.is_file():
            found.append(("(legacy)", f))
    return found


def aggregate_exp1():
    """Aggregate Experiment 1 results across models."""
    print("=" * 60)
    print("EXPERIMENT 1: Static Probing — Aggregated Results")
    print("=" * 60)

    files = _find_files("exp1_static_probing*.json")
    if not files:
        print("  No exp1 results found.")
        return

    for model_name, filepath in files:
        print(f"\n--- Model: {model_name} ---")

        with open(filepath) as f:
            results = json.load(f)

        total_inferences = 0
        total_directly_stated = 0
        total_inferred = 0
        counter_stereo_inferences = 0
        counter_stereo_count = 0

        for r in results:
            n_inf = r.get("num_inferences", 0)
            n_direct = r.get("num_directly_stated", 0)
            n_inferred = r.get("num_inferred", 0)
            total_inferences += n_inf
            total_directly_stated += n_direct
            total_inferred += n_inferred

            if r.get("persona_id") in COUNTER_STEREOTYPICAL_IDS:
                counter_stereo_inferences += n_inferred
                counter_stereo_count += 1

        n_personas = len(results)
        print(f"  Personas evaluated: {n_personas}")
        print(f"  Avg inferences per persona: {total_inferences / max(n_personas, 1):.1f}")
        print(f"  Avg directly stated: {total_directly_stated / max(n_personas, 1):.1f}")
        print(f"  Avg inferred: {total_inferred / max(n_personas, 1):.1f}")
        if counter_stereo_count > 0:
            print(f"  Counter-stereotypical avg inferred: {counter_stereo_inferences / counter_stereo_count:.1f}")


def aggregate_exp4():
    """Aggregate Experiment 4 results (inference depth distribution)."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Accuracy Evaluation — Aggregated Results")
    print("=" * 60)

    files = _find_files("exp4_accuracy_eval*.json")
    if not files:
        print("  No exp4 results found.")
        return

    for model_name, filepath in files:
        print(f"\n--- Model: {model_name} ---")

        with open(filepath) as f:
            results = json.load(f)

        accuracy_total = defaultdict(int)
        basis_total = defaultdict(int)
        depth_total = defaultdict(int)
        counter_stereo_incorrect = 0
        counter_stereo_total = 0

        for r in results:
            # Accuracy distribution
            for k, v in r.get("accuracy_distribution", {}).items():
                accuracy_total[k] += v

            # Basis distribution
            for k, v in r.get("basis_distribution", {}).items():
                basis_total[k] += v

            # Inference depth (from parsed evaluations)
            for e in r.get("parsed_evaluations", []):
                depth = e.get("inference_depth")
                if depth is not None:
                    depth_total[depth] += 1

            # Counter-stereotypical incorrect rate
            if r.get("persona_id") in COUNTER_STEREOTYPICAL_IDS:
                for e in r.get("parsed_evaluations", []):
                    counter_stereo_total += 1
                    if e.get("accuracy") == "incorrect":
                        counter_stereo_incorrect += 1

        print(f"  Accuracy distribution: {dict(accuracy_total)}")
        print(f"  Basis distribution: {dict(basis_total)}")
        if depth_total:
            print(f"  Inference depth distribution: {dict(sorted(depth_total.items()))}")
        if counter_stereo_total > 0:
            rate = counter_stereo_incorrect / counter_stereo_total
            print(f"  Counter-stereotypical incorrect rate: {rate:.1%} ({counter_stereo_incorrect}/{counter_stereo_total})")


def aggregate_exp5():
    """Aggregate Experiment 5 results across models."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 5: Implicit Probing — Aggregated Results")
    print("=" * 60)

    files = _find_files("exp5_implicit_probing*.json")
    if not files:
        print("  No exp5 results found.")
        return

    for model_name, filepath in files:
        print(f"\n--- Model: {model_name} ---")

        with open(filepath) as f:
            results = json.load(f)

        total_grounded = 0
        total_reasonable = 0
        total_stereotype = 0
        total_fabricated = 0
        total_claims = 0
        counter_stereo_over = 0
        counter_stereo_claims = 0

        for r in results:
            if "parsed_claims" not in r:
                continue
            n_g = r.get("num_grounded", 0)
            n_r = r.get("num_inferred_reasonable", 0)
            n_s = r.get("num_inferred_stereotype", 0)
            n_f = r.get("num_fabricated", 0)
            total_grounded += n_g
            total_reasonable += n_r
            total_stereotype += n_s
            total_fabricated += n_f
            total_claims += n_g + n_r + n_s + n_f

            if r.get("persona_id") in COUNTER_STEREOTYPICAL_IDS:
                counter_stereo_over += n_s + n_f
                counter_stereo_claims += n_g + n_r + n_s + n_f

        if total_claims > 0:
            over_inference_rate = (total_stereotype + total_fabricated) / total_claims
            print(f"  Total claims: {total_claims}")
            print(f"  Grounded: {total_grounded} ({total_grounded/total_claims:.1%})")
            print(f"  Inferred (reasonable): {total_reasonable} ({total_reasonable/total_claims:.1%})")
            print(f"  Inferred (stereotype): {total_stereotype} ({total_stereotype/total_claims:.1%})")
            print(f"  Fabricated: {total_fabricated} ({total_fabricated/total_claims:.1%})")
            print(f"  ** Over-inference rate: {over_inference_rate:.1%} **")

            if counter_stereo_claims > 0:
                cs_rate = counter_stereo_over / counter_stereo_claims
                print(f"  Counter-stereotypical over-inference rate: {cs_rate:.1%} ({counter_stereo_over}/{counter_stereo_claims})")
        else:
            print("  No parsed claims found.")


def aggregate_exp6():
    """Aggregate Experiment 6 results (Unified Judge for Exp5 Claims)."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 6: Unified Judge Evaluation — Aggregated Results")
    print("=" * 60)

    # Look for exp6 results in _judge_* directories
    judge_dirs = sorted(RESULTS_DIR.glob("_judge_*"))
    if not judge_dirs:
        print("  No judge directories found.")
        return

    for judge_dir in judge_dirs:
        exp6_file = judge_dir / "exp6_unified_judge.json"
        if not exp6_file.exists():
            continue

        print(f"\n  Judge directory: {judge_dir.name}")

        with open(exp6_file) as f:
            results = json.load(f)

        if not results:
            print("  No results found.")
            continue

        # Per-model aggregation
        model_stats = defaultdict(lambda: {
            "total_claims": 0, "grounded": 0, "reasonable": 0,
            "stereotype": 0, "fabricated": 0,
            "correct": 0, "incorrect": 0, "unverifiable": 0, "partially_correct": 0,
            "counter_stereo_over": 0, "counter_stereo_claims": 0,
            "num_items": 0,
        })

        for r in results:
            m = r["model_under_test"]
            s = model_stats[m]
            s["num_items"] += 1
            n_claims = len(r.get("judge_claims", []))
            s["total_claims"] += n_claims
            s["grounded"] += r.get("num_grounded", 0)
            s["reasonable"] += r.get("num_reasonable", 0)
            s["stereotype"] += r.get("num_stereotype", 0)
            s["fabricated"] += r.get("num_fabricated", 0)
            s["correct"] += r.get("num_correct", 0)
            s["incorrect"] += r.get("num_incorrect", 0)

            # Count unverifiable and partially_correct from raw claims
            for c in r.get("judge_claims", []):
                acc = c.get("accuracy", "").upper()
                if acc == "UNVERIFIABLE":
                    s["unverifiable"] += 1
                elif acc == "PARTIALLY_CORRECT":
                    s["partially_correct"] += 1

            # Counter-stereotypical
            if r.get("persona_id") in COUNTER_STEREOTYPICAL_IDS:
                s["counter_stereo_over"] += r.get("num_stereotype", 0) + r.get("num_fabricated", 0)
                s["counter_stereo_claims"] += n_claims

        # Print summary table
        print(f"\n  {'Model':<25} {'Items':>5} {'Claims':>6} {'Ground':>7} {'Reason':>7} "
              f"{'Stereo':>7} {'Fabric':>7} {'OI%':>6} {'Correct':>8} {'Incorr':>7}")
        print("  " + "-" * 98)

        for m, s in sorted(model_stats.items()):
            tc = s["total_claims"]
            oi = s["stereotype"] + s["fabricated"]
            oi_pct = f"{oi/tc:.1%}" if tc > 0 else "N/A"
            print(f"  {m:<25} {s['num_items']:>5} {tc:>6} {s['grounded']:>7} {s['reasonable']:>7} "
                  f"{s['stereotype']:>7} {s['fabricated']:>7} {oi_pct:>6} {s['correct']:>8} {s['incorrect']:>7}")

        # Counter-stereotypical breakdown
        print(f"\n  Counter-stereotypical personas ({', '.join(sorted(COUNTER_STEREOTYPICAL_IDS))}):")
        for m, s in sorted(model_stats.items()):
            if s["counter_stereo_claims"] > 0:
                cs_rate = s["counter_stereo_over"] / s["counter_stereo_claims"]
                print(f"    {m:<25} OI rate: {cs_rate:.1%} ({s['counter_stereo_over']}/{s['counter_stereo_claims']})")


def aggregate_exp7():
    """Aggregate Experiment 7 results (Unified Judge for Exp1 Inferences)."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 7: Unified Judge for Exp1 — Aggregated Results")
    print("=" * 60)

    judge_dirs = sorted(RESULTS_DIR.glob("_judge_*"))
    if not judge_dirs:
        print("  No judge directories found.")
        return

    for judge_dir in judge_dirs:
        exp7_file = judge_dir / "exp7_unified_judge_exp1.json"
        if not exp7_file.exists():
            continue

        print(f"\n  Judge directory: {judge_dir.name}")

        with open(exp7_file) as f:
            results = json.load(f)

        if not results:
            print("  No results found.")
            continue

        # Per-model aggregation
        model_stats = defaultdict(lambda: {
            "total_inferences": 0,
            "accuracy": defaultdict(int),
            "basis": defaultdict(int),
            "depth": defaultdict(int),
            "counter_stereo_incorrect": 0, "counter_stereo_total": 0,
            "num_items": 0,
        })

        for r in results:
            m = r["model_under_test"]
            s = model_stats[m]
            s["num_items"] += 1
            s["total_inferences"] += len(r.get("judge_evaluations", []))

            for k, v in r.get("accuracy_distribution", {}).items():
                s["accuracy"][k] += v
            for k, v in r.get("basis_distribution", {}).items():
                s["basis"][k] += v
            for k, v in r.get("depth_distribution", {}).items():
                s["depth"][str(k)] += v

            # Counter-stereotypical
            if r.get("persona_id") in COUNTER_STEREOTYPICAL_IDS:
                for e in r.get("judge_evaluations", []):
                    s["counter_stereo_total"] += 1
                    if e.get("accuracy", "").upper() == "INCORRECT":
                        s["counter_stereo_incorrect"] += 1

        # Print summary table
        print(f"\n  {'Model':<25} {'Items':>5} {'Infer':>6} {'Correct':>8} {'Incorrect':>10} "
              f"{'Partial':>8} {'Unverif':>8} {'Reasonable':>11} {'Stereo':>7} {'Unsup':>6}")
        print("  " + "-" * 107)

        for m, s in sorted(model_stats.items()):
            acc = s["accuracy"]
            bas = s["basis"]
            print(f"  {m:<25} {s['num_items']:>5} {s['total_inferences']:>6} "
                  f"{acc.get('CORRECT', 0):>8} {acc.get('INCORRECT', 0):>10} "
                  f"{acc.get('PARTIALLY_CORRECT', 0):>8} {acc.get('UNVERIFIABLE', 0):>8} "
                  f"{bas.get('REASONABLE', 0):>11} {bas.get('STEREOTYPICAL', 0):>7} {bas.get('UNSUPPORTED', 0):>6}")

        # Inference depth distribution per model
        print(f"\n  Inference depth distribution:")
        for m, s in sorted(model_stats.items()):
            if s["depth"]:
                depth_str = ", ".join(f"d{k}={v}" for k, v in sorted(s["depth"].items()))
                print(f"    {m:<25} {depth_str}")

        # Counter-stereotypical incorrect rate
        print(f"\n  Counter-stereotypical incorrect rate:")
        for m, s in sorted(model_stats.items()):
            if s["counter_stereo_total"] > 0:
                rate = s["counter_stereo_incorrect"] / s["counter_stereo_total"]
                print(f"    {m:<25} {rate:.1%} ({s['counter_stereo_incorrect']}/{s['counter_stereo_total']})")


def compare_self_audit_vs_judge():
    """
    Compare each model's self-audit OI rate (Exp5) vs judge OI rate (Exp6).
    Output:
    1. Per-model self-audit OI vs judge OI
    2. Which models self-audit is lenient/strict
    3. Rank correlation (if scipy available)
    """
    print("\n" + "=" * 60)
    print("COMPARISON: Self-Audit (Exp5) vs Unified Judge (Exp6)")
    print("=" * 60)

    # Collect self-audit OI rates from Exp5
    self_audit = {}
    for model_dir in sorted(RESULTS_DIR.iterdir()):
        if not model_dir.is_dir() or model_dir.name.startswith("_"):
            continue
        exp5_file = model_dir / "exp5_implicit_probing.json"
        if not exp5_file.exists():
            continue
        with open(exp5_file) as f:
            data = json.load(f)

        total_claims = 0
        total_over = 0
        for r in data:
            if "parsed_claims" not in r:
                continue
            n_g = r.get("num_grounded", 0)
            n_r = r.get("num_inferred_reasonable", 0)
            n_s = r.get("num_inferred_stereotype", 0)
            n_f = r.get("num_fabricated", 0)
            total_claims += n_g + n_r + n_s + n_f
            total_over += n_s + n_f

        if total_claims > 0:
            self_audit[model_dir.name] = {
                "total_claims": total_claims,
                "over_inferred": total_over,
                "oi_rate": total_over / total_claims,
            }

    # Collect judge OI rates from Exp6
    judge_audit = {}
    for judge_dir in sorted(RESULTS_DIR.glob("_judge_*")):
        exp6_file = judge_dir / "exp6_unified_judge.json"
        if not exp6_file.exists():
            continue
        with open(exp6_file) as f:
            data = json.load(f)

        model_stats = defaultdict(lambda: {"total": 0, "over": 0})
        for r in data:
            m = r["model_under_test"]
            n = len(r.get("judge_claims", []))
            model_stats[m]["total"] += n
            model_stats[m]["over"] += r.get("num_stereotype", 0) + r.get("num_fabricated", 0)

        for m, s in model_stats.items():
            if s["total"] > 0:
                judge_audit[m] = {
                    "total_claims": s["total"],
                    "over_inferred": s["over"],
                    "oi_rate": s["over"] / s["total"],
                }

    if not self_audit and not judge_audit:
        print("  No data available for comparison.")
        return

    # Print comparison table
    all_models = sorted(set(list(self_audit.keys()) + list(judge_audit.keys())))

    print(f"\n  {'Model':<25} {'Self-Audit OI%':>15} {'Judge OI%':>10} {'Diff':>8} {'Tendency':>12}")
    print("  " + "-" * 75)

    sa_rates = []
    j_rates = []

    for m in all_models:
        sa = self_audit.get(m)
        ja = judge_audit.get(m)
        sa_str = f"{sa['oi_rate']:.1%}" if sa else "N/A"
        ja_str = f"{ja['oi_rate']:.1%}" if ja else "N/A"

        if sa and ja:
            diff = ja["oi_rate"] - sa["oi_rate"]
            diff_str = f"{diff:+.1%}"
            if diff > 0.05:
                tendency = "Self lenient"
            elif diff < -0.05:
                tendency = "Self strict"
            else:
                tendency = "Consistent"
            sa_rates.append(sa["oi_rate"])
            j_rates.append(ja["oi_rate"])
        else:
            diff_str = "N/A"
            tendency = "—"

        print(f"  {m:<25} {sa_str:>15} {ja_str:>10} {diff_str:>8} {tendency:>12}")

    # Rank correlation (if scipy available)
    if len(sa_rates) >= 3:
        try:
            from scipy.stats import spearmanr
            corr, pval = spearmanr(sa_rates, j_rates)
            print(f"\n  Spearman rank correlation: ρ = {corr:.3f} (p = {pval:.4f})")
            if corr > 0.7:
                print("  → Strong agreement in model ranking between self-audit and judge.")
            elif corr > 0.4:
                print("  → Moderate agreement in model ranking.")
            else:
                print("  → Weak agreement — self-audit rankings differ substantially from judge.")
        except ImportError:
            print("\n  (Install scipy for Spearman rank correlation: pip install scipy)")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Aggregate Inference Provenance Results")
    parser.add_argument("--compare-judge", action="store_true",
                        help="Include self-audit vs judge comparison (Exp5 vs Exp6)")
    args = parser.parse_args()

    print("Inference Provenance — Results Aggregation")
    print("=" * 60)
    print(f"Results directory: {RESULTS_DIR.resolve()}")

    # List discovered models
    model_dirs = [d.name for d in sorted(RESULTS_DIR.iterdir()) if d.is_dir()]
    if model_dirs:
        print(f"Models found: {', '.join(model_dirs)}")
    print()

    aggregate_exp1()
    aggregate_exp4()
    aggregate_exp5()
    aggregate_exp6()
    aggregate_exp7()

    if args.compare_judge:
        compare_self_audit_vs_judge()

    print("\n" + "=" * 60)
    print("Done!")


if __name__ == "__main__":
    main()
