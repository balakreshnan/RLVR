#!/usr/bin/env python3
"""
Practical Evaluation Suite — RLVR Manufacturing Task Orchestrator
==================================================================
Measures real-world model accuracy across 7 metrics with per-domain
and per-operation breakdowns, error analysis, and a full JSON report.

Usage:
    # Evaluate fine-tuned model
    python evaluate.py \\
        --model_path ./checkpoints/rlvr_v1/final_model \\
        --dataset_path manufacturing_rlvr_dataset.json \\
        --n_samples 200 \\
        --report_path ./eval_report_v1.json

    # Compare two models side by side
    python evaluate.py --model_path Qwen/Qwen2.5-1.5B-Instruct --label base_model
    python evaluate.py --model_path ./checkpoints/rlvr_v1/final_model --label rlvr_v1

    # Drill into a specific domain
    python evaluate.py \\
        --model_path ./checkpoints/rlvr_v1/final_model \\
        --filter_domain finance \\
        --n_samples 50 \\
        --verbose

    # Run without a GPU model — score pre-generated completions from a file
    python evaluate.py \\
        --completions_file my_completions.json \\
        --dataset_path manufacturing_rlvr_dataset.json

Metrics computed:
    1. Format Success Rate      — parseable JSON output?
    2. Required Task Recall     — required tasks present? (most important)
    3. Required Task Precision  — no hallucinated tasks?
    4. Dependency Satisfaction  — tasks in correct dependency order?
    5. Exact Sequence Match     — byte-for-byte match with reference?
    6. Task-level F1            — set-based match vs. correct sequence
    7. Mean RLVR Reward         — composite training signal
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict, Counter
from typing import List, Dict, Any, Optional, Tuple

# ── ML imports are lazy (inside functions) so the metrics module can be
#    imported and unit-tested without GPU / torch / transformers. ──────────────

# Local modules (pure-Python — no GPU deps)
from reward_functions import (
    parse_task_sequence,
    compute_reward,
    compute_format_reward,
    compute_completeness_reward,
    compute_order_reward,
    compute_validity_reward,
)
from generate_dataset import TASK_LIBRARY


def _require_torch():
    """Import torch lazily — called only inside GPU-dependent functions."""
    try:
        import torch
        return torch
    except ImportError:
        raise ImportError(
            "PyTorch is required for model loading. "
            "Install with: pip install torch"
        )


def _get_prompt_builder():
    """Return build_training_prompt from rlvr_train, or a simple fallback."""
    try:
        from rlvr_train import build_training_prompt
        return build_training_prompt
    except (ImportError, Exception):
        # Fallback when rlvr_train can't be loaded (missing GPU deps)
        def build_training_prompt(sample, tokenizer):
            from generate_dataset import build_prompt
            return build_prompt(sample)
        return build_training_prompt


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: METRIC COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def required_task_recall(generated: Optional[List[str]], required: List[str]) -> float:
    """Fraction of required tasks present in generated sequence."""
    if not required:
        return 1.0
    if not generated:
        return 0.0
    return len(set(generated) & set(required)) / len(set(required))


def required_task_precision(
    generated: Optional[List[str]], correct_sequence: List[str]
) -> float:
    """
    Fraction of generated tasks that belong to the correct sequence.
    Tasks in correct_sequence but not generated are NOT penalised here —
    that's what recall captures.
    """
    if not generated:
        return 0.0
    correct_set = set(correct_sequence)
    return len(set(generated) & correct_set) / len(generated)


def task_f1(generated: Optional[List[str]], correct_sequence: List[str]) -> float:
    """Harmonic mean of set-based precision and recall vs. correct sequence."""
    if not generated or not correct_sequence:
        return 0.0
    prec = required_task_precision(generated, correct_sequence)
    rec = len(set(generated) & set(correct_sequence)) / len(set(correct_sequence))
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def exact_match(generated: Optional[List[str]], correct_sequence: List[str]) -> float:
    """1.0 if generated sequence is exactly equal to correct, else 0.0."""
    if not generated:
        return 0.0
    return 1.0 if generated == correct_sequence else 0.0


def dep_satisfaction_rate(
    generated: Optional[List[str]], dependencies: Dict[str, List[str]]
) -> float:
    """Fraction of applicable dependency constraints satisfied."""
    if not generated or not dependencies:
        return 1.0
    pos = {t: i for i, t in enumerate(generated)}
    satisfied, total = 0, 0
    for task, prereqs in dependencies.items():
        for prereq in prereqs:
            if task in pos and prereq in pos:
                total += 1
                if pos[prereq] < pos[task]:
                    satisfied += 1
    return satisfied / total if total > 0 else 1.0


def hallucination_rate(
    generated: Optional[List[str]], available_tasks: List[str]
) -> float:
    """Fraction of generated tasks not in the available task pool."""
    if not generated:
        return 0.0
    avail_set = set(available_tasks)
    bad = [t for t in generated if t not in avail_set]
    return len(bad) / len(generated)


def length_ratio(generated: Optional[List[str]], correct_sequence: List[str]) -> float:
    """
    Ratio of generated length to correct length.
    1.0 = exact length match, <1 = under-generated, >1 = over-generated.
    """
    if not generated or not correct_sequence:
        return 0.0
    return len(generated) / len(correct_sequence)


def compute_all_metrics(
    completion: str,
    sample: Dict[str, Any],
) -> Dict[str, float]:
    """
    Compute all 7 evaluation metrics for a single completion.

    Returns a dict of metric_name → float.
    """
    generated, _ = parse_task_sequence(completion)

    correct_seq   = sample["correct_sequence"]
    required      = sample["required_tasks"]
    dependencies  = sample["dependencies"]
    available     = sample["available_tasks"]

    # Reward components (from training signal)
    rlvr_reward, breakdown = compute_reward(
        completion=completion,
        correct_sequence=correct_seq,
        required_tasks=required,
        dependencies=dependencies,
        available_tasks=available,
        return_breakdown=True,
    )

    return {
        # ── Primary metrics ──
        "format_success":       1.0 if compute_format_reward(completion) >= 0.5 else 0.0,
        "required_recall":      required_task_recall(generated, required),
        "required_precision":   required_task_precision(generated, correct_seq),
        "dep_satisfaction":     dep_satisfaction_rate(generated, dependencies),
        "exact_match":          exact_match(generated, correct_seq),
        "task_f1":              task_f1(generated, correct_seq),
        "rlvr_reward":          rlvr_reward,
        # ── Diagnostic metrics ──
        "hallucination_rate":   hallucination_rate(generated, available),
        "length_ratio":         length_ratio(generated, correct_seq),
        "generated_length":     len(generated) if generated else 0,
        "correct_length":       len(correct_seq),
        # ── Breakdown ──
        "reward_format":        breakdown["format"],
        "reward_completeness":  breakdown["completeness"],
        "reward_order":         breakdown["order"],
        "reward_efficiency":    breakdown["efficiency"],
        # ── Parsed sequence for error analysis ──
        "_generated":           generated,
        "_sample_id":           sample.get("id", ""),
        "_domain":              sample.get("domain", ""),
        "_operation":           sample.get("operation", ""),
        "_query":               sample.get("query", ""),
        "_completion":          completion,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: AGGREGATE STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

FLOAT_METRICS = [
    "format_success", "required_recall", "required_precision",
    "dep_satisfaction", "exact_match", "task_f1", "rlvr_reward",
    "hallucination_rate", "length_ratio",
    "reward_format", "reward_completeness", "reward_order", "reward_efficiency",
]


def aggregate(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute mean over all float metrics."""
    sums = defaultdict(float)
    counts = defaultdict(int)
    for r in results:
        for k in FLOAT_METRICS:
            if k in r:
                sums[k] += r[k]
                counts[k] += 1
    return {k: sums[k] / counts[k] for k in FLOAT_METRICS if counts[k] > 0}


def aggregate_by_key(
    results: List[Dict[str, Any]], key: str
) -> Dict[str, Dict[str, float]]:
    """Group results by a metadata key and aggregate within each group."""
    groups = defaultdict(list)
    for r in results:
        groups[r[key]].append(r)
    return {group: aggregate(items) for group, items in sorted(groups.items())}


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: ERROR ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def find_most_missed_required_tasks(results: List[Dict[str, Any]]) -> List[Tuple[str, int]]:
    """
    Which required tasks are most often absent from the model output?
    These are the tasks the model consistently forgets.
    """
    missed_counter = Counter()
    for r in results:
        sample_required = set()
        # Reconstruct required tasks from the raw sample reference stored in result
        # We need this from the original samples — compare against what was generated
        generated_set = set(r.get("_generated") or [])
        # We can only do this if we stored required_tasks in the result
        # For now, derive from the reward calculation differences
        if "_missing_required" in r:
            for t in r["_missing_required"]:
                missed_counter[t] += 1
    return missed_counter.most_common(15)


def find_most_hallucinated_tasks(results: List[Dict[str, Any]]) -> List[Tuple[str, int]]:
    """
    Which tasks does the model generate most often when they shouldn't be there?
    (Tasks not in the correct sequence but generated anyway.)
    """
    hallucinated_counter = Counter()
    for r in results:
        generated = r.get("_generated") or []
        if "_correct_sequence" in r:
            correct_set = set(r["_correct_sequence"])
            for t in generated:
                if t not in correct_set and t in TASK_LIBRARY:
                    hallucinated_counter[t] += 1
    return hallucinated_counter.most_common(15)


def find_worst_cases(
    results: List[Dict[str, Any]], n: int = 5, metric: str = "rlvr_reward"
) -> List[Dict[str, Any]]:
    """Return the n worst-performing samples by the given metric."""
    scored = [(r[metric], r) for r in results if metric in r]
    scored.sort(key=lambda x: x[0])
    return [r for _, r in scored[:n]]


def find_best_cases(
    results: List[Dict[str, Any]], n: int = 5, metric: str = "rlvr_reward"
) -> List[Dict[str, Any]]:
    """Return the n best-performing samples by the given metric."""
    scored = [(r[metric], r) for r in results if metric in r]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:n]]


def error_pattern_analysis(
    results: List[Dict[str, Any]], samples: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Classify each failure into a pattern:
      - format_failure: couldn't parse JSON
      - missing_required: omitted a required task
      - wrong_order: required tasks present but in wrong order
      - hallucination: included tasks outside the available pool
      - over_generation: >50% more tasks than correct
      - under_generation: <50% of correct length
      - correct: reward >= 0.90
    """
    patterns = Counter()
    missing_tasks = Counter()
    hallucinated_tasks = Counter()

    for result, sample in zip(results, samples):
        generated = result.get("_generated")
        correct_seq = sample["correct_sequence"]
        required = sample["required_tasks"]
        available = sample["available_tasks"]
        avail_set = set(available)

        if result["format_success"] < 0.5:
            patterns["format_failure"] += 1
            continue

        if result["rlvr_reward"] >= 0.90:
            patterns["correct"] += 1
            continue

        # Compute what's missing and what's extra
        gen_set = set(generated) if generated else set()
        correct_set = set(correct_seq)
        req_set = set(required)

        missing = req_set - gen_set
        extras = gen_set - avail_set

        if missing:
            patterns["missing_required"] += 1
            for t in missing:
                missing_tasks[t] += 1
        elif result["dep_satisfaction"] < 0.80:
            patterns["wrong_order"] += 1
        elif extras:
            patterns["hallucination"] += 1
            for t in extras:
                hallucinated_tasks[t] += 1
        elif result["length_ratio"] > 1.5:
            patterns["over_generation"] += 1
        elif result["length_ratio"] < 0.6:
            patterns["under_generation"] += 1
        else:
            patterns["partial_match"] += 1

    return {
        "patterns": dict(patterns),
        "top_missing_required_tasks": missing_tasks.most_common(10),
        "top_hallucinated_tasks": hallucinated_tasks.most_common(10),
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: PRINTING / DISPLAY
# ─────────────────────────────────────────────────────────────────────────────

METRIC_LABELS = {
    "format_success":     "Format Success Rate",
    "required_recall":    "Required Task Recall  ★★★",
    "required_precision": "Required Task Precision ★★",
    "dep_satisfaction":   "Dependency Satisfaction ★★",
    "exact_match":        "Exact Sequence Match",
    "task_f1":            "Task-level F1 (set)",
    "rlvr_reward":        "Mean RLVR Reward",
    "hallucination_rate": "Hallucination Rate   (lower=better)",
    "length_ratio":       "Generated/Correct Length Ratio",
}

THRESHOLDS = {
    "format_success":     (0.70, 0.85, 0.95),
    "required_recall":    (0.65, 0.80, 0.90),
    "required_precision": (0.60, 0.75, 0.85),
    "dep_satisfaction":   (0.70, 0.82, 0.92),
    "exact_match":        (0.05, 0.15, 0.30),
    "task_f1":            (0.65, 0.78, 0.88),
    "rlvr_reward":        (0.60, 0.75, 0.87),
    "hallucination_rate": (0.30, 0.15, 0.05),  # reversed: lower is better
    "length_ratio":       (0.50, 0.75, 0.95),
}


def _grade(metric: str, value: float) -> str:
    """Return coloured grade symbol for a metric value."""
    t = THRESHOLDS.get(metric)
    if t is None:
        return ""
    low, mid, high = t
    if metric == "hallucination_rate":
        if value <= high:
            return "✓✓"
        if value <= mid:
            return "✓ "
        if value <= low:
            return "~ "
        return "✗ "
    else:
        if value >= high:
            return "✓✓"
        if value >= mid:
            return "✓ "
        if value >= low:
            return "~ "
        return "✗ "


def _bar(value: float, width: int = 20) -> str:
    """Simple ASCII progress bar 0–1."""
    filled = round(value * width)
    filled = max(0, min(filled, width))
    return "█" * filled + "░" * (width - filled)


def print_summary(agg: Dict[str, float], label: str = "", n_samples: int = 0):
    """Print the full metrics summary table."""
    print()
    print("╔" + "═" * 70 + "╗")
    title = f"  RLVR Task Orchestrator — Evaluation Results"
    if label:
        title += f"  [{label}]"
    print(f"║{title:70s}║")
    if n_samples:
        sub = f"  {n_samples} samples evaluated"
        print(f"║{sub:70s}║")
    print("╠" + "═" * 70 + "╣")

    primary = ["required_recall", "required_precision", "dep_satisfaction",
               "task_f1", "rlvr_reward", "format_success",
               "hallucination_rate", "exact_match", "length_ratio"]

    for metric in primary:
        if metric not in agg:
            continue
        val = agg[metric]
        label_str = METRIC_LABELS.get(metric, metric)
        bar = _bar(val if metric != "hallucination_rate" else 1.0 - val)
        grade = _grade(metric, val)
        pct = f"{val:.1%}" if metric not in ("length_ratio", "length_ratio") else f"{val:.2f}x"
        if metric == "length_ratio":
            pct = f"{val:.2f}×"
        line = f"  {grade} {label_str:<36s}  {pct:>7s}  {bar}"
        print(f"║{line:<70s}║")

    print("╠" + "═" * 70 + "╣")
    # Reward component breakdown
    components = [("reward_format", "  Format"), ("reward_completeness", "  Completeness"),
                  ("reward_order", "  Order"), ("reward_efficiency", "  Efficiency")]
    print(f"║{'  RLVR Reward Components (weighted):':70s}║")
    for key, name in components:
        if key in agg:
            v = agg[key]
            line = f"{name:<30s}  {v:.3f}  {_bar(v, 15)}"
            print(f"║{line:<70s}║")
    print("╚" + "═" * 70 + "╝")


def print_domain_table(by_domain: Dict[str, Dict[str, float]]):
    """Print a per-domain comparison table."""
    metrics = ["required_recall", "required_precision", "dep_satisfaction",
               "task_f1", "rlvr_reward"]
    col_w = 10

    header = f"{'Domain':<28s}" + "".join(f"{'Recall':>{col_w}}", )
    # Build header
    short_names = {
        "required_recall":    "Recall",
        "required_precision": "Precis.",
        "dep_satisfaction":   "DepSat",
        "task_f1":            "F1",
        "rlvr_reward":        "Reward",
    }
    header = f"  {'Domain':<26s}" + "".join(f"{short_names[m]:>{col_w}}" for m in metrics)
    print("\n  Per-Domain Performance")
    print("  " + "─" * (26 + col_w * len(metrics)))
    print(header)
    print("  " + "─" * (26 + col_w * len(metrics)))

    for domain, agg in by_domain.items():
        row = f"  {domain:<26s}"
        for m in metrics:
            v = agg.get(m, 0.0)
            grade = _grade(m, v)
            row += f"  {v:.2f}{grade}"
        print(row)
    print("  " + "─" * (26 + col_w * len(metrics)))


def print_operation_table(by_op: Dict[str, Dict[str, float]], n_worst: int = 8):
    """Print the N hardest operations."""
    ops_ranked = sorted(by_op.items(), key=lambda x: x[1].get("rlvr_reward", 0))
    print(f"\n  Hardest Operations (lowest reward)")
    print("  " + "─" * 70)
    print(f"  {'Operation':<40s}  {'Recall':>8}  {'F1':>8}  {'Reward':>8}")
    print("  " + "─" * 70)
    for op, agg in ops_ranked[:n_worst]:
        print(f"  {op:<40s}  {agg.get('required_recall',0):.3f}  "
              f"  {agg.get('task_f1',0):.3f}  "
              f"  {agg.get('rlvr_reward',0):.3f}")
    print("  " + "─" * 70)


def print_error_analysis(error_data: Dict[str, Any], total: int):
    """Print error pattern breakdown."""
    print("\n  Failure Pattern Analysis")
    print("  " + "─" * 55)
    patterns = error_data["patterns"]
    for pattern, count in sorted(patterns.items(), key=lambda x: -x[1]):
        pct = count / total * 100
        bar = _bar(count / total, 15)
        print(f"  {pattern:<25s}  {count:4d} ({pct:5.1f}%)  {bar}")
    print("  " + "─" * 55)

    missed = error_data["top_missing_required_tasks"]
    if missed:
        print("\n  Most-missed required tasks (tasks model forgets):")
        for task, count in missed[:8]:
            print(f"    {count:4d}×  {task}")

    hallucinated = error_data["top_hallucinated_tasks"]
    if hallucinated:
        print("\n  Most-hallucinated tasks (tasks model adds incorrectly):")
        for task, count in hallucinated[:8]:
            print(f"    {count:4d}×  {task}")


def print_case_examples(
    worst_cases: List[Dict[str, Any]],
    best_cases: List[Dict[str, Any]],
    n: int = 3,
):
    """Print best and worst case examples."""
    print(f"\n  ── {n} Best Cases ─────────────────────────────────────────────")
    for r in best_cases[:n]:
        print(f"\n  [{r.get('_domain','')}/{r.get('_operation','')}]")
        print(f"  Query:     {r.get('_query','')[:70]}")
        print(f"  Generated: {r.get('_generated')}")
        print(f"  Reward:    {r.get('rlvr_reward',0):.4f}  "
              f"Recall={r.get('required_recall',0):.3f}  "
              f"DepSat={r.get('dep_satisfaction',0):.3f}")

    print(f"\n  ── {n} Worst Cases ────────────────────────────────────────────")
    for r in worst_cases[:n]:
        print(f"\n  [{r.get('_domain','')}/{r.get('_operation','')}]")
        print(f"  Query:     {r.get('_query','')[:70]}")
        print(f"  Generated: {r.get('_generated')}")
        raw = r.get("_completion","")[:120]
        print(f"  Raw output:{repr(raw)}")
        print(f"  Reward:    {r.get('rlvr_reward',0):.4f}  "
              f"Recall={r.get('required_recall',0):.3f}  "
              f"DepSat={r.get('dep_satisfaction',0):.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def load_model_for_eval(model_path: str):
    """Load model and tokenizer for evaluation (requires torch + transformers)."""
    torch = _require_torch()
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"\nLoading model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def generate_completions(
    model,
    tokenizer,
    samples: List[Dict[str, Any]],
    temperature: float = 0.1,
    max_new_tokens: int = 256,
    batch_size: int = 1,
) -> List[str]:
    """Generate task sequence completions for a list of samples."""
    torch = _require_torch()
    build_training_prompt = _get_prompt_builder()
    completions = []
    total = len(samples)

    with torch.no_grad():
        for i, sample in enumerate(samples):
            if i % 10 == 0:
                elapsed_pct = 100 * i / total
                bar = "▓" * (i * 20 // max(total, 1)) + "░" * (20 - i * 20 // max(total, 1))
                print(f"  Generating: {i+1}/{total}  ({elapsed_pct:.0f}%)  {bar}", end="\r")

            prompt = build_training_prompt(sample, tokenizer)
            inputs = tokenizer(
                prompt, return_tensors="pt",
                truncation=True, max_length=2048
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=(temperature > 0.05),
                pad_token_id=tokenizer.eos_token_id,
            )

            input_len = inputs["input_ids"].shape[1]
            generated_text = tokenizer.decode(
                output_ids[0][input_len:], skip_special_tokens=True
            )
            completions.append(generated_text)

    print(f"  Generation complete: {total}/{total}           ")
    return completions


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: REPORT GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def build_report(
    results: List[Dict[str, Any]],
    samples: List[Dict[str, Any]],
    label: str,
    model_path: str,
    n_samples: int,
    errors: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble the full JSON evaluation report."""
    agg = aggregate(results)
    by_domain = aggregate_by_key(results, "_domain")
    by_op = aggregate_by_key(results, "_operation")

    # Serialise results (remove non-serialisable or bulky fields)
    sample_results = []
    for r in results:
        entry = {k: v for k, v in r.items()
                 if not k.startswith("_") or k in ("_domain", "_operation", "_sample_id")}
        entry["generated_sequence"] = r.get("_generated")
        entry["query"] = r.get("_query", "")
        sample_results.append(entry)

    return {
        "meta": {
            "model_path": model_path,
            "label": label,
            "n_samples": n_samples,
        },
        "aggregate": agg,
        "by_domain": by_domain,
        "by_operation": by_op,
        "error_analysis": errors,
        "worst_5": [
            {"sample_id": r.get("_sample_id"), "query": r.get("_query","")[:120],
             "generated": r.get("_generated"), "rlvr_reward": r.get("rlvr_reward",0),
             "required_recall": r.get("required_recall",0)}
            for r in find_worst_cases(results, n=5)
        ],
        "best_5": [
            {"sample_id": r.get("_sample_id"), "query": r.get("_query","")[:120],
             "generated": r.get("_generated"), "rlvr_reward": r.get("rlvr_reward",0)}
            for r in find_best_cases(results, n=5)
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: BASELINE ORACLE EVALUATOR (no model needed)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_oracle(samples: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Compute the reward if the model were PERFECT (outputs exact correct sequence).
    This gives you the theoretical ceiling for your reward function given the
    dataset, since a perfect model should score 1.0 on every sample.
    """
    perfect_completions = [
        json.dumps(s["correct_sequence"]) for s in samples
    ]
    results = [
        compute_all_metrics(c, s)
        for c, s in zip(perfect_completions, samples)
    ]
    return aggregate(results)


def evaluate_random_baseline(
    samples: List[Dict[str, Any]], n_trials: int = 3
) -> Dict[str, float]:
    """
    Compute the reward if the model shuffled the available tasks randomly.
    Gives a lower-bound: anything below this means the model is worse than random.
    """
    import random as _r
    all_results = []
    for _ in range(n_trials):
        for sample in samples:
            shuffled = _r.sample(sample["available_tasks"],
                                 k=min(8, len(sample["available_tasks"])))
            completion = json.dumps(shuffled)
            all_results.append(compute_all_metrics(completion, sample))
    return aggregate(all_results)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: CHECKPOINT COMPARISON (compare across training steps)
# ─────────────────────────────────────────────────────────────────────────────

def compare_checkpoints(
    checkpoint_dir: str,
    samples: List[Dict[str, Any]],
    n_samples: int = 30,
    metrics: Optional[List[str]] = None,
):
    """
    Scan a checkpoint directory for saved models, evaluate each, and print
    a progress table showing how metrics improve over training steps.

    Expects checkpoint directories like:
        checkpoint_dir/checkpoint-100/
        checkpoint_dir/checkpoint-200/
        checkpoint_dir/final_model/
    """
    if metrics is None:
        metrics = ["required_recall", "dep_satisfaction", "rlvr_reward"]

    subdirs = sorted([
        d for d in os.listdir(checkpoint_dir)
        if os.path.isdir(os.path.join(checkpoint_dir, d))
        and ("checkpoint" in d or d == "final_model")
    ])

    if not subdirs:
        print(f"[WARN] No checkpoint subdirectories found in {checkpoint_dir}")
        return

    eval_samples = samples[:n_samples]
    rows = []

    print(f"\nComparing {len(subdirs)} checkpoints on {n_samples} samples...")
    print("This will take a few minutes.\n")

    for subdir in subdirs:
        model_path = os.path.join(checkpoint_dir, subdir)
        try:
            model, tokenizer = load_model_for_eval(model_path)
            completions = generate_completions(
                model, tokenizer, eval_samples, temperature=0.1
            )
            results = [compute_all_metrics(c, s)
                       for c, s in zip(completions, eval_samples)]
            agg = aggregate(results)
            row = {"checkpoint": subdir}
            row.update({m: agg.get(m, 0.0) for m in metrics})
            rows.append(row)

            # Free GPU memory between checkpoints
            del model
            try:
                import torch as _torch
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            except ImportError:
                pass
        except Exception as e:
            print(f"  [WARN] Could not evaluate {subdir}: {e}")

    if not rows:
        return

    # Print comparison table
    col_w = 12
    header = f"  {'Checkpoint':<30s}" + "".join(f"{m:>{col_w}}" for m in metrics)
    print("\n  Checkpoint Progress")
    print("  " + "─" * (30 + col_w * len(metrics)))
    print(header)
    print("  " + "─" * (30 + col_w * len(metrics)))
    for row in rows:
        line = f"  {row['checkpoint']:<30s}"
        for m in metrics:
            v = row.get(m, 0.0)
            grade = _grade(m, v)
            line += f"  {v:.3f}{grade}"
        print(line)
    print("  " + "─" * (30 + col_w * len(metrics)))

    return rows


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9: MAIN
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Practical Evaluation Suite for RLVR Task Orchestrator"
    )
    # Model
    parser.add_argument("--model_path", type=str,
                        default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="Path to fine-tuned model or HuggingFace model ID")
    parser.add_argument("--label", type=str, default="",
                        help="Human-readable label for this evaluation run")

    # Dataset
    parser.add_argument("--dataset_path", type=str,
                        default="manufacturing_rlvr_dataset.json")
    parser.add_argument("--n_samples", type=int, default=100,
                        help="Number of samples to evaluate (taken from end of dataset)")
    parser.add_argument("--filter_domain", type=str, default=None,
                        help="Evaluate only this domain (e.g. 'finance', 'warehouse')")
    parser.add_argument("--filter_operation", type=str, default=None,
                        help="Evaluate only this operation type")

    # Generation
    parser.add_argument("--temperature", type=float, default=0.1,
                        help="Sampling temperature for generation (0.05–0.3 recommended)")
    parser.add_argument("--max_new_tokens", type=int, default=256)

    # Pre-generated completions (skip model loading)
    parser.add_argument("--completions_file", type=str, default=None,
                        help="JSON file with pre-generated completions list to score")

    # Output
    parser.add_argument("--report_path", type=str, default=None,
                        help="Path to save the full JSON evaluation report")
    parser.add_argument("--verbose", action="store_true",
                        help="Print best/worst case examples")

    # Special modes
    parser.add_argument("--baselines", action="store_true",
                        help="Also compute oracle (perfect) and random baselines")
    parser.add_argument("--compare_checkpoints", type=str, default=None,
                        help="Directory containing checkpoint subdirs to compare")
    parser.add_argument("--checkpoint_n_samples", type=int, default=30)

    return parser.parse_args()


def main():
    args = parse_args()

    # ── Load dataset ──────────────────────────────────────────────────────
    if not os.path.exists(args.dataset_path):
        print(f"[ERROR] Dataset not found: {args.dataset_path}")
        print("Run: python generate_dataset.py  first.")
        sys.exit(1)

    print(f"Loading dataset: {args.dataset_path}")
    with open(args.dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    all_samples = data["samples"]

    # Apply filters
    samples = all_samples
    if args.filter_domain:
        samples = [s for s in samples if s["domain"] == args.filter_domain]
        print(f"Domain filter '{args.filter_domain}': {len(samples)} samples")
    if args.filter_operation:
        samples = [s for s in samples if s["operation"] == args.filter_operation]
        print(f"Operation filter '{args.filter_operation}': {len(samples)} samples")

    # Use the LAST n_samples (training typically uses the first portion)
    eval_samples = samples[-min(args.n_samples, len(samples)):]
    n = len(eval_samples)
    print(f"Evaluating on {n} samples...")

    # ── Baselines ─────────────────────────────────────────────────────────
    if args.baselines:
        print("\n  Computing baselines...")
        oracle_agg = evaluate_oracle(eval_samples)
        random_agg = evaluate_random_baseline(eval_samples)

        print("\n  Baseline Comparison:")
        print(f"  {'Metric':<30}  {'Oracle (ceiling)':>18}  {'Random (floor)':>16}")
        print("  " + "─" * 68)
        key_metrics = ["required_recall", "dep_satisfaction", "task_f1", "rlvr_reward"]
        for m in key_metrics:
            print(f"  {m:<30}  {oracle_agg.get(m,0):>18.4f}  {random_agg.get(m,0):>16.4f}")

    # ── Checkpoint comparison mode ─────────────────────────────────────────
    if args.compare_checkpoints:
        compare_checkpoints(
            checkpoint_dir=args.compare_checkpoints,
            samples=eval_samples,
            n_samples=args.checkpoint_n_samples,
        )
        return

    # ── Generate completions ───────────────────────────────────────────────
    if args.completions_file:
        # Load pre-generated completions (skip model inference)
        print(f"Loading completions from: {args.completions_file}")
        with open(args.completions_file, "r") as f:
            completions_data = json.load(f)
        completions = completions_data if isinstance(completions_data, list) else completions_data["completions"]
        completions = completions[:n]
    else:
        model, tokenizer = load_model_for_eval(args.model_path)
        t0 = time.time()
        completions = generate_completions(
            model=model,
            tokenizer=tokenizer,
            samples=eval_samples,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        )
        elapsed = time.time() - t0
        print(f"  Inference time: {elapsed:.1f}s ({elapsed/n:.2f}s/sample)")
        del model  # free GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Score all completions ──────────────────────────────────────────────
    print("  Scoring completions...")
    results = []
    for completion, sample in zip(completions, eval_samples):
        r = compute_all_metrics(completion, sample)
        # Store extra fields for error analysis
        r["_correct_sequence"] = sample["correct_sequence"]
        gen = r.get("_generated") or []
        req_set = set(sample["required_tasks"])
        r["_missing_required"] = list(req_set - set(gen))
        results.append(r)

    # ── Aggregate metrics ──────────────────────────────────────────────────
    agg         = aggregate(results)
    by_domain   = aggregate_by_key(results, "_domain")
    by_operation = aggregate_by_key(results, "_operation")
    errors      = error_pattern_analysis(results, eval_samples)

    # ── Print results ──────────────────────────────────────────────────────
    print_summary(agg, label=args.label, n_samples=n)
    print_domain_table(by_domain)
    print_operation_table(by_operation, n_worst=8)
    print_error_analysis(errors, total=n)

    if args.verbose:
        best = find_best_cases(results)
        worst = find_worst_cases(results)
        print_case_examples(worst, best, n=3)

    # ── Save JSON report ───────────────────────────────────────────────────
    if args.report_path:
        report = build_report(
            results=results,
            samples=eval_samples,
            label=args.label,
            model_path=args.model_path,
            n_samples=n,
            errors=errors,
        )
        with open(args.report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n  Report saved: {args.report_path}")

    # ── Quick guidance based on scores ────────────────────────────────────
    recall = agg.get("required_recall", 0)
    dep    = agg.get("dep_satisfaction", 0)
    fmt    = agg.get("format_success", 0)
    reward = agg.get("rlvr_reward", 0)

    print("\n  ── Actionable Guidance ──────────────────────────────────────")
    if fmt < 0.80:
        print("  ⚠  Low format rate — model isn't outputting clean JSON.")
        print("     → Check prompt template, increase max_completion_length.")
    if recall < 0.70:
        print("  ⚠  Low required task recall — model misses critical steps.")
        print("     → Increase completeness_reward weight or train more epochs.")
    if dep < 0.75:
        print("  ⚠  Low dependency satisfaction — tasks in wrong order.")
        print("     → Increase order_reward weight, or add chain-of-thought prompting.")
    if reward >= 0.87:
        print("  ✓✓ Excellent overall reward — model is production-ready.")
    elif reward >= 0.75:
        print("  ✓  Good reward — consider 1–2 more training epochs to push further.")
    else:
        print("  ~  Moderate reward — continue training; check domain-specific weaknesses.")
    print()

    return agg


if __name__ == "__main__":
    main()
