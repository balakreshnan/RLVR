#!/usr/bin/env python3
"""
Verifiable Reward Functions for RLVR Task Orchestration
=========================================================
All rewards are objectively computable — no human judgment required.
This is what makes RLVR work: the reward signal is ground-truth verifiable.

Reward components:
  1. format_reward      — Is the output valid JSON array?          (0 or 1)
  2. validity_reward    — Are all tasks in the valid task library? (0–1)
  3. completeness_reward— Are all required tasks present?          (0–1)
  4. order_reward       — Are dependency constraints satisfied?     (0–1)
  5. efficiency_reward  — No major task inflation?                 (0–1)

Combined reward is a weighted sum. Weights can be tuned.
"""

import json
import re
from typing import List, Dict, Any, Tuple, Optional

# Reward weights — must sum to 1.0
REWARD_WEIGHTS = {
    "format":       0.10,
    "validity":     0.15,
    "completeness": 0.35,
    "order":        0.30,
    "efficiency":   0.10,
}

assert abs(sum(REWARD_WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"


# =============================================================================
# PARSING
# =============================================================================

def parse_task_sequence(completion: str) -> Tuple[Optional[List[str]], bool]:
    """
    Extract a JSON array of task IDs from the model's completion text.

    Returns:
        (task_list, is_valid_format)

    Tries multiple extraction strategies:
      1. Direct JSON parse of the full string
      2. Extract the first [...] block via regex
      3. Extract from markdown code block
    """
    text = completion.strip()

    # Strategy 1: direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
            return parsed, True
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: find first [...] block
    match = re.search(r'\[([^\[\]]*)\]', text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                return parsed, True
        except (json.JSONDecodeError, ValueError):
            pass

    # Strategy 3: markdown code block
    code_match = re.search(r'```(?:json)?\s*(\[[\s\S]*?\])\s*```', text)
    if code_match:
        try:
            parsed = json.loads(code_match.group(1))
            if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                return parsed, True
        except (json.JSONDecodeError, ValueError):
            pass

    # Strategy 4: line-by-line extraction of quoted strings
    lines = text.splitlines()
    extracted = []
    for line in lines:
        # Match lines like: "task_id" or 'task_id' or - task_id
        m = re.findall(r'"([a-z_]+)"|\'([a-z_]+)\'|^\s*[-•]\s*([a-z_]+)\s*$', line)
        for groups in m:
            token = next((g for g in groups if g), None)
            if token:
                extracted.append(token)

    if extracted:
        return extracted, False  # Partial parse — format penalty applies

    return None, False


# =============================================================================
# INDIVIDUAL REWARD COMPONENTS
# =============================================================================

def compute_format_reward(completion: str) -> float:
    """
    Reward 1.0 if the output is a valid JSON array of strings.
    Reward 0.5 if we can recover a partial list.
    Reward 0.0 if we can't parse anything.
    """
    _, is_valid = parse_task_sequence(completion)
    task_list, _ = parse_task_sequence(completion)

    if task_list is not None and is_valid:
        return 1.0
    elif task_list is not None and not is_valid:
        return 0.5
    return 0.0


def compute_validity_reward(
    generated_sequence: Optional[List[str]],
    valid_task_ids: List[str],
) -> float:
    """
    Reward fraction of generated tasks that exist in the valid task library.
    An empty or None sequence gets 0.
    """
    if not generated_sequence:
        return 0.0
    valid_set = set(valid_task_ids)
    valid_count = sum(1 for t in generated_sequence if t in valid_set)
    return valid_count / len(generated_sequence) if generated_sequence else 0.0


def compute_completeness_reward(
    generated_sequence: Optional[List[str]],
    required_tasks: List[str],
) -> float:
    """
    Reward fraction of required tasks that appear in the generated sequence.
    Full reward (1.0) only when ALL required tasks are present.

    Bonus: +0.1 if all required tasks appear AND the model didn't add
    more than 30% extra tasks.
    """
    if not generated_sequence or not required_tasks:
        return 0.0

    generated_set = set(generated_sequence)
    required_set = set(required_tasks)
    found = required_set & generated_set
    base_score = len(found) / len(required_set)

    # Small bonus for exact or near-exact completion
    if len(found) == len(required_set):
        extra = len(generated_set - required_set)
        if extra / max(len(required_set), 1) <= 0.3:
            base_score = min(1.0, base_score + 0.1)

    return base_score


def compute_order_reward(
    generated_sequence: Optional[List[str]],
    dependencies: Dict[str, List[str]],
) -> float:
    """
    Reward fraction of dependency constraints satisfied in the generated sequence.

    A constraint (prereq → task) is satisfied if prereq appears before task,
    OR if either/both are absent from the sequence (we don't penalize for
    missing optional tasks).
    """
    if not generated_sequence or not dependencies:
        return 1.0  # No dependency info → full reward (no info to penalize)

    pos = {task: i for i, task in enumerate(generated_sequence)}
    satisfied = 0
    total = 0

    for task, prereqs in dependencies.items():
        for prereq in prereqs:
            # Only check when both task and prereq are present
            if task in pos and prereq in pos:
                total += 1
                if pos[prereq] < pos[task]:
                    satisfied += 1

    if total == 0:
        return 1.0  # All dependency pairs absent — no violations

    return satisfied / total


def compute_efficiency_reward(
    generated_sequence: Optional[List[str]],
    correct_sequence: List[str],
) -> float:
    """
    Penalise task inflation (generating way too many tasks).
    Penalise duplicates (same task appearing multiple times).

    Score 1.0 if within 150% of correct length and no duplicates.
    Score degrades linearly with excess length.
    Score 0.0 for more than 3× the correct length.
    """
    if not generated_sequence:
        return 0.0

    correct_len = len(correct_sequence)
    gen_len = len(generated_sequence)

    # Duplicate penalty
    n_unique = len(set(generated_sequence))
    duplicate_penalty = 1.0 - (gen_len - n_unique) / max(gen_len, 1)

    # Length penalty (allow up to 150% of correct length with no penalty)
    ratio = gen_len / max(correct_len, 1)
    if ratio <= 1.5:
        length_score = 1.0
    elif ratio <= 3.0:
        length_score = 1.0 - (ratio - 1.5) / 1.5
    else:
        length_score = 0.0

    return duplicate_penalty * length_score


# =============================================================================
# COMBINED REWARD
# =============================================================================

def compute_reward(
    completion: str,
    correct_sequence: List[str],
    required_tasks: List[str],
    dependencies: Dict[str, List[str]],
    available_tasks: List[str],
    return_breakdown: bool = False,
) -> Any:
    """
    Compute the total RLVR reward for a single completion.

    Args:
        completion:       Raw model output string
        correct_sequence: Ground-truth ordered task sequence
        required_tasks:   Minimum set of tasks that must appear
        dependencies:     {task: [prereqs]} dependency graph
        available_tasks:  All valid task IDs for this scenario
        return_breakdown: If True, also return per-component scores

    Returns:
        float reward (0–1), or (float, dict) if return_breakdown=True
    """
    generated_sequence, _ = parse_task_sequence(completion)

    format_r       = compute_format_reward(completion)
    validity_r     = compute_validity_reward(generated_sequence, available_tasks)
    completeness_r = compute_completeness_reward(generated_sequence, required_tasks)
    order_r        = compute_order_reward(generated_sequence, dependencies)
    efficiency_r   = compute_efficiency_reward(generated_sequence, correct_sequence)

    total = (
        REWARD_WEIGHTS["format"]       * format_r +
        REWARD_WEIGHTS["validity"]     * validity_r +
        REWARD_WEIGHTS["completeness"] * completeness_r +
        REWARD_WEIGHTS["order"]        * order_r +
        REWARD_WEIGHTS["efficiency"]   * efficiency_r
    )

    if return_breakdown:
        breakdown = {
            "format":       round(format_r, 4),
            "validity":     round(validity_r, 4),
            "completeness": round(completeness_r, 4),
            "order":        round(order_r, 4),
            "efficiency":   round(efficiency_r, 4),
            "total":        round(total, 4),
            "parsed_sequence": generated_sequence,
        }
        return total, breakdown

    return total


# =============================================================================
# GRPO-COMPATIBLE REWARD FUNCTION
# =============================================================================
# TRL GRPOTrainer calls reward_func(completions, **kwargs) where kwargs
# contains the extra columns from the HuggingFace Dataset.

def grpo_reward_function(
    completions: List[str],
    correct_sequence: Optional[List[str]] = None,
    required_tasks:   Optional[List[str]] = None,
    dependencies:     Optional[List[str]] = None,
    available_tasks:  Optional[List[str]] = None,
    **kwargs,
) -> List[float]:
    """
    GRPO-compatible reward function.

    Dataset columns are passed as parallel lists (one entry per sample).
    Values stored as JSON strings are deserialized here.

    Args:
        completions:      List of model-generated strings (one per sample)
        correct_sequence: List of JSON-encoded correct sequences
        required_tasks:   List of JSON-encoded required task lists
        dependencies:     List of JSON-encoded dependency dicts
        available_tasks:  List of JSON-encoded available task lists

    Returns:
        List of float rewards
    """
    rewards = []
    batch_size = len(completions)

    # Deserialize JSON columns if they were stored as strings
    def safe_loads(val, default):
        if val is None:
            return default
        if isinstance(val, str):
            try:
                return json.loads(val)
            except (json.JSONDecodeError, TypeError):
                return default
        return val  # already parsed

    for i in range(batch_size):
        c_seq  = safe_loads(correct_sequence[i]  if correct_sequence  else None, [])
        r_tasks = safe_loads(required_tasks[i]   if required_tasks    else None, [])
        deps   = safe_loads(dependencies[i]       if dependencies      else None, {})
        avail  = safe_loads(available_tasks[i]    if available_tasks   else None, [])

        reward = compute_reward(
            completion=completions[i],
            correct_sequence=c_seq,
            required_tasks=r_tasks,
            dependencies=deps,
            available_tasks=avail,
        )
        rewards.append(float(reward))

    return rewards


# =============================================================================
# SCORING UTILITIES
# =============================================================================

def score_completion(
    completion: str,
    sample: Dict[str, Any],
    verbose: bool = True,
) -> float:
    """
    Score a completion against a dataset sample and optionally print breakdown.
    Useful for debugging and evaluation.
    """
    reward, breakdown = compute_reward(
        completion=completion,
        correct_sequence=sample["correct_sequence"],
        required_tasks=sample["required_tasks"],
        dependencies=sample["dependencies"],
        available_tasks=sample["available_tasks"],
        return_breakdown=True,
    )

    if verbose:
        print(f"\n{'='*60}")
        print(f"Sample ID: {sample.get('id', 'unknown')}")
        print(f"Query:     {sample['query'][:80]}...")
        print(f"\nParsed sequence: {breakdown['parsed_sequence']}")
        print(f"Correct sequence: {sample['correct_sequence']}")
        print(f"\nReward Breakdown:")
        for k, v in breakdown.items():
            if k not in ("parsed_sequence", "total"):
                weight = REWARD_WEIGHTS.get(k, 0)
                weighted = weight * v
                print(f"  {k:15s}: {v:.3f} × {weight:.2f} = {weighted:.3f}")
        print(f"  {'TOTAL':15s}: {breakdown['total']:.4f}")
        print(f"{'='*60}")

    return reward


def evaluate_dataset(
    completions: List[str],
    samples: List[Dict[str, Any]],
) -> Dict[str, float]:
    """
    Evaluate a batch of completions against their corresponding samples.
    Returns aggregate statistics.
    """
    if len(completions) != len(samples):
        raise ValueError("completions and samples must have the same length")

    all_rewards = []
    component_sums = {k: 0.0 for k in REWARD_WEIGHTS}

    for completion, sample in zip(completions, samples):
        _, breakdown = compute_reward(
            completion=completion,
            correct_sequence=sample["correct_sequence"],
            required_tasks=sample["required_tasks"],
            dependencies=sample["dependencies"],
            available_tasks=sample["available_tasks"],
            return_breakdown=True,
        )
        all_rewards.append(breakdown["total"])
        for k in REWARD_WEIGHTS:
            component_sums[k] += breakdown[k]

    n = len(completions)
    stats = {
        "mean_reward":   sum(all_rewards) / n,
        "min_reward":    min(all_rewards),
        "max_reward":    max(all_rewards),
        "pct_above_0.8": sum(1 for r in all_rewards if r >= 0.8) / n,
        "pct_above_0.5": sum(1 for r in all_rewards if r >= 0.5) / n,
    }
    for k in REWARD_WEIGHTS:
        stats[f"mean_{k}"] = component_sums[k] / n

    return stats


# =============================================================================
# QUICK SELF-TEST
# =============================================================================

if __name__ == "__main__":
    sample = {
        "id": "test_expense",
        "query": "Process my expense claim for a client dinner receipt.",
        "correct_sequence": [
            "authenticate_user", "verify_enterprise_membership",
            "capture_source_document_image", "extract_data_from_document",
            "identify_expense_category", "check_expense_policy_compliance",
            "submit_for_financial_approval", "process_financial_approval",
            "execute_payment_run",
        ],
        "required_tasks": [
            "authenticate_user", "capture_source_document_image",
            "extract_data_from_document", "submit_for_financial_approval",
            "execute_payment_run",
        ],
        "dependencies": {
            "verify_enterprise_membership": ["authenticate_user"],
            "capture_source_document_image": ["verify_enterprise_membership"],
            "extract_data_from_document": ["capture_source_document_image"],
            "identify_expense_category": ["extract_data_from_document"],
            "check_expense_policy_compliance": ["identify_expense_category"],
            "submit_for_financial_approval": ["check_expense_policy_compliance"],
            "process_financial_approval": ["submit_for_financial_approval"],
            "execute_payment_run": ["process_financial_approval"],
        },
        "available_tasks": [
            "authenticate_user", "verify_enterprise_membership",
            "capture_source_document_image", "extract_data_from_document",
            "validate_extracted_document_data", "identify_expense_category",
            "check_expense_policy_compliance", "attach_gl_account_code",
            "submit_for_financial_approval", "process_financial_approval",
            "execute_payment_run", "log_activity",
            "create_purchase_order", "receive_goods_at_dock",  # distractors
        ],
    }

    print("=== Testing Reward Functions ===\n")

    # Perfect completion
    perfect = json.dumps(sample["correct_sequence"])
    print("1. Perfect completion:")
    score_completion(perfect, sample)

    # Missing required tasks
    partial = json.dumps(["authenticate_user", "capture_source_document_image",
                          "execute_payment_run"])
    print("\n2. Missing required tasks:")
    score_completion(partial, sample)

    # Wrong order
    wrong_order = json.dumps([
        "execute_payment_run", "authenticate_user",
        "capture_source_document_image", "submit_for_financial_approval",
    ])
    print("\n3. Wrong order (dependency violations):")
    score_completion(wrong_order, sample)

    # Invalid JSON
    bad_format = "I would suggest: authenticate_user, then verify, then submit"
    print("\n4. Invalid format:")
    score_completion(bad_format, sample)

    # Markdown JSON block
    md_format = '```json\n["authenticate_user", "verify_enterprise_membership", "capture_source_document_image", "extract_data_from_document", "submit_for_financial_approval", "execute_payment_run"]\n```'
    print("\n5. Markdown code block (partial match):")
    score_completion(md_format, sample)
