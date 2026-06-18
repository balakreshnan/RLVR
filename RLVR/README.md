# RLVR Manufacturing Task Orchestrator

**Reinforcement Learning with Verifiable Rewards** for enterprise task sequence planning across manufacturing operations. A small language model (Qwen2.5-1.5B) learns to answer the question:

> *"Given a business request, what is the correct sequence of steps to execute it?"*

---

## What Problem This Solves

In an enterprise, any business operation is really a **workflow of tasks with dependencies**. When an employee says *"submit my expense report"*, the correct flow is:

```
authenticate_user
  └─► verify_enterprise_membership
        └─► capture_source_document_image
              └─► extract_data_from_document
                    └─► identify_expense_category
                          └─► check_expense_policy_compliance
                                └─► submit_for_financial_approval
                                      └─► process_financial_approval
                                            └─► execute_payment_run
```

A model that understands this can drive agent orchestration automatically — no hard-coded flowcharts, no manual task routing. The model plans the workflow from natural language.

---

## Architecture

```
                        ┌─────────────────────────────────────────┐
                        │          RLVR Training Loop             │
                        └─────────────────────────────────────────┘

  User Query ──► Prompt Template ──► Qwen2.5-1.5B (policy model)
                                           │
                               Generate G=8 completions
                               (task sequences, JSON arrays)
                                           │
                          ┌────────────────┼────────────────┐
                          │                │                │
                     sequence_1       sequence_2  ...  sequence_8
                          │                │                │
                    ┌─────▼────────────────▼────────────────▼─────┐
                    │         VERIFIABLE REWARD FUNCTION           │
                    │   format × 0.10  +  validity × 0.15  +      │
                    │   completeness × 0.35  +  order × 0.30  +   │
                    │   efficiency × 0.10                          │
                    └─────────────────────────────────────────────-┘
                          │                │                │
                          r₁               r₂  ...         r₈
                          │
                    ┌─────▼──────────────────────────────────────┐
                    │      GRPO Loss (Group Relative PO)         │
                    │   Normalize rewards within the group       │
                    │   Advantage = (r - mean(r)) / std(r)       │
                    │   Loss = -E[A × log π(y|x)] + β·KL        │
                    └─────────────────────────────────────────────┘
                          │
                    Model weights updated ──► better sequences next turn
```

---

## How RLVR Works (Simple Explanation)

Traditional fine-tuning (SFT) gives the model the answer and says "learn to copy this."

RLVR works differently:
1. The model **tries multiple answers** (8 per query during training).
2. A **rule-based verifier** scores each answer (no human, no judge model).
3. The model learns: *"the sequences that scored higher were better — do more of that."*
4. Over thousands of queries, it discovers the patterns that produce valid, correctly-ordered task sequences.

This works well for task orchestration because the reward is **objectively computable**: either the required tasks are present or they aren't, either the dependencies are satisfied or they aren't.

### Why GRPO over PPO?

| Method | Needs separate value model? | Memory overhead |
|--------|-----------------------------|-----------------|
| PPO    | Yes (critic network)        | 2× model memory |
| GRPO   | No (group baseline)         | ~1.2× model memory |

GRPO replaces the critic with a group of completions. The baseline is the **mean reward of the group** — cheap and effective.

---

## Dataset

### Structure

```
manufacturing_rlvr_dataset.json
├── metadata
│   ├── total_samples: 1000
│   ├── domains: [supply_chain, factory_operations, ...]
│   └── total_tasks_in_library: 174
└── samples[]
    ├── id                  "finance_expense_report_0042"
    ├── domain              "finance"
    ├── operation           "expense_report_submission"
    ├── title               "Employee Expense Report Submission and Approval"
    ├── query               "I took a photo of my hotel receipt. Submit my expense."
    ├── correct_sequence    ["authenticate_user", "verify_enterprise_membership", ...]
    ├── required_tasks      ["authenticate_user", "capture_source_document_image", ...]
    ├── dependencies        {"verify_enterprise_membership": ["authenticate_user"], ...}
    └── available_tasks     ["authenticate_user", ..., <distractors>]
```

### Domain Coverage

| Domain | Samples | Operations |
|--------|---------|------------|
| Supply Chain | 195 | Standard PO, Emergency Procurement, Supplier Onboarding, Goods Receipt, Supplier Review |
| Factory Operations | 156 | Work Order, NCR/Quality Hold, Overtime Planning, Line Changeover |
| HR & Compliance | 152 | Employee Onboarding, Incident Reporting, Safety Training, Compliance Audit |
| Warehouse | 152 | Inbound Receiving, Order Fulfillment, Cycle Count, Customer Returns |
| Factory Maintenance | 117 | Preventive Maintenance, Breakdown Repair, Instrument Calibration |
| Finance | 114 | Expense Report, Vendor Invoice (AP), CapEx Request |
| Sales | 114 | Order Processing, Quotation, Customer Complaint |
| **Total** | **1,000** | **26 operations** |

### Task Library

174 enterprise tasks span the full manufacturing value chain:

- **Common** (10): authenticate, check_permissions, log_activity, escalate, notify...
- **Supply Chain** (23): create_purchase_order, evaluate_quotations, receive_goods...
- **Factory Operations** (20): create_work_order, execute_production_run, perform_FAI...
- **Maintenance** (21): perform_LOTO, execute_maintenance_task, calibrate_instrument...
- **Warehouse** (25): execute_putaway, execute_order_picking, pack_shipment...
- **Sales** (19): calculate_quotation_pricing, create_sales_order, create_RMA...
- **Finance** (24): extract_data_from_document, three_way_invoice_match, post_GL_entry...
- **HR/Compliance** (20): initiate_onboarding, file_incident_report, conduct_audit...

---

## Reward Function

Every reward is **deterministically computable** — no LLM judge, no human annotation.

### Components

```python
total_reward = (
    0.10 × format_reward        +  # Is it valid JSON?
    0.15 × validity_reward      +  # Are all task IDs real tasks?
    0.35 × completeness_reward  +  # Are all REQUIRED tasks present?
    0.30 × order_reward         +  # Do dependencies hold?
    0.10 × efficiency_reward       # Not bloated with extra tasks?
)
```

### Completeness (35% weight — most important)

```
required_tasks = ["authenticate_user", "capture_document", "submit_for_approval", "execute_payment"]

generated      = ["authenticate_user", "capture_document", "extract_data", "submit_for_approval"]

found = {authenticate_user, capture_document, submit_for_approval}  ← 3 of 4 required
completeness_reward = 3/4 = 0.75
```

### Order (30% weight)

For each dependency constraint `(task → requires → prereq)`, check that `prereq` appears before `task` in the generated sequence. Only checked when **both tasks appear** in the output.

```
dependency: execute_payment → requires → process_approval

generated = [..., "process_approval", ..., "execute_payment", ...]
                       ↑                         ↑
                     pos=4                      pos=7    ✓  4 < 7
```

### Reward Levels Guide

| Reward | Meaning | Common causes |
|--------|---------|---------------|
| 0.95–1.0 | Near-perfect | Correct tasks, correct order |
| 0.80–0.95 | Good | 1–2 missing required tasks, minor ordering issues |
| 0.60–0.80 | Partial | Several missing tasks or dependency violations |
| 0.30–0.60 | Poor | Most required tasks missing or wrong domain tasks |
| 0.0–0.30 | Failed | Unparseable output or completely wrong tasks |

---

## File Structure

```
rlvr_manufacturing/
├── generate_dataset.py          ← Step 1: Create the 1000-sample dataset
├── manufacturing_rlvr_dataset.json  ← Generated dataset (2.9 MB)
├── reward_functions.py          ← Verifiable reward computation
├── rlvr_train.py                ← Step 2: GRPO training with Qwen2.5
├── inference.py                 ← Step 3: Run the trained model
├── evaluate.py                  ← Step 4: Measure real-world accuracy
├── requirements.txt             ← Python dependencies
└── README.md                    ← This file
```

---

## Setup

### Prerequisites

- Python 3.10+
- CUDA GPU with ≥16 GB VRAM (recommended) OR CPU (very slow, use tiny batch)
- 10 GB disk space for model weights

### Install

```bash
# Create a clean virtual environment
python -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify GPU is detected
python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

### For CPU-Only Training

Edit `rlvr_train.py`:
```python
# Change this call in load_model_and_tokenizer():
use_4bit = False   # BitsAndBytes requires CUDA
# The model will load in float32 on CPU
```

Then train with a tiny batch:
```bash
python rlvr_train.py \
    --use_4bit False \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --num_generations 4 \
    --max_samples 100     # Quick smoke test
```

---

## Training Guide

### Step 1 — Generate the Dataset

```bash
python generate_dataset.py
```

Output: `manufacturing_rlvr_dataset.json` (1,000 samples, ~2.9 MB)

To generate more samples, edit the `total_samples` argument:
```python
# In generate_dataset.py, main():
samples = generate_dataset(total_samples=5000)
```

### Step 2 — Run RLVR Training

**Standard (recommended) — Qwen2.5-1.5B on a single 16GB GPU:**

```bash
python rlvr_train.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --output_dir ./checkpoints/rlvr_v1 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --num_generations 8 \
    --learning_rate 5e-6 \
    --kl_beta 0.1
```

**Larger model — Qwen2.5-3B on a 40GB GPU:**

```bash
python rlvr_train.py \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --output_dir ./checkpoints/rlvr_3b \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --num_generations 8
```

**Quick smoke test (CPU or small GPU):**

```bash
python rlvr_train.py \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --max_samples 50 \
    --num_train_epochs 1 \
    --num_generations 4 \
    --per_device_train_batch_size 1
```

### Training Parameters Explained

| Parameter | Default | What it does |
|-----------|---------|--------------|
| `num_generations` | 8 | How many task sequences to generate per query (G in GRPO). Higher = better gradient estimate, more VRAM. |
| `kl_beta` | 0.1 | KL penalty strength. Higher = stays closer to base model (less exploration). Try 0.05–0.2. |
| `learning_rate` | 5e-6 | Very low LR to avoid catastrophic forgetting. Don't go above 1e-5. |
| `lora_r` | 16 | LoRA rank. Higher = more parameters, more expressive, more VRAM. Try 8–64. |
| `max_prompt_length` | 1024 | Truncates prompts longer than this. Increase if getting truncation warnings. |
| `max_completion_length` | 256 | Max tokens the model can generate for the task sequence. 256 covers ~15 tasks. |

### Expected Training Curve

Training reward should improve like this over 3 epochs:

```
Epoch 1, Step   0:  reward ≈ 0.40–0.55  (random/near-base performance)
Epoch 1, Step  50:  reward ≈ 0.55–0.65  (learning format and common tasks)
Epoch 1, Step 150:  reward ≈ 0.65–0.75  (learning task dependencies)
Epoch 2, Step 200:  reward ≈ 0.75–0.82  (ordering improving)
Epoch 3, Step 350:  reward ≈ 0.82–0.90  (near-convergence)
```

If reward stays flat or drops:
- Try lowering `learning_rate` to 1e-6
- Increase `num_generations` to 16
- Lower `kl_beta` to 0.05 for more exploration

### Checkpoint Resumption

```bash
python rlvr_train.py \
    --resume_from_checkpoint ./checkpoints/rlvr_v1/checkpoint-200
```

---

## Inference Guide

### Demo Mode (try all 7 scenario demos)

```bash
python inference.py \
    --model_path ./checkpoints/rlvr_v1/final_model \
    --demo
```

### Single Query

```bash
python inference.py \
    --model_path ./checkpoints/rlvr_v1/final_model \
    --domain finance \
    --query "I need to submit my expense claim for a hotel receipt from the Chicago trip."
```

### Interactive Mode

```bash
python inference.py \
    --model_path ./checkpoints/rlvr_v1/final_model \
    --interactive
```

### Using the Base Model (without fine-tuning)

Replace `--model_path` with the HuggingFace model ID to compare base vs fine-tuned:

```bash
python inference.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --demo
```

---

## Evaluation Guide

Full guide in the [Evaluation section](#evaluation-metrics) below.

```bash
# Full evaluation on 200 held-out samples
python evaluate.py \
    --model_path ./checkpoints/rlvr_v1/final_model \
    --dataset_path manufacturing_rlvr_dataset.json \
    --n_samples 200 \
    --report_path ./eval_report.json

# Compare base model vs fine-tuned
python evaluate.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --label "base_model" \
    --n_samples 100

python evaluate.py \
    --model_path ./checkpoints/rlvr_v1/final_model \
    --label "rlvr_epoch3" \
    --n_samples 100
```

---

## Evaluation Metrics

### The 7 Metrics That Matter

#### 1. Format Success Rate
**What it measures:** Can the model produce a parseable JSON array?

```
Format rate = (samples with valid JSON output) / (total samples)
```

A base model might output explanations or markdown around the JSON. A well-trained model outputs clean JSON every time. **Target: >95%.**

#### 2. Required Task Recall
**What it measures:** Of all mandatory steps, how many did the model include?

```
Required Recall = |generated ∩ required| / |required|
```

This is the single most important metric for correctness. Missing a required task means the workflow will fail or skip a critical step. **Target: >0.90.**

#### 3. Required Task Precision
**What it measures:** Of all generated tasks, how many were actually required or correct (not hallucinated)?

```
Required Precision = |generated ∩ correct_sequence| / |generated|
```

Low precision means the model added random tasks that don't belong. **Target: >0.80.**

#### 4. Dependency Satisfaction Rate
**What it measures:** Of all dependency constraints (A must come before B), what fraction does the generated sequence satisfy?

```
Dep Satisfaction = (satisfied constraints) / (applicable constraints)
```

An applicable constraint is one where both A and B appear in the generated sequence. **Target: >0.85.**

#### 5. Exact Sequence Match (Strict)
**What it measures:** Is the generated sequence byte-for-byte identical to the reference?

This is a strict metric. Because some tasks are interchangeable in order (parallel steps), a sequence can be correct but score 0 here. Use as a lower-bound signal. **Target: >0.20 (strict).**

#### 6. Task-level F1 (Set Match)
**What it measures:** Treating both sequences as sets (ignoring order), compute F1 between generated and correct.

```
Precision = |generated ∩ correct| / |generated|
Recall    = |generated ∩ correct| / |correct|
F1        = 2 × Precision × Recall / (Precision + Recall)
```

**Target: >0.80.**

#### 7. Mean RLVR Reward
**What it measures:** The combined weighted reward score from all 5 components.

This is the training signal, so it's directly comparable to training curves. **Target: >0.80.**

### Score Interpretation Table

| Metric | Poor | Acceptable | Good | Excellent |
|--------|------|------------|------|-----------|
| Format Success | <70% | 70–85% | 85–95% | >95% |
| Required Recall | <0.65 | 0.65–0.80 | 0.80–0.90 | >0.90 |
| Required Precision | <0.60 | 0.60–0.75 | 0.75–0.85 | >0.85 |
| Dep Satisfaction | <0.70 | 0.70–0.82 | 0.82–0.92 | >0.92 |
| Task F1 | <0.65 | 0.65–0.78 | 0.78–0.88 | >0.88 |
| Mean Reward | <0.60 | 0.60–0.75 | 0.75–0.87 | >0.87 |

### Diagnosing Common Problems

#### Model outputs prose instead of JSON
```
Symptom:  Format success rate < 80%
Cause:    Model not learning the output format
Fix:      - Add more few-shot examples in the prompt
          - Check max_completion_length (increase if truncating)
          - Verify chat template is applied correctly
```

#### High recall, low precision (too many tasks)
```
Symptom:  Recall=0.95, Precision=0.55, Reward≈0.75
Cause:    Model is generating too many tasks ("task inflation")
Fix:      - Increase efficiency_reward weight in REWARD_WEIGHTS
          - Lower kl_beta slightly (0.05) to allow more exploration
          - Check if training prompts emphasize conciseness
```

#### Low recall (missing required tasks)
```
Symptom:  Recall < 0.65, Reward < 0.65
Cause:    Model doesn't know which tasks are mandatory
Fix:      - Increase completeness_reward weight (try 0.45)
          - Check if required_tasks are varied enough in the dataset
          - Train for more epochs
```

#### Good format and recall but low dependency satisfaction
```
Symptom:  Format=98%, Recall=0.88, Dep Satisfaction=0.60
Cause:    Model doesn't understand task ordering constraints
Fix:      - Increase order_reward weight (try 0.40)
          - Add chain-of-thought prompting ("Think step by step about prerequisites")
          - Add more examples with explicit dependency violations as negatives
```

#### Domain-specific failures
```
Symptom:  Finance recall=0.90, Maintenance recall=0.55
Cause:    Under-representation of the weak domain in training
Fix:      - Increase samples for that domain (edit generate_dataset.py)
          - Check that domain task names are consistent
          - Add domain-specific few-shot examples in the prompt
```

---

## Extending the System

### Adding a New Domain

In `generate_dataset.py`, add a new key to `SCENARIO_TEMPLATES`:

```python
SCENARIO_TEMPLATES["quality_management"] = [
    {
        "operation": "customer_8d_report",
        "title": "8D Customer Complaint Resolution",
        "correct_sequence": [
            "authenticate_user",
            "verify_customer_account_status",
            "log_and_investigate_complaint",
            "issue_non_conformance_report",
            # ... your tasks
        ],
        "required_tasks": ["authenticate_user", "log_and_investigate_complaint"],
        "dependencies": {
            "log_and_investigate_complaint": ["authenticate_user"],
            # ...
        },
        "domain_tasks": [...],
        "query_templates": [
            "Customer raised an 8D complaint about {product}.",
            # ...
        ],
        "query_params": {"product": ["Part A", "Assembly B"]},
    }
]
```

Then add new task IDs to `TASK_LIBRARY` and regenerate the dataset.

### Adding a Custom Reward Component

In `reward_functions.py`, add your component and update weights:

```python
def compute_authentication_first_reward(generated_sequence):
    """Bonus reward if authenticate_user is always the first task."""
    if not generated_sequence:
        return 0.0
    return 1.0 if generated_sequence[0] == "authenticate_user" else 0.0

# Update REWARD_WEIGHTS:
REWARD_WEIGHTS = {
    "format":        0.10,
    "validity":      0.10,
    "completeness":  0.30,
    "order":         0.25,
    "efficiency":    0.10,
    "auth_first":    0.15,  # ← new component
}
```

Then pass it through `compute_reward()`.

### Connecting to a Real Orchestration Engine

The trained model produces a task sequence. Connect it to your task runner:

```python
import json
from inference import load_model, generate_task_sequence

model, tokenizer = load_model("./checkpoints/rlvr_v1/final_model")

def orchestrate(user_query: str, domain: str, available_tasks: list) -> list:
    result = generate_task_sequence(
        model=model,
        tokenizer=tokenizer,
        domain=domain,
        query=user_query,
        available_tasks=available_tasks,
        temperature=0.05,  # Low temp for production (deterministic)
    )
    return result["task_sequence"]

# Example: expense report
tasks = orchestrate(
    user_query="Submit my hotel receipt from the Seattle trip",
    domain="finance",
    available_tasks=["authenticate_user", "verify_enterprise_membership",
                     "capture_source_document_image", "extract_data_from_document",
                     "identify_expense_category", "check_expense_policy_compliance",
                     "submit_for_financial_approval", "execute_payment_run"],
)

# Execute each task in sequence
for task_id in tasks:
    print(f"Executing: {task_id}")
    task_executor.run(task_id)
```

---

## Troubleshooting

### CUDA Out of Memory

```bash
# Option 1: Reduce batch size and increase gradient accumulation
python rlvr_train.py \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --num_generations 4   # Reduce from 8

# Option 2: Use a smaller model
python rlvr_train.py --model_name Qwen/Qwen2.5-0.5B-Instruct

# Option 3: Reduce prompt length
python rlvr_train.py --max_prompt_length 512
```

### TRL Version Incompatibility

```bash
# This code targets TRL >= 0.9. Check your version:
pip show trl | grep Version

# If < 0.9, upgrade:
pip install trl>=0.9.0 --upgrade
```

### Model Generates Empty Output

The model is hitting `max_completion_length` too early or the prompt is too long.

```bash
python rlvr_train.py \
    --max_prompt_length 768 \
    --max_completion_length 384
```

### Reward Stays at 0.3 After Many Steps

The model is outputting prose instead of JSON and the format reward is 0.

Check: is the chat template being applied correctly?
```python
# In rlvr_train.py, add this debug line to build_training_prompt():
print(formatted[-200:])  # Should end with <|im_start|>assistant\n
```

### Low Dependency Satisfaction on Specific Operations

Some operations have long dependency chains that are hard to learn. To diagnose:

```bash
python evaluate.py \
    --model_path ./checkpoints/rlvr_v1/final_model \
    --domain factory_maintenance \
    --n_samples 50 \
    --verbose
```

---

## References

- **GRPO**: [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)
- **RLVR**: [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)
- **TRL Library**: [Hugging Face TRL Documentation](https://huggingface.co/docs/trl)
- **Qwen2.5**: [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)
- **LoRA**: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
