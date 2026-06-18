#!/usr/bin/env python3
"""
RLVR Training Script — Manufacturing Task Orchestrator
=======================================================
Uses Group Relative Policy Optimization (GRPO) to train a Qwen2.5-1.5B-Instruct
model to predict correct enterprise task sequences from natural language queries.

Training approach: RLVR (RL with Verifiable Rewards)
  - The model generates task sequences
  - Rewards are computed by deterministic verification (no human / LLM judge)
  - GRPO updates the policy to prefer higher-reward sequences

Usage:
    # First generate the dataset
    python generate_dataset.py

    # Then train
    python rlvr_train.py

    # With custom arguments
    python rlvr_train.py \\
        --model_name Qwen/Qwen2.5-1.5B-Instruct \\
        --dataset_path manufacturing_rlvr_dataset.json \\
        --output_dir ./checkpoints/rlvr_orchestrator \\
        --num_train_epochs 3 \\
        --per_device_train_batch_size 2 \\
        --num_generations 8 \\
        --learning_rate 5e-6

Hardware requirements:
    - Minimum: 1× GPU with 16GB VRAM (Qwen2.5-1.5B + LoRA + GRPO buffers)
    - Recommended: 1× A100 40GB or 2× A100 for faster training
    - CPU-only: Possible but very slow (remove load_in_4bit and use float32)
"""

import argparse
import json
import os
import sys
from typing import List, Dict, Any, Optional

import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from trl import GRPOTrainer, GRPOConfig

# Local reward functions
from reward_functions import grpo_reward_function, REWARD_WEIGHTS
from generate_dataset import build_prompt, TASK_LIBRARY

# =============================================================================
# CONSTANTS
# =============================================================================

SYSTEM_PROMPT = (
    "You are an enterprise task orchestrator for a manufacturing company. "
    "Given a business operation request, your job is to output the correct "
    "sequence of task IDs that must be executed to complete it. "
    "Tasks must be ordered correctly — each task's prerequisites must appear "
    "before it. Output ONLY a valid JSON array of task ID strings. "
    "Do not include any explanation, markdown, or extra text."
)

FEW_SHOT_EXAMPLES = [
    {
        "domain": "Finance",
        "operation": "Expense Report Submission",
        "query": "I took a photo of my hotel receipt. Submit my expense report.",
        "available": [
            "authenticate_user", "verify_enterprise_membership",
            "capture_source_document_image", "extract_data_from_document",
            "identify_expense_category", "check_expense_policy_compliance",
            "submit_for_financial_approval", "execute_payment_run",
            "create_purchase_order",  # distractor
        ],
        "answer": [
            "authenticate_user", "verify_enterprise_membership",
            "capture_source_document_image", "extract_data_from_document",
            "identify_expense_category", "check_expense_policy_compliance",
            "submit_for_financial_approval", "execute_payment_run",
        ],
    },
    {
        "domain": "Supply Chain",
        "operation": "Purchase Order Creation",
        "query": "Create a PO for steel coils from our approved supplier.",
        "available": [
            "authenticate_user", "check_user_permissions", "check_current_inventory",
            "identify_material_requirements", "check_preferred_supplier_list",
            "create_purchase_requisition", "attach_budget_approval",
            "route_for_procurement_approval", "create_purchase_order",
            "send_po_to_supplier", "log_activity",
            "execute_production_run",  # distractor
        ],
        "answer": [
            "authenticate_user", "check_user_permissions", "check_current_inventory",
            "identify_material_requirements", "check_preferred_supplier_list",
            "create_purchase_requisition", "attach_budget_approval",
            "route_for_procurement_approval", "create_purchase_order",
            "send_po_to_supplier", "log_activity",
        ],
    },
]


# =============================================================================
# PROMPT BUILDING
# =============================================================================

def format_few_shot_block() -> str:
    """Build the few-shot examples section of the prompt."""
    lines = []
    for ex in FEW_SHOT_EXAMPLES:
        task_list = "\n".join(
            f"  - {t}: {TASK_LIBRARY.get(t, '')}" for t in ex["available"]
        )
        answer_json = json.dumps(ex["answer"])
        lines.append(
            f"EXAMPLE\n"
            f"DOMAIN: {ex['domain']}\n"
            f"OPERATION: {ex['operation']}\n"
            f"USER REQUEST: {ex['query']}\n"
            f"AVAILABLE TASKS:\n{task_list}\n"
            f"ANSWER: {answer_json}"
        )
    return "\n\n".join(lines)


FEW_SHOT_BLOCK = format_few_shot_block()


def build_training_prompt(sample: Dict[str, Any], tokenizer) -> str:
    """
    Build the full chat-formatted prompt for training.
    Uses Qwen2.5-Instruct chat template.
    """
    user_content = (
        f"Here are two examples of correct task sequences:\n\n"
        f"{FEW_SHOT_BLOCK}\n\n"
        f"---\n\n"
        f"Now solve this one:\n\n"
        f"{build_prompt(sample)}"
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    # Apply Qwen2.5 chat template, do not add generation prompt
    # (the trainer will handle the assistant turn)
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return formatted


# =============================================================================
# DATASET PREPARATION
# =============================================================================

def load_dataset(
    path: str,
    tokenizer,
    max_samples: Optional[int] = None,
    train_split: float = 0.9,
) -> tuple:
    """
    Load manufacturing_rlvr_dataset.json and convert to HuggingFace Dataset.

    The dataset needs these columns for the reward function:
      - prompt             : formatted chat prompt string
      - correct_sequence   : JSON string of the ground-truth task list
      - required_tasks     : JSON string of required tasks
      - dependencies       : JSON string of dependency dict
      - available_tasks    : JSON string of available task IDs
    """
    print(f"Loading dataset from {path}...")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = data["samples"]
    if max_samples:
        samples = samples[:max_samples]

    rows = []
    for sample in samples:
        prompt = build_training_prompt(sample, tokenizer)
        rows.append({
            "prompt":           prompt,
            "correct_sequence": json.dumps(sample["correct_sequence"]),
            "required_tasks":   json.dumps(sample["required_tasks"]),
            "dependencies":     json.dumps(sample["dependencies"]),
            "available_tasks":  json.dumps(sample["available_tasks"]),
            # Keep metadata for logging
            "sample_id":        sample.get("id", ""),
            "domain":           sample.get("domain", ""),
            "query":            sample.get("query", ""),
        })

    dataset = Dataset.from_list(rows)

    # Train / eval split
    split = dataset.train_test_split(test_size=1.0 - train_split, seed=42)
    train_ds = split["train"]
    eval_ds  = split["test"]

    print(f"Train: {len(train_ds)} samples | Eval: {len(eval_ds)} samples")
    return train_ds, eval_ds


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model_and_tokenizer(
    model_name: str,
    use_4bit: bool = True,
    device_map: str = "auto",
):
    """
    Load Qwen2.5-1.5B-Instruct (or any compatible model) with optional 4-bit
    quantization and LoRA adapters for memory-efficient GRPO fine-tuning.
    """
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="left",   # Required for GRPO batch generation
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {model_name} (4-bit={use_4bit})")

    if use_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device_map,
            trust_remote_code=True,
            attn_implementation="flash_attention_2" if _flash_attn_available() else "eager",
        )
    else:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device_map if torch.cuda.is_available() else "cpu",
            trust_remote_code=True,
        )

    return model, tokenizer


def _flash_attn_available() -> bool:
    try:
        import flash_attn  # noqa: F401
        return True
    except ImportError:
        return False


def apply_lora(
    model,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
):
    """Apply LoRA adapters for parameter-efficient GRPO training."""
    if target_modules is None:
        # Qwen2.5 attention projection layers
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                          "up_proj", "down_proj"]

    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# =============================================================================
# GRPO TRAINING CONFIGURATION
# =============================================================================

def _trl_version() -> tuple:
    """Return the installed TRL version as a (major, minor, patch) tuple."""
    try:
        import trl as _trl
        parts = _trl.__version__.split(".")
        # Strip pre-release suffixes like "0.15.0a0"
        clean = [p.split("a")[0].split("b")[0].split("rc")[0] for p in parts[:3]]
        return tuple(int(x) for x in clean)
    except Exception:
        return (0, 0, 0)


def _accepted_params(cls) -> set:
    """
    Return the set of parameter names that cls.__init__ actually accepts.
    Works for both plain classes and dataclasses.
    """
    import inspect
    params = set(inspect.signature(cls.__init__).parameters.keys())
    params.discard("self")
    params.discard("kwargs")
    params.discard("args")
    return params


def build_grpo_config(args) -> GRPOConfig:
    """
    Build GRPOConfig compatible with TRL 0.9 through 0.15+.

    TRL renamed several GRPO-specific parameters across versions:
      TRL ≤ 0.14  max_prompt_length, max_completion_length, top_p
      TRL ≥ 0.15  max_prompt_length removed; max_completion_length → max_new_tokens

    We inspect what the installed GRPOConfig actually accepts and only
    pass those parameters, with explicit fallbacks for renamed ones.
    """
    ver = _trl_version()
    accepted = _accepted_params(GRPOConfig)
    print(f"  TRL version detected: {'.'.join(str(v) for v in ver)}")
    print(f"  GRPOConfig accepted params (GRPO-specific): "
          f"{sorted(p for p in accepted if p in ('max_prompt_length','max_completion_length','max_new_tokens','num_generations','temperature','beta','top_p'))}")

    def _add(d: dict, key: str, value) -> dict:
        """Add key→value only if key is accepted by this GRPOConfig version."""
        if key in accepted:
            d[key] = value
        return d

    cfg: dict = {
        # ── Output ────────────────────────────────────────────────────────
        "output_dir": args.output_dir,

        # ── Training loop (TrainingArguments — stable across TRL versions) ─
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "gradient_checkpointing": True,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "fp16": False,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "save_total_limit": 3,
        "seed": 42,
        "remove_unused_columns": False,

        # ── GRPO core (present in every TRL version with GRPO) ────────────
        "num_generations": args.num_generations,
        "temperature": 1.0,
        "beta": args.kl_beta,
    }

    # ── Version-conditional parameters ────────────────────────────────────
    _add(cfg, "run_name",               args.run_name)
    _add(cfg, "eval_steps",             args.eval_steps)
    _add(cfg, "load_best_model_at_end", False)
    _add(cfg, "dataloader_num_workers", 0)
    _add(cfg, "top_p",                  0.9)
    _add(cfg, "report_to",              "tensorboard" if args.tensorboard else "none")

    # max_prompt_length: present in TRL ≤ 0.14, removed in TRL ≥ 0.15
    _add(cfg, "max_prompt_length", args.max_prompt_length)

    # Completion length: max_completion_length (old) vs max_new_tokens (new)
    if "max_completion_length" in accepted:
        cfg["max_completion_length"] = args.max_completion_length
    elif "max_new_tokens" in accepted:
        cfg["max_new_tokens"] = args.max_completion_length
    else:
        # Fallback: pass as max_new_tokens if neither is found
        cfg["max_new_tokens"] = args.max_completion_length

    return GRPOConfig(**cfg)


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train(args):
    """Full RLVR training pipeline."""

    # 1. Load model + tokenizer
    model, tokenizer = load_model_and_tokenizer(
        model_name=args.model_name,
        use_4bit=args.use_4bit,
    )

    # 2. Apply LoRA
    if args.use_lora:
        model = apply_lora(model, r=args.lora_r, lora_alpha=args.lora_alpha)

    # 3. Load and prepare dataset
    train_ds, eval_ds = load_dataset(
        path=args.dataset_path,
        tokenizer=tokenizer,
        max_samples=args.max_samples,
        train_split=args.train_split,
    )

    # 4. Build GRPO config
    grpo_config = build_grpo_config(args)

    # 5. Create trainer — handle processing_class vs tokenizer rename across TRL versions
    trainer_accepted = _accepted_params(GRPOTrainer)
    trainer_kwargs = dict(
        model=model,
        reward_funcs=grpo_reward_function,
        args=grpo_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds if len(eval_ds) > 0 else None,
    )
    # TRL ≥ 0.12 uses processing_class; older TRL used tokenizer
    if "processing_class" in trainer_accepted:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_accepted:
        trainer_kwargs["tokenizer"] = tokenizer
    else:
        trainer_kwargs["processing_class"] = tokenizer  # best guess for future versions

    trainer = GRPOTrainer(**trainer_kwargs)

    # 6. Train
    print("\n" + "="*60)
    print("Starting RLVR Training (GRPO)")
    print(f"  Model:        {args.model_name}")
    print(f"  Dataset:      {args.dataset_path} ({len(train_ds)} train samples)")
    print(f"  Epochs:       {args.num_train_epochs}")
    print(f"  Batch size:   {args.per_device_train_batch_size}")
    print(f"  Generations:  {args.num_generations} per prompt")
    print(f"  KL beta:      {args.kl_beta}")
    print(f"  Reward weights: {REWARD_WEIGHTS}")
    print("="*60 + "\n")

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # 7. Save the final model
    final_path = os.path.join(args.output_dir, "final_model")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\nModel saved to: {final_path}")

    return trainer


# =============================================================================
# EVALUATION (post-training)
# =============================================================================

def evaluate_model(model_path: str, dataset_path: str, n_samples: int = 50):
    """
    Quick post-training evaluation: generate sequences for n_samples and score.
    """
    from reward_functions import evaluate_dataset, score_completion

    print(f"\nEvaluating model at: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    with open(dataset_path, "r") as f:
        data = json.load(f)

    samples = data["samples"][-n_samples:]  # Use last n samples (unseen during training)
    completions = []

    for sample in samples:
        prompt = build_training_prompt(sample, tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        # Decode only the generated part
        input_len = inputs["input_ids"].shape[1]
        generated = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
        completions.append(generated)

    stats = evaluate_dataset(completions, samples)
    print("\nEvaluation Results:")
    for k, v in stats.items():
        print(f"  {k:30s}: {v:.4f}")
    return stats


# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="RLVR Training for Manufacturing Task Orchestration"
    )

    # ---- Model ----
    parser.add_argument("--model_name", type=str,
                        default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="HuggingFace model ID. Options: "
                             "Qwen/Qwen2.5-1.5B-Instruct, "
                             "Qwen/Qwen2.5-3B-Instruct, "
                             "Qwen/Qwen2-1.5B-Instruct")
    parser.add_argument("--use_4bit", action="store_true", default=True,
                        help="Load model in 4-bit (QLoRA) to save VRAM")
    parser.add_argument("--use_lora", action="store_true", default=True,
                        help="Apply LoRA adapters")
    parser.add_argument("--lora_r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="LoRA alpha")

    # ---- Dataset ----
    parser.add_argument("--dataset_path", type=str,
                        default="manufacturing_rlvr_dataset.json",
                        help="Path to the generated dataset JSON file")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Cap total samples (useful for quick tests)")
    parser.add_argument("--train_split", type=float, default=0.9,
                        help="Fraction of data used for training (rest = eval)")

    # ---- Training ----
    parser.add_argument("--output_dir", type=str,
                        default="./checkpoints/rlvr_orchestrator",
                        help="Directory to save checkpoints")
    parser.add_argument("--run_name", type=str,
                        default="manufacturing_rlvr_qwen",
                        help="Experiment run name")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    # ---- GRPO ----
    parser.add_argument("--num_generations", type=int, default=8,
                        help="G: number of completions per prompt for GRPO")
    parser.add_argument("--max_prompt_length", type=int, default=1024,
                        help="Maximum prompt length in tokens")
    parser.add_argument("--max_completion_length", type=int, default=256,
                        help="Maximum generated completion length in tokens")
    parser.add_argument("--kl_beta", type=float, default=0.1,
                        help="KL divergence penalty coefficient (β)")

    # ---- Logging ----
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--tensorboard", action="store_true", default=False)

    # ---- Post-training eval ----
    parser.add_argument("--eval_after_train", action="store_true", default=True,
                        help="Run evaluation after training completes")

    return parser.parse_args()


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    args = parse_args()

    # Validate paths
    if not os.path.exists(args.dataset_path):
        print(f"[ERROR] Dataset not found: {args.dataset_path}")
        print("Run: python generate_dataset.py  first.")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    # Train
    trainer = train(args)

    # Post-training evaluation
    if args.eval_after_train:
        final_model_path = os.path.join(args.output_dir, "final_model")
        evaluate_model(
            model_path=final_model_path,
            dataset_path=args.dataset_path,
            n_samples=50,
        )


if __name__ == "__main__":
    main()
