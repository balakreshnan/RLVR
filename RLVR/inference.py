#!/usr/bin/env python3
"""
Inference — Manufacturing Task Orchestrator (RLVR-trained)
===========================================================
Run the trained (or base) model to generate task sequences for
enterprise manufacturing operations.

Usage:
    # Interactive mode (prompts for input)
    python inference.py --model_path ./checkpoints/rlvr_orchestrator/final_model

    # Single query
    python inference.py \\
        --model_path ./checkpoints/rlvr_orchestrator/final_model \\
        --domain finance \\
        --query "I need to submit my hotel receipt from the Chicago trip" \\
        --show_scores

    # Batch evaluation on the test set
    python inference.py \\
        --model_path ./checkpoints/rlvr_orchestrator/final_model \\
        --eval_mode \\
        --n_eval_samples 100
"""

import argparse
import json
import sys
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Local modules
from generate_dataset import (
    build_prompt, TASK_LIBRARY, SCENARIO_TEMPLATES, generate_dataset
)
from reward_functions import parse_task_sequence, score_completion, evaluate_dataset
from rlvr_train import SYSTEM_PROMPT, FEW_SHOT_BLOCK, build_training_prompt


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model(model_path: str, device: str = "auto"):
    """Load a fine-tuned or base model for inference."""
    print(f"Loading model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map=device if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


# =============================================================================
# GENERATION
# =============================================================================

def generate_task_sequence(
    model,
    tokenizer,
    domain: str,
    query: str,
    available_tasks: Optional[List[str]] = None,
    operation_title: str = "General Operation",
    temperature: float = 0.1,
    max_new_tokens: int = 256,
    n_beams: int = 1,
) -> Dict[str, Any]:
    """
    Generate a task sequence for a given query.

    Args:
        model, tokenizer: Loaded model
        domain:           Business domain (e.g., 'finance', 'supply_chain')
        query:            Natural language user request
        available_tasks:  List of valid task IDs (if None, uses all tasks)
        operation_title:  Human-readable operation name
        temperature:      Sampling temperature (lower = more deterministic)
        max_new_tokens:   Max tokens to generate

    Returns:
        Dict with keys: query, generated_text, task_sequence, task_descriptions
    """
    if available_tasks is None:
        # Use all tasks in library
        available_tasks = list(TASK_LIBRARY.keys())

    # Build the sample dict (same format as training)
    sample = {
        "id": "inference",
        "domain": domain,
        "title": operation_title,
        "query": query,
        "available_tasks": available_tasks,
        "correct_sequence": [],   # unknown at inference time
        "required_tasks": [],
        "dependencies": {},
    }

    prompt = build_training_prompt(sample, tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=(temperature > 0),
            num_beams=n_beams,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only the generated portion
    input_len = inputs["input_ids"].shape[1]
    generated_text = tokenizer.decode(
        output_ids[0][input_len:], skip_special_tokens=True
    )

    # Parse the task sequence from the output
    task_sequence, is_valid_format = parse_task_sequence(generated_text)

    # Resolve task descriptions
    task_descriptions = {}
    if task_sequence:
        for tid in task_sequence:
            task_descriptions[tid] = TASK_LIBRARY.get(tid, "⚠ Unknown task ID")

    return {
        "query": query,
        "domain": domain,
        "operation": operation_title,
        "generated_text": generated_text,
        "task_sequence": task_sequence or [],
        "task_descriptions": task_descriptions,
        "format_valid": is_valid_format,
        "n_tasks": len(task_sequence) if task_sequence else 0,
    }


def pretty_print_result(result: Dict[str, Any], show_raw: bool = False):
    """Pretty print a generation result."""
    print("\n" + "="*65)
    print(f"Domain:    {result['domain'].replace('_', ' ').title()}")
    print(f"Operation: {result['operation']}")
    print(f"Query:     {result['query']}")
    print("-"*65)

    if result["task_sequence"]:
        print(f"Task Sequence ({result['n_tasks']} steps):\n")
        for i, tid in enumerate(result["task_sequence"], start=1):
            desc = result["task_descriptions"].get(tid, "Unknown")
            flag = "✓" if tid in TASK_LIBRARY else "✗"
            print(f"  {i:2d}. [{flag}] {tid}")
            print(f"         → {desc}")
    else:
        print("  ⚠ Could not parse a task sequence from model output.")
        print(f"  Raw output: {result['generated_text'][:200]}")

    if not result["format_valid"]:
        print("\n  ⚠ Warning: Output was not clean JSON — partial parsing used.")

    if show_raw:
        print(f"\n  Raw model output: {result['generated_text']}")

    print("="*65)


# =============================================================================
# DEMONSTRATION SCENARIOS
# =============================================================================

DEMO_SCENARIOS = [
    {
        "domain": "finance",
        "operation": "Expense Report Submission",
        "query": "I just got back from the Chicago client visit. I have receipts for hotel, meals, and taxi. Submit my expense report.",
        "available_tasks": [
            "authenticate_user", "verify_enterprise_membership",
            "verify_employee_active_status", "capture_source_document_image",
            "extract_data_from_document", "validate_extracted_document_data",
            "identify_expense_category", "check_expense_policy_compliance",
            "attach_gl_account_code", "verify_cost_center",
            "submit_for_financial_approval", "process_financial_approval",
            "execute_payment_run", "post_general_ledger_entry",
            "archive_financial_documents", "send_confirmation_notification",
            "log_activity",
        ],
    },
    {
        "domain": "supply_chain",
        "operation": "Emergency Purchase Order",
        "query": "Production line is about to stop! We're completely out of hydraulic oil. Need emergency procurement NOW.",
        "available_tasks": [
            "authenticate_user", "verify_enterprise_membership",
            "check_current_inventory", "identify_material_requirements",
            "escalate_to_manager", "check_preferred_supplier_list",
            "create_purchase_requisition", "attach_budget_approval",
            "process_procurement_approval", "create_purchase_order",
            "send_po_to_supplier", "track_inbound_shipment",
            "notify_stakeholders", "log_activity",
        ],
    },
    {
        "domain": "factory_maintenance",
        "operation": "Emergency Breakdown Repair",
        "query": "The CNC lathe on Line 2 just broke down mid-shift. It's a critical machine — get maintenance on it immediately.",
        "available_tasks": [
            "authenticate_user", "verify_enterprise_membership",
            "identify_equipment_by_asset_id", "escalate_to_manager",
            "create_maintenance_work_order", "check_spare_parts_in_storeroom",
            "request_spare_parts_procurement", "assign_maintenance_technician",
            "obtain_safety_work_permit", "perform_lockout_tagout",
            "execute_maintenance_task", "perform_post_maintenance_test",
            "remove_lockout_tagout", "conduct_failure_root_cause_analysis",
            "update_maintenance_log_in_cmms", "notify_stakeholders", "log_activity",
        ],
    },
    {
        "domain": "warehouse",
        "operation": "Outbound Order Fulfillment",
        "query": "Customer order SO-2024-5001 for Acme Corp needs to ship today — 500 units of Gear Assembly A. Pick, pack, and dispatch.",
        "available_tasks": [
            "authenticate_user", "check_user_permissions",
            "receive_outbound_pick_request", "verify_pick_list_accuracy",
            "execute_order_picking", "perform_pick_verification",
            "pack_shipment_for_delivery", "apply_shipping_label_and_barcode",
            "create_shipping_documentation", "tender_shipment_to_carrier",
            "update_order_shipment_tracking", "notify_stakeholders", "log_activity",
        ],
    },
    {
        "domain": "factory_operations",
        "operation": "Production Work Order",
        "query": "We need to produce 500 units of Pump Housing B for customer order WO-2024-2045. Start the production run.",
        "available_tasks": [
            "authenticate_user", "check_user_permissions",
            "review_production_schedule", "check_material_availability",
            "check_machine_availability", "check_labor_availability",
            "create_work_order", "allocate_materials_to_work_order",
            "set_up_production_line", "perform_first_article_inspection",
            "execute_production_run", "conduct_in_process_quality_check",
            "record_production_output", "perform_final_quality_inspection",
            "release_finished_goods", "update_production_kpis",
            "log_activity", "close_workflow",
        ],
    },
    {
        "domain": "hr_compliance",
        "operation": "Safety Incident Reporting",
        "query": "A forklift near-miss incident just occurred on the warehouse floor. Need to file the safety report and investigate.",
        "available_tasks": [
            "authenticate_user", "verify_enterprise_membership",
            "file_initial_safety_incident_report", "escalate_to_manager",
            "conduct_incident_investigation", "implement_corrective_action",
            "file_regulatory_report", "update_maintenance_sop",
            "notify_stakeholders", "log_activity", "close_workflow",
        ],
    },
    {
        "domain": "sales",
        "operation": "Sales Quotation",
        "query": "New prospect Global Engineering is asking for a quote for 1,000 units of Valve Assemblies. Prepare and send the quotation.",
        "available_tasks": [
            "authenticate_user", "check_user_permissions",
            "qualify_customer_inquiry", "verify_customer_account_status",
            "identify_requested_products", "check_product_availability",
            "calculate_quotation_pricing", "obtain_sales_approval",
            "prepare_sales_quotation_document", "send_quotation_to_customer",
            "follow_up_on_open_quotation", "update_crm_opportunity", "log_activity",
        ],
    },
]


# =============================================================================
# INTERACTIVE MODE
# =============================================================================

def interactive_mode(model, tokenizer):
    """Run interactive inference — user enters domain and query."""
    print("\n" + "="*65)
    print("  Manufacturing Task Orchestrator — Interactive Mode")
    print("  Type 'quit' to exit, 'demo' for demo scenarios")
    print("="*65)

    domains = list(SCENARIO_TEMPLATES.keys())

    while True:
        print(f"\nAvailable domains: {', '.join(domains)}")
        domain = input("Enter domain (or 'demo'/'quit'): ").strip().lower()

        if domain == "quit":
            break
        if domain == "demo":
            run_demos(model, tokenizer, n=3)
            continue
        if domain not in domains:
            print(f"Unknown domain. Choose from: {domains}")
            continue

        query = input("Enter your request: ").strip()
        if not query:
            continue

        result = generate_task_sequence(
            model=model,
            tokenizer=tokenizer,
            domain=domain,
            query=query,
            temperature=0.1,
        )
        pretty_print_result(result, show_raw=False)


def run_demos(model, tokenizer, n: Optional[int] = None):
    """Run demonstration scenarios."""
    scenarios = DEMO_SCENARIOS[:n] if n else DEMO_SCENARIOS

    print(f"\nRunning {len(scenarios)} demonstration scenarios...\n")
    for scenario in scenarios:
        result = generate_task_sequence(
            model=model,
            tokenizer=tokenizer,
            domain=scenario["domain"],
            operation_title=scenario["operation"],
            query=scenario["query"],
            available_tasks=scenario["available_tasks"],
            temperature=0.1,
        )
        pretty_print_result(result)
        input("\nPress Enter for next scenario...")


# =============================================================================
# BATCH EVALUATION
# =============================================================================

def run_evaluation(model, tokenizer, dataset_path: str, n_samples: int = 100):
    """Evaluate model on held-out test samples."""
    print(f"\nLoading dataset: {dataset_path}")
    with open(dataset_path, "r") as f:
        data = json.load(f)

    samples = data["samples"][-n_samples:]
    print(f"Evaluating on {len(samples)} samples...")

    completions = []
    for i, sample in enumerate(samples):
        if i % 10 == 0:
            print(f"  Sample {i+1}/{len(samples)}...")

        result = generate_task_sequence(
            model=model,
            tokenizer=tokenizer,
            domain=sample["domain"],
            query=sample["query"],
            available_tasks=sample["available_tasks"],
            operation_title=sample["title"],
            temperature=0.1,
        )
        completions.append(result["generated_text"])

    stats = evaluate_dataset(completions, samples)

    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    for k, v in stats.items():
        print(f"  {k:35s}: {v:.4f}")
    print("="*50)
    return stats


# =============================================================================
# ARGUMENT PARSER & MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Inference for Manufacturing Task Orchestrator"
    )
    parser.add_argument("--model_path", type=str,
                        default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="Path to fine-tuned model or HuggingFace model ID")
    parser.add_argument("--domain", type=str, default=None,
                        help="Business domain for single-query mode")
    parser.add_argument("--query", type=str, default=None,
                        help="User query for single-query mode")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--show_scores", action="store_true",
                        help="Show reward scores (requires correct_sequence)")
    parser.add_argument("--show_raw", action="store_true",
                        help="Show raw model output text")
    parser.add_argument("--demo", action="store_true",
                        help="Run all demo scenarios")
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive query mode")
    parser.add_argument("--eval_mode", action="store_true",
                        help="Run batch evaluation on test set")
    parser.add_argument("--dataset_path", type=str,
                        default="manufacturing_rlvr_dataset.json")
    parser.add_argument("--n_eval_samples", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    model, tokenizer = load_model(args.model_path)

    if args.eval_mode:
        run_evaluation(model, tokenizer, args.dataset_path, args.n_eval_samples)

    elif args.demo:
        run_demos(model, tokenizer)

    elif args.interactive:
        interactive_mode(model, tokenizer)

    elif args.domain and args.query:
        result = generate_task_sequence(
            model=model,
            tokenizer=tokenizer,
            domain=args.domain,
            query=args.query,
            temperature=args.temperature,
        )
        pretty_print_result(result, show_raw=args.show_raw)

    else:
        # Default: run first 3 demos
        run_demos(model, tokenizer, n=3)


if __name__ == "__main__":
    main()
