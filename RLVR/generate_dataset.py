#!/usr/bin/env python3
"""
Manufacturing RLVR Dataset Generator
=====================================
Generates 1000 realistic manufacturing business operation scenarios for training
an RLVR (Reinforcement Learning with Verifiable Rewards) task orchestration model.

Domains covered:
  - Supply Chain       (purchase orders, suppliers, logistics)
  - Factory Operations (production, quality control, scheduling)
  - Factory Maintenance(PM, breakdowns, calibration)
  - Warehouse          (receiving, putaway, shipping, cycle counts)
  - Sales              (orders, quotes, customer management)
  - Finance            (expenses, invoices, budgets, payments)
  - HR & Compliance    (onboarding, safety, audits)

Output: manufacturing_rlvr_dataset.json
"""

import json
import random
from typing import List, Dict, Any
from copy import deepcopy

random.seed(42)

# =============================================================================
# SECTION 1: GLOBAL TASK LIBRARY
# =============================================================================

TASK_LIBRARY: Dict[str, str] = {
    # ---- COMMON / SHARED ----
    "authenticate_user":              "Authenticate user via SSO or MFA",
    "check_user_permissions":         "Verify user has required system roles",
    "verify_enterprise_membership":   "Confirm user is an active enterprise employee",
    "verify_cost_center":             "Validate cost center code and budget availability",
    "log_activity":                   "Create immutable audit trail entry",
    "notify_stakeholders":            "Send automated notifications to relevant parties",
    "generate_completion_report":     "Generate workflow completion summary report",
    "close_workflow":                 "Mark workflow complete and archive records",
    "escalate_to_manager":            "Route exception or decision to manager",
    "send_confirmation_notification": "Send confirmation to original requester",
    "attach_supporting_documents":    "Attach relevant documents to the request",

    # ---- SUPPLY CHAIN ----
    "identify_material_requirements":  "Identify materials needed based on BOM or demand",
    "check_preferred_supplier_list":   "Verify supplier is on approved vendor list",
    "search_supplier_catalog":         "Search supplier catalog for required items/specs",
    "request_competitive_quotes":      "Send RFQ to multiple qualified suppliers",
    "evaluate_supplier_quotations":    "Compare quotes on price, quality, lead time",
    "select_preferred_supplier":       "Choose optimal supplier based on criteria matrix",
    "check_current_inventory":         "Check current stock levels in ERP/WMS",
    "calculate_reorder_quantity":      "Calculate order quantity (EOQ, min-max, or MRP signal)",
    "create_purchase_requisition":     "Create purchase requisition document in ERP",
    "attach_budget_approval":          "Attach budget code and confirm funds available",
    "route_for_procurement_approval":  "Route PR to authorized approver per authority matrix",
    "process_procurement_approval":    "Review and approve or reject purchase requisition",
    "create_purchase_order":           "Generate official purchase order document",
    "review_po_terms":                 "Review PO payment terms, delivery terms, and SLA",
    "send_po_to_supplier":             "Transmit approved PO to supplier via EDI/email/portal",
    "confirm_supplier_acknowledgment": "Obtain supplier's order acknowledgment/confirmation",
    "schedule_delivery":               "Arrange delivery date and inbound logistics",
    "track_inbound_shipment":          "Monitor inbound shipment via carrier tracking",
    "receive_goods_at_dock":           "Perform physical goods receipt at receiving dock",
    "inspect_received_goods":          "Quality and quantity inspection of received goods",
    "create_goods_receipt_note":       "Record GRN in ERP system against open PO",
    "update_inventory_on_receipt":     "Update stock levels and bin locations post-receipt",
    "process_supplier_invoice":        "Match supplier invoice to PO and GRN (3-way match)",
    "approve_invoice_for_payment":     "Approve matched invoice for payment processing",
    "schedule_supplier_payment":       "Schedule payment per agreed payment terms",
    "update_supplier_performance_kpi": "Record supplier delivery/quality performance KPIs",
    "onboard_new_supplier":            "Complete supplier qualification and onboarding",
    "verify_supplier_certifications":  "Verify supplier quality certs (ISO, IATF, etc.)",
    "initiate_return_to_vendor":       "Initiate and process return of defective goods to vendor",
    "create_return_shipment":          "Arrange return shipment and create return documents",
    "request_supplier_credit_memo":    "Request credit memo or replacement from supplier",
    "evaluate_supplier_contract":      "Review and renew/terminate supplier contract",

    # ---- FACTORY OPERATIONS ----
    "review_production_schedule":       "Review and confirm production schedule from MPS",
    "check_material_availability":      "Verify all BOM components are available in stock",
    "check_machine_availability":       "Confirm required equipment is operational and free",
    "check_labor_availability":         "Verify skilled operators are scheduled and available",
    "create_work_order":                "Generate production work order in MES/ERP",
    "allocate_materials_to_work_order": "Reserve/issue BOM materials to production work order",
    "set_up_production_line":           "Configure machines and fixtures for production run",
    "perform_first_article_inspection": "Inspect first piece for dimensional and spec conformance",
    "execute_production_run":           "Run production according to approved work order",
    "conduct_in_process_quality_check": "Perform in-process SPC and quality inspections",
    "record_production_output":         "Log actual quantities, scrap, rework in MES",
    "perform_final_quality_inspection": "Conduct final QC inspection of finished goods",
    "release_finished_goods":           "Release FG from production to warehouse",
    "update_production_kpis":           "Update OEE, yield, downtime, scrap rate dashboards",
    "issue_non_conformance_report":     "Create NCR for quality or process deviations",
    "route_ncr_disposition":            "Route NCR for engineering/quality disposition decision",
    "process_rework_order":             "Create and manage rework work order for NCR items",
    "schedule_production_changeover":   "Plan and schedule production line changeover/setup",
    "review_production_capacity":       "Assess capacity utilization and identify constraints",
    "plan_overtime_production":         "Plan and approve overtime or weekend production run",
    "update_bom_or_routing":            "Update Bill of Materials or routing in ERP",

    # ---- FACTORY MAINTENANCE ----
    "identify_equipment_by_asset_id":   "Identify specific asset/equipment by asset tag or ID",
    "check_pm_schedule":                "Review preventive maintenance schedule in CMMS",
    "create_maintenance_work_order":    "Generate maintenance work order in CMMS",
    "check_spare_parts_in_storeroom":   "Verify required spare parts are in maintenance storeroom",
    "request_spare_parts_procurement":  "Request emergency procurement of spare parts",
    "obtain_safety_work_permit":        "Obtain required safety permits (LOTO, hot work, confined space)",
    "assign_maintenance_technician":    "Assign qualified/certified technician to work order",
    "perform_lockout_tagout":           "Execute LOTO procedure to safely isolate energy sources",
    "execute_maintenance_task":         "Perform the actual maintenance, repair, or overhaul work",
    "perform_post_maintenance_test":    "Test and verify equipment functionality post-maintenance",
    "remove_lockout_tagout":            "Remove LOTO and safely restore energy to equipment",
    "update_maintenance_log_in_cmms":   "Record maintenance completed, parts used, hours in CMMS",
    "update_equipment_health_metrics":  "Update predictive maintenance health and reliability metrics",
    "schedule_next_pm_event":           "Schedule next PM based on OEM recommendations and usage",
    "conduct_failure_root_cause_analysis": "Perform RCA for equipment failures or chronic breakdowns",
    "update_maintenance_sop":           "Update maintenance SOPs based on RCA findings",
    "calibrate_measurement_instrument": "Perform calibration of measurement/test instruments",
    "update_calibration_records":       "Record calibration results and schedule next calibration",
    "conduct_equipment_condition_inspection": "Perform scheduled equipment condition/reliability inspection",
    "order_capital_spare":              "Request capital spare/long-lead part procurement",
    "perform_predictive_maintenance":   "Conduct vibration, thermography, or oil analysis",

    # ---- WAREHOUSE ----
    "schedule_inbound_dock_appointment": "Schedule dock appointment for inbound delivery",
    "prepare_receiving_dock_area":       "Stage receiving area, equipment, and labor",
    "verify_delivery_documents":         "Check BOL, packing list, and COC against open PO",
    "perform_inbound_quantity_count":    "Count and verify received quantities vs documents",
    "perform_inbound_quality_inspection":"Inspect goods for damage, contamination, and spec compliance",
    "create_warehouse_goods_receipt":    "Record goods receipt in WMS against open PO/ASN",
    "assign_putaway_storage_location":   "Determine optimal storage location using putaway rules",
    "execute_putaway_task":              "Physically move and scan goods to assigned storage location",
    "update_wms_stock_positions":        "Update WMS with new stock locations and quantities",
    "receive_outbound_pick_request":     "Receive and validate picking task from WMS/OMS",
    "verify_pick_list_accuracy":         "Verify pick list details against sales or work order",
    "execute_order_picking":             "Pick items per pick list using RF, paper, or voice",
    "perform_pick_verification":         "Verify picked items: SKU, quantity, lot, condition",
    "pack_shipment_for_delivery":        "Pack items per customer or carrier requirements",
    "apply_shipping_label_and_barcode":  "Generate and apply shipping label/barcode",
    "create_shipping_documentation":     "Generate packing list, BOL, and export documents",
    "tender_shipment_to_carrier":        "Hand shipment to carrier at dock",
    "update_order_shipment_tracking":    "Record tracking number in OMS and notify customer",
    "conduct_inventory_cycle_count":     "Perform scheduled inventory cycle count for a zone",
    "investigate_inventory_discrepancy": "Investigate root cause of inventory variance",
    "post_inventory_adjustment":         "Post approved inventory adjustment in WMS/ERP",
    "receive_customer_return":           "Receive and log customer return at returns dock",
    "inspect_customer_returned_goods":   "Inspect returned items for restocking qualification",
    "process_return_disposition":        "Determine: restock, refurbish, scrap, or return-to-vendor",
    "issue_customer_credit_memo":        "Generate credit memo for validated customer return",

    # ---- SALES ----
    "qualify_customer_inquiry":          "Assess customer inquiry for product fit and viability",
    "verify_customer_account_status":    "Verify customer account is active and in good standing",
    "check_customer_credit_limit":       "Check available credit and credit hold/release status",
    "identify_requested_products":       "Identify exact products and specifications requested",
    "check_product_availability":        "Check current stock or production capacity",
    "calculate_quotation_pricing":       "Calculate price applying customer discount and margins",
    "prepare_sales_quotation_document":  "Prepare formal quotation document with terms",
    "obtain_sales_approval":             "Get manager approval for non-standard pricing/terms",
    "send_quotation_to_customer":        "Send quotation to customer via email/portal",
    "follow_up_on_open_quotation":       "Follow up with customer on quotation status",
    "receive_and_validate_customer_po":  "Receive customer PO and validate against quotation",
    "create_sales_order_in_erp":         "Create sales order in ERP/CRM system",
    "confirm_delivery_date_to_customer": "Confirm and commit delivery date to customer",
    "trigger_warehouse_fulfillment":     "Trigger pick-pack-ship fulfillment in WMS",
    "generate_and_send_customer_invoice":"Generate and send customer invoice",
    "log_and_investigate_complaint":     "Log customer complaint and start investigation",
    "create_return_merchandise_authorization": "Create RMA for authorized customer return",
    "negotiate_and_execute_contract":    "Negotiate, approve, and execute sales contract",
    "update_crm_opportunity":            "Update CRM with deal status and next steps",

    # ---- FINANCE ----
    "verify_submitter_identity":         "Verify identity of finance transaction submitter",
    "verify_employee_active_status":     "Confirm employee is active in HRIS",
    "capture_source_document_image":     "Capture or scan receipt, invoice, or source document",
    "extract_data_from_document":        "OCR/AI extract structured data from document",
    "validate_extracted_document_data":  "Human or automated validation of extracted data",
    "identify_expense_category":         "Classify expense into correct GL category",
    "check_expense_policy_compliance":   "Verify expense against T&E policy limits and rules",
    "attach_gl_account_code":            "Attach appropriate GL account and cost center",
    "submit_for_financial_approval":     "Route for manager/controller approval per policy",
    "process_financial_approval":        "Review and approve or reject financial request",
    "execute_payment_run":               "Execute payment via ACH, wire, or check",
    "post_general_ledger_entry":         "Post journal entry in general ledger",
    "reconcile_bank_transaction":        "Reconcile transaction against bank statement",
    "archive_financial_documents":       "Archive documents per retention and compliance policy",
    "process_vendor_invoice_receipt":    "Receive and register vendor invoice in AP system",
    "perform_three_way_invoice_match":   "Three-way match: Invoice vs PO vs GRN",
    "flag_and_resolve_invoice_discrepancy": "Flag and work with vendor to resolve discrepancies",
    "release_approved_invoice_to_payment": "Release approved invoice to next payment run",
    "create_capex_request":              "Create capital expenditure request with justification",
    "perform_capex_financial_analysis":  "Calculate NPV, IRR, and payback period for CapEx",
    "route_capex_for_committee_approval":"Route CapEx to investment committee for approval",
    "conduct_budget_variance_analysis":  "Analyze actual vs. budget and explain variances",
    "process_intercompany_transaction":  "Process intercompany charge or settlement",

    # ---- HR & COMPLIANCE ----
    "initiate_onboarding_checklist":     "Start new employee onboarding checklist in HRIS",
    "verify_employment_eligibility":     "Verify employment eligibility documents (I-9, visa)",
    "provision_system_access":           "Provision system access and user accounts per role",
    "assign_mandatory_training":         "Assign required compliance and safety training",
    "complete_safety_orientation":       "Complete mandatory safety orientation and site tour",
    "assign_buddy_or_mentor":            "Assign buddy/mentor for new employee integration",
    "setup_payroll_direct_deposit":      "Configure direct deposit and tax withholding in payroll",
    "issue_ppe_and_tools":               "Issue personal protective equipment and tools",
    "verify_safety_certification_validity": "Check validity and expiry of required safety certs",
    "schedule_safety_training_session":  "Schedule required safety training with trainer",
    "deliver_safety_training":           "Deliver safety training per approved curriculum",
    "issue_safety_certification":        "Issue certification upon successful training completion",
    "file_initial_safety_incident_report": "File initial safety incident report in EHS system",
    "conduct_incident_investigation":    "Investigate root cause of safety incident",
    "file_regulatory_report":            "File required regulatory reports (OSHA 300, EPA, etc.)",
    "implement_corrective_action":       "Implement and track corrective actions",
    "plan_compliance_audit":             "Plan and schedule internal compliance audit",
    "conduct_compliance_audit":          "Execute compliance audit with documented findings",
    "document_audit_findings":           "Document, classify, and prioritize audit findings",
    "develop_corrective_action_plan":    "Develop corrective action plan for audit findings",
    "verify_corrective_action_completion": "Verify all corrective actions are completed and effective",
    "issue_compliance_certificate":      "Issue compliance certificate upon successful audit",
}

ALL_TASK_IDS = list(TASK_LIBRARY.keys())

# =============================================================================
# SECTION 2: SCENARIO TEMPLATES
# Each template defines the canonical task sequence and metadata for one
# business operation. The generator will create query variations from these.
# =============================================================================

# Helper: build dependencies as {task: [must_come_before_task]}
def deps(*pairs):
    """Build dependency dict from (task, prereqs...) tuples."""
    d = {}
    for item in pairs:
        task, *prereqs = item
        if prereqs:
            d[task] = list(prereqs)
    return d


SCENARIO_TEMPLATES = {

    # =========================================================================
    # DOMAIN: SUPPLY CHAIN
    # =========================================================================
    "supply_chain": [
        {
            "operation": "standard_purchase_order",
            "title": "Standard Purchase Order Creation",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions", "check_current_inventory",
                "identify_material_requirements", "check_preferred_supplier_list",
                "attach_budget_approval", "create_purchase_requisition",
                "route_for_procurement_approval", "process_procurement_approval",
                "create_purchase_order", "review_po_terms", "send_po_to_supplier",
                "confirm_supplier_acknowledgment", "schedule_delivery",
                "log_activity", "send_confirmation_notification",
            ],
            "required_tasks": [
                "authenticate_user", "create_purchase_requisition",
                "route_for_procurement_approval", "create_purchase_order",
                "send_po_to_supplier",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("check_current_inventory", "authenticate_user"),
                ("identify_material_requirements", "check_current_inventory"),
                ("check_preferred_supplier_list", "identify_material_requirements"),
                ("create_purchase_requisition", "check_preferred_supplier_list", "attach_budget_approval"),
                ("attach_budget_approval", "authenticate_user"),
                ("route_for_procurement_approval", "create_purchase_requisition"),
                ("process_procurement_approval", "route_for_procurement_approval"),
                ("create_purchase_order", "process_procurement_approval"),
                ("review_po_terms", "create_purchase_order"),
                ("send_po_to_supplier", "review_po_terms"),
                ("confirm_supplier_acknowledgment", "send_po_to_supplier"),
                ("schedule_delivery", "confirm_supplier_acknowledgment"),
                ("log_activity", "schedule_delivery"),
                ("send_confirmation_notification", "log_activity"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "check_current_inventory",
                "identify_material_requirements", "check_preferred_supplier_list",
                "search_supplier_catalog", "create_purchase_requisition",
                "attach_budget_approval", "route_for_procurement_approval",
                "process_procurement_approval", "create_purchase_order",
                "review_po_terms", "send_po_to_supplier",
                "confirm_supplier_acknowledgment", "schedule_delivery",
                "track_inbound_shipment", "log_activity", "send_confirmation_notification",
                "escalate_to_manager",
            ],
            "query_templates": [
                "I need to create a purchase order for {material} from our approved supplier.",
                "Please help me order {qty} units of {material} for the factory.",
                "We need to replenish our stock of {material}. Process a PO.",
                "Create a purchase order for {material} — our inventory is running low.",
                "Our MRP system flagged a reorder for {material}. Start the PO process.",
                "I need to procure {material} urgently for the production line.",
                "Generate a purchase order for {material} from the preferred vendor.",
            ],
            "query_params": {
                "material": ["steel coils", "aluminium billets", "hydraulic fittings", "cutting tools",
                             "raw polymer pellets", "copper wire", "machine lubricant", "safety gloves",
                             "welding electrodes", "precision bearings", "packaging material", "adhesives"],
                "qty": ["500", "1,000", "250", "50", "2,000", "10,000", "100"],
            },
        },
        {
            "operation": "emergency_material_procurement",
            "title": "Emergency Material Procurement",
            "correct_sequence": [
                "authenticate_user", "verify_enterprise_membership",
                "check_current_inventory", "identify_material_requirements",
                "escalate_to_manager", "check_preferred_supplier_list",
                "create_purchase_requisition", "attach_budget_approval",
                "process_procurement_approval", "create_purchase_order",
                "send_po_to_supplier", "track_inbound_shipment",
                "log_activity", "notify_stakeholders",
            ],
            "required_tasks": [
                "authenticate_user", "escalate_to_manager",
                "create_purchase_order", "send_po_to_supplier", "track_inbound_shipment",
            ],
            "dependencies": deps(
                ("verify_enterprise_membership", "authenticate_user"),
                ("check_current_inventory", "authenticate_user"),
                ("identify_material_requirements", "check_current_inventory"),
                ("escalate_to_manager", "identify_material_requirements"),
                ("check_preferred_supplier_list", "escalate_to_manager"),
                ("create_purchase_requisition", "check_preferred_supplier_list"),
                ("attach_budget_approval", "authenticate_user"),
                ("process_procurement_approval", "create_purchase_requisition", "attach_budget_approval"),
                ("create_purchase_order", "process_procurement_approval"),
                ("send_po_to_supplier", "create_purchase_order"),
                ("track_inbound_shipment", "send_po_to_supplier"),
                ("log_activity", "track_inbound_shipment"),
                ("notify_stakeholders", "log_activity"),
            ),
            "domain_tasks": [
                "authenticate_user", "verify_enterprise_membership", "check_current_inventory",
                "identify_material_requirements", "escalate_to_manager",
                "check_preferred_supplier_list", "request_competitive_quotes",
                "create_purchase_requisition", "attach_budget_approval",
                "process_procurement_approval", "create_purchase_order",
                "send_po_to_supplier", "track_inbound_shipment",
                "log_activity", "notify_stakeholders",
            ],
            "query_templates": [
                "Our production line is about to stop — we need {material} ASAP!",
                "Emergency: we're out of {material} and need to expedite a purchase order.",
                "Critical shortage of {material}. Start an emergency procurement now.",
                "Factory halt risk — {material} stock is zero. Emergency PO needed.",
                "We're running out of {material} mid-shift. Get an urgent PO out.",
            ],
            "query_params": {
                "material": ["hydraulic oil", "cutting inserts", "O-rings", "fuses", "raw material",
                             "welding wire", "coolant", "lubricating grease", "seals"],
            },
        },
        {
            "operation": "new_supplier_onboarding",
            "title": "New Supplier Onboarding",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "onboard_new_supplier", "verify_supplier_certifications",
                "check_preferred_supplier_list", "evaluate_supplier_quotations",
                "attach_budget_approval", "route_for_procurement_approval",
                "process_procurement_approval", "update_supplier_performance_kpi",
                "log_activity", "notify_stakeholders",
            ],
            "required_tasks": [
                "authenticate_user", "onboard_new_supplier",
                "verify_supplier_certifications", "process_procurement_approval",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("onboard_new_supplier", "check_user_permissions"),
                ("verify_supplier_certifications", "onboard_new_supplier"),
                ("check_preferred_supplier_list", "verify_supplier_certifications"),
                ("evaluate_supplier_quotations", "check_preferred_supplier_list"),
                ("attach_budget_approval", "authenticate_user"),
                ("route_for_procurement_approval", "evaluate_supplier_quotations", "attach_budget_approval"),
                ("process_procurement_approval", "route_for_procurement_approval"),
                ("update_supplier_performance_kpi", "process_procurement_approval"),
                ("log_activity", "update_supplier_performance_kpi"),
                ("notify_stakeholders", "log_activity"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "onboard_new_supplier",
                "verify_supplier_certifications", "check_preferred_supplier_list",
                "request_competitive_quotes", "evaluate_supplier_quotations",
                "select_preferred_supplier", "attach_budget_approval",
                "route_for_procurement_approval", "process_procurement_approval",
                "update_supplier_performance_kpi", "log_activity", "notify_stakeholders",
            ],
            "query_templates": [
                "We need to add a new supplier for {material} to our approved vendor list.",
                "Onboard {supplier} as a qualified supplier for {material}.",
                "We found a new vendor for {material}. Start the qualification process.",
                "Add a new approved supplier for {material} components.",
                "Quality has approved a new supplier for {material}. Complete onboarding.",
            ],
            "query_params": {
                "material": ["castings", "electronics components", "packaging", "chemicals",
                             "specialty fasteners", "precision machined parts", "tooling"],
                "supplier": ["Acme Industries", "Global Parts Co.", "TechSupply Ltd.", "PrecisionParts Inc."],
            },
        },
        {
            "operation": "goods_receipt_and_inspection",
            "title": "Goods Receipt and Incoming Inspection",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "verify_delivery_documents", "perform_inbound_quantity_count",
                "perform_inbound_quality_inspection", "create_goods_receipt_note",
                "update_inventory_on_receipt", "process_supplier_invoice",
                "log_activity", "notify_stakeholders",
            ],
            "required_tasks": [
                "authenticate_user", "verify_delivery_documents",
                "perform_inbound_quality_inspection", "create_goods_receipt_note",
                "update_inventory_on_receipt",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("verify_delivery_documents", "check_user_permissions"),
                ("perform_inbound_quantity_count", "verify_delivery_documents"),
                ("perform_inbound_quality_inspection", "perform_inbound_quantity_count"),
                ("create_goods_receipt_note", "perform_inbound_quality_inspection"),
                ("update_inventory_on_receipt", "create_goods_receipt_note"),
                ("process_supplier_invoice", "update_inventory_on_receipt"),
                ("log_activity", "process_supplier_invoice"),
                ("notify_stakeholders", "log_activity"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "verify_delivery_documents",
                "perform_inbound_quantity_count", "perform_inbound_quality_inspection",
                "create_goods_receipt_note", "update_inventory_on_receipt",
                "process_supplier_invoice", "approve_invoice_for_payment",
                "log_activity", "notify_stakeholders", "initiate_return_to_vendor",
            ],
            "query_templates": [
                "A delivery just arrived for PO {po_number}. Process the goods receipt.",
                "Material from {supplier} has arrived at the dock. Complete the receiving process.",
                "We received a shipment of {material}. Process the GRN.",
                "Inbound delivery arrived. Do the receiving and quality check.",
                "Goods from our supplier are at the dock — process receipt and inspection.",
            ],
            "query_params": {
                "po_number": ["PO-2024-001", "PO-2024-452", "PO-2024-789"],
                "supplier": ["Acme Industries", "Global Parts", "TechSupply"],
                "material": ["raw steel", "aluminium sheets", "hydraulic components", "electrical parts"],
            },
        },
        {
            "operation": "supplier_performance_review",
            "title": "Supplier Performance Review",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "evaluate_supplier_quotations", "update_supplier_performance_kpi",
                "check_preferred_supplier_list", "evaluate_supplier_contract",
                "route_for_procurement_approval", "process_procurement_approval",
                "notify_stakeholders", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "update_supplier_performance_kpi",
                "evaluate_supplier_contract", "process_procurement_approval",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("evaluate_supplier_quotations", "check_user_permissions"),
                ("update_supplier_performance_kpi", "evaluate_supplier_quotations"),
                ("check_preferred_supplier_list", "update_supplier_performance_kpi"),
                ("evaluate_supplier_contract", "check_preferred_supplier_list"),
                ("route_for_procurement_approval", "evaluate_supplier_contract"),
                ("process_procurement_approval", "route_for_procurement_approval"),
                ("notify_stakeholders", "process_procurement_approval"),
                ("log_activity", "notify_stakeholders"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "evaluate_supplier_quotations",
                "update_supplier_performance_kpi", "check_preferred_supplier_list",
                "evaluate_supplier_contract", "route_for_procurement_approval",
                "process_procurement_approval", "notify_stakeholders", "log_activity",
            ],
            "query_templates": [
                "Run the quarterly performance review for supplier {supplier}.",
                "Evaluate {supplier}'s delivery and quality metrics for Q{quarter}.",
                "Supplier scorecard review time — process {supplier}.",
                "Conduct annual supplier assessment for {supplier}.",
                "Review and renew contract with {supplier} based on performance.",
            ],
            "query_params": {
                "supplier": ["Acme Industries", "TechParts Ltd.", "Global Supply Co.", "Precision Metals"],
                "quarter": ["1", "2", "3", "4"],
            },
        },
    ],

    # =========================================================================
    # DOMAIN: FACTORY OPERATIONS
    # =========================================================================
    "factory_operations": [
        {
            "operation": "production_work_order",
            "title": "Create and Execute Production Work Order",
            "correct_sequence": [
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
            "required_tasks": [
                "authenticate_user", "review_production_schedule",
                "check_material_availability", "create_work_order",
                "execute_production_run", "perform_final_quality_inspection",
                "release_finished_goods",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("review_production_schedule", "authenticate_user"),
                ("check_material_availability", "review_production_schedule"),
                ("check_machine_availability", "review_production_schedule"),
                ("check_labor_availability", "review_production_schedule"),
                ("create_work_order", "check_material_availability", "check_machine_availability", "check_labor_availability"),
                ("allocate_materials_to_work_order", "create_work_order"),
                ("set_up_production_line", "allocate_materials_to_work_order"),
                ("perform_first_article_inspection", "set_up_production_line"),
                ("execute_production_run", "perform_first_article_inspection"),
                ("conduct_in_process_quality_check", "execute_production_run"),
                ("record_production_output", "conduct_in_process_quality_check"),
                ("perform_final_quality_inspection", "record_production_output"),
                ("release_finished_goods", "perform_final_quality_inspection"),
                ("update_production_kpis", "release_finished_goods"),
                ("log_activity", "update_production_kpis"),
                ("close_workflow", "log_activity"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "review_production_schedule",
                "check_material_availability", "check_machine_availability", "check_labor_availability",
                "create_work_order", "allocate_materials_to_work_order", "set_up_production_line",
                "perform_first_article_inspection", "execute_production_run",
                "conduct_in_process_quality_check", "record_production_output",
                "perform_final_quality_inspection", "release_finished_goods",
                "update_production_kpis", "log_activity", "close_workflow",
                "issue_non_conformance_report", "plan_overtime_production",
            ],
            "query_templates": [
                "Start production for {product} — quantity {qty} units for work order {wo}.",
                "Create and kick off a work order to manufacture {qty} units of {product}.",
                "We need to produce {qty} pieces of {product} by end of shift.",
                "Start the production run for customer order {wo}.",
                "Launch production of {product} — {qty} units needed urgently.",
                "Open a production work order for {product} batch {wo}.",
            ],
            "query_params": {
                "product": ["Gear Assembly A", "Pump Housing B", "Bracket C", "Valve Body D",
                            "Control Panel E", "Shaft Assembly F", "Motor Mount G"],
                "qty": ["100", "500", "250", "1,000", "50", "2,500"],
                "wo": ["WO-2024-1001", "WO-2024-1002", "WO-2024-2045", "WO-2024-3100"],
            },
        },
        {
            "operation": "quality_hold_management",
            "title": "Quality Hold and NCR Management",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "issue_non_conformance_report", "conduct_in_process_quality_check",
                "perform_final_quality_inspection", "route_ncr_disposition",
                "escalate_to_manager", "process_rework_order",
                "update_production_kpis", "log_activity", "notify_stakeholders",
            ],
            "required_tasks": [
                "authenticate_user", "issue_non_conformance_report",
                "route_ncr_disposition", "log_activity",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("issue_non_conformance_report", "check_user_permissions"),
                ("conduct_in_process_quality_check", "issue_non_conformance_report"),
                ("perform_final_quality_inspection", "conduct_in_process_quality_check"),
                ("route_ncr_disposition", "perform_final_quality_inspection"),
                ("escalate_to_manager", "route_ncr_disposition"),
                ("process_rework_order", "escalate_to_manager"),
                ("update_production_kpis", "process_rework_order"),
                ("log_activity", "update_production_kpis"),
                ("notify_stakeholders", "log_activity"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "issue_non_conformance_report",
                "conduct_in_process_quality_check", "perform_final_quality_inspection",
                "route_ncr_disposition", "escalate_to_manager", "process_rework_order",
                "update_production_kpis", "log_activity", "notify_stakeholders",
                "update_bom_or_routing",
            ],
            "query_templates": [
                "Quality inspector found a defect in {product}. Raise an NCR and manage the hold.",
                "Batch of {product} failed QC inspection. Start the NCR process.",
                "We have non-conforming {product} on the shop floor. Manage the disposition.",
                "Customer returned {product} for quality issue. Issue an NCR.",
                "Found dimensional out-of-spec on {product} — initiate quality hold.",
            ],
            "query_params": {
                "product": ["Gear Assembly A", "Valve Body D", "shaft components", "bracket parts",
                            "pump housing", "control panel units", "castings"],
            },
        },
        {
            "operation": "overtime_production_planning",
            "title": "Overtime Production Planning and Approval",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "review_production_schedule", "review_production_capacity",
                "check_labor_availability", "plan_overtime_production",
                "escalate_to_manager", "route_for_procurement_approval",
                "process_procurement_approval", "update_production_kpis",
                "notify_stakeholders", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "review_production_schedule",
                "plan_overtime_production", "escalate_to_manager",
                "process_procurement_approval",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("review_production_schedule", "authenticate_user"),
                ("review_production_capacity", "review_production_schedule"),
                ("check_labor_availability", "review_production_capacity"),
                ("plan_overtime_production", "check_labor_availability"),
                ("escalate_to_manager", "plan_overtime_production"),
                ("route_for_procurement_approval", "escalate_to_manager"),
                ("process_procurement_approval", "route_for_procurement_approval"),
                ("update_production_kpis", "process_procurement_approval"),
                ("notify_stakeholders", "update_production_kpis"),
                ("log_activity", "notify_stakeholders"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "review_production_schedule",
                "review_production_capacity", "check_labor_availability",
                "plan_overtime_production", "escalate_to_manager",
                "route_for_procurement_approval", "process_procurement_approval",
                "update_production_kpis", "notify_stakeholders", "log_activity",
            ],
            "query_templates": [
                "We're behind schedule on {product}. Plan an overtime shift this weekend.",
                "Customer order for {product} is at risk. Schedule Saturday overtime.",
                "Production is behind — request weekend overtime to catch up on {product}.",
                "Authorize overtime production to meet the {product} delivery deadline.",
            ],
            "query_params": {
                "product": ["Pump Assembly", "Control Panels", "Gear Housings", "Valve Bodies",
                            "Customer Order ABC", "Export Shipment"],
            },
        },
        {
            "operation": "production_changeover",
            "title": "Production Line Changeover",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "review_production_schedule", "schedule_production_changeover",
                "check_material_availability", "check_machine_availability",
                "set_up_production_line", "perform_first_article_inspection",
                "execute_production_run", "update_production_kpis",
                "log_activity", "notify_stakeholders",
            ],
            "required_tasks": [
                "authenticate_user", "schedule_production_changeover",
                "set_up_production_line", "perform_first_article_inspection",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("review_production_schedule", "authenticate_user"),
                ("schedule_production_changeover", "review_production_schedule"),
                ("check_material_availability", "schedule_production_changeover"),
                ("check_machine_availability", "schedule_production_changeover"),
                ("set_up_production_line", "check_material_availability", "check_machine_availability"),
                ("perform_first_article_inspection", "set_up_production_line"),
                ("execute_production_run", "perform_first_article_inspection"),
                ("update_production_kpis", "execute_production_run"),
                ("log_activity", "update_production_kpis"),
                ("notify_stakeholders", "log_activity"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "review_production_schedule",
                "schedule_production_changeover", "check_material_availability",
                "check_machine_availability", "set_up_production_line",
                "perform_first_article_inspection", "execute_production_run",
                "update_production_kpis", "log_activity", "notify_stakeholders",
            ],
            "query_templates": [
                "Switch production line {line} from {product_a} to {product_b}.",
                "Changeover Line {line} to start making {product_b} after current run.",
                "We need to change over Line {line} for the next job: {product_b}.",
                "Schedule a changeover on {line} — switch from {product_a} to {product_b}.",
            ],
            "query_params": {
                "line": ["Line 1", "Line 2", "Line 3", "Assembly Line A"],
                "product_a": ["Part X100", "Gear Set A", "Valve Body"],
                "product_b": ["Part Y200", "Pump Housing", "Bracket Assembly"],
            },
        },
    ],

    # =========================================================================
    # DOMAIN: FACTORY MAINTENANCE
    # =========================================================================
    "factory_maintenance": [
        {
            "operation": "preventive_maintenance",
            "title": "Scheduled Preventive Maintenance",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "identify_equipment_by_asset_id", "check_pm_schedule",
                "create_maintenance_work_order", "check_spare_parts_in_storeroom",
                "assign_maintenance_technician", "obtain_safety_work_permit",
                "perform_lockout_tagout", "execute_maintenance_task",
                "perform_post_maintenance_test", "remove_lockout_tagout",
                "update_maintenance_log_in_cmms", "schedule_next_pm_event",
                "update_equipment_health_metrics", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "identify_equipment_by_asset_id",
                "create_maintenance_work_order", "obtain_safety_work_permit",
                "perform_lockout_tagout", "execute_maintenance_task",
                "perform_post_maintenance_test", "remove_lockout_tagout",
                "update_maintenance_log_in_cmms",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("identify_equipment_by_asset_id", "authenticate_user"),
                ("check_pm_schedule", "identify_equipment_by_asset_id"),
                ("create_maintenance_work_order", "check_pm_schedule"),
                ("check_spare_parts_in_storeroom", "create_maintenance_work_order"),
                ("assign_maintenance_technician", "check_spare_parts_in_storeroom"),
                ("obtain_safety_work_permit", "assign_maintenance_technician"),
                ("perform_lockout_tagout", "obtain_safety_work_permit"),
                ("execute_maintenance_task", "perform_lockout_tagout"),
                ("perform_post_maintenance_test", "execute_maintenance_task"),
                ("remove_lockout_tagout", "perform_post_maintenance_test"),
                ("update_maintenance_log_in_cmms", "remove_lockout_tagout"),
                ("schedule_next_pm_event", "update_maintenance_log_in_cmms"),
                ("update_equipment_health_metrics", "schedule_next_pm_event"),
                ("log_activity", "update_equipment_health_metrics"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "identify_equipment_by_asset_id",
                "check_pm_schedule", "create_maintenance_work_order",
                "check_spare_parts_in_storeroom", "request_spare_parts_procurement",
                "assign_maintenance_technician", "obtain_safety_work_permit",
                "perform_lockout_tagout", "execute_maintenance_task",
                "perform_post_maintenance_test", "remove_lockout_tagout",
                "update_maintenance_log_in_cmms", "schedule_next_pm_event",
                "update_equipment_health_metrics", "log_activity",
            ],
            "query_templates": [
                "Schedule and execute PM for {equipment} — asset ID {asset_id}.",
                "Preventive maintenance is due for {equipment}. Process the PM work order.",
                "Carry out the quarterly PM for {equipment} on Line {line}.",
                "PM alert: {equipment} is due for maintenance. Complete the PM procedure.",
                "Execute scheduled maintenance for {equipment} per OEM schedule.",
                "Run PM on {equipment} — it's overdue by {days} days.",
            ],
            "query_params": {
                "equipment": ["CNC Machine", "Hydraulic Press", "Conveyor Belt", "Air Compressor",
                              "Robotic Arm", "Pump Unit", "Cooling Tower", "Electrical Panel"],
                "asset_id": ["AST-001", "AST-112", "AST-230", "AST-445", "AST-067"],
                "line": ["1", "2", "3", "A"],
                "days": ["3", "7", "14", "2"],
            },
        },
        {
            "operation": "equipment_breakdown_repair",
            "title": "Emergency Equipment Breakdown Repair",
            "correct_sequence": [
                "authenticate_user", "verify_enterprise_membership",
                "identify_equipment_by_asset_id", "escalate_to_manager",
                "create_maintenance_work_order", "check_spare_parts_in_storeroom",
                "request_spare_parts_procurement", "assign_maintenance_technician",
                "obtain_safety_work_permit", "perform_lockout_tagout",
                "execute_maintenance_task", "perform_post_maintenance_test",
                "remove_lockout_tagout", "conduct_failure_root_cause_analysis",
                "update_maintenance_log_in_cmms", "update_equipment_health_metrics",
                "notify_stakeholders", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "identify_equipment_by_asset_id",
                "escalate_to_manager", "create_maintenance_work_order",
                "perform_lockout_tagout", "execute_maintenance_task",
                "perform_post_maintenance_test", "remove_lockout_tagout",
                "conduct_failure_root_cause_analysis",
            ],
            "dependencies": deps(
                ("verify_enterprise_membership", "authenticate_user"),
                ("identify_equipment_by_asset_id", "authenticate_user"),
                ("escalate_to_manager", "identify_equipment_by_asset_id"),
                ("create_maintenance_work_order", "escalate_to_manager"),
                ("check_spare_parts_in_storeroom", "create_maintenance_work_order"),
                ("request_spare_parts_procurement", "check_spare_parts_in_storeroom"),
                ("assign_maintenance_technician", "request_spare_parts_procurement"),
                ("obtain_safety_work_permit", "assign_maintenance_technician"),
                ("perform_lockout_tagout", "obtain_safety_work_permit"),
                ("execute_maintenance_task", "perform_lockout_tagout"),
                ("perform_post_maintenance_test", "execute_maintenance_task"),
                ("remove_lockout_tagout", "perform_post_maintenance_test"),
                ("conduct_failure_root_cause_analysis", "remove_lockout_tagout"),
                ("update_maintenance_log_in_cmms", "conduct_failure_root_cause_analysis"),
                ("update_equipment_health_metrics", "update_maintenance_log_in_cmms"),
                ("notify_stakeholders", "update_equipment_health_metrics"),
                ("log_activity", "notify_stakeholders"),
            ),
            "domain_tasks": [
                "authenticate_user", "verify_enterprise_membership",
                "identify_equipment_by_asset_id", "escalate_to_manager",
                "create_maintenance_work_order", "check_spare_parts_in_storeroom",
                "request_spare_parts_procurement", "assign_maintenance_technician",
                "obtain_safety_work_permit", "perform_lockout_tagout",
                "execute_maintenance_task", "perform_post_maintenance_test",
                "remove_lockout_tagout", "conduct_failure_root_cause_analysis",
                "update_maintenance_log_in_cmms", "update_equipment_health_metrics",
                "notify_stakeholders", "log_activity",
            ],
            "query_templates": [
                "{equipment} on Line {line} just broke down. Start the repair process.",
                "Emergency breakdown on {equipment}. Machine is down — get maintenance on it.",
                "{equipment} failed during production shift. Initiate emergency repair.",
                "Machine {equipment} is out of service. Escalate and start repair.",
                "Critical equipment failure: {equipment}. Start breakdown repair immediately.",
            ],
            "query_params": {
                "equipment": ["CNC Lathe", "Injection Moulding Machine", "Assembly Robot",
                              "Hydraulic Press", "Conveyor Motor", "Air Compressor"],
                "line": ["1", "2", "3", "Assembly A"],
            },
        },
        {
            "operation": "instrument_calibration",
            "title": "Measurement Instrument Calibration",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "identify_equipment_by_asset_id", "check_pm_schedule",
                "create_maintenance_work_order", "assign_maintenance_technician",
                "obtain_safety_work_permit", "calibrate_measurement_instrument",
                "update_calibration_records", "update_maintenance_log_in_cmms",
                "issue_safety_certification", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "identify_equipment_by_asset_id",
                "calibrate_measurement_instrument", "update_calibration_records",
                "issue_safety_certification",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("identify_equipment_by_asset_id", "authenticate_user"),
                ("check_pm_schedule", "identify_equipment_by_asset_id"),
                ("create_maintenance_work_order", "check_pm_schedule"),
                ("assign_maintenance_technician", "create_maintenance_work_order"),
                ("obtain_safety_work_permit", "assign_maintenance_technician"),
                ("calibrate_measurement_instrument", "obtain_safety_work_permit"),
                ("update_calibration_records", "calibrate_measurement_instrument"),
                ("update_maintenance_log_in_cmms", "update_calibration_records"),
                ("issue_safety_certification", "update_maintenance_log_in_cmms"),
                ("log_activity", "issue_safety_certification"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "identify_equipment_by_asset_id",
                "check_pm_schedule", "create_maintenance_work_order",
                "assign_maintenance_technician", "obtain_safety_work_permit",
                "calibrate_measurement_instrument", "update_calibration_records",
                "update_maintenance_log_in_cmms", "issue_safety_certification", "log_activity",
            ],
            "query_templates": [
                "Calibrate the {instrument} in the quality lab — ID {asset_id}.",
                "Annual calibration due for {instrument}. Process the calibration work order.",
                "{instrument} calibration cert is expiring. Get it calibrated and recertified.",
                "Quality requirement: calibrate all {instrument} units before the audit.",
            ],
            "query_params": {
                "instrument": ["Vernier Calipers", "CMM Machine", "Torque Wrenches",
                               "Pressure Gauges", "Temperature Sensors", "Hardness Tester"],
                "asset_id": ["CAL-001", "CAL-045", "CAL-112", "CAL-088"],
            },
        },
    ],

    # =========================================================================
    # DOMAIN: WAREHOUSE
    # =========================================================================
    "warehouse": [
        {
            "operation": "inbound_goods_receiving",
            "title": "Inbound Goods Receiving and Putaway",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "schedule_inbound_dock_appointment", "prepare_receiving_dock_area",
                "verify_delivery_documents", "perform_inbound_quantity_count",
                "perform_inbound_quality_inspection", "create_warehouse_goods_receipt",
                "assign_putaway_storage_location", "execute_putaway_task",
                "update_wms_stock_positions", "notify_stakeholders", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "verify_delivery_documents",
                "perform_inbound_quantity_count", "create_warehouse_goods_receipt",
                "execute_putaway_task", "update_wms_stock_positions",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("schedule_inbound_dock_appointment", "authenticate_user"),
                ("prepare_receiving_dock_area", "schedule_inbound_dock_appointment"),
                ("verify_delivery_documents", "prepare_receiving_dock_area"),
                ("perform_inbound_quantity_count", "verify_delivery_documents"),
                ("perform_inbound_quality_inspection", "perform_inbound_quantity_count"),
                ("create_warehouse_goods_receipt", "perform_inbound_quality_inspection"),
                ("assign_putaway_storage_location", "create_warehouse_goods_receipt"),
                ("execute_putaway_task", "assign_putaway_storage_location"),
                ("update_wms_stock_positions", "execute_putaway_task"),
                ("notify_stakeholders", "update_wms_stock_positions"),
                ("log_activity", "notify_stakeholders"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions",
                "schedule_inbound_dock_appointment", "prepare_receiving_dock_area",
                "verify_delivery_documents", "perform_inbound_quantity_count",
                "perform_inbound_quality_inspection", "create_warehouse_goods_receipt",
                "assign_putaway_storage_location", "execute_putaway_task",
                "update_wms_stock_positions", "notify_stakeholders", "log_activity",
                "initiate_return_to_vendor",
            ],
            "query_templates": [
                "Receive and put away the inbound delivery arriving on {date} for PO {po}.",
                "A truck delivery of {material} is arriving today. Process receiving and putaway.",
                "Process the goods receipt for delivery note {dn}.",
                "Inbound shipment arriving at Dock {dock}. Handle receiving and storage.",
                "Stock {material} arriving from supplier — complete the receiving process.",
            ],
            "query_params": {
                "date": ["Monday", "Tuesday", "tomorrow", "today"],
                "po": ["PO-2024-0512", "PO-2024-1100", "PO-2024-0878"],
                "dn": ["DN-45612", "DN-23401", "DN-78900"],
                "dock": ["1", "2", "3", "A"],
                "material": ["raw steel", "finished components", "packaging material", "spare parts"],
            },
        },
        {
            "operation": "outbound_order_fulfillment",
            "title": "Outbound Order Picking, Packing, and Shipping",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "receive_outbound_pick_request", "verify_pick_list_accuracy",
                "execute_order_picking", "perform_pick_verification",
                "pack_shipment_for_delivery", "apply_shipping_label_and_barcode",
                "create_shipping_documentation", "tender_shipment_to_carrier",
                "update_order_shipment_tracking", "notify_stakeholders", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "receive_outbound_pick_request",
                "execute_order_picking", "pack_shipment_for_delivery",
                "tender_shipment_to_carrier", "update_order_shipment_tracking",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("receive_outbound_pick_request", "authenticate_user"),
                ("verify_pick_list_accuracy", "receive_outbound_pick_request"),
                ("execute_order_picking", "verify_pick_list_accuracy"),
                ("perform_pick_verification", "execute_order_picking"),
                ("pack_shipment_for_delivery", "perform_pick_verification"),
                ("apply_shipping_label_and_barcode", "pack_shipment_for_delivery"),
                ("create_shipping_documentation", "apply_shipping_label_and_barcode"),
                ("tender_shipment_to_carrier", "create_shipping_documentation"),
                ("update_order_shipment_tracking", "tender_shipment_to_carrier"),
                ("notify_stakeholders", "update_order_shipment_tracking"),
                ("log_activity", "notify_stakeholders"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions",
                "receive_outbound_pick_request", "verify_pick_list_accuracy",
                "execute_order_picking", "perform_pick_verification",
                "pack_shipment_for_delivery", "apply_shipping_label_and_barcode",
                "create_shipping_documentation", "tender_shipment_to_carrier",
                "update_order_shipment_tracking", "notify_stakeholders", "log_activity",
            ],
            "query_templates": [
                "Ship order {order} to customer {customer} — pick, pack, and dispatch.",
                "Fulfil sales order {order} for {customer}. Pick from warehouse and ship.",
                "Process outbound shipment for order {order}.",
                "Pick and ship {qty} units of {product} for customer order {order}.",
                "Customer order {order} needs to ship today. Complete pick-pack-ship.",
            ],
            "query_params": {
                "order": ["SO-2024-5001", "SO-2024-6712", "SO-2024-4390"],
                "customer": ["Acme Corp", "Global Industries", "Tech Manufacturing"],
                "product": ["Gear Assembly A", "Pump Housings", "Valve Bodies"],
                "qty": ["50", "200", "1,000", "500"],
            },
        },
        {
            "operation": "inventory_cycle_count",
            "title": "Inventory Cycle Count and Reconciliation",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "conduct_inventory_cycle_count", "investigate_inventory_discrepancy",
                "reconcile_bank_transaction", "post_inventory_adjustment",
                "update_inventory_records", "generate_completion_report",
                "notify_stakeholders", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "conduct_inventory_cycle_count",
                "investigate_inventory_discrepancy", "post_inventory_adjustment",
                "update_inventory_records",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("conduct_inventory_cycle_count", "authenticate_user"),
                ("investigate_inventory_discrepancy", "conduct_inventory_cycle_count"),
                ("reconcile_bank_transaction", "investigate_inventory_discrepancy"),
                ("post_inventory_adjustment", "reconcile_bank_transaction"),
                ("update_inventory_records", "post_inventory_adjustment"),
                ("generate_completion_report", "update_inventory_records"),
                ("notify_stakeholders", "generate_completion_report"),
                ("log_activity", "notify_stakeholders"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions",
                "conduct_inventory_cycle_count", "investigate_inventory_discrepancy",
                "reconcile_bank_transaction", "post_inventory_adjustment",
                "update_inventory_records", "generate_completion_report",
                "notify_stakeholders", "log_activity",
            ],
            "query_templates": [
                "Run the monthly cycle count for warehouse zone {zone}.",
                "Conduct stock count for {zone} and reconcile discrepancies.",
                "Inventory audit needed for aisle {zone}. Start the cycle count.",
                "Quarter-end cycle count for {zone}. Count, reconcile, and update.",
                "We have a variance in zone {zone}. Do a cycle count and adjust.",
            ],
            "query_params": {
                "zone": ["Zone A", "Zone B", "Zone C", "Aisle 1", "Aisle 5", "Cold Storage"],
            },
        },
        {
            "operation": "customer_returns_processing",
            "title": "Customer Returns (RMA) Processing",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "receive_customer_return", "inspect_customer_returned_goods",
                "process_return_disposition", "update_wms_stock_positions",
                "issue_customer_credit_memo", "update_returns_tracking",
                "notify_stakeholders", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "receive_customer_return",
                "inspect_customer_returned_goods", "process_return_disposition",
                "issue_customer_credit_memo",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("receive_customer_return", "authenticate_user"),
                ("inspect_customer_returned_goods", "receive_customer_return"),
                ("process_return_disposition", "inspect_customer_returned_goods"),
                ("update_wms_stock_positions", "process_return_disposition"),
                ("issue_customer_credit_memo", "update_wms_stock_positions"),
                ("update_returns_tracking", "issue_customer_credit_memo"),
                ("notify_stakeholders", "update_returns_tracking"),
                ("log_activity", "notify_stakeholders"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions",
                "receive_customer_return", "inspect_customer_returned_goods",
                "process_return_disposition", "update_wms_stock_positions",
                "issue_customer_credit_memo", "update_returns_tracking",
                "notify_stakeholders", "log_activity", "initiate_return_to_vendor",
            ],
            "query_templates": [
                "Customer {customer} is returning {product}. Process the RMA.",
                "Handle customer return for order {order} — {product} coming back.",
                "Process return from {customer} for damaged {product}.",
                "RMA {rma} arrived from {customer}. Handle receiving, inspection, and credit.",
                "Customer return for {product}: receive, inspect, and issue credit.",
            ],
            "query_params": {
                "customer": ["Acme Corp", "Global Industries", "Tech Manufacturing"],
                "product": ["Gear Assemblies", "Pump Units", "Valve Bodies", "Control Panels"],
                "order": ["SO-2024-5001", "SO-2024-6712"],
                "rma": ["RMA-001", "RMA-045", "RMA-089"],
            },
        },
    ],

    # =========================================================================
    # DOMAIN: SALES
    # =========================================================================
    "sales": [
        {
            "operation": "customer_order_processing",
            "title": "Customer Order Processing End-to-End",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "verify_customer_account_status", "check_customer_credit_limit",
                "identify_requested_products", "check_product_availability",
                "receive_and_validate_customer_po", "create_sales_order_in_erp",
                "confirm_delivery_date_to_customer", "trigger_warehouse_fulfillment",
                "generate_and_send_customer_invoice", "update_crm_opportunity",
                "log_activity", "send_confirmation_notification",
            ],
            "required_tasks": [
                "authenticate_user", "verify_customer_account_status",
                "check_customer_credit_limit", "receive_and_validate_customer_po",
                "create_sales_order_in_erp", "confirm_delivery_date_to_customer",
                "trigger_warehouse_fulfillment",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("verify_customer_account_status", "authenticate_user"),
                ("check_customer_credit_limit", "verify_customer_account_status"),
                ("identify_requested_products", "check_customer_credit_limit"),
                ("check_product_availability", "identify_requested_products"),
                ("receive_and_validate_customer_po", "check_product_availability"),
                ("create_sales_order_in_erp", "receive_and_validate_customer_po"),
                ("confirm_delivery_date_to_customer", "create_sales_order_in_erp"),
                ("trigger_warehouse_fulfillment", "confirm_delivery_date_to_customer"),
                ("generate_and_send_customer_invoice", "trigger_warehouse_fulfillment"),
                ("update_crm_opportunity", "generate_and_send_customer_invoice"),
                ("log_activity", "update_crm_opportunity"),
                ("send_confirmation_notification", "log_activity"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions",
                "verify_customer_account_status", "check_customer_credit_limit",
                "identify_requested_products", "check_product_availability",
                "receive_and_validate_customer_po", "create_sales_order_in_erp",
                "confirm_delivery_date_to_customer", "trigger_warehouse_fulfillment",
                "generate_and_send_customer_invoice", "update_crm_opportunity",
                "log_activity", "send_confirmation_notification", "escalate_to_manager",
            ],
            "query_templates": [
                "Process incoming order from {customer} for {qty} units of {product}.",
                "Customer {customer} sent us a PO for {product}. Create the sales order.",
                "New order received from {customer}. Process from PO to invoice.",
                "Handle {customer}'s order for {product} — {qty} pieces.",
                "Process {customer}'s purchase order and confirm delivery date.",
            ],
            "query_params": {
                "customer": ["Acme Corp", "Global Industries", "MegaManufacturing",
                             "TechCorp Ltd", "Precision Works"],
                "product": ["Gear Assemblies", "Pump Housings", "Valve Bodies", "Bearings"],
                "qty": ["100", "500", "1,000", "250", "50"],
            },
        },
        {
            "operation": "quotation_management",
            "title": "Sales Quotation Generation and Management",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "qualify_customer_inquiry", "verify_customer_account_status",
                "identify_requested_products", "check_product_availability",
                "calculate_quotation_pricing", "obtain_sales_approval",
                "prepare_sales_quotation_document", "send_quotation_to_customer",
                "follow_up_on_open_quotation", "update_crm_opportunity",
                "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "qualify_customer_inquiry",
                "calculate_quotation_pricing", "prepare_sales_quotation_document",
                "send_quotation_to_customer",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("qualify_customer_inquiry", "authenticate_user"),
                ("verify_customer_account_status", "qualify_customer_inquiry"),
                ("identify_requested_products", "verify_customer_account_status"),
                ("check_product_availability", "identify_requested_products"),
                ("calculate_quotation_pricing", "check_product_availability"),
                ("obtain_sales_approval", "calculate_quotation_pricing"),
                ("prepare_sales_quotation_document", "obtain_sales_approval"),
                ("send_quotation_to_customer", "prepare_sales_quotation_document"),
                ("follow_up_on_open_quotation", "send_quotation_to_customer"),
                ("update_crm_opportunity", "follow_up_on_open_quotation"),
                ("log_activity", "update_crm_opportunity"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "qualify_customer_inquiry",
                "verify_customer_account_status", "identify_requested_products",
                "check_product_availability", "calculate_quotation_pricing",
                "obtain_sales_approval", "prepare_sales_quotation_document",
                "send_quotation_to_customer", "follow_up_on_open_quotation",
                "update_crm_opportunity", "log_activity",
            ],
            "query_templates": [
                "Prepare and send a quotation to {customer} for {qty} units of {product}.",
                "Customer {customer} is requesting a quote for {product}. Create the RFQ response.",
                "Generate a sales quotation for {customer}'s inquiry about {product}.",
                "New RFQ from {customer} for {product}. Respond with a quote.",
                "Prepare competitive quotation for {product} for customer {customer}.",
            ],
            "query_params": {
                "customer": ["Acme Corp", "New Prospect Ltd", "Global Engineering", "TechMfg"],
                "product": ["Custom Brackets", "Precision Shafts", "Valve Assemblies", "Pump Sets"],
                "qty": ["100", "500", "1,000"],
            },
        },
        {
            "operation": "customer_complaint_handling",
            "title": "Customer Complaint Investigation and Resolution",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "verify_customer_account_status", "log_and_investigate_complaint",
                "issue_non_conformance_report", "escalate_to_manager",
                "route_ncr_disposition", "create_return_merchandise_authorization",
                "update_crm_opportunity", "send_confirmation_notification",
                "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "log_and_investigate_complaint",
                "issue_non_conformance_report", "escalate_to_manager",
                "create_return_merchandise_authorization",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("verify_customer_account_status", "authenticate_user"),
                ("log_and_investigate_complaint", "verify_customer_account_status"),
                ("issue_non_conformance_report", "log_and_investigate_complaint"),
                ("escalate_to_manager", "issue_non_conformance_report"),
                ("route_ncr_disposition", "escalate_to_manager"),
                ("create_return_merchandise_authorization", "route_ncr_disposition"),
                ("update_crm_opportunity", "create_return_merchandise_authorization"),
                ("send_confirmation_notification", "update_crm_opportunity"),
                ("log_activity", "send_confirmation_notification"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions",
                "verify_customer_account_status", "log_and_investigate_complaint",
                "issue_non_conformance_report", "escalate_to_manager",
                "route_ncr_disposition", "create_return_merchandise_authorization",
                "update_crm_opportunity", "send_confirmation_notification", "log_activity",
            ],
            "query_templates": [
                "Customer {customer} is complaining about {issue} with their {product} order.",
                "Handle complaint from {customer}: {issue} on order {order}.",
                "Process quality complaint from {customer} regarding {product}.",
                "{customer} raised a complaint about {issue}. Manage resolution.",
            ],
            "query_params": {
                "customer": ["Acme Corp", "Global Industries", "TechMfg", "MegaManufacturing"],
                "product": ["Gear Assemblies", "Pump Units", "Valve Bodies"],
                "issue": ["dimensional non-conformance", "surface finish defects",
                          "wrong part number shipped", "damaged packaging", "late delivery"],
                "order": ["SO-2024-5001", "SO-2024-6712", "SO-2024-4390"],
            },
        },
    ],

    # =========================================================================
    # DOMAIN: FINANCE
    # =========================================================================
    "finance": [
        {
            "operation": "expense_report_submission",
            "title": "Employee Expense Report Submission and Approval",
            "correct_sequence": [
                "authenticate_user", "verify_enterprise_membership",
                "verify_employee_active_status", "capture_source_document_image",
                "extract_data_from_document", "validate_extracted_document_data",
                "identify_expense_category", "check_expense_policy_compliance",
                "attach_gl_account_code", "verify_cost_center",
                "submit_for_financial_approval", "process_financial_approval",
                "post_general_ledger_entry", "execute_payment_run",
                "archive_financial_documents", "send_confirmation_notification",
                "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "verify_enterprise_membership",
                "capture_source_document_image", "extract_data_from_document",
                "identify_expense_category", "check_expense_policy_compliance",
                "submit_for_financial_approval", "process_financial_approval",
                "post_general_ledger_entry", "execute_payment_run",
            ],
            "dependencies": deps(
                ("verify_enterprise_membership", "authenticate_user"),
                ("verify_employee_active_status", "verify_enterprise_membership"),
                ("capture_source_document_image", "verify_employee_active_status"),
                ("extract_data_from_document", "capture_source_document_image"),
                ("validate_extracted_document_data", "extract_data_from_document"),
                ("identify_expense_category", "validate_extracted_document_data"),
                ("check_expense_policy_compliance", "identify_expense_category"),
                ("attach_gl_account_code", "check_expense_policy_compliance"),
                ("verify_cost_center", "attach_gl_account_code"),
                ("submit_for_financial_approval", "verify_cost_center"),
                ("process_financial_approval", "submit_for_financial_approval"),
                ("post_general_ledger_entry", "process_financial_approval"),
                ("execute_payment_run", "post_general_ledger_entry"),
                ("archive_financial_documents", "execute_payment_run"),
                ("send_confirmation_notification", "archive_financial_documents"),
                ("log_activity", "send_confirmation_notification"),
            ),
            "domain_tasks": [
                "authenticate_user", "verify_enterprise_membership",
                "verify_employee_active_status", "capture_source_document_image",
                "extract_data_from_document", "validate_extracted_document_data",
                "identify_expense_category", "check_expense_policy_compliance",
                "attach_gl_account_code", "verify_cost_center",
                "submit_for_financial_approval", "process_financial_approval",
                "post_general_ledger_entry", "execute_payment_run",
                "archive_financial_documents", "send_confirmation_notification",
                "log_activity", "escalate_to_manager",
            ],
            "query_templates": [
                "I took a photo of my {expense_type} receipt. Submit my expense report.",
                "Process my expense claim for {expense_type} — total ${amount}.",
                "Submit my {expense_type} expenses from {trip} trip.",
                "I need to file an expense report for {expense_type} costing ${amount}.",
                "Expense reimbursement request: {expense_type} receipt attached.",
                "File my business expense: {expense_type} receipt, ${amount}.",
                "Process expense reimbursement for {expense_type} — photo attached.",
            ],
            "query_params": {
                "expense_type": ["client dinner", "business travel", "hotel stay", "conference fee",
                                 "software subscription", "office supplies", "taxi/Uber", "airline ticket",
                                 "customer entertainment", "training course"],
                "amount": ["45.00", "250.00", "1,200.00", "89.50", "350.00", "75.00"],
                "trip": ["Chicago", "New York", "Dallas", "customer site visit", "trade show"],
            },
        },
        {
            "operation": "vendor_invoice_processing",
            "title": "Vendor Invoice Processing (AP 3-Way Match)",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "process_vendor_invoice_receipt", "perform_three_way_invoice_match",
                "flag_and_resolve_invoice_discrepancy", "attach_gl_account_code",
                "verify_cost_center", "submit_for_financial_approval",
                "process_financial_approval", "release_approved_invoice_to_payment",
                "execute_payment_run", "post_general_ledger_entry",
                "archive_financial_documents", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "process_vendor_invoice_receipt",
                "perform_three_way_invoice_match", "submit_for_financial_approval",
                "process_financial_approval", "execute_payment_run",
                "post_general_ledger_entry",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("process_vendor_invoice_receipt", "authenticate_user"),
                ("perform_three_way_invoice_match", "process_vendor_invoice_receipt"),
                ("flag_and_resolve_invoice_discrepancy", "perform_three_way_invoice_match"),
                ("attach_gl_account_code", "flag_and_resolve_invoice_discrepancy"),
                ("verify_cost_center", "attach_gl_account_code"),
                ("submit_for_financial_approval", "verify_cost_center"),
                ("process_financial_approval", "submit_for_financial_approval"),
                ("release_approved_invoice_to_payment", "process_financial_approval"),
                ("execute_payment_run", "release_approved_invoice_to_payment"),
                ("post_general_ledger_entry", "execute_payment_run"),
                ("archive_financial_documents", "post_general_ledger_entry"),
                ("log_activity", "archive_financial_documents"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions",
                "process_vendor_invoice_receipt", "perform_three_way_invoice_match",
                "flag_and_resolve_invoice_discrepancy", "attach_gl_account_code",
                "verify_cost_center", "submit_for_financial_approval",
                "process_financial_approval", "release_approved_invoice_to_payment",
                "execute_payment_run", "post_general_ledger_entry",
                "archive_financial_documents", "log_activity",
            ],
            "query_templates": [
                "Invoice {invoice_no} from {vendor} arrived. Process AP payment.",
                "Vendor {vendor} sent invoice for ${amount}. Complete 3-way match and pay.",
                "Process payment for invoice {invoice_no} — PO {po_no}.",
                "AP invoice from {vendor} for {service}. Match, approve, and pay.",
                "Handle vendor invoice {invoice_no} from {vendor} — ${amount}.",
            ],
            "query_params": {
                "invoice_no": ["INV-2024-4501", "INV-2024-1102", "INV-2024-8830"],
                "vendor": ["Acme Supplies", "Tech Parts Co.", "Global Logistics", "Precision Metals"],
                "amount": ["5,450.00", "12,800.00", "890.00", "34,200.00"],
                "po_no": ["PO-2024-001", "PO-2024-450", "PO-2024-789"],
                "service": ["raw material delivery", "maintenance services", "tooling supply", "logistics"],
            },
        },
        {
            "operation": "capex_request",
            "title": "Capital Expenditure (CapEx) Request and Approval",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "create_capex_request", "attach_supporting_documents",
                "perform_capex_financial_analysis", "verify_cost_center",
                "route_capex_for_committee_approval", "escalate_to_manager",
                "process_financial_approval", "post_general_ledger_entry",
                "notify_stakeholders", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "create_capex_request",
                "perform_capex_financial_analysis", "route_capex_for_committee_approval",
                "process_financial_approval",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("create_capex_request", "authenticate_user"),
                ("attach_supporting_documents", "create_capex_request"),
                ("perform_capex_financial_analysis", "attach_supporting_documents"),
                ("verify_cost_center", "perform_capex_financial_analysis"),
                ("route_capex_for_committee_approval", "verify_cost_center"),
                ("escalate_to_manager", "route_capex_for_committee_approval"),
                ("process_financial_approval", "escalate_to_manager"),
                ("post_general_ledger_entry", "process_financial_approval"),
                ("notify_stakeholders", "post_general_ledger_entry"),
                ("log_activity", "notify_stakeholders"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "create_capex_request",
                "attach_supporting_documents", "perform_capex_financial_analysis",
                "verify_cost_center", "route_capex_for_committee_approval",
                "escalate_to_manager", "process_financial_approval",
                "post_general_ledger_entry", "notify_stakeholders", "log_activity",
            ],
            "query_templates": [
                "Submit CapEx request for a new {equipment} — estimated cost ${amount}.",
                "Raise capital expenditure approval for {equipment} purchase.",
                "I need to request budget approval for a ${amount} {equipment} investment.",
                "Process CapEx for new {equipment} for the factory.",
                "Submit investment request for {equipment} — ${amount} capital expenditure.",
            ],
            "query_params": {
                "equipment": ["CNC machine", "robotic welding cell", "conveyor system",
                              "ERP upgrade", "quality inspection system", "warehouse racking"],
                "amount": ["150,000", "450,000", "85,000", "1,200,000", "250,000"],
            },
        },
    ],

    # =========================================================================
    # DOMAIN: HR & COMPLIANCE
    # =========================================================================
    "hr_compliance": [
        {
            "operation": "new_employee_onboarding",
            "title": "New Employee Onboarding",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "initiate_onboarding_checklist", "verify_employment_eligibility",
                "setup_payroll_direct_deposit", "provision_system_access",
                "issue_ppe_and_tools", "assign_mandatory_training",
                "complete_safety_orientation", "assign_buddy_or_mentor",
                "generate_completion_report", "log_activity", "notify_stakeholders",
            ],
            "required_tasks": [
                "authenticate_user", "initiate_onboarding_checklist",
                "verify_employment_eligibility", "provision_system_access",
                "assign_mandatory_training", "complete_safety_orientation",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("initiate_onboarding_checklist", "authenticate_user"),
                ("verify_employment_eligibility", "initiate_onboarding_checklist"),
                ("setup_payroll_direct_deposit", "verify_employment_eligibility"),
                ("provision_system_access", "verify_employment_eligibility"),
                ("issue_ppe_and_tools", "provision_system_access"),
                ("assign_mandatory_training", "provision_system_access"),
                ("complete_safety_orientation", "assign_mandatory_training"),
                ("assign_buddy_or_mentor", "complete_safety_orientation"),
                ("generate_completion_report", "assign_buddy_or_mentor"),
                ("log_activity", "generate_completion_report"),
                ("notify_stakeholders", "log_activity"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions",
                "initiate_onboarding_checklist", "verify_employment_eligibility",
                "setup_payroll_direct_deposit", "provision_system_access",
                "issue_ppe_and_tools", "assign_mandatory_training",
                "complete_safety_orientation", "assign_buddy_or_mentor",
                "generate_completion_report", "log_activity", "notify_stakeholders",
            ],
            "query_templates": [
                "Onboard new {role} employee {name} starting on {date}.",
                "New hire {name} joining as {role} on {date}. Start onboarding.",
                "Complete onboarding for {name}, new {role} in the {department} department.",
                "Employee {name} starts next {date} as {role}. Process onboarding.",
                "Initiate onboarding checklist for new {department} team member {name}.",
            ],
            "query_params": {
                "role": ["Production Operator", "Maintenance Technician", "Quality Inspector",
                         "Warehouse Associate", "Sales Engineer", "Finance Analyst"],
                "name": ["John Smith", "Maria Garcia", "David Chen", "Sarah Johnson"],
                "date": ["Monday", "next week", "the 15th", "tomorrow"],
                "department": ["Production", "Maintenance", "Quality", "Warehouse", "Sales"],
            },
        },
        {
            "operation": "safety_incident_reporting",
            "title": "Safety Incident Reporting and Investigation",
            "correct_sequence": [
                "authenticate_user", "verify_enterprise_membership",
                "file_initial_safety_incident_report", "escalate_to_manager",
                "conduct_incident_investigation", "implement_corrective_action",
                "file_regulatory_report", "update_maintenance_sop",
                "notify_stakeholders", "log_activity", "close_workflow",
            ],
            "required_tasks": [
                "authenticate_user", "verify_enterprise_membership",
                "file_initial_safety_incident_report", "escalate_to_manager",
                "conduct_incident_investigation", "file_regulatory_report",
                "implement_corrective_action",
            ],
            "dependencies": deps(
                ("verify_enterprise_membership", "authenticate_user"),
                ("file_initial_safety_incident_report", "verify_enterprise_membership"),
                ("escalate_to_manager", "file_initial_safety_incident_report"),
                ("conduct_incident_investigation", "escalate_to_manager"),
                ("implement_corrective_action", "conduct_incident_investigation"),
                ("file_regulatory_report", "conduct_incident_investigation"),
                ("update_maintenance_sop", "file_regulatory_report"),
                ("notify_stakeholders", "update_maintenance_sop"),
                ("log_activity", "notify_stakeholders"),
                ("close_workflow", "log_activity"),
            ),
            "domain_tasks": [
                "authenticate_user", "verify_enterprise_membership",
                "file_initial_safety_incident_report", "escalate_to_manager",
                "conduct_incident_investigation", "implement_corrective_action",
                "file_regulatory_report", "update_maintenance_sop",
                "notify_stakeholders", "log_activity", "close_workflow",
                "issue_safety_certification",
            ],
            "query_templates": [
                "Employee {name} had a {incident_type} accident in {area}. Report the incident.",
                "Safety incident in {area}: {incident_type}. Start the incident report.",
                "Near-miss event occurred in {area}. File the safety report.",
                "Workplace injury reported in {area}. Process incident reporting.",
                "{incident_type} in the {area}. File and investigate the safety incident.",
            ],
            "query_params": {
                "name": ["John", "Maria", "David", "an operator", "a technician"],
                "incident_type": ["slip and fall", "near-miss", "equipment contact",
                                  "chemical exposure", "struck-by incident", "forklift near-miss"],
                "area": ["assembly line", "warehouse floor", "maintenance shop",
                         "loading dock", "chemical storage area"],
            },
        },
        {
            "operation": "safety_training_certification",
            "title": "Safety Training and Certification",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "verify_safety_certification_validity", "schedule_safety_training_session",
                "deliver_safety_training", "issue_safety_certification",
                "update_maintenance_log_in_cmms", "notify_stakeholders", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "verify_safety_certification_validity",
                "schedule_safety_training_session", "deliver_safety_training",
                "issue_safety_certification",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("verify_safety_certification_validity", "authenticate_user"),
                ("schedule_safety_training_session", "verify_safety_certification_validity"),
                ("deliver_safety_training", "schedule_safety_training_session"),
                ("issue_safety_certification", "deliver_safety_training"),
                ("update_maintenance_log_in_cmms", "issue_safety_certification"),
                ("notify_stakeholders", "update_maintenance_log_in_cmms"),
                ("log_activity", "notify_stakeholders"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions",
                "verify_safety_certification_validity", "schedule_safety_training_session",
                "deliver_safety_training", "issue_safety_certification",
                "update_maintenance_log_in_cmms", "notify_stakeholders", "log_activity",
            ],
            "query_templates": [
                "Certify {name} for {training_type} training.",
                "Schedule and run {training_type} certification for {role} team.",
                "{name}'s {training_type} cert is expiring. Renew it.",
                "New {role} needs {training_type} certification before starting work.",
                "Conduct annual {training_type} recertification for {name}.",
            ],
            "query_params": {
                "name": ["John Smith", "the maintenance crew", "new operators", "Maria"],
                "training_type": ["forklift operator", "LOTO", "confined space entry",
                                  "hazmat handling", "fire safety", "first aid/CPR",
                                  "overhead crane", "electrical safety"],
                "role": ["maintenance technician", "warehouse operator", "production operator"],
            },
        },
        {
            "operation": "compliance_audit",
            "title": "Internal Compliance Audit",
            "correct_sequence": [
                "authenticate_user", "check_user_permissions",
                "plan_compliance_audit", "conduct_compliance_audit",
                "document_audit_findings", "develop_corrective_action_plan",
                "implement_corrective_action", "verify_corrective_action_completion",
                "issue_compliance_certificate", "generate_completion_report",
                "notify_stakeholders", "log_activity",
            ],
            "required_tasks": [
                "authenticate_user", "plan_compliance_audit", "conduct_compliance_audit",
                "document_audit_findings", "develop_corrective_action_plan",
                "verify_corrective_action_completion", "issue_compliance_certificate",
            ],
            "dependencies": deps(
                ("check_user_permissions", "authenticate_user"),
                ("plan_compliance_audit", "authenticate_user"),
                ("conduct_compliance_audit", "plan_compliance_audit"),
                ("document_audit_findings", "conduct_compliance_audit"),
                ("develop_corrective_action_plan", "document_audit_findings"),
                ("implement_corrective_action", "develop_corrective_action_plan"),
                ("verify_corrective_action_completion", "implement_corrective_action"),
                ("issue_compliance_certificate", "verify_corrective_action_completion"),
                ("generate_completion_report", "issue_compliance_certificate"),
                ("notify_stakeholders", "generate_completion_report"),
                ("log_activity", "notify_stakeholders"),
            ),
            "domain_tasks": [
                "authenticate_user", "check_user_permissions", "plan_compliance_audit",
                "conduct_compliance_audit", "document_audit_findings",
                "develop_corrective_action_plan", "implement_corrective_action",
                "verify_corrective_action_completion", "issue_compliance_certificate",
                "generate_completion_report", "notify_stakeholders", "log_activity",
            ],
            "query_templates": [
                "Schedule and run the {audit_type} internal audit for {area}.",
                "We have a {audit_type} audit coming up. Process the audit workflow.",
                "Conduct {audit_type} compliance audit for the {area} department.",
                "Run annual {audit_type} audit and close all findings.",
                "Internal audit for {area}: {audit_type}. Start the process.",
            ],
            "query_params": {
                "audit_type": ["ISO 9001", "ISO 14001", "OSHA", "SOX", "IATF 16949",
                               "food safety", "environmental compliance", "5S"],
                "area": ["production floor", "warehouse", "maintenance", "quality lab",
                         "finance", "HR", "all departments"],
            },
        },
    ],
}


# =============================================================================
# SECTION 3: DATASET GENERATION
# =============================================================================

def fill_template(template: str, params: Dict[str, List[str]]) -> str:
    """Fill a query template with random parameter values."""
    result = template
    for key, values in params.items():
        placeholder = "{" + key + "}"
        if placeholder in result:
            result = result.replace(placeholder, random.choice(values))
    return result


def generate_samples_from_template(
    domain: str,
    template: Dict[str, Any],
    n: int,
) -> List[Dict[str, Any]]:
    """Generate n samples from a single scenario template."""
    samples = []
    query_templates = template["query_templates"]
    query_params = template.get("query_params", {})

    for i in range(n):
        query = fill_template(random.choice(query_templates), query_params)

        # Build the available tasks list (domain tasks + small random subset of others)
        domain_tasks = list(template["domain_tasks"])
        distractors = random.sample(
            [t for t in ALL_TASK_IDS if t not in domain_tasks],
            k=min(8, len(ALL_TASK_IDS) - len(domain_tasks)),
        )
        available_tasks = domain_tasks + distractors
        random.shuffle(available_tasks)

        sample = {
            "id": f"{domain}_{template['operation']}_{i:04d}",
            "domain": domain,
            "operation": template["operation"],
            "title": template["title"],
            "query": query,
            "correct_sequence": template["correct_sequence"],
            "required_tasks": template["required_tasks"],
            "dependencies": template["dependencies"],
            "available_tasks": available_tasks,
        }
        samples.append(sample)

    return samples


def generate_dataset(total_samples: int = 1000) -> List[Dict[str, Any]]:
    """Generate the full manufacturing RLVR dataset."""
    all_templates = []
    for domain, templates in SCENARIO_TEMPLATES.items():
        for t in templates:
            all_templates.append((domain, t))

    total_templates = len(all_templates)
    base_per_template = total_samples // total_templates
    remainder = total_samples % total_templates

    all_samples = []
    for idx, (domain, template) in enumerate(all_templates):
        n = base_per_template + (1 if idx < remainder else 0)
        samples = generate_samples_from_template(domain, template, n)
        all_samples.extend(samples)

    random.shuffle(all_samples)

    # Re-assign sequential IDs after shuffle
    for i, s in enumerate(all_samples):
        s["global_id"] = i

    return all_samples


def build_prompt(sample: Dict[str, Any]) -> str:
    """
    Build the LLM prompt for a given scenario.
    This is the format used during both training and inference.
    """
    task_list = "\n".join(
        f"  - {tid}: {TASK_LIBRARY.get(tid, 'Unknown task')}"
        for tid in sample["available_tasks"]
    )
    prompt = (
        f"DOMAIN: {sample['domain'].replace('_', ' ').title()}\n"
        f"OPERATION: {sample['title']}\n"
        f"USER REQUEST: {sample['query']}\n\n"
        f"AVAILABLE TASKS:\n{task_list}\n\n"
        f"Output ONLY a JSON array of task IDs in the correct execution order."
    )
    return prompt


def validate_sample(sample: Dict[str, Any]) -> bool:
    """Sanity check: verify that the correct sequence respects dependencies."""
    seq = sample["correct_sequence"]
    deps = sample["dependencies"]
    pos = {task: i for i, task in enumerate(seq)}

    for task, prereqs in deps.items():
        if task not in pos:
            continue
        for prereq in prereqs:
            if prereq in pos and pos[prereq] >= pos[task]:
                print(f"[WARN] Dependency violation in {sample['id']}: "
                      f"{prereq} must come before {task}")
                return False
    return True


def main():
    print("Generating manufacturing RLVR dataset...")
    samples = generate_dataset(total_samples=1000)

    # Validate samples
    invalid = [s for s in samples if not validate_sample(s)]
    if invalid:
        print(f"[WARN] {len(invalid)} samples failed validation.")

    # Build dataset with prompts included
    dataset = {
        "metadata": {
            "total_samples": len(samples),
            "domains": list(SCENARIO_TEMPLATES.keys()),
            "total_tasks_in_library": len(TASK_LIBRARY),
            "description": "Manufacturing enterprise task orchestration dataset for RLVR training",
        },
        "samples": samples,
    }

    output_path = "manufacturing_rlvr_dataset.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"Dataset saved to: {output_path}")
    print(f"Total samples: {len(samples)}")

    # Print domain breakdown
    from collections import Counter
    domain_counts = Counter(s["domain"] for s in samples)
    print("\nDomain breakdown:")
    for domain, count in sorted(domain_counts.items()):
        print(f"  {domain:30s}: {count} samples")

    # Print a sample prompt
    sample = random.choice(samples)
    print(f"\n--- Sample prompt ({sample['id']}) ---")
    print(build_prompt(sample))
    print(f"\nCorrect sequence: {sample['correct_sequence']}")


if __name__ == "__main__":
    main()
