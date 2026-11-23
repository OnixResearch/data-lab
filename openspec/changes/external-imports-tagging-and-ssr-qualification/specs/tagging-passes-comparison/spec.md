# Specification: First-pass item tagging vs two-stage folder-rulebook filing (`#13`)

## Schema and CLI
- Command: `data-lab compare-tagging-passes [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.tagging-passes-comparison-input.v1`
- Output schema: `data-lab.tagging-passes-comparison.v1`

## Requirements

### R13.1 Default-off framing, pinned references, and anti-scraping / anti-paid-API guards
- Pins `data-lab` revision `b669405fa4bb0582963de8e1340c53bf5f67707d` and the three Zach Lieberman X posts (`2124175861632909619`, `2123798766218006875`, `2115223648839631046`) with `author_claims_non_gating == true`.
- Enforces `external_scrape_forbidden == true`, `paid_provider_api_forbidden == true`, and `separate_from_ssr_and_jev == true`.
- Rejects any arm declaring a paid provider or scraping backend; supports `deterministic_stub`, `local_model`, and `unavailable` (recording unavailable arms as `unsupported_model_unavailable` with zero fabricated filing outputs).

### R13.2 Frozen authored fixture, folder tree, and strict gold-label isolation
- Defines a bounded frozen authored fixture of `1..=128` short items with FIPS 180-4 SHA-256 verified content digests, family keys, and held-out gold folder sets, plus a bounded folder tree (`1..=32` folders with acyclic `parent_folder_id`, folder summary, and one-sentence gold include/exclude intent).
- Rejects any arm where `adapter_saw_gold_labels == true`, `rule_author_saw_gold_labels == true`, or `rule_author_saw_filed_items == true`.
- Arm A (`first_pass_item_tagging`) must have `rulebook_used == false` and no authored rules; Arm B (`two_stage_folder_rulebook`) must have `rulebook_used == true` with one-sentence include and exclude rules covering every folder in the tree.

### R13.3 Complete filing metrics, exact evaluated-set gating, and separate downstream cohorts
- For every evaluated arm, conserves `total_items == filed_items + abstained_items + unsupported_or_failed_items` (with `evaluated_items = filed_items + abstained_items`) and reports `exact_match_items`, `exact_agreement_bps`, `tp`, `over_filing_fp`, `under_filing_fn`, `precision_bps`, `recall_bps`, `f1_bps`, and `disagreement_vs_first_pass_items`.
- Computes `paired_common_evaluated_items` and `paired_common_delta_exact_bps` against Arm A, gating headline `delta_exact_agreement_bps` to `None` (`unqualified_comparison_allowed = false`) whenever evaluated item sets differ or are empty.
- Scores optional downstream held-out cohort outcomes strictly separately from intermediate tagging metrics, with exact outcome conservation (`planned == passed + failed + timeouts + unverified_unknown + missing`).

### R13.4 `#3` cost accounting and amortized rule-authoring cost
- Counts rule-authoring as a labeling cost and amortizes it across filed items (`amortized_rule_authoring_x1000`).
- Preserves call counts and optional token counts (`Option<u64>`); missing or stub costs remain `None` (`unknown != 0`, never coerced to 0).
- Checks definite budget overflow (`known_labeling_floor > matched_labeling_budget_units || known_compute_floor > matched_compute_budget_units`) BEFORE `inconclusive_incomplete_cost`.
