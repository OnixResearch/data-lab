# Specification: Effective-dated HRIS ontology comparison (`#6`)

## Schema and CLI
- Command: `data-lab compare-hris-ontology [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.hris-ontology-comparison-input.v1`
- Output schema: `data-lab.hris-ontology-comparison.v1`

## Requirements

### R6.1 Wholly synthetic HRIS schema bounds and multi-instance reference independence
- Enforces `synthetic_data_only == true`, `table_count <= 8`, `database_instances.len() >= 2` with every instance `row_count <= 10_000`, and `questions.len() <= 60`.
- Requires explicit nonempty `business_date_semantics`, `as_of_semantics`, and comparison rules (`bag_or_set_rule`, `ordering_rule`, `null_rule`, `numeric_comparison_rule`).
- Covers HRIS schema challenges: effective-dated assignments, rehires vs stable person identity, concurrent assignments, ambiguous joins, duplicate entities, nulls, misleading column names, and missing concepts.
- Requires `reference_independent_of_ontology == true` with pinned `gold_sql_sha256` and `reference_program_id` per question; rejects any exposure of `final_eval` gold SQL/results, final labels, or future revision IDs in ingestion, curation, or retrieval inputs.

### R6.2 Condition separation, matched scaffold, and exemplar controls
- Supports five explicitly distinct condition kinds: `schema_only_no_tool`, `curated_metadata_matched_scaffold`, `auto_ontology_matched_scaffold`, `auto_ontology_upstream_end_to_end`, and optional `auxiliary_exemplar_treatment`.
- Enforces `curated_is_synthetic_baseline == true` and `primary_comparison_exemplars_disabled == true`.
- Verifies that `curated_metadata_matched_scaffold` and `auto_ontology_matched_scaffold` share the exact same `main_model_id`, `admitted_source_metadata_sha256`, and `sql_retrieval_scaffold_id`.
- Preserves `schema_only_no_tool` vs `auto_ontology_upstream_end_to_end` as a separate end-to-end system comparison and never conflates it with the matched-scaffold metadata comparison; records role-specific models, prompts, tools, context limits, and resource differences for every condition.
- If `auxiliary_exemplar_treatment` is present, requires separate provenance and budget accounting and never credits it to the ontology alone.

### R6.3 Bounded second metadata/data revision (`rev_1 -> rev_2`) and provenance binding
- Evaluates `rev_1` and `rev_2` covering a corrected join/definition, a revoked certification, and an unrelated unchanged concept.
- Binds every catalog term, relationship, SQL attribute, and answer to exact `source_revision` and observed `certification_status` (`certified`, `revoked`, `uncertified`, `stale_certified`).
- Scores `changed` (`corrected_join_or_definition`, `revoked_certification`) and `unaffected` (`unchanged_concept`) questions separately.
- Lists unsupported upstream revision operations explicitly without attributing lab-side policy to the upstream backend.

### R6.4 Distinct outcomes, multi-instance discrimination, full costs, health gate, and verdict
- Classifies every `(condition, revision, question)` into mutually exclusive outcomes: `correct`, `wrong_but_executable`, `unavailable_concept`, `stale_provenance`, `refusal`, `sql_error`, `model_failure`, `rate_limit`, `timeout`, `missing_output`.
- Flags queries that agree on instance 1 but disagree on another database instance as `wrong_but_executable` and counts `caught_by_multi_instance`.
- Reports paired fixes/regressions with complete denominators (`planned == observed + missing`).
- Predeclares `max_model_calls`, `max_tokens`, `max_retries`, `max_sql_time_ms`, `max_result_rows`, and `max_total_runtime_ms`; accounts for realized `ingestion`, `ontology_construction`, `human_review_certification`, `embedding_reranking`, `sql_execution`, `inference`, and `failed_work` using `#3` `CostMeasurement` (`unknown != 0`).
- Emits `GO`, `NO_GO`, or `INCONCLUSIVE` against frozen thresholds: increased wrong-but-executable answers or stale-certified evidence forces `NO_GO`; unhealthy/incomplete runs or unknown costs cannot produce an unqualified accuracy headline or `GO` (yield `INCONCLUSIVE`).
