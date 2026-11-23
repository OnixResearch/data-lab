# Specification: Content and lineage equivalence key qualification (`#4`)

## Schema and CLI
- Command: `data-lab qualify-equivalence-keys [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.equivalence-qualification-input.v1`
- Output schema: `data-lab.equivalence-qualification.v1`

## Requirements

### R4.1 Pinned hashing, normalization, and separated key classes
- Pins `source_repo`, `source_revision`, `task_family`, `byte_hash_algorithm`, `normalization_version`, and common `canonicalization_policy` (`first_eligible_in_authored_order` or `lowest_record_id_in_component`).
- Separates three distinct key classes on every record, each carrying an explicit epistemic claim class (`exact`, `producer_declared`, `inferred`, `unknown`):
  1. `cryptographic_content_hash`: exact SHA-256 computed over `raw_content_bytes` (verified against `declared_content_sha256` if provided).
  2. `canonical_normalized_key`: producer-declared normalized scenario key (e.g., `rsi-lab` `normalized_parent`).
  3. `administrative_metadata_key`: administrative family/bucket label (explicitly never treated as cryptographic or semantic proof).

### R4.2 Relation retention, bounded closure, and quarantine order-invariance
- Retains every record and every supplied relation (`exact_byte_copy`, `alpha_renamed_scenario`, `derived_descendant`, `alias_of`, `admin_family_link`, `approximate_semantic_match`), including cycles, aliases, derived descendants, and content-equivalent rows with different administrative families.
- Bounds record count (`<= 256`), relation count (`<= 1024`), and closure steps (`<= 8192`).
- Undirected transitive closure over all equivalence keys and non-approximate relations (plus flagged approximate links audited separately) quarantines any training record connected to `validation`/`test`/`lockbox` regardless of input order, late held-out arrival, or unknown-cost bridging rows.
- Verifies order-invariance: reversing input order produces the exact same quarantined train record set (`dedup_order_bypass_blocked == true`).

### R4.3 Canonical representative conflict audit
- Audits every equivalence cluster for conflicting `domain`, `cost_units`, or `label_source` metadata across duplicates.
- Enforces the common `canonicalization_policy`; a cheaper duplicate cannot automatically replace a canonical representative (`cheaper_duplicate_rejected` explicitly recorded).

### R4.4 Independent adversarial controls and held-out isolation boundary
- Evaluates explicit adversarial controls: exact copy across different admin families, alpha-renamed cross-split leak, multi-hop unknown-cost bridge, late held-out arrival, dedup-order permutation, false-merge control, and false-split control.
- Computes approximate-detector confusion matrix (`true_matches`, `false_matches`, `missed_matches`, `true_non_matches`, `uncertain_unknown_pairs`) and reports contamination rates over the full train and full audited populations, explicitly noting zero reported collisions does not prove clean data.
- Projects an explicit `SelectorCandidateView` containing zero held-out labels/outcomes, proves mutating held-out labels produces bit-identical selector views, distinguishes `trusted_in_process_field_discipline` from an OS/process isolation boundary, and states that quarantine is an eligibility decision only.
