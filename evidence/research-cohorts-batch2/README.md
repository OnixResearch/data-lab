# Retained evidence: research cohorts batch 2 (`#6`, `#7`, `#8`, `#10`, `#11`)

Bounded deterministic artifact sets verifying GitHub issues `#6`, `#7`, `#8`, `#10`, and `#11` in Data Lab without external dependencies (`Cargo.toml` and `Cargo.lock` untouched, `unsafe_code = "forbid"`).

## Published artifact sets

- **`#6` (`compare-hris-ontology/`)**: Wholly synthetic effective-dated HRIS comparison (`authored_contract_fixture`, 8 tables, 3 discriminating database instances `<= 10,000` rows, 12 questions split across disjoint `dev_pilot`/`final_eval` template families) separating matched curated-vs-generated scaffolds (`curated-synthetic-matched` vs `auto-ontology-matched`) from the upstream no-tool-vs-tool end-to-end pair, keeping primary exemplars disabled, scoring `rev_1 -> rev_2` changed vs unaffected questions separately, catching multi-instance wrong queries and stale-certified provenance overrides, accounting `#3` costs (`unknown != 0`), and emitting **NO-GO** on stale-certified regression.
- **`#7` (`compare-repo-survey/`)**: Source-grounded repository-history survey comparison (`authored_contract_fixture`) over 30 frozen public commits with verified FIPS 180-4 SHA-256 content hashes, transitive lineage and chronological split isolation (`10 taxonomy_dev` / `20 held_out_eval`), exact `(commit_sha, file_path, span_id)` citation checks, prompt-injection and forced-choice failure detection, retained bounded retries, default-off SSR (`arXiv:2510.08338v3`), quality-vs-coverage metrics, reviewer correction time, `#3` costs, and review-only export framing (`Mneme #21`).
- **`#8` (`evaluate-drifting-distillation/`)**: Synthesized drifting dataset distillation vs selection-based curation (`authored_contract_fixture`) under matched compute (`1000` units) and storage (`4096` B) budgets, verifying transitive split isolation across source pools and drifting target statistics, separating intermediate coverage/compression/drift and synthesis failures from multi-cohort held-out outcomes (`gain` in-distribution vs `regression` under cross-architecture shift; `inconclusive_incomplete_cost` for unknown synthesis cost), with upstream ImageNet claims kept non-gating.
- **`#10` (`evaluate-selfplay-pretraining/`)**: Zero-data UTM self-play and synthetic-seed curricula vs human-curated fixed corpus (`authored_contract_fixture`) under matched `#3` budgets (`1200` units), conserving full-funnel program rollouts (non-halting timeouts, syntax/runtime invalid, trivial constant outputs, duplicates, usable), running deterministic per-round collapse diagnostics (`collapsed` flagged despite `9800` bps internal self-play win rate), evaluating on 2 disjoint external held-out cohorts, and marking the post-only source as speculative and non-gating.
- **`#11` (`compare-relational-incontext/`)**: Strictly default-off (`execution_enabled: false`, `default_off_contract_fixture`) STAR RT-J (`arXiv:2610.17867`) vs flattened-table RelBench comparison contract with pre-score pins, THE JOIN / RelBench lineage explicitly calling out LLM-generated labels (`pretraining_labels_independently_verified: false`), identical labeled example sets (`example_set_sha256`) across `[8, 32, 128]`, complete-population reporting of evaluated/failure/abstention/unsupported-schema tasks, and strict rejection of upstream claims as acceptance targets.

## Verification

- `cargo fmt --all -- --check`: exit 0
- `cargo clippy --all-targets --locked -- -D warnings`: exit 0
- `cargo test --locked --all-targets`: 65 passed, 0 failed (49 prior + 16 new)
- `cargo test --locked --doc`: 0 failed
- `nix flake check --no-update-lock-file --option builders ''`: exit 0
- 2-run byte-identical repeatability verified across all 13 CLI commands (`benchmark`, `audit-rsi-splits`, `compare-target-cohorts`, `compare-replay-policies`, `import-rsi-cohort`, `compare-learner-cohorts`, `account-experience-costs`, `qualify-equivalence-keys`, `compare-hris-ontology`, `compare-repo-survey`, `evaluate-drifting-distillation`, `evaluate-selfplay-pretraining`, `compare-relational-incontext`).
- All 8 prior retained evidence sets verified 100% byte-identical.
- Exact source, test, build, and artifact SHA-256 digests are recorded in [manifest.json](manifest.json). Empty `COMPLETE` markers confirm artifact publication only.
