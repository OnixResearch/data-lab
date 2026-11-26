# Tasks

## Phase 1 — Cryptographic Re-Hash & Transitive Lineage
- [ ] Add `ContentKeyKind::VerifiedRawPayloadSha256`, `template_family`, and `transcript_seed_id` leak channels in `src/rsi_splits.rs`.
- [ ] Verify canonical raw scenario bytes via `src/sha256.rs` in `src/rsi_import.rs` with fail-closed `ContentHashMismatch` and `weight_compiler_exclusions_v66.json` import support.

## Phase 2 — Pinned Receipts & Verification
- [ ] Emit pinned `source_repo` + `source_revision` `mneme.lab-run.v1` receipts in `src/main.rs`.
- [ ] Add negative fixtures for payload tampering, Memphis transcript leaks, and paraphrase-family collisions; pass `cargo test` and `cargo clippy --all-targets -- -D warnings`.
