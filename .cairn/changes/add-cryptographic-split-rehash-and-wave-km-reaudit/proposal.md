# Why

The live `onix-labs-mneme` frontier holds an open `proposed_only` no-go blocker on `data-lab/rsi-beyond-rules-r1-split-audit-v1` (`OnixResearch/rsi-lab@8948b339`):

1. **Non-cryptographic manifest-only audit:** 17/25 audited rows relied on `administrative_metadata` keys with zero raw scenario payload re-hashing, leaving 5 quarantined train rows (`exact_id_collision`, `content_key_leak`, `lineage_component_leak`).
2. **Untracked paraphrase & real-transcript lineage:** Waves K–M (`rsi-lab-mneme/06..09`) introduced `configs/weight_compiler_exclusions_v66.json` (`17,470` normalized parents) and disjoint paraphrase families (`train_v2_a`/`dev_v2_c`/`lockbox_v2_b`), while *Memphis* (`x-bookmarks-mneme/papers/arxiv-2611.29824.adoc`) demonstrates that seeding tasks from real agent transcripts creates transitive lineage leaks missed by exact-ID matching alone.
3. **No pinned `mneme.lab-run.v1` retest receipt:** Re-auditing current `rsi-lab` manifests cannot automatically retire `retested_blocker` in `onix-labs-mneme`.

# What Changes

- Extend `src/rsi_splits.rs` with `ContentKeyKind::VerifiedRawPayloadSha256`, `template_family: Option<String>`, and `transcript_seed_id: Option<String>` transitive leak channels.
- Update `src/rsi_import.rs` and `src/sha256.rs` to verify canonical raw scenario payload bytes via `sha256_hex` (failing closed with `ContentHashMismatch` if an administrative key masquerades as a hash) and import `weight_compiler_exclusions_v66.json` exclusion sets directly.
- Emit pinned `mneme.lab-run.v1` receipts (`source_repo` + exact `source_revision`) from `src/main.rs` so re-audits clear stale blockers in `onix-labs-mneme`.
