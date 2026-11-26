# Design: Cryptographic Split Re-Hashing, Transitive Lineage, & Pinned Lab Receipts

## 1. Cryptographic Payload Verification (`src/rsi_splits.rs`, `src/rsi_import.rs`, `src/sha256.rs`)
- Add `ContentKeyKind::VerifiedRawPayloadSha256` requiring `sha256_hex` over canonical serialized scenario payload bytes.
- Fail closed (`ContentHashMismatch`) when declared `content_key` disagrees with recomputed payload SHA-256 or an `administrative_metadata` key is submitted under a verified-hash profile.
- Support direct ingestion of normalized parent exclusion sets (`weight_compiler_exclusions_v66.json`).

## 2. Paraphrase-Template & Memphis Transcript Lineage Channels
- Add optional `template_family` and `transcript_seed_id` fields to `RsiSplitRow`.
- Build transitive connected components across `(content_key, lineage_root, template_family, transcript_seed_id)` so any overlap between `train` and `dev`/`lockbox` splits quarantines the entire component deterministically.

## 3. Pinned `mneme.lab-run.v1` Retest Receipts (`src/main.rs`)
- Populate `source_repo` (e.g. `OnixResearch/rsi-lab`), exact `source_revision` SHA, and `retested_blocker` metadata in `inputs.json`/`results.json` ending with atomic `COMPLETE` marker for `mneme lab ingest`.

## Verification Plan
- Unit & CLI tests (`tests/rsi_splits.rs`, `tests/cli.rs`) covering raw payload byte tampering, cross-split Memphis transcript leak, `train_v2_a` vs `lockbox_v2_b` template-family collision, and deterministic `mneme.lab-run.v1` receipt validation.
