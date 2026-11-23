# Design

## Pure core vs imperative shell

All JSON parsing, strict schema and bounds validation, pure-Rust FIPS 180-4 SHA-256 verification, undirected transitive lineage/split closure, `#3` cost accounting (`unknown != 0`, definite budget overflow checked before incomplete cost), exact evaluated-set gating on paired deltas, integer fixed-point SSR cosine-similarity PMF calculation, and deterministic JSON/Markdown report formatting live in four new pure deterministic Rust modules with zero external crate dependencies (`unsafe_code = "forbid"`):

- `src/jev_decisions.rs` (`#9`): Bounded Jev 720k decision dataset importer & independent label quality contract harness (`import-jev-decisions`).
- `src/marin_mochi.rs` (`#12`): Default-off Marin Mochi intermediate-checkpoint cohort manifest, lineage, filter conservation, cost, and probe isolation harness (`import-marin-mochi`).
- `src/tagging_passes.rs` (`#13`): Default-off first-pass item tagging vs two-stage folder-rulebook filing comparison engine (`compare-tagging-passes`).
- `src/ssr_qualification.rs` (`#14`): Default-off pinned Semantic Similarity Rating (`arXiv:2510.08338v3`) deterministic authored-vector qualification engine (`qualify-ssr`).

Built-in deterministic fixtures live in `src/fixture_batch3.rs` and are re-exported via `src/fixture.rs` without altering any existing fixture. Shared primitives (`src/json.rs`, `src/sha256.rs`, `src/rsi_splits::is_sha256_hex`) are reused directly. `src/main.rs` adds only CLI argument parsing and dispatch for the 4 new subcommands, reusing `read_bounded_utf8` and `publish_artifacts` (`inputs.json`, `results.json`, `summary.md`, then empty `COMPLETE`).

## Pinned upstream references (related work / external contracts, never live network fetches)

- **`#9` (`import-jev-decisions`)**:
  - Bookmark: `https://x.com/MaziyarPanahi/status/2118418069920088298`
  - Primary dataset URL: explicitly recorded as `dataset_url_located: false` in the built-in contract fixture (URL was not located in the 2026-11-17 sweep); unpinned network downloads are strictly forbidden.
  - Related issues: `#1` (cohort import lineage/SHA-256), `#4` (equivalence/split closure), `#3` (cost accounting).
- **`#12` (`import-marin-mochi`)**:
  - Bookmark: `https://x.com/dlwh/status/2122799840057004296`
  - Blog: `https://openathena.ai/blog/marin-mochi-pretraining-checkpoints/`
  - HF repo card: `https://huggingface.co/open-athena/Marin-Mochi-535B-A23B`
  - Tokenizer pin: `marin-community/marin-tokenizer` @ `a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2`
  - License pin: `OpenMDW-1.1`
  - Cohort policy: bounded declared subset (e.g. one snapshot per reported context phase + final `step-393491` / `main`), weights kept out of git, default-off local fetch, never overwrite previous checkout, authors' missing/withdrawn benchmarks never imported as lab scores.
- **`#13` (`compare-tagging-passes`)**:
  - Reviewed data-lab tree: `b669405fa4bb0582963de8e1340c53bf5f67707d`
  - X posts (author claims only, non-gating):
    - `https://x.com/zachlieberman/status/2124175861632909619`
    - `https://x.com/zachlieberman/status/2123798766218006875`
    - `https://x.com/zachlieberman/status/2115223648839631046`
  - Strictly separate from `#14` (SSR) and `#9` (Jev); zero X/Instagram scraping, zero paid Anthropic/Apify calls, zero SigLIP 2 visual search.
- **`#14` (`qualify-ssr`)**:
  - Paper: `https://arxiv.org/abs/2510.08338v3`
  - Write-up: `https://www.pymc-labs.com/blog-posts/AI-based-Customer-Research`
  - Package pin: `pymc-labs/semantic-similarity-rating` @ `86dcd2597c7824e4fd6546b884c5500c43a4b022` (`v1.1.0`)
  - X posts (paraphrased commentary, non-gating): `https://x.com/politicalmath/status/2124117909702107331`, `https://x.com/HowToPrompt__/status/2124040349068964215`
  - Recorded anomalies: `LICENSE` file is `Apache-2.0` while `README.md` and `pyproject.toml` claim `MIT`; `__init__.py` reports `1.0.0` vs tag `v1.1.0`; default embedder is `sentence-transformers/all-MiniLM-L6-v2` rather than the paper's `text-embedding-3-small`.

## Key invariants across `#9`, `#12`, `#13`, `#14`

1. **Exact integer arithmetic, zero floats, zero host-path leaks**: All rates, similarities, PMF probabilities (sum = `10_000` bps via deterministic largest-remainder rounding), expected Likert scores (`1000..=5000` milli-Likert), total variation distances (bps), and amortized costs (`x1000`) use deterministic integer arithmetic (`u64`/`u128`/`i64`), `BTreeMap`/`BTreeSet`, and contain zero host filesystem paths or clocks.
2. **`unknown != 0` and definite budget overflow precedence**: Across all four modules, missing/stub costs remain `None` (never coerced to 0), and whenever the known-cost floor already exceeds a declared budget ceiling, `inconclusive_budget_exceeded` takes strict precedence over `inconclusive_incomplete_cost`.
3. **Exact evaluated-set gating on paired deltas**: Paired arm comparisons (`#13` two-stage vs first-pass; `#14` optional second-embedder vs primary) compute common-set paired deltas and gate headline unqualified deltas (`None` / `unqualified_comparison_allowed = false`) whenever evaluated item sets differ or are empty.
4. **Fail-closed split isolation & cryptographic lineage**: `#9` verifies every row's SHA-256 payload and sample manifest digest and runs undirected transitive closure across `decision_id`, `session_id`, `parent_decision_id`, and `content_sha256`; `#12` verifies monotonic step lineage and isolates probes against known leaked benchmark digests; `#13` verifies SHA-256 item hashes and rejects any gold-label or item leakage into rule-author or adapter inputs; `#14` rejects any attempt to make SSR gating, replace independent task checkers, invoke commercial APIs, or reproduce the private 57-survey human panel.
