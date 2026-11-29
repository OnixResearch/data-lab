# Retained evidence: CPU Egglog `M = 3` Semantic Augmentation & Structural Parity-Split Hygiene

Bounded deterministic artifact set upstreaming `OnixResearch/rsi-lab` Wave E2 (Datalog-guarded Egglog `M = 3` equivalent-program augmentation + precedence-aware natural-syntax pretty-printer) and Wave Z7/Z8 (structural even-DEV / odd-OOD parity-split disjointness & fair structured few-shot baseline hygiene validator) without external crate dependencies (`Cargo.toml`, `Cargo.lock`, `flake.nix`, and `flake.lock` untouched; `#![forbid(unsafe_code)]`; strictly default-off `--enable-experiment`).

## Published artifact set

- **`egglog-augment-and-parity-audit/`**: Output of `data-lab egglog-augment-and-parity-audit --enable-experiment --out <dir>`:
  - `overall_verdict = "pass_all_equiv_and_hygiene_clean"`, `default_off_enforced = true`, `gpu_calls = 0`, `teacher_calls = 0`, `optimizer_updates = 0`.
  - **Track 1 (CPU Egglog `M = 3` Equivalent-Program Augmentation, Precedence-Aware Natural Syntax):**
    - `12/12` (`3/3` across all 4 seeds including loop program `seed-loop-ledger`) verified distinct equivalent forms.
    - `228/228` (`100%`) VM equivalence checks passed across public + deterministic stress vectors.
    - Precedence-aware natural syntax vs Wave E2 fully-parenthesized baseline: parentheses reduced **`-79.26%`** (`34` vs `164`), lexical tokens reduced **`-22.10%`** (`458` vs `588`).
  - **Track 1B (Datalog Soundness Guard vs Unsound Rewrite Ablation):**
    - Guarded mode preserved `100%` VM equivalence across all seeds (`19/19` each).
    - Unguarded integer-division reassociation ablation failed on `seed-tariff-clamp` (`2/19`, `17` silent corruptions caught) and `seed-reserve-discount` (`4/19`, `15` silent corruptions caught) — `32` silent semantic corruptions caught total.
  - **Track 2 (Structural Parity-Split OOD Disjointness & Fair Few-Shot Hygiene):**
    - `verdict = "pass_fail_closed_clean"` across `dev_even = 8` and `ood_eval_odd = 8`, `0` parity mismatches, `0` tuple/policy/content-SHA-256/exemplar overlaps, and all 5 required control arms (`solo_no_comm`, `placebo`, `counterfactual_swap`, `zero_shot_text`, `structured_few_shot_text >= 2` disjoint examples) present.
    - Integration tests (`tests/egglog_augment.rs`) verify fail-closed rejection on parity leaks, cross-split overlaps, missing structured few-shot text baselines, and exemplar-to-eval leaks.

## Verification

- `cargo fmt --all -- --check`: exit 0
- `cargo clippy --all-targets --locked -- -D warnings`: verified clean
- `cargo test --locked`: 93 passed, 0 failed (`6` new `tests/egglog_augment.rs` + `1` new `tests/cli.rs` + all `86` prior tests)
- 2-run byte-identical repeatability verified (`diff -ru` clean); external `--input` round-trip verified; zero host-local paths or IPs in emitted artifacts.
- Exact source, test, and artifact SHA-256 digests are recorded in [manifest.json](manifest.json). Empty `COMPLETE` markers confirm artifact publication only.
