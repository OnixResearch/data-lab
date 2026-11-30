# Lexical-Leakage Forensic Audit (`GPU-HW-44`) & 0%-Overlap Alive2 CEGIS DEV Corpus Pipeline (`GPU-HW-46B`)

- **Date:** 2026-11-30
- **Source Commits & Artifacts (`OnixResearch/noble-lang`):**
  - `f195bcd9`, `9b6a8d76` (`GPU-HW-44A/B`): `crossover-corpus-100.json` (`sha256: f26b61bc...`), `hw44-heldout-paraphrased-50.json` (`sha256: 13b2e7c2...`), `hw44-dominance-receipt.json`
  - `c00d3130` (`GPU-HW-46B`): `generate-hw46-dev-corpus.mjs`, `hw46-dev-corpus-300.json` (`sha256: a9074df8...`)

---

## 1. Forensic Lesson: Verbatim Lexical Leakage Can Make a `0.01 ms` Regex Beat a Frontier LLM

During `GPU-HW-43`, an LLM flat symbol prior (`gpt-6.2-astra`, `Arm 3b`) doubled verified synthesis coverage over unguided search (`22/100 → 44/100`, `p = 4.77 × 10⁻⁷`). Independent reviews by `claude-fable-5-2` and `gpt-6.2-astra` flagged an uncontrolled confound: **verbatim lexical leakage in `spec_english`**.

A mechanical lexical-leakage audit (`validate-hw44-corpus.mjs`) quantified the exact exposure:

| Corpus | Constants Verbatim | Ops Verbatim | Combined Verbatim | Specs Containing Digits |
| --- | ---: | ---: | ---: | ---: |
| `crossover-corpus-100.json` (`spec_english`) | `215/216` (**`99.5%`**) | `333/364` (**`91.5%`**) | `548/580` (**`94.5%`**) | `100/100` (**`100.0%`**) |
| `hw44-heldout-paraphrased-50.json` (`spec_english_paraphrase`) | `0/129` (**`0.0%`**) | `0/170` (**`0.0%`**) | `0/299` (**`0.0%`**) | `0/50` (**`0.0%`**) |

When evaluated under an equal `120 s` total wall-clock budget in `GPU-HW-44` (`hw44-dominance-receipt.json`):
- **Split A (`94.5%` verbatim leakage):** A `0.01 ms` zero-LLM regex prior (`Arm K`) **beat** `gpt-6.2-astra` flat weights (**`43/100` vs. `37/100`**, with `42/100` solved in `<2 s`).
- **Split B (`0.0%` verbatim leakage, 10 held-out semantic families):** `Arm K` dropped to **`19/50 (38%)`**, while `Arm 3b` rose to **`29/50 (58%)`** (`family_id`-clustered `+20 pp`, 95% CI `[+10 pp, +30 pp]`).

### Mandatory `data-lab` Hygiene Rules Derived from This Finding
1. **Always audit verbatim token & numeral leakage** on any synthetic `(spec, program)` dataset before claiming neural semantic reasoning.
2. **Always include a cheap lexical/TF-IDF baseline (`Arm K`)** alongside neural priors.
3. **Never synthesize train and eval paraphrases with the same rigid template or model family:** Separate semantic families *before* generating natural-language prose, and report family-clustered CIs rather than i.i.d. Wilson intervals.
4. **Finite test suites leak subtle bugs (`34` spurious test-passing candidates in `HW-44`):** Never accept synthetic training labels solely on unit-test pass — require formal equivalence (`Alive2 v21.0 SOUND`) + native bit-exact execution.

---

## 2. Reusable 0%-Overlap Verified DEV + CEGIS Repair Pipeline (`GPU-HW-46B`)

`generate-hw46-dev-corpus.mjs` implements a verified synthetic training corpus pipeline producing `hw46-dev-corpus-300.json` (`dev_corpus_sha256: a9074df8d5719871fe46755663209bc701c1188f019eb5d840e9b238a96c5ef9`):

- **Stratification (300 tasks = 6 tiers × 50):** T1 (`1–2` ops) through T5 (`9–12` ops) plus **T6 (`13–20` ops, `5–8` peak live variables, `9–22` max def-use distance)** to stress long-horizon variable binding recall. `76/250 (30.4%)` of T2–T6 tasks contain structured `if/yield` with both branches covered.
- **Mechanical 0%-Overlap Gate:** Every generated DEV function is rejected if its 32-vector per-arity behavioral signature OR canonical `alpha_normalized_blake3` collides with any task in `crossover-corpus-100.json` (`0/100`), `hw44-heldout-paraphrased-50.json` (`0/50`), or earlier DEV tasks (`0/300`).
- **100% Formal + Native Verification:** `300/300` pass `noble-gpu-lower` + LLVM 21 `opt -passes=default<O3>` + **Alive2 v21.0 SOUND** + `llc -O2` + `clang -O2` **`3,600/3,600` native x86_64 bit-exact**.
- **Authentic Alive2 CEGIS Repair Traces (`100` examples):** Controlled single-op (`56`) and single-constant (`44`) mutations are run through real `alive-tv` to capture authentic `Example: / Source value: / Target value:` counterexamples (cross-checked by exact 64-bit evaluation), yielding `400` verified SFT training items (`300` direct with natural `ret` + `100` counterexample-repair traces).
