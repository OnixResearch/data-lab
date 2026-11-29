# Data Lab Egglog M=3 Equivalent-Program Augmentation & Parity-Split Hygiene Report

Scenario `rsi-lab-wave-e2-z7-z8-egglog-augment-and-parity-v1` | Overall verdict: `pass_all_equiv_and_hygiene_clean` | Default-off enforced: `true` | GPU calls: `0` | Teacher calls: `0` | Optimizer updates: `0`.

## Track 1: CPU Egglog M=3 Semantic Augmentation (Precedence-Aware Natural Syntax)

- Verified distinct forms: `12/12`
- VM equivalence checks passed: `228/228` (`100%` target)
- Parentheses (natural vs fully-parenthesized): `34` vs `164` (`-79.26%`)
- Lexical tokens (natural vs fully-parenthesized): `458` vs `588` (`-22.10%`)

| Seed | Family | E-Classes / E-Nodes | Verified Forms | Parens (Nat / Full) | Tokens (Nat / Full) |
| --- | --- | --- | --- | --- | --- |
| `seed-tariff-clamp` | `piecewise_tariff_clamp` | 15 / 24 | 3/3 | 6 / 48 | 131 / 173 |
| `seed-reserve-discount` | `discount_reserve_cap` | 10 / 14 | 3/3 | 4 / 30 | 70 / 96 |
| `seed-dispatch-quota` | `tiered_dispatch_quota` | 16 / 28 | 3/3 | 16 / 38 | 121 / 143 |
| `seed-loop-ledger` | `looped_batch_ledger` | 54 / 81 | 3/3 | 8 / 48 | 136 / 176 |

## Track 1B: Datalog Soundness Guard vs Unsound Rewrite Ablation

| Seed | Guarded VM Pass | Unguarded VM Pass | Silent Semantic Corruptions Caught |
| --- | --- | --- | --- |
| `seed-tariff-clamp` | 19/19 | 2/19 | 17 |
| `seed-reserve-discount` | 19/19 | 4/19 | 15 |
| `seed-dispatch-quota` | 19/19 | 19/19 | 0 |
| `seed-loop-ledger` | 19/19 | 19/19 | 0 |

## Track 2: Structural Parity-Split OOD Disjointness & Fair Few-Shot Hygiene

- Cohort `wave-z7-z8-odd-parity-lockbox-hygiene-v1` | Verdict: `pass_fail_closed_clean` | Passed: `true`
- Population: `dev_even = 8`, `ood_eval_odd = 8`, `parity_mismatches = 0`
- Cross-split overlaps: `tuples = 0`, `policy_ids = 0`, `content_sha256 = 0`, `exemplar_to_eval = 0`
- Required controls: `solo = true`, `placebo = true`, `cf_swap = true`, `zero_shot_text = true`, `structured_few_shot_text = true`
