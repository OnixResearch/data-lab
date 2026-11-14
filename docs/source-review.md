# Source review

Reviewed 2026-11-14. The files below were read to ground ownership and experiment design. This is source inspection, not an executed owner integration, imported corpus, learner evaluation or audit of the entire repositories.

| Repository / pinned revision | Inspected source | Existing behavior and implication |
| --- | --- | --- |
| RSI Lab `a667d4e89f82a0af880b218bee5380abbc8aaf9e` | [train/data.py](https://github.com/OnixResearch/rsi-lab/blob/a667d4e89f82a0af880b218bee5380abbc8aaf9e/python/src/rwkv_clm_adapter/train/data.py) | Episode-level stable hash splits, explicit split validation, manifest-bound episode files, duplicate episode checks during mixing, and leakage reporting for episode/task/problem/stream-question overlap already exist. Extend comparisons through those contracts instead of introducing a second production data registry. |
| RSI Lab, same revision | [train/selflearn/data.py](https://github.com/OnixResearch/rsi-lab/blob/a667d4e89f82a0af880b218bee5380abbc8aaf9e/python/src/rwkv_clm_adapter/train/selflearn/data.py) | Self-supervised, mined and replay provenance are explicit. Corpus label sources are checked; episode rows are filtered by declared splits after manifest validation. This source owns actual replay-row construction and model-driven distractor mining. The Data Lab seed executes neither. |
| RSI Lab, same revision | [train/recursive_curriculum.py](https://github.com/OnixResearch/rsi-lab/blob/a667d4e89f82a0af880b218bee5380abbc8aaf9e/python/src/rwkv_clm_adapter/train/recursive_curriculum.py) | The inspected partition/admission code binds parent and normalized scenario identity, rejects renamed duplicates across cohorts, admits training experience against known parents and held-out lineage, and requires exact source-bound evaluation cohorts. Curation experiments must preserve these existing gates. A checkpoint or corpus-coverage score cannot substitute for whole-task outcomes. |
| Memory Lab `419922d2dfefd6ad7712ed9d9e81d8639cab7107` | [src/lib.rs](https://github.com/OnixResearch/memory-lab/blob/419922d2dfefd6ad7712ed9d9e81d8639cab7107/src/lib.rs) | Memory adapters receive observed assertion/retraction events and query keys; evaluator-side recomputation supplies answers and transition metrics outside the adapter interface. Data Lab may compare which experiences are retained for learning, while memory semantics and memory-policy scoring remain with their owners. |

The RSI sources inspect manifests and actual learner data. This seed instead has only authored metadata keys and cost units. It does not import or claim compatibility with their schemas. Its transitive closure is a small local reference gate and does not replace RSI's scenario normalization, data splitting, corpus conversion or replay machinery.

## Scaffold provenance

The Rust/Nix/CI scaffold follows the already verified Memory Lab and Systems Lab seed configuration. Root owns its final pins and execution evidence. A declared flake platform is not an executed platform qualification. No production implementation from RSI, Memory Lab, Mneme or Memory IR was copied into this repository.
