# Budgeted curation requirements

## Requirement: common bounded input

The runner SHALL validate finite record/string/cost/budget bounds and unique record IDs before selection or publication. Both policies SHALL receive the same authored input and common eligibility rules.

### Scenario: malformed corpus

Given duplicate record IDs, invalid fields or out-of-bound counts/costs, when a comparison is requested, it returns an explicit error before producing output.

## Requirement: transitive split isolation

The runner SHALL compute connected components under equal family or content keys across all rows. A validation/test row SHALL remain held out; every training row in its component SHALL be quarantined before cost filtering or deduplication.

### Scenario: indirect held-out relation

Given a training row sharing content with a second row that shares a family with a third row connected to held-out content, when the corpus is gated, no training row in the connected component is eligible regardless of row order or cost availability.

## Requirement: explicit cost and duplicate accounting

Unknown-cost safe training rows SHALL be excluded without treating absence as zero. Canonical representatives SHALL be the first remaining known-cost training rows per content key. All copies SHALL remain represented with their primary reason and canonical link when applicable.

### Scenario: earlier unknown-cost copy

Given an unknown-cost copy before a known-cost training row with the same content key in a safe component, when canonicalization runs, the unknown record cannot block the known-cost representative.

### Scenario: zero budget

Given a zero budget and a mix of explicit zero, positive and unknown costs, when a policy runs, only explicit zero-cost eligible rows can be selected. The finite record bound still guarantees termination.

## Requirement: complete population and truthful metrics

Selected and excluded counts SHALL partition every input record. Selected cost SHALL not exceed the shared budget. Coverage SHALL expose selected/eligible domain counts, without claiming model quality or transferable improvement.

### Scenario: balanced authored fixture

Given the frozen 14-record fixture, when both policies run, each selects three records for six units while input-order covers one of three eligible domains and domain-balanced covers three. These are curation observations only.

## Requirement: reproducible publication

The CLI SHALL require a new output directory with an existing parent, write inputs/results/summary, then create an empty completion marker. Existing runs SHALL remain unchanged.

### Scenario: repeated run

Given the same supported build and authored fixture, when two fresh runs complete, their artifact bytes agree. An absent completion marker identifies an incomplete publication, without making a claim about learner success.
