# Seed budgeted curation comparison

## Why

A selected corpus can look larger or more balanced while hiding duplicated experience, held-out lineage or unknown labeling costs. A bounded inspectable comparison establishes the accounting mechanics needed before curation can be connected to learner outcomes.

## Change

Add a dependency-free Rust core that validates a finite authored corpus, quarantines transitive split-related components, preserves duplicate and unknown-cost rows, and compares two selection policies under the same budget. Add a fresh-directory CLI, invariant/failure tests, pinned tooling and source-grounded documentation.

## Scope

Only authored metadata and labeling units are implemented. There is no external corpus, semantic equivalence detector, learner training, model execution, physical-cost measurement, transfer result or production acceptance authority.
