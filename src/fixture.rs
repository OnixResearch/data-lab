//! Authored fixture; identities and labeling units are supplied development data.

use crate::{Record, Scenario, Split};

pub fn curation() -> Scenario {
    let mut records: Vec<_> = (1..=6)
        .map(|n| Record {
            id: format!("algebra-{n}"),
            domain: "algebra".into(),
            family: format!("algebra-family-{n}"),
            content_key: format!("algebra-content-{n}"),
            split: Split::Train,
            label_cost_units: Some(2),
        })
        .collect();
    for (id, domain, family, content, split, cost) in [
        (
            "code-1",
            "code",
            "code-family-1",
            "code-content-1",
            Split::Train,
            Some(2),
        ),
        (
            "planning-1",
            "planning",
            "planning-family-1",
            "planning-content-1",
            Split::Train,
            Some(2),
        ),
        (
            "algebra-copy",
            "algebra",
            "algebra-family-1",
            "algebra-content-1",
            Split::Train,
            Some(2),
        ),
        (
            "code-unknown",
            "code",
            "code-family-2",
            "code-content-2",
            Split::Train,
            None,
        ),
        (
            "validation-descendant",
            "algebra",
            "validation-family",
            "derived-content",
            Split::Train,
            Some(2),
        ),
        (
            "validation-source",
            "algebra",
            "validation-family",
            "validation-content",
            Split::Validation,
            Some(2),
        ),
        (
            "test-source",
            "planning",
            "test-family",
            "test-content",
            Split::Test,
            None,
        ),
        (
            "test-copy",
            "planning",
            "renamed-test-family",
            "test-content",
            Split::Train,
            Some(2),
        ),
    ] {
        records.push(Record {
            id: id.into(),
            domain: domain.into(),
            family: family.into(),
            content_key: content.into(),
            split,
            label_cost_units: cost,
        });
    }
    Scenario {
        id: "curation-budget-v1".into(),
        budget_units: 6,
        records,
    }
}
