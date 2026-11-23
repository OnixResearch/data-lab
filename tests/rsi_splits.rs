use std::collections::BTreeSet;

use data_lab::fixture;
use data_lab::json::parse_json;
use data_lab::rsi_splits::{
    audit_rsi_splits, parse_rsi_split_manifest_json, rsi_split_manifest_json,
    validate_rsi_split_manifest, ContentKeyKind, RsiSplit, RsiSplitManifest, RsiSplitRow,
    SplitDisposition, SplitRowCost,
};

fn check_split_accounting(
    manifest: &RsiSplitManifest,
    result: &data_lab::rsi_splits::RsiSplitAuditResult,
) {
    let p = &result.population;
    assert_eq!(p.total, manifest.rows.len());
    assert_eq!(
        p.total,
        p.train_total + p.held_out_val + p.held_out_lockbox + p.excluded_prior
    );
    assert_eq!(
        p.quarantined_total,
        p.exact_id_collision + p.content_key_leak + p.lineage_component_leak
    );
    assert_eq!(
        p.train_total,
        p.quarantined_total + p.unknown_cost + p.duplicate + p.eligible
    );
    assert_eq!(result.rows.len(), manifest.rows.len());
    assert_eq!(
        result.key_classification.administrative_content_key_rows
            + result
                .key_classification
                .cryptographic_hash_content_key_rows,
        p.total
    );

    let mut eligible_scenarios = BTreeSet::new();
    let mut eligible_contents = BTreeSet::new();
    for (row_res, input) in result.rows.iter().zip(&manifest.rows) {
        assert_eq!(&row_res.row, input);
        if row_res.disposition == SplitDisposition::Eligible {
            assert_eq!(input.split, RsiSplit::Train);
            assert!(input.costs.is_complete());
            assert!(row_res.tainted_by_splits.is_empty());
            assert!(eligible_scenarios.insert(input.scenario_id.as_str()));
            assert!(eligible_contents.insert(input.content_key.as_str()));

            // Independently walk transitive closure over (scenario_id, seed, content_key, lineage_group).
            let mut connected: BTreeSet<&str> = BTreeSet::from([input.row_id.as_str()]);
            loop {
                let old = connected.clone();
                for a in &manifest.rows {
                    if !old.contains(a.row_id.as_str()) {
                        continue;
                    }
                    for b in &manifest.rows {
                        let linked = a.scenario_id == b.scenario_id
                            || a.seed == b.seed
                            || a.content_key == b.content_key
                            || (a.lineage_group.is_some() && a.lineage_group == b.lineage_group);
                        if linked {
                            connected.insert(b.row_id.as_str());
                        }
                    }
                }
                if connected == old {
                    break;
                }
            }
            assert!(
                !manifest
                    .rows
                    .iter()
                    .any(|r| connected.contains(r.row_id.as_str()) && r.split.is_protected()),
                "eligible row {} transitively reaches a protected row",
                input.row_id
            );
        }
        if row_res.disposition == SplitDisposition::Duplicate {
            let canonical_id = row_res.duplicate_of.as_deref().unwrap();
            let canonical = result
                .rows
                .iter()
                .find(|r| r.row.row_id == canonical_id)
                .unwrap();
            assert_eq!(canonical.disposition, SplitDisposition::Eligible);
            assert!(
                canonical.row.scenario_id == input.scenario_id
                    || canonical.row.content_key == input.content_key
            );
        }
    }
}

#[test]
fn beyond_rules_r1_manifest_enforces_complete_accounting_and_adversarial_quarantine() {
    let manifest = fixture::rsi_splits_beyond_rules_r1();
    let result = audit_rsi_splits(&manifest).unwrap();
    check_split_accounting(&manifest, &result);

    let p = &result.population;
    assert_eq!(p.total, 25);
    assert_eq!(p.train_total, 13);
    assert_eq!(p.held_out_val, 4);
    assert_eq!(p.held_out_lockbox, 4);
    assert_eq!(p.excluded_prior, 4);
    assert_eq!(p.exact_id_collision, 1);
    assert_eq!(p.content_key_leak, 2);
    assert_eq!(p.lineage_component_leak, 2);
    assert_eq!(p.quarantined_total, 5);
    assert_eq!(p.unknown_cost, 1);
    assert_eq!(p.duplicate, 1);
    assert_eq!(p.eligible, 6);

    let by_id = |id: &str| result.rows.iter().find(|r| r.row.row_id == id).unwrap();
    assert_eq!(
        by_id("adv-train-exact-id-collision").disposition,
        SplitDisposition::ExactIdCollision
    );
    assert_eq!(
        by_id("adv-train-direct-content-leak").disposition,
        SplitDisposition::ContentKeyLeak
    );
    assert_eq!(
        by_id("adv-train-2hop-bridge").disposition,
        SplitDisposition::ContentKeyLeak
    );
    let leaf = by_id("adv-train-2hop-leaf");
    assert_eq!(leaf.disposition, SplitDisposition::LineageComponentLeak);
    assert_eq!(leaf.tainted_by_splits, vec![RsiSplit::Lockbox]);
    assert_eq!(leaf.leak_channels, vec!["transitive_component"]);
    assert_eq!(
        leaf.component_id,
        by_id("adv-train-2hop-bridge").component_id
    );
    assert_eq!(leaf.component_id, by_id("lockbox-row-c1").component_id);

    let seed_leak = by_id("adv-train-seed-leak");
    assert_eq!(
        seed_leak.disposition,
        SplitDisposition::LineageComponentLeak
    );
    assert_eq!(seed_leak.tainted_by_splits, vec![RsiSplit::Val]);
    assert_eq!(seed_leak.leak_channels, vec!["seed"]);

    // Earlier unknown-cost copy does not block later known-cost representative.
    assert_eq!(
        by_id("adv-train-unknown-cost").disposition,
        SplitDisposition::UnknownCost
    );
    assert_eq!(
        by_id("r1-train-row-05").disposition,
        SplitDisposition::Eligible
    );

    // Explicit zero cost is distinct from unknown cost and remains eligible.
    let zero_row = by_id("adv-train-zero-cost");
    assert_eq!(zero_row.disposition, SplitDisposition::Eligible);
    assert_eq!(zero_row.exact_total_cost_units, Some(0));
    assert_eq!(result.cost_summary.eligible_explicit_zero_cost_rows, 1);

    // Unknown cost across all training rows is never coerced to zero.
    assert_eq!(result.cost_summary.all_train_exact_total_units, None);
    assert_eq!(result.cost_summary.train_rows_with_any_unknown_cost, 1);

    // Duplicate points to canonical eligible row.
    let dup = by_id("adv-train-duplicate");
    assert_eq!(dup.disposition, SplitDisposition::Duplicate);
    assert_eq!(dup.duplicate_of.as_deref(), Some("r1-train-row-01"));

    // Administrative vs cryptographic key classification is explicit.
    assert_eq!(
        result
            .key_classification
            .cryptographic_hash_content_key_rows,
        8
    );
    assert_eq!(
        result.key_classification.administrative_content_key_rows,
        17
    );
}

#[test]
fn primary_reason_precedence_and_three_hop_chain_independent_of_row_order() {
    let known = SplitRowCost {
        generation_units: Some(1),
        labeling_units: Some(1),
        filtering_units: Some(1),
    };
    let manifest = RsiSplitManifest {
        manifest_id: "precedence-and-3hop".into(),
        source_repo: "OnixResearch/rsi-lab".into(),
        source_revision: "8948b339cef809ab329aa8d6fe97968ffa9f9678".into(),
        campaign_id: "beyond-rules-20261122".into(),
        cost_basis: "authored_units".into(),
        rows: vec![
            // Has BOTH exact scenario_id collision, direct content_key leak, AND unknown cost.
            RsiSplitRow {
                row_id: "t-multi-fault".into(),
                scenario_id: "shared-scn-id".into(),
                pool_label: "train".into(),
                split: RsiSplit::Train,
                family: "nontrivial_local_vs_remote".into(),
                seed: 10,
                content_key: "shared-content".into(),
                content_key_kind: ContentKeyKind::AdministrativeMetadata,
                lineage_group: None,
                costs: SplitRowCost {
                    generation_units: None,
                    labeling_units: None,
                    filtering_units: None,
                },
            },
            // 3-hop chain: hop1 -seed-> hop2 -content-> hop3 -lineage-> lockbox-end
            RsiSplitRow {
                row_id: "hop-1".into(),
                scenario_id: "scn-hop-1".into(),
                pool_label: "train".into(),
                split: RsiSplit::Train,
                family: "nontrivial_local_vs_remote".into(),
                seed: 700,
                content_key: "ck-hop-1".into(),
                content_key_kind: ContentKeyKind::AdministrativeMetadata,
                lineage_group: None,
                costs: known.clone(),
            },
            RsiSplitRow {
                row_id: "hop-2".into(),
                scenario_id: "scn-hop-2".into(),
                pool_label: "train".into(),
                split: RsiSplit::Train,
                family: "nontrivial_local_vs_remote".into(),
                seed: 700,
                content_key: "ck-bridge-23".into(),
                content_key_kind: ContentKeyKind::AdministrativeMetadata,
                lineage_group: None,
                costs: known.clone(),
            },
            RsiSplitRow {
                row_id: "hop-3".into(),
                scenario_id: "scn-hop-3".into(),
                pool_label: "train".into(),
                split: RsiSplit::Train,
                family: "nontrivial_local_vs_remote".into(),
                seed: 701,
                content_key: "ck-bridge-23".into(),
                content_key_kind: ContentKeyKind::AdministrativeMetadata,
                lineage_group: Some("lin-chain".into()),
                costs: known.clone(),
            },
            // Same family, completely disjoint links -> must stay eligible!
            RsiSplitRow {
                row_id: "clean-same-family".into(),
                scenario_id: "scn-clean".into(),
                pool_label: "train".into(),
                split: RsiSplit::Train,
                family: "nontrivial_local_vs_remote".into(),
                seed: 999,
                content_key: "ck-clean".into(),
                content_key_kind: ContentKeyKind::AdministrativeMetadata,
                lineage_group: None,
                costs: known.clone(),
            },
            RsiSplitRow {
                row_id: "val-anchor".into(),
                scenario_id: "shared-scn-id".into(),
                pool_label: "val".into(),
                split: RsiSplit::Val,
                family: "nontrivial_local_vs_remote".into(),
                seed: 20,
                content_key: "shared-content".into(),
                content_key_kind: ContentKeyKind::AdministrativeMetadata,
                lineage_group: None,
                costs: known.clone(),
            },
            RsiSplitRow {
                row_id: "lockbox-end".into(),
                scenario_id: "scn-lockbox-end".into(),
                pool_label: "lockbox".into(),
                split: RsiSplit::Lockbox,
                family: "nontrivial_local_vs_remote".into(),
                seed: 800,
                content_key: "ck-lockbox-end".into(),
                content_key_kind: ContentKeyKind::AdministrativeMetadata,
                lineage_group: Some("lin-chain".into()),
                costs: known,
            },
        ],
    };

    let result = audit_rsi_splits(&manifest).unwrap();
    check_split_accounting(&manifest, &result);

    let disp = |id: &str| {
        result
            .rows
            .iter()
            .find(|r| r.row.row_id == id)
            .unwrap()
            .disposition
    };
    assert_eq!(disp("t-multi-fault"), SplitDisposition::ExactIdCollision);
    assert_eq!(disp("hop-1"), SplitDisposition::LineageComponentLeak);
    assert_eq!(disp("hop-2"), SplitDisposition::LineageComponentLeak);
    assert_eq!(disp("hop-3"), SplitDisposition::LineageComponentLeak);
    assert_eq!(disp("clean-same-family"), SplitDisposition::Eligible);
}

#[test]
fn held_out_costs_family_and_pool_labels_never_affect_training_eligibility() {
    let base = fixture::rsi_splits_beyond_rules_r1();
    let baseline = audit_rsi_splits(&base).unwrap();

    let mut mutated = base.clone();
    for row in mutated.rows.iter_mut().filter(|r| r.split.is_protected()) {
        row.family = "mutated-holdout-family".into();
        row.pool_label = "mutated-pool".into();
        row.costs = SplitRowCost {
            generation_units: Some(0),
            labeling_units: Some(999),
            filtering_units: None,
        };
    }
    let after = audit_rsi_splits(&mutated).unwrap();
    let eligible_ids = |res: &data_lab::rsi_splits::RsiSplitAuditResult| {
        res.rows
            .iter()
            .filter(|r| r.disposition == SplitDisposition::Eligible)
            .map(|r| r.row.row_id.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(eligible_ids(&baseline), eligible_ids(&after));
}

#[test]
fn json_round_trip_and_strict_parser_and_validator_rejections() {
    let manifest = fixture::rsi_splits_beyond_rules_r1();
    let serialized = rsi_split_manifest_json(&manifest);
    let reparsed = parse_rsi_split_manifest_json(&serialized).unwrap();
    assert_eq!(manifest, reparsed);

    // Malformed cryptographic hash rejected.
    let mut bad = manifest.clone();
    bad.rows[0].content_key_kind = ContentKeyKind::CryptographicHash;
    bad.rows[0].content_key = "not-a-64-hex-sha256".into();
    assert!(validate_rsi_split_manifest(&bad).is_err());

    // Uppercase hex rejected for canonical SHA-256.
    bad.rows[0].content_key = "A".repeat(64);
    assert!(validate_rsi_split_manifest(&bad).is_err());

    // Duplicate row_id rejected.
    let mut dup_id = manifest.clone();
    dup_id.rows[1].row_id = dup_id.rows[0].row_id.clone();
    assert!(validate_rsi_split_manifest(&dup_id).is_err());

    // Out-of-bound cost rejected.
    let mut big_cost = manifest.clone();
    big_cost.rows[0].costs.generation_units = Some(1_000_001);
    assert!(validate_rsi_split_manifest(&big_cost).is_err());

    // Over-bound row count (>1024) rejected; 768-row full campaign manifest accepted & round-trips.
    let mut full_campaign = manifest.clone();
    full_campaign.rows = (0..768)
        .map(|i| RsiSplitRow {
            row_id: format!("row-{i:04}"),
            scenario_id: format!("scn-{i:04}"),
            pool_label: "r1_train".into(),
            split: if i < 192 {
                RsiSplit::Train
            } else if i < 384 {
                RsiSplit::Val
            } else if i < 576 {
                RsiSplit::Lockbox
            } else {
                RsiSplit::Excluded
            },
            family: "nontrivial_local_vs_remote".into(),
            seed: 282_101_000 + i as u64,
            content_key: format!("ck-{i:04}"),
            content_key_kind: ContentKeyKind::AdministrativeMetadata,
            lineage_group: None,
            costs: SplitRowCost {
                generation_units: Some(1),
                labeling_units: Some(1),
                filtering_units: Some(1),
            },
        })
        .collect();
    let full_json = rsi_split_manifest_json(&full_campaign);
    let reparsed_full = parse_rsi_split_manifest_json(&full_json).unwrap();
    assert_eq!(reparsed_full.rows.len(), 768);
    let full_audit = audit_rsi_splits(&reparsed_full).unwrap();
    assert_eq!(full_audit.population.eligible, 192);
    assert_eq!(full_audit.population.quarantined_total, 0);

    let mut too_many = manifest.clone();
    too_many.rows.resize(1_025, too_many.rows[0].clone());
    assert!(validate_rsi_split_manifest(&too_many).is_err());

    // Strict JSON parser rejects duplicate keys, unknown keys, floats, negatives, deep nesting.
    assert!(parse_json("{\"a\":1,\"a\":2}").is_err());
    assert!(parse_json("{\"a\":-1}").is_err());
    assert!(parse_json("{\"a\":1.5}").is_err());
    assert!(parse_json(&format!("{}{}", "[".repeat(40), "]".repeat(40))).is_err());
    let unknown_field =
        serialized.replace("\"manifest_id\":", "\"extra_field\":1,\"manifest_id\":");
    assert!(parse_rsi_split_manifest_json(&unknown_field).is_err());
}
