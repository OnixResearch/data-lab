use std::collections::BTreeMap;

use data_lab::cost_accounting::{CostMeasurement, CostStatus};
use data_lab::equivalence::{
    check_functorial_migration_invariants, AlgebraicInstance, AlgebraicObject, AlgebraicRow,
    AlgebraicSchema, ForeignKeyEdge, MigrationViolationKind, SchemaMappingFunctor,
};
use data_lab::fixture::ontoaxiom_comparison_v1;
use data_lab::ontoaxiom::{
    compare_ontoaxiom, ontoaxiom_input_json, parse_ontoaxiom_json, AxiomType, OntoAxiomArmKind,
    OntoAxiomArmVerdict, OntoRecordDisposition,
};
use data_lab::sha256::sha256_hex;

#[test]
fn ontoaxiom_fixture_verifies_five_axiom_types_quarantine_costs_and_functorial_checks() {
    let spec = ontoaxiom_comparison_v1();
    let round_tripped = parse_ontoaxiom_json(&ontoaxiom_input_json(&spec)).unwrap();
    assert_eq!(spec, round_tripped);

    let report = compare_ontoaxiom(&spec).unwrap();
    assert_eq!(report.execution_mode, "default_off_contract_fixture");
    assert!(report.default_off_enforced);
    assert!(!report.live_llm_execution_enabled);
    assert!(!report.external_network_fetch_enabled);
    assert!(report.gold_withheld_from_inducer);
    assert!(report.author_claims_non_gating);
    assert!(report.split_isolation_verified);

    // Cohort conservation: 27 = 4 train_admitted + 1 quarantined + 1 unknown_cost + 1 duplicate + 20 held_out_eval.
    let cc = &report.cohort_conservation;
    assert_eq!(cc.total_records, 27);
    assert_eq!(cc.train_admitted, 4);
    assert_eq!(cc.cross_split_quarantined, 1);
    assert_eq!(cc.unknown_cost_excluded, 1);
    assert_eq!(cc.duplicate_excluded, 1);
    assert_eq!(cc.held_out_eval, 20);
    for ty in AxiomType::all() {
        assert_eq!(cc.eval_by_type.get(&ty).copied(), Some(4));
    }

    let leaked = report
        .record_eligibility
        .iter()
        .find(|r| r.axiom_id == "train-leaked-range")
        .unwrap();
    assert_eq!(
        leaked.disposition,
        OntoRecordDisposition::CrossSplitQuarantined
    );
    let unknown = report
        .record_eligibility
        .iter()
        .find(|r| r.axiom_id == "train-unknown-cost")
        .unwrap();
    assert_eq!(
        unknown.disposition,
        OntoRecordDisposition::UnknownCostExcluded
    );
    let dup = report
        .record_eligibility
        .iter()
        .find(|r| r.axiom_id == "train-dup-sub")
        .unwrap();
    assert_eq!(dup.disposition, OntoRecordDisposition::DuplicateExcluded);
    assert_eq!(dup.duplicate_of.as_deref(), Some("train-sub-1"));

    // Arm 0: schema-curated-baseline (TP=5, FP=1, FN=5, TN=9 -> P=8333, R=5000, F1=6250).
    let schema = &report.arms[0];
    assert_eq!(schema.kind, OntoAxiomArmKind::SchemaCuratedBaseline);
    assert_eq!(schema.evaluated_count, 20);
    assert_eq!(
        (schema.tp, schema.fp, schema.fn_count, schema.tn),
        (5, 1, 5, 9)
    );
    assert_eq!(schema.precision_bps, Some(8_333));
    assert_eq!(schema.recall_bps, Some(5_000));
    assert_eq!(schema.f1_bps, Some(6_250));
    assert_eq!(schema.actual_label_units, 20);
    assert_eq!(schema.six_dim_exact_cost_total, Some(60));
    assert_eq!(schema.verdict, OntoAxiomArmVerdict::Baseline);

    // Arm 1: auto-ontology-matched (#6, TP=7, FP=2, FN=3, TN=8 -> P=7777, R=7000, F1=7368, +1118 bps).
    let auto = &report.arms[1];
    assert_eq!(auto.kind, OntoAxiomArmKind::AutoOntology);
    assert_eq!((auto.tp, auto.fp, auto.fn_count, auto.tn), (7, 2, 3, 8));
    assert_eq!(auto.precision_bps, Some(7_777));
    assert_eq!(auto.recall_bps, Some(7_000));
    assert_eq!(auto.f1_bps, Some(7_368));
    assert_eq!(auto.delta_f1_vs_schema_curated_bps, Some(1_118));
    assert_eq!(auto.actual_label_units, 32);
    assert_eq!(auto.six_dim_exact_cost_total, Some(92));
    assert_eq!(auto.verdict, OntoAxiomArmVerdict::Gain);

    // Arm 2: bounded-axiom-induction (#16, TP=9, FP=1, FN=1, TN=9 -> P=9000, R=9000, F1=9000, +2750/+1632 bps).
    let induced = &report.arms[2];
    assert_eq!(induced.kind, OntoAxiomArmKind::BoundedAxiomInduction);
    assert!(induced.induction_active);
    assert_eq!(
        (induced.tp, induced.fp, induced.fn_count, induced.tn),
        (9, 1, 1, 9)
    );
    assert_eq!(induced.precision_bps, Some(9_000));
    assert_eq!(induced.recall_bps, Some(9_000));
    assert_eq!(induced.f1_bps, Some(9_000));
    assert_eq!(induced.delta_f1_vs_schema_curated_bps, Some(2_750));
    assert_eq!(induced.delta_f1_vs_auto_ontology_bps, Some(1_632));
    assert_eq!(induced.actual_label_units, 40);
    assert_eq!(induced.six_dim_exact_cost_total, Some(120));
    assert_eq!(induced.per_axiom_type.len(), 5);
    assert_eq!(induced.verdict, OntoAxiomArmVerdict::Gain);

    // Arm 3: unavailable-external-llm -> cleanly separated as UnavailableExternalRuntime.
    let unavail = &report.arms[3];
    assert_eq!(unavail.kind, OntoAxiomArmKind::UnavailableExternalRuntime);
    assert!(!unavail.runtime_available);
    assert_eq!(unavail.evaluated_count, 0);
    assert_eq!(unavail.unavailable_count, 20);
    assert_eq!(unavail.precision_bps, None);
    assert_eq!(unavail.recall_bps, None);
    assert_eq!(unavail.f1_bps, None);
    assert_eq!(unavail.six_dim_unknown_dimensions, 3);
    assert!(!unavail.all_costs_complete);
    assert_eq!(
        unavail.verdict,
        OntoAxiomArmVerdict::UnavailableExternalRuntime
    );

    // Functorial migration & negative controls.
    assert!(report.functorial_migration.lossless);
    assert!(report.functorial_migration.round_trip_unit_isomorphism);
    assert!(report.functorial_migration.lineage_equivalence_preserved);
    assert!(report.negative_controls.default_off_runtime_check_passed);
    assert!(report.negative_controls.leakage_quarantine_check_passed);
    assert!(report.negative_controls.lossless_migration_check_passed);
    assert!(report.negative_controls.lossy_orphan_migration_caught);
    assert!(report.negative_controls.unavailable_runtime_separated);
}

#[test]
fn ontoaxiom_enforces_default_off_sha_integrity_and_budget_precedence() {
    let mut bad_default = ontoaxiom_comparison_v1();
    bad_default.default_off_enforced = false;
    assert!(compare_ontoaxiom(&bad_default).is_err());

    let mut live_llm = ontoaxiom_comparison_v1();
    live_llm.live_llm_execution_enabled = true;
    assert!(compare_ontoaxiom(&live_llm).is_err());

    let mut net_fetch = ontoaxiom_comparison_v1();
    net_fetch.external_network_fetch_enabled = true;
    assert!(compare_ontoaxiom(&net_fetch).is_err());

    let mut gold_exposed = ontoaxiom_comparison_v1();
    gold_exposed.gold_withheld_from_inducer = false;
    assert!(compare_ontoaxiom(&gold_exposed).is_err());

    let mut tampered = ontoaxiom_comparison_v1();
    tampered.records[0].statement = "tampered statement".into();
    assert!(compare_ontoaxiom(&tampered).is_err());

    // Opting out of bounded axiom induction yields 0 evaluated, 0 charged label units, DefaultOffInactive.
    let mut opt_out = ontoaxiom_comparison_v1();
    opt_out.arms[2].induction_opt_in = false;
    let opt_out_report = compare_ontoaxiom(&opt_out).unwrap();
    assert!(!opt_out_report.arms[2].induction_active);
    assert_eq!(opt_out_report.arms[2].evaluated_count, 0);
    assert_eq!(opt_out_report.arms[2].actual_label_units, 0);
    assert_eq!(
        opt_out_report.arms[2].verdict,
        OntoAxiomArmVerdict::DefaultOffInactive
    );

    // Definite budget overflow precedes inconclusive_incomplete_cost (unknown != 0).
    let mut overflow_unknown = ontoaxiom_comparison_v1();
    overflow_unknown.budgets.matched_label_budget_units = 30; // arm 2 uses 40
    overflow_unknown.arms[2].costs.training = CostMeasurement {
        amount: None,
        status: CostStatus::Unknown,
        unit: "authored_units".into(),
        attribution: "unknown_training".into(),
    };
    let over_report = compare_ontoaxiom(&overflow_unknown).unwrap();
    assert!(!over_report.arms[2].all_costs_complete);
    assert!(over_report.arms[2].definite_budget_exceeded);
    assert_eq!(
        over_report.arms[2].verdict,
        OntoAxiomArmVerdict::InconclusiveBudgetExceeded
    );

    // Incomplete cost without definite overflow -> InconclusiveIncompleteCost.
    let mut incomplete = ontoaxiom_comparison_v1();
    incomplete.arms[2].costs.training = CostMeasurement {
        amount: None,
        status: CostStatus::Unknown,
        unit: "authored_units".into(),
        attribution: "unknown_training".into(),
    };
    let inc_report = compare_ontoaxiom(&incomplete).unwrap();
    assert!(!inc_report.arms[2].definite_budget_exceeded);
    assert_eq!(
        inc_report.arms[2].verdict,
        OntoAxiomArmVerdict::InconclusiveIncompleteCost
    );

    // Evaluated-set SHA mismatch gates deltas to None and prevents Gain.
    let mut sha_mismatch = ontoaxiom_comparison_v1();
    sha_mismatch.arms[2].evaluated_set_sha256 = "0".repeat(64);
    let mismatch_report = compare_ontoaxiom(&sha_mismatch).unwrap();
    assert!(!mismatch_report.arms[2].exact_same_eval_set);
    assert_eq!(mismatch_report.arms[2].delta_f1_vs_schema_curated_bps, None);
    assert_eq!(mismatch_report.arms[2].delta_f1_vs_auto_ontology_bps, None);
    assert_eq!(
        mismatch_report.arms[2].verdict,
        OntoAxiomArmVerdict::Inconclusive
    );
}

#[test]
fn functorial_migration_integration_catches_lossy_and_orphan_cohort_evolutions() {
    let v1 = AlgebraicSchema {
        schema_id: "cohort-v1".into(),
        objects: vec![
            AlgebraicObject {
                name: "split_root".into(),
                attributes: vec!["split_name".into()],
                foreign_keys: vec![],
            },
            AlgebraicObject {
                name: "sample".into(),
                attributes: vec!["domain".into()],
                foreign_keys: vec![ForeignKeyEdge {
                    name: "root".into(),
                    target_object: "split_root".into(),
                }],
            },
        ],
        equations: vec![],
    };
    let v2 = AlgebraicSchema {
        schema_id: "cohort-v2".into(),
        objects: vec![
            AlgebraicObject {
                name: "split_root_v2".into(),
                attributes: vec!["split_name".into()],
                foreign_keys: vec![],
            },
            AlgebraicObject {
                name: "sample_v2".into(),
                attributes: vec!["domain".into(), "schema_rev".into()],
                foreign_keys: vec![ForeignKeyEdge {
                    name: "root_v2".into(),
                    target_object: "split_root_v2".into(),
                }],
            },
        ],
        equations: vec![],
    };
    let mapping = SchemaMappingFunctor {
        mapping_id: "int-lossless".into(),
        source_schema: v1,
        target_schema: v2,
        object_map: BTreeMap::from([
            ("split_root".into(), "split_root_v2".into()),
            ("sample".into(), "sample_v2".into()),
        ]),
        morphism_map: BTreeMap::from([("sample.root".into(), "root_v2".into())]),
        attribute_map: BTreeMap::from([
            ("split_root.split_name".into(), "split_name".into()),
            ("sample.domain".into(), "domain".into()),
        ]),
    };
    let good = AlgebraicInstance {
        instance_id: "good".into(),
        schema_id: "cohort-v1".into(),
        rows: vec![
            AlgebraicRow {
                object: "split_root".into(),
                row_key: "r-train".into(),
                lineage_key: "lin-r-train".into(),
                content_sha256: sha256_hex(b"r-train"),
                split: "train".into(),
                attributes: BTreeMap::from([("split_name".into(), "train".into())]),
                foreign_keys: BTreeMap::new(),
            },
            AlgebraicRow {
                object: "sample".into(),
                row_key: "s-1".into(),
                lineage_key: "lin-s-1".into(),
                content_sha256: sha256_hex(b"s-1"),
                split: "train".into(),
                attributes: BTreeMap::from([("domain".into(), "ontology".into())]),
                foreign_keys: BTreeMap::from([("root".into(), "r-train".into())]),
            },
        ],
    };
    let ok_report = check_functorial_migration_invariants(&mapping, &good).unwrap();
    assert!(ok_report.lossless);
    assert!(ok_report.round_trip_unit_isomorphism);
    assert!(ok_report.lineage_equivalence_preserved);

    // Orphan foreign key fails lossless migration.
    let mut bad = good;
    bad.rows[1]
        .foreign_keys
        .insert("root".into(), "r-missing".into());
    let bad_report = check_functorial_migration_invariants(&mapping, &bad).unwrap();
    assert!(!bad_report.lossless);
    assert!(!bad_report.referential_integrity_ok);
    assert!(bad_report
        .violations
        .iter()
        .any(|v| v.kind == MigrationViolationKind::OrphanForeignKey));
}
