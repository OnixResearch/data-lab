//! Imperative shell for arguments, serialization and bounded artifact publication.

use std::env;
use std::fmt::Write as FmtWrite;
use std::fs::{self, OpenOptions};
use std::io::Write as IoWrite;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use data_lab::{compare, fixture, ArmResult, Record, Scenario};

const HELP: &str = "Data Lab: authored corpus-curation comparison\n\nUsage:\n  data-lab benchmark --out NEW_DIRECTORY\n  data-lab --help\n\nThe output directory must not exist; its parent must exist.\nWrites inputs.json, results.json, summary.md, then an empty COMPLETE marker.\nLabeling units are authored estimates; no learner or physical cost is measured.\n";

enum Command {
    Help,
    Benchmark(PathBuf),
}

fn parse(args: &[String]) -> Result<Command, String> {
    match args {
        [arg] if arg == "--help" || arg == "-h" => Ok(Command::Help),
        [command, flag, path]
            if command == "benchmark"
                && flag == "--out"
                && !path.is_empty()
                && !path.starts_with('-') =>
        {
            Ok(Command::Benchmark(PathBuf::from(path)))
        }
        _ => Err("expected `benchmark --out NEW_DIRECTORY` or `--help`".into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args().skip(1).collect();
    let command = match parse(&args) {
        Ok(command) => command,
        Err(error) => {
            eprintln!("{error}\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    match command {
        Command::Help => {
            print!("{HELP}");
            ExitCode::SUCCESS
        }
        Command::Benchmark(path) => match benchmark(&path) {
            Ok(summary) => {
                print!("{summary}");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("data-lab: {error}");
                ExitCode::FAILURE
            }
        },
    }
}

fn benchmark(path: &Path) -> Result<String, String> {
    let scenario = fixture::curation();
    let arms = compare(&scenario)?;
    let inputs = input_json(&scenario);
    let results = results_json(&scenario, &arms);
    let summary = summary_markdown(&scenario, &arms);
    fs::create_dir(path)
        .map_err(|e| format!("cannot create new output directory {}: {e}", path.display()))?;
    for (name, content) in [
        ("inputs.json", inputs.as_str()),
        ("results.json", results.as_str()),
        ("summary.md", summary.as_str()),
    ] {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path.join(name))
            .map_err(|e| format!("incomplete output at {}: {e}", path.display()))?;
        file.write_all(content.as_bytes())
            .map_err(|e| format!("incomplete output at {}: {e}", path.display()))?;
    }
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path.join("COMPLETE"))
        .map_err(|e| format!("incomplete output at {}: {e}", path.display()))?;
    Ok(summary)
}

fn quoted(value: &str) -> String {
    let mut text = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => text.push_str("\\\""),
            '\\' => text.push_str("\\\\"),
            '\n' => text.push_str("\\n"),
            '\r' => text.push_str("\\r"),
            '\t' => text.push_str("\\t"),
            ch if ch <= '\u{1f}' => {
                write!(text, "\\u{:04x}", ch as u32).expect("String write");
            }
            ch => text.push(ch),
        }
    }
    text.push('"');
    text
}

fn optional_number(value: Option<u64>) -> String {
    value.map_or_else(|| "null".into(), |number| number.to_string())
}

fn record_json(record: &Record) -> String {
    format!("{{\"id\":{},\"domain\":{},\"family\":{},\"content_key\":{},\"split\":{},\"label_cost_units\":{}}}",
        quoted(&record.id), quoted(&record.domain), quoted(&record.family), quoted(&record.content_key),
        quoted(record.split.name()), optional_number(record.label_cost_units))
}

fn input_json(scenario: &Scenario) -> String {
    let records: Vec<_> = scenario.records.iter().map(record_json).collect();
    format!("{{\"schema\":\"data-lab.inputs.v1\",\"scenario_id\":{},\"budget_units\":{},\"cost_basis\":\"authored labeling units; no currency or wall time\",\"records\":[{}]}}\n",
        quoted(&scenario.id), scenario.budget_units, records.join(",\n"))
}

fn results_json(scenario: &Scenario, arms: &[ArmResult]) -> String {
    let reports: Vec<_> = arms.iter().map(|arm| {
        let p = &arm.population;
        let domains: Vec<_> = arm.domains.iter().map(|d| format!(
            "{{\"domain\":{},\"eligible_records\":{},\"selected_records\":{},\"charged_units\":{}}}",
            quoted(&d.domain), d.eligible_records, d.selected_records, d.charged_units)).collect();
        let rows: Vec<_> = arm.rows.iter().map(|row| format!(
            "{{\"record\":{},\"component_id\":{},\"disposition\":{},\"duplicate_of\":{},\"selection_order\":{},\"charged_units\":{}}}",
            record_json(&row.record), quoted(&row.component_id), quoted(row.disposition.name()),
            row.duplicate_of.as_deref().map_or_else(|| "null".into(), quoted),
            row.selection_order.map_or_else(|| "null".into(), |rank| rank.to_string()), row.charged_units)).collect();
        format!("{{\"policy\":{},\"population\":{{\"total\":{},\"selected\":{},\"budget_excluded\":{},\"held_out\":{},\"split_quarantined\":{},\"duplicate\":{},\"unknown_cost\":{}}},\"eligible_records\":{},\"selected_domains\":{},\"eligible_domains\":{},\"charged_units\":{},\"remaining_units\":{},\"domains\":[{}],\"rows\":[{}]}}",
            quoted(arm.policy.name()), p.total, p.selected, p.budget_excluded, p.held_out, p.split_quarantined,
            p.duplicate, p.unknown_cost, arm.eligible_records, arm.selected_domains, arm.domains.len(),
            arm.charged_units, arm.remaining_units, domains.join(",\n"), rows.join(",\n"))
    }).collect();
    format!("{{\"schema\":\"data-lab.report.v1\",\"scenario_id\":{},\"budget_units\":{},\"package_version\":{},\"source_revision\":null,\"source_revision_status\":\"not_recorded\",\"measurement_scope\":\"authored curation mechanics and labeling-unit accounting; no learner, transfer or physical-cost measurement\",\"arms\":[{}]}}\n",
        quoted(&scenario.id), scenario.budget_units, quoted(env!("CARGO_PKG_VERSION")), reports.join(",\n"))
}

fn summary_markdown(scenario: &Scenario, arms: &[ArmResult]) -> String {
    let mut text = format!("# Data Lab authored curation report\n\nScenario `{}`; common labeling-unit budget {}. Costs and identities are authored development inputs.\n\n| Policy | Selected/eligible | Selected/all rows | Domain coverage | Charged/budget units | Budget excluded |\n| --- | --- | --- | --- | --- | --- |\n", scenario.id, scenario.budget_units);
    for arm in arms {
        writeln!(
            text,
            "| {} | {}/{} | {}/{} | {}/{} | {}/{} | {} |",
            arm.policy.name(),
            arm.population.selected,
            arm.eligible_records,
            arm.population.selected,
            arm.population.total,
            arm.selected_domains,
            arm.domains.len(),
            arm.charged_units,
            scenario.budget_units,
            arm.population.budget_excluded
        )
        .expect("String write");
    }
    text.push_str("\n## Complete exclusion accounting\n\n| Policy | Held out | Cross-split lineage | Duplicate | Unknown cost |\n| --- | --- | --- | --- | --- |\n");
    for arm in arms {
        let p = &arm.population;
        writeln!(
            text,
            "| {} | {} | {} | {} | {} |",
            arm.policy.name(),
            p.held_out,
            p.split_quarantined,
            p.duplicate,
            p.unknown_cost
        )
        .expect("String write");
    }
    text.push_str("\nPrimary reasons are mutually exclusive, in order: held-out split, transitive cross-split lineage, unknown cost, duplicate, then selection/budget. Optional cost fields remain present for every row, so the unknown-cost reason is not a count of every unknown field. Duplicate representatives are the first eligible known-cost training record in authored order; an unknown-cost copy cannot block a later known-cost copy.\n\nDomain coverage uses domains with eligible canonical training records as its denominator. The balanced arm prefers an affordable record in the least-selected domain, with authored order for ties. It does not optimize semantic diversity or guarantee learning gains. Both arms may skip unaffordable records. Explicit zero cost is allowed; absent cost is unknown and excluded. Only selected labeling units debit the budget; acquisition, generation, checking, compute, and opportunity costs are not measured.\n\nFamily/content equivalence is supplied administrative metadata. Its transitive closure is used only to exclude contaminated components. No held-out labels or outcomes are supplied or scored. The selector is trusted code in one process; this is not an access-control boundary or a proof of semantic deduplication.\n\nNo learner, model, external corpus, owner integration, or physical cost instrument executed. Coverage differences do not demonstrate transferable improvement. Raw rows retain every input record and its primary disposition. Suite/package labels are not content hashes, and source revision is explicitly unrecorded. The empty `COMPLETE` marker means the artifact set was published, not that a training or evaluation run succeeded.\n");
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serialization_preserves_control_characters_and_unknown_values() {
        assert_eq!(quoted("\"\\\n\u{0000}é"), "\"\\\"\\\\\\n\\u0000é\"");
        assert_eq!(optional_number(None), "null");
        assert_eq!(optional_number(Some(0)), "0");
    }

    #[test]
    fn malformed_arguments_are_rejected() {
        for args in [
            vec![],
            vec!["benchmark", "--out", ""],
            vec!["benchmark", "--out", "--bad"],
            vec!["benchmark", "--out", "x", "extra"],
        ] {
            assert!(parse(&args.into_iter().map(String::from).collect::<Vec<_>>()).is_err());
        }
    }
}
