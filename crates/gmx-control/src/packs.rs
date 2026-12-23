// SPDX-License-Identifier: LGPL-2.1-or-later
//! Workflow packs over the wire.
//!
//! The packs themselves are [`gmx_workflows`]; this module turns one into what a client
//! reads, and turns a pack with a person's answers into a plan. Nothing is run here: a
//! plan says what would be run, in what order, and which of its steps this build cannot
//! run. Running a plan is the next phase (`docs/gui-plan.md`, G4).

use gmx_workflows::pack::{Pack, Parameter, Requirement};
use gmx_workflows::plan::{Abilities, Answers, Planned};

use crate::api::{PackParameter, PackRequirement, PlannedStep, WorkflowPack, WorkflowPlan};
use crate::{ControlError, ControlResult};

/// What this build can do, by the names a step's `needs` uses.
fn abilities() -> Abilities {
    Abilities::of_this_build()
}

/// A pack as a client reads it.
#[must_use]
pub fn described(pack: &Pack) -> WorkflowPack {
    let can = abilities();
    WorkflowPack {
        id: pack.id.clone(),
        name: pack.name.clone(),
        domain: pack.domain.clone(),
        summary: pack.summary.clone(),
        reports: pack.reports.clone(),
        caveats: pack.caveats.clone(),
        cost: pack.cost.clone(),
        reference: pack.reference.clone(),
        requires: pack.requirements.iter().map(requirement).collect(),
        parameters: pack.parameters.iter().map(parameter).collect(),
        steps: u32::try_from(pack.steps.len()).unwrap_or(u32::MAX),
        missing: pack.needs().into_iter().filter(|n| !can.has.contains(n)).collect(),
    }
}

fn requirement(one: &Requirement) -> PackRequirement {
    PackRequirement {
        kind: one.kind.clone(),
        name: one.name.clone(),
        why: one.why.clone(),
        from: one.from.clone(),
    }
}

fn parameter(one: &Parameter) -> PackParameter {
    PackParameter {
        name: one.name.clone(),
        kind: format!("{:?}", one.kind).to_lowercase(),
        label: one.label.clone(),
        help: one.help.clone(),
        default: one.default.clone(),
        min: one.min,
        max: one.max,
        choices: one.choices.clone(),
        unit: one.unit.clone(),
    }
}

fn planned(one: &Planned) -> PlannedStep {
    PlannedStep {
        id: one.id.clone(),
        step: one.step.clone(),
        label: one.label.clone(),
        kind: format!("{:?}", one.kind).to_lowercase(),
        after: one.after.clone(),
        note: one.note.clone(),
        options: one.options.clone(),
        needs: one.needs.clone(),
        blocked: one.blocked.clone(),
    }
}

/// The plan of `pack` with `answers`.
///
/// # Errors
/// `BadRequest` when an answer is missing and has no default, is of the wrong kind, is
/// outside its bounds, or is not something the pack asks for. The message names the
/// parameter, because that is the field the wizard has to point at.
pub fn plan(
    pack: &Pack,
    answers: &std::collections::BTreeMap<String, String>,
) -> ControlResult<WorkflowPlan> {
    let given: Answers = answers.clone();
    let made = gmx_workflows::plan(pack, &given, &abilities())
        .map_err(|e| ControlError::BadRequest(e.message))?;
    let runnable = u32::try_from(made.runnable()).unwrap_or(u32::MAX);
    Ok(WorkflowPlan {
        pack: made.pack,
        name: made.name,
        answers: made.answers,
        runnable,
        steps: made.steps.iter().map(planned).collect(),
        missing: made.missing,
        caveats: made.caveats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const PACK: &str = r#"
id = "T1"
name = "A test workflow"
domain = "cosmetics"
summary = "Does nothing."
reports = ["nothing"]
caveats = ["it measures nothing"]
cost = "none"

[[parameter]]
name = "rounds"
kind = "integer"
label = "Rounds"
default = "2"
min = 1
max = 5

[[step]]
id = "run"
label = "Run"
kind = "run"
repeat = "rounds"

[[step]]
id = "estimate"
label = "Free energy"
kind = "analyse"
after = ["run"]
needs = ["mbar"]
"#;

    fn pack() -> Pack {
        Pack::parse(PACK, Path::new("test.toml")).expect("a pack")
    }

    #[test]
    fn a_pack_is_described_with_what_this_build_has_not() {
        let described = described(&pack());
        assert_eq!(described.id, "T1");
        assert_eq!(described.steps, 2);
        assert_eq!(described.missing, ["mbar"]);
        assert_eq!(described.parameters.first().map(|p| p.kind.as_str()), Some("integer"));
    }

    #[test]
    fn a_plan_expands_the_rounds_and_marks_what_cannot_run() {
        let plan = plan(&pack(), &std::collections::BTreeMap::new()).expect("a plan");
        assert_eq!(plan.steps.len(), 3);
        assert_eq!(plan.runnable, 2);
        let blocked = plan.steps.iter().filter(|s| s.blocked.is_some()).count();
        assert_eq!(blocked, 1);
        assert_eq!(plan.caveats, ["it measures nothing"]);
    }

    #[test]
    fn an_answer_the_pack_refuses_names_the_parameter() {
        let answers = [("rounds".to_owned(), "99".to_owned())].into_iter().collect();
        let error = plan(&pack(), &answers).expect_err("99 is above 5");
        assert!(error.to_string().contains("rounds"), "{error}");
    }
}
