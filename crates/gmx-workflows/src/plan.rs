// SPDX-License-Identifier: LGPL-2.1-or-later
//! Turning a pack and a person's answers into a plan: the steps in order, each with its
//! settings filled in, and each saying whether this build can run it.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::pack::{Kind, Pack, Step, StepKind, references};
use crate::{PackError, PackResult};

/// What a person answered, by parameter name.
pub type Answers = BTreeMap<String, String>;

/// A step of a plan: one thing that will be done, once.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Planned {
    /// `run`, or `run.3` when the step repeats.
    pub id: String,
    /// The step of the pack it came from.
    pub step: String,
    /// What it is called on a screen; a repeated step carries its round.
    pub label: String,
    /// What it does.
    pub kind: StepKind,
    /// The ids of the planned steps that must be done before it.
    pub after: Vec<String>,
    /// What it does, in a sentence.
    pub note: Option<String>,
    /// Its settings, with every `{{parameter}}` filled in.
    pub options: BTreeMap<String, String>,
    /// What it needs that this build may not have.
    pub needs: Vec<String>,
    /// Whether this build can run it, and why not when it cannot.
    pub blocked: Option<String>,
}

/// A whole plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plan {
    /// The pack it came from.
    pub pack: String,
    /// Its name.
    pub name: String,
    /// The answers it was made from, with the defaults filled in.
    pub answers: Answers,
    /// The steps, in an order that respects `after`.
    pub steps: Vec<Planned>,
    /// What the whole plan needs and this build has not.
    pub missing: Vec<String>,
    /// What the result does not mean; carried into the plan so that nothing has to go
    /// back to the pack to find it.
    pub caveats: Vec<String>,
}

impl Plan {
    /// How many steps this build can run.
    #[must_use]
    pub fn runnable(&self) -> usize {
        self.steps.iter().filter(|s| s.blocked.is_none()).count()
    }
}

/// What this build can do, by the names a step's `needs` uses.
///
/// A name that is not here blocks the step that needs it. The list is given rather than
/// guessed, so that a build with more in it answers for itself.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Abilities {
    /// The names this build has.
    pub has: Vec<String>,
}

impl Abilities {
    /// What `gmx-control` can do today: run molecular dynamics and energy minimisation
    /// from a run input file, write a report of a run, and measure the few things
    /// `gmx-analysis` measures. Everything else — building a system, making a run input
    /// file, free energy, clustering, MM/PBSA — is named here by its absence.
    #[must_use]
    pub fn of_this_build() -> Self {
        Self {
            has: ["mdrun", "report", "rmsd", "rdf", "density", "order-parameters"]
                .iter()
                .map(|n| (*n).to_owned())
                .collect(),
        }
    }

    /// A build that has these names.
    #[must_use]
    pub fn with(names: &[&str]) -> Self {
        Self { has: names.iter().map(|n| (*n).to_owned()).collect() }
    }

    fn knows(&self, name: &str) -> bool {
        self.has.iter().any(|n| n == name)
    }
}

/// Fills the answers out with the defaults of the pack, and refuses an answer the
/// parameter does not take.
///
/// # Errors
/// When an answer is missing and has no default, is not a number where a number is
/// asked, is outside its bounds, or is not one of a choice's choices.
pub fn complete(pack: &Pack, given: &Answers) -> PackResult<Answers> {
    let wrong = |m: String| PackError::new(&pack.path, m);
    let mut out = Answers::new();
    for parameter in &pack.parameters {
        let value = match given.get(&parameter.name).or(parameter.default.as_ref()) {
            Some(value) => value.clone(),
            None => {
                return Err(wrong(format!("`{}` has no answer and no default", parameter.name)));
            }
        };
        match parameter.kind {
            Kind::Integer => {
                let Ok(number) = value.trim().parse::<i64>() else {
                    return Err(wrong(format!("`{}` takes a whole number", parameter.name)));
                };
                check_bounds(parameter.min, parameter.max, number as f64, &parameter.name)
                    .map_err(wrong)?;
            }
            Kind::Number => {
                let Ok(number) = value.trim().parse::<f64>() else {
                    return Err(wrong(format!("`{}` takes a number", parameter.name)));
                };
                check_bounds(parameter.min, parameter.max, number, &parameter.name)
                    .map_err(wrong)?;
            }
            Kind::Choice if !parameter.choices.contains(&value) => {
                return Err(wrong(format!(
                    "`{}` takes one of: {}",
                    parameter.name,
                    parameter.choices.join(", ")
                )));
            }
            Kind::Flag if !matches!(value.as_str(), "yes" | "no" | "true" | "false") => {
                return Err(wrong(format!("`{}` takes yes or no", parameter.name)));
            }
            Kind::File if value.len() != 64 || !value.chars().all(|c| c.is_ascii_hexdigit()) => {
                return Err(wrong(format!(
                    "`{}` takes a file of the store, by its hash",
                    parameter.name
                )));
            }
            _ => {}
        }
        out.insert(parameter.name.clone(), value);
    }
    for name in given.keys() {
        if pack.parameter(name).is_none() {
            return Err(wrong(format!("`{name}` is not something this pack asks for")));
        }
    }
    Ok(out)
}

fn check_bounds(min: Option<f64>, max: Option<f64>, value: f64, name: &str) -> Result<(), String> {
    if min.is_some_and(|m| value < m) {
        return Err(format!("`{name}` is below {}", min.unwrap_or_default()));
    }
    if max.is_some_and(|m| value > m) {
        return Err(format!("`{name}` is above {}", max.unwrap_or_default()));
    }
    Ok(())
}

/// Makes the plan of `pack` with `given`, for a build that can do `abilities`.
///
/// # Errors
/// Those of [`complete`].
pub fn plan(pack: &Pack, given: &Answers, abilities: &Abilities) -> PackResult<Plan> {
    let answers = complete(pack, given)?;
    let mut steps: Vec<Planned> = Vec::new();
    // The ids each pack step turned into, so that a later step can wait for all of them.
    let mut made: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for step in order(pack) {
        let rounds = rounds_of(step, &answers);
        let mut ids: Vec<String> = Vec::new();
        for round in 1..=rounds.max(1) {
            let id = if rounds > 1 { format!("{}.{round}", step.id) } else { step.id.clone() };
            let label = if rounds > 1 {
                format!("{} ({round} of {rounds})", step.label)
            } else {
                step.label.clone()
            };
            let mut after: Vec<String> =
                step.after.iter().filter_map(|b| made.get(b.as_str())).flatten().cloned().collect();
            // A round of a repeated step follows the round before it: evaporation takes
            // away solvent round after round, and a window follows the one it was
            // started from.
            if round > 1
                && let Some(previous) = ids.last()
            {
                after.push(previous.clone());
            }
            let options = fill(&step.options, &answers);
            let blocked = blocked_by(step, abilities);
            steps.push(Planned {
                id: id.clone(),
                step: step.id.clone(),
                label,
                kind: step.kind,
                after,
                note: step.note.clone(),
                options,
                needs: step.needs.clone(),
                blocked,
            });
            ids.push(id);
        }
        made.insert(step.id.as_str(), ids);
    }
    // What the whole plan needs: what its steps say they need, and what their kinds need
    // without saying so.
    let mut wanted = pack.needs();
    wanted.extend(pack.steps.iter().filter_map(|s| ability_of_kind(s.kind)).map(ToOwned::to_owned));
    wanted.sort();
    wanted.dedup();
    let missing: Vec<String> = wanted.into_iter().filter(|n| !abilities.knows(n)).collect();
    Ok(Plan {
        pack: pack.id.clone(),
        name: pack.name.clone(),
        answers,
        steps,
        missing,
        caveats: pack.caveats.clone(),
    })
}

/// Why this build cannot run a step, when it cannot.
///
/// A step is blocked by what it says it needs, and also by what its kind needs, which a
/// pack does not spell out: building a system is not mdrun, and nothing in this build
/// does it. A step a person does by hand is blocked too — not because something is
/// missing, but because waiting for a person is not running.
fn blocked_by(step: &Step, abilities: &Abilities) -> Option<String> {
    if step.kind == StepKind::Manual {
        return Some("a person does this step, with their own tools".to_owned());
    }
    let mut missing: Vec<&str> = Vec::new();
    if let Some(needed) = ability_of_kind(step.kind)
        && !abilities.knows(needed)
    {
        missing.push(needed);
    }
    missing.extend(step.needs.iter().map(String::as_str).filter(|n| !abilities.knows(n)));
    missing.dedup();
    if missing.is_empty() {
        return None;
    }
    Some(missing.iter().map(|name| why_missing(name)).collect::<Vec<_>>().join(" "))
}

/// Why one missing ability stops a step, in words that say who cannot do it.
///
/// "This build has no `grompp`" would be false: `gmx grompp` is in this repository and is
/// checked against upstream. What has no `grompp` is the *control plane*, which is given
/// run input files and does not make them. A message that blames the whole build for a
/// limit of one program sends people looking for something that is already there.
fn why_missing(name: &str) -> String {
    match name {
        "grompp" => "The control plane does not make run input files. Prepare one with                      `gmx grompp` and give it to this step."
            .to_owned(),
        "build" => "The control plane does not build systems. Build it with `gmx` or                     another tool and give this step its files."
            .to_owned(),
        "mdrun" => "This build cannot run molecular dynamics, which should not happen.".to_owned(),
        other => format!("This build has no {other}."),
    }
}

/// What a kind of step needs of a build, by the name an ability goes by.
fn ability_of_kind(kind: StepKind) -> Option<&'static str> {
    match kind {
        StepKind::Build => Some("build"),
        StepKind::Prepare => Some("grompp"),
        StepKind::Run => Some("mdrun"),
        StepKind::Report => Some("report"),
        // An analysis says what it needs; there is no one ability behind all of them.
        StepKind::Analyse | StepKind::Manual => None,
    }
}

/// How many times a step runs.
fn rounds_of(step: &Step, answers: &Answers) -> usize {
    let Some(name) = &step.repeat else { return 1 };
    answers
        .get(name)
        .and_then(|v| v.trim().parse::<i64>().ok())
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(1)
        .max(1)
}

/// The steps in an order that respects `after`; the pack was checked, so there is one.
fn order(pack: &Pack) -> Vec<&Step> {
    let mut out: Vec<&Step> = Vec::new();
    let mut left: Vec<&Step> = pack.steps.iter().collect();
    while !left.is_empty() {
        let (ready, rest): (Vec<&Step>, Vec<&Step>) = left
            .into_iter()
            .partition(|s| s.after.iter().all(|b| out.iter().any(|done| done.id == *b)));
        if ready.is_empty() {
            // A checked pack has no cycle; an unchecked one keeps its order rather than
            // losing steps.
            out.extend(rest);
            break;
        }
        out.extend(ready);
        left = rest;
    }
    out
}

/// Every `{{parameter}}` replaced by its answer.
fn fill(options: &BTreeMap<String, String>, answers: &Answers) -> BTreeMap<String, String> {
    options
        .iter()
        .map(|(key, value)| {
            let mut filled = value.clone();
            for name in references(value) {
                if let Some(answer) = answers.get(&name) {
                    filled = filled.replace(&format!("{{{{{name}}}}}"), answer);
                    filled = filled.replace(&format!("{{{{ {name} }}}}"), answer);
                }
            }
            (key.clone(), filled)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const PACK: &str = r#"
id = "T1"
name = "A test workflow"
domain = "cosmetics"
summary = "Does nothing, in rounds."
reports = ["nothing"]
caveats = ["it measures nothing"]
cost = "none"

[[parameter]]
name = "rounds"
kind = "integer"
label = "Rounds"
default = "3"
min = 1
max = 10

[[parameter]]
name = "temperature"
kind = "number"
label = "Temperature"
default = "300"
unit = "K"

[[step]]
id = "prepare"
label = "Prepare"
kind = "prepare"

[[step]]
id = "run"
label = "Run"
kind = "run"
after = ["prepare"]
repeat = "rounds"
options = { ref_t = "{{temperature}}" }

[[step]]
id = "free-energy"
label = "Free energy"
kind = "analyse"
after = ["run"]
needs = ["mbar"]
"#;

    fn pack() -> Pack {
        Pack::parse(PACK, Path::new("test.toml")).expect("a pack")
    }

    fn answers(pairs: &[(&str, &str)]) -> Answers {
        pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
    }

    #[test]
    fn the_defaults_fill_the_answers_out() {
        let filled = complete(&pack(), &Answers::new()).expect("defaults");
        assert_eq!(filled.get("rounds").map(String::as_str), Some("3"));
        assert_eq!(filled.get("temperature").map(String::as_str), Some("300"));
    }

    #[test]
    fn an_answer_outside_its_bounds_is_refused() {
        let error = complete(&pack(), &answers(&[("rounds", "99")])).expect_err("above 10");
        assert!(error.message.contains("above"), "{}", error.message);
    }

    #[test]
    fn an_answer_that_is_not_a_number_is_refused() {
        let error = complete(&pack(), &answers(&[("rounds", "many")])).expect_err("not a number");
        assert!(error.message.contains("whole number"), "{}", error.message);
    }

    #[test]
    fn an_answer_the_pack_does_not_ask_for_is_refused() {
        let error = complete(&pack(), &answers(&[("wibble", "1")])).expect_err("not asked");
        assert!(error.message.contains("wibble"), "{}", error.message);
    }

    #[test]
    fn a_repeated_step_becomes_one_step_per_round_each_after_the_last() {
        let plan = plan(&pack(), &answers(&[("rounds", "3")]), &Abilities::of_this_build())
            .expect("a plan");
        let runs: Vec<&Planned> = plan.steps.iter().filter(|s| s.step == "run").collect();
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0].id, "run.1");
        assert_eq!(runs[1].after, ["prepare", "run.1"]);
        assert_eq!(runs[2].label, "Run (3 of 3)");
    }

    #[test]
    fn a_step_that_follows_a_repeated_step_waits_for_every_round() {
        let plan = plan(&pack(), &answers(&[("rounds", "2")]), &Abilities::of_this_build())
            .expect("a plan");
        let last = plan.steps.iter().find(|s| s.step == "free-energy").expect("the analysis");
        assert_eq!(last.after, ["run.1", "run.2"]);
    }

    #[test]
    fn the_settings_of_a_step_have_the_answers_in_them() {
        let plan = plan(&pack(), &answers(&[("temperature", "310")]), &Abilities::of_this_build())
            .expect("a plan");
        let run = plan.steps.iter().find(|s| s.step == "run").expect("the run");
        assert_eq!(run.options.get("ref_t").map(String::as_str), Some("310"));
    }

    #[test]
    fn a_step_this_build_cannot_run_says_so_and_the_rest_still_can() {
        let plan = plan(&pack(), &Answers::new(), &Abilities::of_this_build()).expect("a plan");
        let last = plan.steps.iter().find(|s| s.step == "free-energy").expect("the analysis");
        assert_eq!(last.blocked.as_deref(), Some("This build has no mbar."));
        // Nothing here makes a run input file, which the pack never had to say.
        let prepare = plan.steps.iter().find(|s| s.step == "prepare").expect("the preparation");
        // Not "this build has no grompp": `gmx grompp` is in this repository. What does
        // not make run input files is the control plane.
        let said = prepare.blocked.as_deref().unwrap_or_default();
        assert!(said.starts_with("The control plane does not make run input files"), "{said}");
        assert!(said.contains("`gmx grompp`"), "{said}");
        assert_eq!(plan.missing, ["grompp", "mbar"]);
        assert_eq!(plan.runnable(), plan.steps.len() - 2);
    }

    #[test]
    fn a_build_that_has_what_a_step_needs_is_not_blocked() {
        let plan = plan(&pack(), &Answers::new(), &Abilities::with(&["mdrun", "grompp", "mbar"]))
            .expect("a plan");
        assert!(plan.steps.iter().all(|s| s.blocked.is_none()));
        assert!(plan.missing.is_empty());
    }

    #[test]
    fn the_plan_carries_what_the_result_does_not_mean() {
        let plan = plan(&pack(), &Answers::new(), &Abilities::of_this_build()).expect("a plan");
        assert_eq!(plan.caveats, ["it measures nothing"]);
    }
}
