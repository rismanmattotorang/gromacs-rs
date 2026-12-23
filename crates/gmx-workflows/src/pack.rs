// SPDX-License-Identifier: LGPL-2.1-or-later
//! The pack format: what a workflow is, as it is written in `packs/<domain>/<id>.toml`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{PackError, PackResult};

/// One workflow, as a pack file holds it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pack {
    /// Short identifier, as the specification names it: `B1`, `H5`.
    pub id: String,
    /// What it is called on a screen.
    pub name: String,
    /// `cosmetics` or `healthcare`.
    pub domain: String,
    /// What it does, in a sentence or two.
    pub summary: String,
    /// What it reports.
    pub reports: Vec<String>,
    /// What the result does **not** mean. Shown before the run, never in a footnote.
    pub caveats: Vec<String>,
    /// Roughly what it costs, in the words a person plans with.
    pub cost: String,
    /// The observable the pack itself was checked against.
    #[serde(default)]
    pub reference: Option<String>,
    /// Force fields, programs and data the workflow needs.
    #[serde(default, rename = "requires")]
    pub requirements: Vec<Requirement>,
    /// What the person is asked, in the order they are asked.
    #[serde(default, rename = "parameter")]
    pub parameters: Vec<Parameter>,
    /// The steps, in no particular order; `after` says what must come first.
    #[serde(rename = "step")]
    pub steps: Vec<Step>,
    /// Where the pack was read from; not part of the file.
    #[serde(skip)]
    pub path: PathBuf,
}

/// Something a workflow needs that is not in this program.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Requirement {
    /// `forcefield`, `tool` or `data`.
    pub kind: String,
    /// Its name, as its own documentation writes it.
    pub name: String,
    /// What it is needed for.
    pub why: String,
    /// Where it comes from, when it is not shipped.
    #[serde(default)]
    pub from: Option<String>,
}

/// One question the wizard asks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameter {
    /// How a step refers to it: `{{name}}`.
    pub name: String,
    /// What kind of answer it takes.
    pub kind: Kind,
    /// The question, as a label.
    pub label: String,
    /// One or two lines of help under it.
    #[serde(default)]
    pub help: Option<String>,
    /// The answer when the person gives none.
    #[serde(default)]
    pub default: Option<String>,
    /// Smallest value, for a number.
    #[serde(default)]
    pub min: Option<f64>,
    /// Largest value, for a number.
    #[serde(default)]
    pub max: Option<f64>,
    /// The answers a choice may take.
    #[serde(default)]
    pub choices: Vec<String>,
    /// The unit, for a number: shown beside the field and never guessed.
    #[serde(default)]
    pub unit: Option<String>,
}

/// What kind of answer a parameter takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// A whole number.
    Integer,
    /// A number.
    Number,
    /// A line of text.
    Text,
    /// One of `choices`.
    Choice,
    /// Yes or no.
    Flag,
    /// A selection, in the language of `gmx-select`.
    Atoms,
    /// A file the person gives, by its hash in the store.
    File,
}

/// One step of a workflow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    /// How other steps refer to it.
    pub id: String,
    /// What it is called on a screen.
    pub label: String,
    /// What it does.
    pub kind: StepKind,
    /// The steps that must be done before it.
    #[serde(default)]
    pub after: Vec<String>,
    /// What it does, in a sentence.
    #[serde(default)]
    pub note: Option<String>,
    /// The parameter whose number says how many times it runs; once when missing.
    #[serde(default)]
    pub repeat: Option<String>,
    /// What this step needs that this build may not have: `plumed`, `mbar`, `mlip`,
    /// `docking`, and so on. A step that needs nothing can be run by this build.
    #[serde(default)]
    pub needs: Vec<String>,
    /// Settings of the run this step makes, as `mdp` option names and values; the values
    /// may hold `{{parameter}}`.
    #[serde(default)]
    pub options: std::collections::BTreeMap<String, String>,
}

/// What a step does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StepKind {
    /// Builds a system: a box, a bilayer, a slab.
    Build,
    /// Makes a run input file (`grompp`).
    Prepare,
    /// Runs molecular dynamics or energy minimisation (`mdrun`).
    Run,
    /// Measures something from a trajectory.
    Analyse,
    /// Writes what was found.
    Report,
    /// Something a person does, with their own tools, between the steps around it.
    Manual,
}

impl Pack {
    /// Reads a pack from `text`, which came from `path`.
    ///
    /// # Errors
    /// When the text is not a pack, or the pack does not hold together: a step that comes
    /// after a step that is not there, a cycle, a parameter a step uses but the pack does
    /// not declare, a default outside its own bounds.
    pub fn parse(text: &str, path: &Path) -> PackResult<Self> {
        let mut pack: Self = toml::from_str(text)
            .map_err(|e| PackError::new(path, format!("this is not a pack: {e}")))?;
        pack.path = path.to_path_buf();
        pack.check()?;
        Ok(pack)
    }

    /// Reads the pack at `path`.
    ///
    /// # Errors
    /// Those of [`Pack::parse`], and when the file cannot be read.
    pub fn read(path: &Path) -> PackResult<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| PackError::new(path, format!("cannot read it: {e}")))?;
        Self::parse(&text, path)
    }

    /// The parameter of this name, if the pack declares one.
    #[must_use]
    pub fn parameter(&self, name: &str) -> Option<&Parameter> {
        self.parameters.iter().find(|p| p.name == name)
    }

    /// The step of this id, if the pack has one.
    #[must_use]
    pub fn step(&self, id: &str) -> Option<&Step> {
        self.steps.iter().find(|s| s.id == id)
    }

    /// Everything the steps need that this build may not have, each named once.
    #[must_use]
    pub fn needs(&self) -> Vec<String> {
        let mut out: Vec<String> = self.steps.iter().flat_map(|s| s.needs.clone()).collect();
        out.sort();
        out.dedup();
        out
    }

    /// Whether the pack holds together.
    fn check(&self) -> PackResult<()> {
        let wrong = |message: String| PackError::new(&self.path, message);
        if self.steps.is_empty() {
            return Err(wrong("a pack has at least one step".to_owned()));
        }
        let mut seen = BTreeSet::new();
        for step in &self.steps {
            if !seen.insert(step.id.as_str()) {
                return Err(wrong(format!("there are two steps called `{}`", step.id)));
            }
        }
        let mut names = BTreeSet::new();
        for parameter in &self.parameters {
            if !names.insert(parameter.name.as_str()) {
                return Err(wrong(format!("there are two parameters called `{}`", parameter.name)));
            }
            parameter.check().map_err(wrong)?;
        }
        for step in &self.steps {
            for before in &step.after {
                if !seen.contains(before.as_str()) {
                    return Err(wrong(format!(
                        "step `{}` comes after `{before}`, which is not a step of this pack",
                        step.id
                    )));
                }
            }
            if let Some(repeat) = &step.repeat {
                match self.parameter(repeat) {
                    None => {
                        return Err(wrong(format!(
                            "step `{}` repeats `{repeat}` times, which the pack does not ask for",
                            step.id
                        )));
                    }
                    Some(parameter) if parameter.kind != Kind::Integer => {
                        return Err(wrong(format!(
                            "step `{}` repeats `{repeat}` times, and `{repeat}` is not a whole \
                             number",
                            step.id
                        )));
                    }
                    Some(_) => {}
                }
            }
            for value in step.options.values() {
                for used in references(value) {
                    if self.parameter(&used).is_none() {
                        return Err(wrong(format!(
                            "step `{}` uses `{{{{{used}}}}}`, which the pack does not ask for",
                            step.id
                        )));
                    }
                }
            }
        }
        self.check_order()
    }

    /// Whether the steps can be put in an order: a cycle cannot.
    fn check_order(&self) -> PackResult<()> {
        let mut done: BTreeSet<&str> = BTreeSet::new();
        let mut left: Vec<&Step> = self.steps.iter().collect();
        while !left.is_empty() {
            let (ready, rest): (Vec<&Step>, Vec<&Step>) =
                left.into_iter().partition(|s| s.after.iter().all(|b| done.contains(b.as_str())));
            if ready.is_empty() {
                let names: Vec<&str> = rest.iter().map(|s| s.id.as_str()).collect();
                return Err(PackError::new(
                    &self.path,
                    format!("these steps wait for each other: {}", names.join(", ")),
                ));
            }
            for step in ready {
                done.insert(step.id.as_str());
            }
            left = rest;
        }
        Ok(())
    }
}

impl Parameter {
    /// Whether the parameter holds together.
    fn check(&self) -> Result<String, String> {
        if self.name.trim().is_empty() {
            return Err("a parameter has a name".to_owned());
        }
        if self.kind == Kind::Choice && self.choices.is_empty() {
            return Err(format!("`{}` is a choice between nothing", self.name));
        }
        if let (Some(min), Some(max)) = (self.min, self.max)
            && min > max
        {
            return Err(format!("`{}` has a smallest value above its largest", self.name));
        }
        if let Some(default) = &self.default {
            match self.kind {
                Kind::Integer | Kind::Number => {
                    let Ok(value) = default.parse::<f64>() else {
                        return Err(format!("the default of `{}` is not a number", self.name));
                    };
                    if self.min.is_some_and(|m| value < m) || self.max.is_some_and(|m| value > m) {
                        return Err(format!(
                            "the default of `{}` is outside its own bounds",
                            self.name
                        ));
                    }
                }
                Kind::Choice if !self.choices.contains(default) => {
                    return Err(format!(
                        "the default of `{}` is not one of its choices",
                        self.name
                    ));
                }
                _ => {}
            }
        }
        Ok(self.name.clone())
    }
}

/// The parameters a text refers to: `{{rounds}}` gives `rounds`.
#[must_use]
pub fn references(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("{{") {
        let after = &rest[start + 2..];
        let Some(end) = after.find("}}") else { break };
        out.push(after[..end].trim().to_owned());
        rest = &after[end + 2..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIMPLE: &str = r#"
id = "T1"
name = "A test workflow"
domain = "cosmetics"
summary = "Does nothing, twice."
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
options = { nsteps = "{{rounds}}" }
"#;

    fn parse(text: &str) -> PackResult<Pack> {
        Pack::parse(text, Path::new("test.toml"))
    }

    #[test]
    fn a_pack_is_read_with_its_steps_and_parameters() {
        let pack = parse(SIMPLE).expect("a pack");
        assert_eq!(pack.id, "T1");
        assert_eq!(pack.steps.len(), 2);
        assert_eq!(pack.parameter("rounds").map(|p| p.kind), Some(Kind::Integer));
        assert_eq!(pack.step("run").map(|s| s.kind), Some(StepKind::Run));
    }

    #[test]
    fn a_step_after_a_step_that_is_not_there_is_refused() {
        let text = SIMPLE.replace(r#"after = ["prepare"]"#, r#"after = ["wibble"]"#);
        let error = parse(&text).expect_err("wibble is not a step");
        assert!(error.message.contains("wibble"), "{}", error.message);
    }

    #[test]
    fn steps_that_wait_for_each_other_are_refused() {
        let text = r#"
id = "T2"
name = "A circle"
domain = "cosmetics"
summary = "Waits for itself."
reports = ["nothing"]
caveats = ["none"]
cost = "none"

[[step]]
id = "a"
label = "A"
kind = "run"
after = ["b"]

[[step]]
id = "b"
label = "B"
kind = "run"
after = ["a"]
"#;
        let error = parse(text).expect_err("a cycle");
        assert!(error.message.contains("wait for each other"), "{}", error.message);
    }

    #[test]
    fn a_parameter_a_step_uses_but_the_pack_does_not_ask_for_is_refused() {
        let text = SIMPLE.replace("{{rounds}}", "{{seeds}}");
        let error = parse(&text).expect_err("seeds is not a parameter");
        assert!(error.message.contains("seeds"), "{}", error.message);
    }

    #[test]
    fn a_default_outside_its_own_bounds_is_refused() {
        let text = SIMPLE.replace(r#"default = "3""#, r#"default = "30""#);
        let error = parse(&text).expect_err("30 is above the largest");
        assert!(error.message.contains("bounds"), "{}", error.message);
    }

    #[test]
    fn a_repeat_that_is_not_a_whole_number_is_refused() {
        let text = SIMPLE.replace(r#"kind = "integer""#, r#"kind = "number""#);
        let error = parse(&text).expect_err("a repeat counts");
        assert!(error.message.contains("whole number"), "{}", error.message);
    }

    #[test]
    fn two_steps_of_one_name_are_refused() {
        let text = SIMPLE.replace(r#"id = "run""#, r#"id = "prepare""#);
        assert!(parse(&text).is_err());
    }

    #[test]
    fn the_parameters_a_text_refers_to_are_found() {
        assert_eq!(references("{{a}} and {{ b }}"), ["a", "b"]);
        assert_eq!(references("none here"), Vec::<String>::new());
        assert_eq!(references("{{ unclosed"), Vec::<String>::new());
    }

    #[test]
    fn what_a_pack_needs_is_named_once() {
        let text =
            SIMPLE.replace(r#"kind = "run""#, "kind = \"run\"\nneeds = [\"plumed\", \"mbar\"]");
        let pack = parse(&text).expect("a pack");
        assert_eq!(pack.needs(), ["mbar", "plumed"]);
    }
}
