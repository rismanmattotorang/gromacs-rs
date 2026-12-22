// SPDX-License-Identifier: LGPL-2.1-or-later
//! Options in the style of GROMACS: `-name value`, and `-name` or `-noname` for switches.

use std::collections::BTreeMap;
use std::io::Write;

use gmx_core::{GmxError, GmxResult, RVec};

/// Writes a message.
///
/// # Errors
/// `FileIo` if that fails.
pub fn say(messages: &mut dyn Write, text: &str) -> GmxResult<()> {
    messages
        .write_all(text.as_bytes())
        .and_then(|()| messages.flush())
        .map_err(|e| GmxError::FileIo(format!("cannot write a message: {e}")))
}

/// What an option takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A switch, which is on or off by default.
    Switch(bool),
    /// A value, with the text of the default; none if the option is off without a value.
    Value(Option<&'static str>),
    /// As `Value` with a second text for the option without a value (`-cpi`).
    OptionalValue(&'static str),
    /// Numbers, with the text of the default.
    Values(Option<&'static str>),
}

/// An option of a command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Opt {
    /// Name without the dash.
    pub name: &'static str,
    /// What it takes.
    pub kind: Kind,
    /// One line for the help.
    pub help: &'static str,
}

/// The options of a command line.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Options {
    switches: BTreeMap<&'static str, bool>,
    values: BTreeMap<&'static str, String>,
    lists: BTreeMap<&'static str, Vec<String>>,
    set: Vec<&'static str>,
    /// Options given without their optional value.
    bare: Vec<&'static str>,
}

fn invalid(m: String) -> GmxError {
    GmxError::InvalidInput(m)
}

/// Whether an argument is an option, not a value: negative numbers are values.
fn is_option(arg: &str) -> bool {
    arg.strip_prefix('-').is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_alphabetic()))
}

impl Options {
    /// Reads `args`.
    ///
    /// # Errors
    /// `InvalidInput` for unknown options, options given twice and missing values.
    pub fn parse(known: &[Opt], args: &[String]) -> GmxResult<Self> {
        let mut out = Self::default();
        for option in known {
            match option.kind {
                Kind::Switch(on) => {
                    out.switches.insert(option.name, on);
                }
                Kind::Value(Some(v)) | Kind::Values(Some(v)) => {
                    out.values.insert(option.name, v.to_owned());
                }
                Kind::Value(None) | Kind::OptionalValue(_) | Kind::Values(None) => {}
            }
        }
        let mut args = args.iter().peekable();
        while let Some(arg) = args.next() {
            let name = arg
                .strip_prefix('-')
                .filter(|_| is_option(arg))
                .ok_or_else(|| invalid(format!("'{arg}' is not an option")))?;
            let find = |name: &str| known.iter().find(|o| o.name == name);
            let switch = |o: &&Opt| matches!(o.kind, Kind::Switch(_));
            let (option, on) = match (find(name), name.strip_prefix("no").and_then(find)) {
                (Some(o), _) => (o, true),
                (None, Some(o)) if switch(&o) => (o, false),
                _ => return Err(invalid(format!("unknown option '{arg}'"))),
            };
            if out.set.contains(&option.name) {
                return Err(invalid(format!("option '-{}' is given twice", option.name)));
            }
            out.set.push(option.name);
            let value = args.next_if(|v| !is_option(v));
            match (option.kind, value) {
                (Kind::Switch(_), None) => {
                    out.switches.insert(option.name, on);
                }
                (Kind::Switch(_), Some(v)) => {
                    return Err(invalid(format!("option '{arg}' takes no value, '{v}' is given")));
                }
                (Kind::OptionalValue(default), None) => {
                    out.bare.push(option.name);
                    out.values.insert(option.name, default.to_owned());
                }
                (Kind::Value(_) | Kind::Values(_), None) => {
                    return Err(invalid(format!("option '{arg}' needs a value")));
                }
                (Kind::Values(_), Some(v)) => {
                    let mut list = vec![v.clone()];
                    while let Some(v) = args.next_if(|v| !is_option(v)) {
                        list.push(v.clone());
                    }
                    out.values.insert(option.name, list.join(" "));
                    out.lists.insert(option.name, list);
                }
                (_, Some(v)) => {
                    out.values.insert(option.name, v.clone());
                }
            }
        }
        Ok(out)
    }

    /// Whether the command line has the option.
    #[must_use]
    pub fn is_set(&self, name: &str) -> bool {
        self.set.contains(&name)
    }

    /// Whether the option is given without its optional value.
    #[must_use]
    pub fn is_bare(&self, name: &str) -> bool {
        self.bare.contains(&name)
    }

    /// The state of a switch.
    #[must_use]
    pub fn switch(&self, name: &str) -> bool {
        self.switches.get(name).copied().unwrap_or(false)
    }

    /// The value of an option, if it has one.
    #[must_use]
    pub fn value(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }

    /// The values that were given for an option with several.
    #[must_use]
    pub fn list(&self, name: &str) -> &[String] {
        self.lists.get(name).map_or(&[], Vec::as_slice)
    }

    /// The value as a number.
    ///
    /// # Errors
    /// `InvalidInput` if it is none.
    pub fn number<T: std::str::FromStr>(&self, name: &str) -> GmxResult<Option<T>> {
        self.value(name)
            .map(|v| {
                v.parse().map_err(|_| invalid(format!("option '-{name}': not a number: '{v}'")))
            })
            .transpose()
    }

    /// The values as a vector. One value is for all of its components.
    ///
    /// # Errors
    /// `InvalidInput` if they are no numbers, or not one or three.
    pub fn vector(&self, name: &str) -> GmxResult<Option<RVec>> {
        let Some(text) = self.value(name) else { return Ok(None) };
        let number = |v: &str| {
            v.parse().map_err(|_| invalid(format!("option '-{name}': not a number: '{v}'")))
        };
        let list = text.split_whitespace().map(number).collect::<GmxResult<Vec<f32>>>()?;
        match list[..] {
            [a] => Ok(Some([a; 3])),
            [a, b, c] => Ok(Some([a, b, c])),
            _ => Err(invalid(format!("option '-{name}' needs 1 or 3 numbers, not '{text}'"))),
        }
    }
}

/// The help of a command.
#[must_use]
pub fn help(summary: &str, known: &[Opt]) -> String {
    let mut out = format!("{summary}\n\noptions:\n");
    for o in known {
        let (name, default) = match o.kind {
            Kind::Switch(on) => {
                (format!("-[no]{}", o.name), if on { " (yes)" } else { " (no)" }.to_owned())
            }
            Kind::Value(v) => {
                (format!("-{} <value>", o.name), v.map_or(String::new(), |v| format!(" ({v})")))
            }
            Kind::Values(v) => {
                (format!("-{} <vector>", o.name), v.map_or(String::new(), |v| format!(" ({v})")))
            }
            Kind::OptionalValue(v) => (format!("-{} [<value>]", o.name), format!(" ({v})")),
        };
        out += &format!("  {name:<20} {}{default}\n", o.help);
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    const KNOWN: [Opt; 6] = [
        Opt { name: "box", kind: Kind::Values(None), help: "edges" },
        Opt { name: "append", kind: Kind::Switch(true), help: "go on" },
        Opt { name: "nsteps", kind: Kind::Value(Some("-2")), help: "steps" },
        Opt { name: "x", kind: Kind::Value(None), help: "file" },
        Opt { name: "cpi", kind: Kind::OptionalValue("state.cpt"), help: "checkpoint" },
        Opt { name: "v", kind: Kind::Switch(false), help: "more" },
    ];

    fn parse(line: &str) -> GmxResult<Options> {
        let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        Options::parse(&KNOWN, &args)
    }

    #[test]
    fn options_are_read() {
        let o = parse("").unwrap();
        assert!(o.switch("append") && !o.switch("v") && !o.is_set("append"));
        assert_eq!(o.number::<i64>("nsteps").unwrap(), Some(-2));
        assert_eq!((o.value("x"), o.value("cpi")), (None, None));
        let o = parse("-noappend -nsteps -1 -cpi -v -x a.xtc").unwrap();
        assert!(!o.switch("append") && o.switch("v") && o.is_set("append"));
        assert_eq!(o.number::<i64>("nsteps").unwrap(), Some(-1));
        assert_eq!((o.value("x"), o.value("cpi")), (Some("a.xtc"), Some("state.cpt")));
        assert!(o.is_bare("cpi"));
        let o = parse("-cpi state.cpt").unwrap();
        assert!(o.value("cpi") == Some("state.cpt") && !o.is_bare("cpi"));
    }

    #[test]
    fn vectors_are_one_or_three_numbers() {
        let vector = |line| parse(line).unwrap().vector("box");
        assert_eq!(vector("").unwrap(), None);
        assert_eq!(vector("-box 2 -v").unwrap(), Some([2.0; 3]));
        assert_eq!(vector("-box 2 -3 .5 -v").unwrap(), Some([2.0, -3.0, 0.5]));
        assert!(vector("-box 2 3").is_err() && vector("-box 1 2 3 4").is_err());
        assert!(vector("-box a").is_err() && parse("-box -v").is_err());
    }

    #[test]
    fn mistakes_are_reported() {
        for line in ["-y", "y", "-x", "-nox a", "-v -nov", "-v yes", "-x a b", "-", "-nosteps 3"] {
            assert!(matches!(parse(line), Err(GmxError::InvalidInput(_))), "{line}");
        }
        assert!(parse("-nsteps ten").unwrap().number::<i64>("nsteps").is_err());
        let text = help("summary", &KNOWN);
        assert!(text.contains("-[no]append") && text.contains("-cpi [<value>]"));
    }
}
