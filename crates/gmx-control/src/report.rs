// SPDX-License-Identifier: LGPL-2.1-or-later
//! A report of one run: a single HTML file that opens anywhere, with nothing fetched.
//!
//! A report is what a person sends to a colleague, attaches to a notebook, or opens in
//! two years. So it carries no script, no stylesheet and no picture from anywhere else:
//! the charts are SVG written into the file, and everything the page says is in the file
//! itself. It also carries what the run was — the hashes of its input, its engine and
//! its options — because a chart without its provenance is decoration.

use gmx_io::edr::EdrReader;

use crate::api::Job;
use crate::{ControlError, ControlResult};

/// How many points one chart of the report holds; a longer run is thinned, evenly.
pub const POINTS: usize = 600;

/// One term of the energy file over the run.
#[derive(Debug, Clone, PartialEq)]
pub struct Observable {
    /// Its name in the energy file.
    pub name: String,
    /// Its unit.
    pub unit: String,
    /// Time in ps and the value.
    pub points: Vec<[f64; 2]>,
}

impl Observable {
    /// Its mean, when it has points.
    #[must_use]
    pub fn mean(&self) -> Option<f64> {
        if self.points.is_empty() {
            return None;
        }
        Some(self.points.iter().map(|p| p[1]).sum::<f64>() / self.points.len() as f64)
    }

    /// Its smallest and largest value.
    #[must_use]
    pub fn range(&self) -> Option<(f64, f64)> {
        let first = self.points.first()?[1];
        Some(
            self.points
                .iter()
                .fold((first, first), |(low, high), p| (low.min(p[1]), high.max(p[1]))),
        )
    }

    /// Whether it changed at all over the run.
    #[must_use]
    pub fn moved(&self) -> bool {
        self.range().is_some_and(|(low, high)| high > low)
    }

    /// How far the last tenth of the run sits from the tenth before it, as a fraction of
    /// the whole range: a number that says "this had not settled" when it is large.
    #[must_use]
    pub fn drift(&self) -> Option<f64> {
        let n = self.points.len();
        if n < 20 {
            return None;
        }
        let tenth = n / 10;
        let mean_of =
            |part: &[[f64; 2]]| part.iter().map(|p| p[1]).sum::<f64>() / part.len() as f64;
        let last = mean_of(self.points.get(n - tenth..)?);
        let before = mean_of(self.points.get(n - 2 * tenth..n - tenth)?);
        let (low, high) = self.range()?;
        let span = high - low;
        if span <= 0.0 {
            return Some(0.0);
        }
        Some((last - before) / span)
    }
}

/// Every term of an energy file, over the whole run, thinned to at most `most` points.
///
/// # Errors
/// `BadRequest` when the bytes are not an energy file.
pub fn observables(bytes: &[u8], most: usize) -> ControlResult<Vec<Observable>> {
    let bad = |e: gmx_core::GmxError| ControlError::BadRequest(format!("the energy file: {e}"));
    let mut reader = EdrReader::new(bytes).map_err(bad)?;
    let names: Vec<(String, String)> =
        reader.names().iter().map(|n| (n.name.clone(), n.unit.clone())).collect();
    let mut series: Vec<Observable> = names
        .iter()
        .map(|(name, unit)| Observable {
            name: name.clone(),
            unit: unit.clone(),
            points: Vec::new(),
        })
        .collect();
    while let Some(frame) = reader.next_frame().map_err(bad)? {
        for (i, term) in frame.energies.iter().enumerate() {
            if let Some(one) = series.get_mut(i) {
                one.points.push([frame.t, term.e]);
            }
        }
    }
    for one in &mut series {
        one.points = thin(&one.points, most);
    }
    Ok(series)
}

/// At most `most` points, evenly spread, keeping the first and the last.
#[must_use]
pub fn thin(points: &[[f64; 2]], most: usize) -> Vec<[f64; 2]> {
    if most == 0 {
        return Vec::new();
    }
    if points.len() <= most {
        return points.to_vec();
    }
    let step = points.len() as f64 / most as f64;
    let mut out: Vec<[f64; 2]> =
        (0..most).filter_map(|i| points.get((i as f64 * step) as usize).copied()).collect();
    if let (Some(last), Some(end)) = (points.last(), out.last_mut()) {
        *end = *last;
    }
    out
}

/// The report of a run as one HTML file.
#[must_use]
pub fn report(job: &Job, observables: &[Observable], notes: &[String]) -> String {
    let mut html = String::with_capacity(16 * 1024);
    html.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    html.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    html.push_str(&format!("<title>{} — GROMACS-RS run {}</title>\n", escape(&job.name), job.id));
    html.push_str(STYLE);
    html.push_str("</head>\n<body>\n<main>\n");
    html.push_str(&format!(
        "<h1>{}</h1>\n<p class=\"lead\">Run {} · {} · {} atoms · {} steps of {} ps</p>\n",
        escape(&job.name),
        job.id,
        escape(&format!("{:?}", job.state).to_lowercase()),
        job.atoms,
        job.nsteps,
        escape(&job.timestep)
    ));

    html.push_str("<h2>What this run was</h2>\n<table class=\"facts\">\n");
    let fact = |name: &str, value: String| format!("<tr><th>{name}</th><td>{value}</td></tr>\n");
    html.push_str(&fact("Run input (hash)", code(&job.tpr)));
    html.push_str(&fact("Engine (hash)", code(&job.engine)));
    html.push_str(&fact(
        "Threads",
        job.threads.map_or_else(|| "every one of the machine".to_owned(), |t| t.to_string()),
    ));
    if let Some(parent) = job.parent {
        html.push_str(&fact("Went on from run", parent.to_string()));
    }
    if let Some(error) = &job.error {
        html.push_str(&fact("It failed", escape(error)));
    }
    html.push_str("</table>\n");

    if !job.outputs.is_empty() {
        html.push_str("<h2>What it wrote</h2>\n<table class=\"facts\">\n");
        for output in &job.outputs {
            html.push_str(&format!(
                "<tr><th>{}</th><td>{}</td></tr>\n",
                escape(&output.name),
                code(&output.artefact.hash)
            ));
        }
        html.push_str("</table>\n");
    }

    html.push_str("<h2>What it did</h2>\n");
    if observables.is_empty() {
        html.push_str("<p>This run wrote no energies.</p>\n");
    }
    // A term that never moved says one thing, and a chart of a straight line says it
    // worse than a number does.
    let (moving, flat): (Vec<&Observable>, Vec<&Observable>) =
        observables.iter().filter(|o| o.points.len() >= 2).partition(|o| o.moved());
    for one in moving {
        html.push_str("<figure>\n");
        html.push_str(&format!(
            "<figcaption><strong>{}</strong> <span>{}</span></figcaption>\n",
            escape(&one.name),
            escape(&one.unit)
        ));
        html.push_str(&chart(one));
        html.push_str("<table class=\"facts\">\n");
        if let Some(mean) = one.mean() {
            html.push_str(&format!("<tr><th>mean</th><td>{}</td></tr>\n", number(mean)));
        }
        if let Some((low, high)) = one.range() {
            html.push_str(&format!(
                "<tr><th>range</th><td>{} to {}</td></tr>\n",
                number(low),
                number(high)
            ));
        }
        if let Some(drift) = one.drift() {
            html.push_str(&format!(
                "<tr><th>drift over the last tenth</th><td>{} of its range</td></tr>\n",
                number(drift)
            ));
        }
        html.push_str("</table>\n</figure>\n");
    }
    if !flat.is_empty() {
        html.push_str("<h2>Terms that did not move</h2>\n<table class=\"facts\">\n");
        for one in flat {
            let value = one.points.first().map_or(0.0, |p| p[1]);
            html.push_str(&format!(
                "<tr><th>{}</th><td>{} {}</td></tr>\n",
                escape(&one.name),
                number(value),
                escape(&one.unit)
            ));
        }
        html.push_str("</table>\n");
    }

    html.push_str("<h2>What this report does not say</h2>\n<ul>\n");
    for note in notes {
        html.push_str(&format!("<li>{}</li>\n", escape(note)));
    }
    for note in [
        "A run that finished is not a run that is right. The force field, the box, the \
         ensemble, the equilibration and the convergence were chosen by a person, and \
         this report repeats those choices rather than judging them.",
        "Drift is the difference between the last tenth of the run and the tenth before \
         it, as a fraction of the whole range. It is a hint that something had not \
         settled, not a test of equilibration.",
        "Every number here comes from the files of this run. Nothing was fetched, and \
         this file needs nothing from the network to be read again.",
    ] {
        html.push_str(&format!("<li>{}</li>\n", escape(note)));
    }
    html.push_str("</ul>\n");
    html.push_str(&format!(
        "<footer>GROMACS-RS {} · run {} · this file is self-contained</footer>\n",
        env!("CARGO_PKG_VERSION"),
        job.id
    ));
    html.push_str("</main>\n</body>\n</html>\n");
    html
}

/// One chart as SVG, written into the page.
fn chart(one: &Observable) -> String {
    const WIDTH: f64 = 720.0;
    const HEIGHT: f64 = 200.0;
    const PAD: f64 = 8.0;
    let (low, high) = match one.range() {
        Some(range) => range,
        None => return String::new(),
    };
    let first = one.points.first().map_or(0.0, |p| p[0]);
    let last = one.points.last().map_or(1.0, |p| p[0]);
    let span_x = if last > first { last - first } else { 1.0 };
    let span_y = if high > low { high - low } else { 1.0 };
    let mut path = String::with_capacity(one.points.len() * 16);
    for (i, point) in one.points.iter().enumerate() {
        let x = PAD + (point[0] - first) / span_x * (WIDTH - 2.0 * PAD);
        let y = HEIGHT - PAD - (point[1] - low) / span_y * (HEIGHT - 2.0 * PAD);
        path.push_str(if i == 0 { "M" } else { "L" });
        path.push_str(&format!("{x:.1} {y:.1} "));
    }
    format!(
        "<svg viewBox=\"0 0 {WIDTH} {HEIGHT}\" role=\"img\" aria-label=\"{} against time\">\
         <path d=\"{}\" fill=\"none\" stroke=\"#2563eb\" stroke-width=\"1.5\"/></svg>\n\
         <p class=\"axis\"><span>{} ps</span><span>{} ps</span></p>\n",
        escape(&one.name),
        path.trim_end(),
        number(first),
        number(last)
    )
}

/// A number with enough digits to be read and no more.
fn number(value: f64) -> String {
    if !value.is_finite() {
        return "—".to_owned();
    }
    let size = value.abs();
    if size != 0.0 && (size < 1e-3 || size >= 1e6) {
        format!("{value:.3e}")
    } else {
        format!("{value:.4}").trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// Text that cannot close a tag or open an attribute, whatever it holds.
#[must_use]
pub fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

fn code(text: &str) -> String {
    format!("<code>{}</code>", escape(text))
}

const STYLE: &str = r#"<style>
:root { color-scheme: light dark; }
body { margin: 0; background: #f6f7fb; color: #10131a;
  font: 15px/1.55 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 820px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 32px 0 10px; }
.lead { color: #4a5265; margin: 0 0 8px; }
table.facts { width: 100%; border-collapse: collapse; margin: 8px 0 0; }
table.facts th { text-align: left; font-weight: 500; color: #4a5265; width: 15em;
  padding: 5px 8px 5px 0; vertical-align: top; }
table.facts td { padding: 5px 0; }
code { font: 13px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace; word-break: break-all; }
figure { margin: 20px 0 0; padding: 14px 16px; background: #fff; border: 1px solid #dfe3ea;
  border-radius: 10px; }
figcaption { display: flex; justify-content: space-between; margin-bottom: 6px; }
figcaption span { color: #767f93; font-size: 13px; }
svg { width: 100%; height: auto; display: block; }
.axis { display: flex; justify-content: space-between; color: #767f93; font-size: 12px;
  margin: 2px 0 0; }
ul { padding-left: 1.1em; color: #4a5265; }
footer { margin-top: 40px; color: #767f93; font-size: 12px; }
@media (prefers-color-scheme: dark) {
  body { background: #0e1117; color: #e8ecf4; }
  .lead, table.facts th, ul { color: #a7b0c2; }
  figure { background: #161a23; border-color: #272d3a; }
}
</style>
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Artefact, JobState, Output};

    fn job() -> Job {
        Job {
            id: 7,
            name: "bilayer <script>".to_owned(),
            state: JobState::Finished,
            tpr: "a".repeat(64),
            engine: "b".repeat(64),
            threads: Some(4),
            atoms: 923,
            nsteps: 1000,
            timestep: "0.002".to_owned(),
            parent: None,
            created: 0,
            started: Some(1),
            ended: Some(2),
            error: None,
            outputs: vec![Output {
                name: "run.xtc".to_owned(),
                artefact: Artefact { hash: "c".repeat(64), size: 10 },
            }],
        }
    }

    fn rising() -> Observable {
        Observable {
            name: "Temperature".to_owned(),
            unit: "K".to_owned(),
            points: (0..100).map(|i| [f64::from(i) * 0.1, 300.0 + f64::from(i)]).collect(),
        }
    }

    #[test]
    fn the_report_names_the_run_and_what_it_came_from() {
        let html = report(&job(), &[rising()], &[]);
        assert!(html.contains("Run 7"), "{html}");
        assert!(html.contains(&"a".repeat(64)), "the run input is named by its hash");
        assert!(html.contains(&"b".repeat(64)), "and so is the engine");
    }

    #[test]
    fn a_name_cannot_carry_markup_into_the_report() {
        let html = report(&job(), &[], &[]);
        assert!(!html.contains("<script>"), "a job name is text, not markup");
        assert!(html.contains("&lt;script&gt;"));
    }

    #[test]
    fn the_report_fetches_nothing() {
        let html = report(&job(), &[rising()], &[]);
        for forbidden in ["http://", "https://", "<script", "src="] {
            assert!(!html.contains(forbidden), "a report must open with no network: {forbidden}");
        }
    }

    #[test]
    fn a_chart_is_drawn_for_every_term_that_has_points() {
        let html = report(&job(), &[rising()], &[]);
        assert_eq!(html.matches("<svg").count(), 1);
        assert!(html.contains("Temperature"));
    }

    #[test]
    fn a_term_with_one_point_is_left_out_rather_than_drawn_as_a_dot() {
        let one = Observable {
            name: "Pressure".to_owned(),
            unit: "bar".to_owned(),
            points: vec![[0.0, 1.0]],
        };
        let html = report(&job(), &[one], &[]);
        assert!(!html.contains("<svg"), "{html}");
    }

    #[test]
    fn a_term_that_never_moved_is_named_rather_than_drawn() {
        let flat = Observable {
            name: "Connect Bonds".to_owned(),
            unit: "kJ/mol".to_owned(),
            points: (0..50).map(|i| [f64::from(i), 0.0]).collect(),
        };
        let html = report(&job(), &[rising(), flat], &[]);
        assert_eq!(html.matches("<svg").count(), 1, "only the one that moved is drawn");
        assert!(html.contains("Terms that did not move"));
        assert!(html.contains("Connect Bonds"));
    }

    #[test]
    fn the_report_says_what_it_does_not_say() {
        let html = report(&job(), &[rising()], &[]);
        assert!(html.contains("does not say"));
        assert!(html.contains("is not a run that is right"));
    }

    #[test]
    fn a_term_that_keeps_climbing_shows_its_drift() {
        let drift = rising().drift().expect("a drift");
        assert!(drift > 0.05, "{drift}");
    }

    #[test]
    fn a_term_that_sits_still_drifts_by_nothing() {
        let steady = Observable {
            name: "Volume".to_owned(),
            unit: "nm^3".to_owned(),
            points: (0..100).map(|i| [f64::from(i), 10.0]).collect(),
        };
        assert_eq!(steady.drift(), Some(0.0));
    }

    #[test]
    fn a_short_run_is_not_given_a_drift_it_cannot_support() {
        let short = Observable {
            name: "Volume".to_owned(),
            unit: "nm^3".to_owned(),
            points: (0..5).map(|i| [f64::from(i), 10.0]).collect(),
        };
        assert_eq!(short.drift(), None);
    }

    #[test]
    fn a_long_run_is_thinned_and_keeps_its_ends() {
        let points: Vec<[f64; 2]> = (0..5000).map(|i| [f64::from(i), f64::from(i)]).collect();
        let fewer = thin(&points, 100);
        assert_eq!(fewer.len(), 100);
        assert_eq!(fewer.first(), points.first());
        assert_eq!(fewer.last(), points.last());
    }

    #[test]
    fn a_short_run_is_left_as_it_is() {
        let points: Vec<[f64; 2]> = (0..10).map(|i| [f64::from(i), 1.0]).collect();
        assert_eq!(thin(&points, 100), points);
    }
}
