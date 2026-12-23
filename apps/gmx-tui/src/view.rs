// SPDX-License-Identifier: LGPL-2.1-or-later
//! Draws the [`Model`].

use gmx_control::api::JobState;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Gauge, Paragraph, Row, Sparkline, Table, TableState};

use crate::model::{Curve, Model};

const KEYS: &str = "↑↓ choose   s stop   c checkpoint   f fork   q quit";

const fn color(state: JobState) -> Color {
    match state {
        JobState::Queued => Color::Yellow,
        JobState::Running => Color::Cyan,
        JobState::Finished => Color::Green,
        JobState::Cancelled => Color::DarkGray,
        JobState::Failed | JobState::Interrupted => Color::Red,
    }
}

/// Draws everything.
pub fn draw(frame: &mut Frame<'_>, model: &Model) {
    let [title, middle, log, foot] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Fill(3),
        Constraint::Fill(2),
        Constraint::Length(1),
    ])
    .areas(frame.area());
    let [jobs, details] =
        Layout::horizontal([Constraint::Percentage(45), Constraint::Fill(1)]).areas(middle);
    let machine = model.system.as_ref().map_or_else(
        || " gromacs-rs   no server".to_owned(),
        |s| {
            format!(
                " gromacs-rs {}   {} {}, {} threads, {}, {} job(s) at a time",
                s.version, s.os, s.arch, s.threads, s.simd, s.max_running
            )
        },
    );
    frame
        .render_widget(Line::styled(machine, Style::new().add_modifier(Modifier::REVERSED)), title);
    draw_jobs(frame, model, jobs);
    draw_details(frame, model, details);
    draw_log(frame, model, log);
    let foot_text = if model.message.is_empty() { KEYS } else { &model.message };
    frame.render_widget(Line::raw(format!(" {foot_text}")), foot);
}

fn draw_jobs(frame: &mut Frame<'_>, model: &Model, area: Rect) {
    let rows = model.jobs.iter().map(|job| {
        Row::new([
            Span::raw(job.id.to_string()),
            Span::styled(job.state.name(), color(job.state)),
            Span::raw(job.atoms.to_string()),
            Span::raw(job.name.as_str()),
        ])
    });
    let widths =
        [Constraint::Length(5), Constraint::Length(11), Constraint::Length(9), Constraint::Fill(1)];
    let table = Table::new(rows, widths)
        .header(Row::new(["id", "state", "atoms", "name"]).style(Modifier::BOLD))
        .row_highlight_style(Modifier::REVERSED)
        .block(Block::bordered().title(" Jobs "));
    let at = model.jobs.iter().position(|j| Some(j.id) == model.selected);
    let mut state = TableState::new().with_selected(at);
    frame.render_stateful_widget(table, area, &mut state);
}

fn draw_details(frame: &mut Frame<'_>, model: &Model, area: Rect) {
    let block = Block::bordered().title(match model.job() {
        Some(job) => format!(" {} · {} ", job.id, job.name),
        None => " No job ".to_owned(),
    });
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let Some(job) = model.job() else { return };
    if let Some(error) = &job.error {
        frame.render_widget(Paragraph::new(error.as_str()).style(Color::Red), inner);
        return;
    }
    let [gauge, curves] =
        Layout::vertical([Constraint::Length(1), Constraint::Fill(1)]).areas(inner);
    let speed = model.speed.map_or_else(String::new, |s| format!("   {s:.1} ns/day"));
    let (step, time) = model.progress.unwrap_or((0, 0.0));
    let label = match model.part_done() {
        Some(part) => format!("{:.0} %   step {step}   {time:.1} ps{speed}", 100.0 * part),
        None => format!("step {step}   {time:.1} ps{speed}"),
    };
    let done = Gauge::default()
        .ratio(model.part_done().unwrap_or(0.0))
        .label(label)
        .gauge_style(color(job.state));
    frame.render_widget(done, gauge);
    let count = model.curves.len().min(usize::from(curves.height / 2)).max(1);
    let areas = Layout::vertical(vec![Constraint::Fill(1); count]).split(curves);
    for (curve, area) in model.curves.iter().zip(areas.iter()) {
        draw_curve(frame, curve, *area);
    }
}

/// The heights of a curve between its least (1) and its greatest value (`top`).
fn heights(values: impl Iterator<Item = f64> + Clone, top: u64) -> Vec<u64> {
    let least = values.clone().fold(f64::INFINITY, f64::min);
    let greatest = values.clone().fold(f64::NEG_INFINITY, f64::max);
    let scale = (greatest - least).max(f64::MIN_POSITIVE);
    values.map(|v| 1 + ((v - least) / scale * (top - 1) as f64).round() as u64).collect()
}

fn draw_curve(frame: &mut Frame<'_>, curve: &Curve, area: Rect) {
    let [title, picture] =
        Layout::vertical([Constraint::Length(1), Constraint::Fill(1)]).areas(area);
    let last = curve.values.back().copied().unwrap_or(0.0);
    let text = format!("{} {last:.6} {}", curve.name, curve.unit);
    frame.render_widget(Line::styled(text, Modifier::BOLD), title);
    let first = curve.values.len().saturating_sub(usize::from(picture.width));
    let data = heights(curve.values.iter().skip(first).copied(), 64);
    let line = Sparkline::default().data(data).max(64).style(Color::Cyan);
    frame.render_widget(line, picture);
}

fn draw_log(frame: &mut Frame<'_>, model: &Model, area: Rect) {
    let block = Block::bordered().title(" Log ");
    let first = model.log.len().saturating_sub(usize::from(block.inner(area).height));
    let lines: Vec<Line<'_>> =
        model.log.iter().skip(first).map(|l| Line::raw(l.as_str())).collect();
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmx_control::api::{Event, Job, Term};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn text(model: &Model, width: u16, height: u16) -> String {
        let Ok(mut terminal) = Terminal::new(TestBackend::new(width, height));
        let Ok(_) = terminal.draw(|frame| draw(frame, model));
        let buffer = terminal.backend().buffer();
        let rows = buffer.content().chunks(usize::from(width));
        rows.map(|row| row.iter().map(|c| c.symbol()).collect::<String>() + "\n").collect()
    }

    fn job(state: JobState, error: Option<&str>) -> Job {
        Job {
            id: 7,
            name: "lysozyme".to_owned(),
            state,
            tpr: String::new(),
            engine: String::new(),
            threads: None,
            atoms: 21087,
            nsteps: 400,
            timestep: "0.002".to_owned(),
            parent: None,
            created: 0,
            started: None,
            ended: None,
            error: error.map(str::to_owned),
            outputs: Vec::new(),
        }
    }

    #[test]
    fn what_is_on_the_screen() {
        let mut model = Model::default();
        let empty = text(&model, 100, 30);
        assert!(empty.contains("no server") && empty.contains("No job"), "{empty}");
        model.set_jobs(vec![job(JobState::Running, None)]);
        for step in [0, 100] {
            let value = Some(300.0 + step as f64);
            let term = Term { name: "Temperature".to_owned(), unit: "K".to_owned(), value };
            let ns_per_day = Some(12.34);
            model.event(7, Event::Energies { step, time: 0.2, terms: vec![term], ns_per_day });
        }
        model.event(7, Event::Log { text: "first\nlast line\n".to_owned(), again: false });
        let shown = text(&model, 100, 30);
        for part in
            ["lysozyme", "running", "21087", "25 %", "step 100", "12.3 ns/day", "Temperature 400"]
        {
            assert!(shown.contains(part), "no {part}:\n{shown}");
        }
        assert!(shown.contains("last line") && shown.contains("q quit"), "{shown}");
        model.set_jobs(vec![job(JobState::Failed, Some("LINCS warning"))]);
        assert!(text(&model, 100, 30).contains("LINCS warning"));
        // Small terminals are no reason to fail.
        for (width, height) in [(1, 1), (10, 3), (30, 8), (400, 5)] {
            text(&model, width, height);
        }
    }

    #[test]
    fn heights_of_a_curve() {
        assert_eq!(heights([1.0, 3.0, 2.0].into_iter(), 65), [1, 65, 33]);
        assert_eq!(heights([5.0, 5.0].into_iter(), 65), [1, 1]);
        assert!(heights(std::iter::empty(), 65).is_empty());
    }
}
