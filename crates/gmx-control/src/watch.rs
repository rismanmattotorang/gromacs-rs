// SPDX-License-Identifier: LGPL-2.1-or-later
//! Reads the files of a run while it writes them.

use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use gmx_io::edr::{EdrFrame, EdrReader};
use gmx_io::xdr::XdrReader;
use gmx_io::xtc;

use crate::api::{Event, FRAME_MAGIC, Term};
use crate::{ControlError, ControlResult, failed};

/// Most bytes that one look at a file reads; the next look goes on from there.
const CHUNK: u64 = 8 << 20;

/// Follows the energies and the log of a run.
#[derive(Debug)]
pub struct Watcher {
    energies: PathBuf,
    log: PathBuf,
    /// The start of the energy file with the names, and where to read on.
    names: Vec<u8>,
    energies_read: u64,
    log_read: u64,
    /// The last bytes read of the two files. A run that goes on from a checkpoint cuts its
    /// files, and by the next look they can be longer than before.
    energies_end: Vec<u8>,
    log_end: Vec<u8>,
    after: Option<i64>,
    /// Step and time of the energies that were told.
    told: Vec<(i64, f64)>,
    /// Time in the run and on the clock at the first energies written since the start of the
    /// watch.
    speed_from: Option<(f64, Instant)>,
    /// All that was there at the start of the watch has been read.
    live: bool,
}

/// Up to `limit` bytes of a file from `from` on, and its length; nothing if there is no file.
fn read_from(path: &Path, from: u64, limit: u64) -> ControlResult<(Vec<u8>, u64)> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok((Vec::new(), 0)),
        Err(e) => return Err(failed("open", path)(e)),
    };
    let length = file.metadata().map_err(failed("read", path))?.len();
    let mut bytes = Vec::new();
    if from < length {
        file.seek(SeekFrom::Start(from)).map_err(failed("read", path))?;
        file.take(limit).read_to_end(&mut bytes).map_err(failed("read", path))?;
    }
    Ok((bytes, length))
}

/// Most bytes that are kept to see that a file is still the same.
const END: usize = 4096;

/// Whether the bytes before `read` are still `end`.
fn is_same(path: &Path, read: u64, end: &[u8]) -> ControlResult<bool> {
    let length = end.len() as u64;
    Ok(read_from(path, read.saturating_sub(length), length)?.0 == end)
}

/// Keeps the last bytes of what was read.
fn keep(end: &mut Vec<u8>, new: &[u8]) {
    end.extend_from_slice(&new[new.len().saturating_sub(END)..]);
    end.drain(..end.len().saturating_sub(END));
}

impl Watcher {
    /// Watches the run in `dir`, whose files are called `run`. Energies are told from the first
    /// step after `after`.
    #[must_use]
    pub fn new(dir: &Path, after: Option<i64>) -> Self {
        Self {
            energies: dir.join("run.edr"),
            log: dir.join("run.log"),
            names: Vec::new(),
            energies_read: 0,
            log_read: 0,
            energies_end: Vec::new(),
            log_end: Vec::new(),
            after,
            told: Vec::new(),
            speed_from: None,
            live: false,
        }
    }

    /// What is new since the last call.
    ///
    /// # Errors
    /// If a file cannot be read. A file that is not there yet, or that ends within a frame, is
    /// no error.
    pub fn poll(&mut self) -> ControlResult<Vec<Event>> {
        let mut events = Vec::new();
        self.poll_log(&mut events)?;
        let more = self.poll_energies(&mut events)?;
        self.live |= !more;
        Ok(events)
    }

    fn poll_log(&mut self, events: &mut Vec<Event>) -> ControlResult<()> {
        let again = !is_same(&self.log, self.log_read, &self.log_end)?;
        if again {
            (self.log_read, self.log_end) = (0, Vec::new());
        }
        let (bytes, _) = read_from(&self.log, self.log_read, CHUNK)?;
        let complete = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        if complete > 0 || again {
            self.log_read += complete as u64;
            keep(&mut self.log_end, &bytes[..complete]);
            let text = String::from_utf8_lossy(&bytes[..complete]).into_owned();
            events.push(Event::Log { text, again });
        }
        Ok(())
    }

    /// Whether there is more to read at once.
    fn poll_energies(&mut self, events: &mut Vec<Event>) -> ControlResult<bool> {
        if !is_same(&self.energies, self.energies_read, &self.energies_end)? {
            self.cut(events)?;
        }
        let (new, length) = read_from(&self.energies, self.energies_read, CHUNK)?;
        let mut bytes = self.names.clone();
        bytes.extend_from_slice(&new);
        // Until the names and the head of a first frame are there, this fails.
        let Ok(mut reader) = EdrReader::new(&bytes) else { return Ok(false) };
        let known = self.names.len();
        if known == 0 {
            self.names = bytes[..reader.position()].to_vec();
        }
        let mut frames = 0;
        let wrong = |e| ControlError::Internal(format!("{}: {e}", self.energies.display()));
        while let Some(frame) = reader.next_frame().map_err(wrong)? {
            frames += 1;
            let last = self.told.last().map(|t| t.0).max(self.after);
            if last.is_some_and(|last| frame.step <= last) {
                continue;
            }
            self.told.push((frame.step, frame.t));
            let terms = reader.names().iter().zip(&frame.energies);
            let terms = terms
                .map(|(name, energy)| Term {
                    name: name.name.clone(),
                    unit: name.unit.clone(),
                    value: energy.e.is_finite().then_some(energy.e),
                })
                .collect();
            let ns_per_day = if self.live { speed(&mut self.speed_from, &frame) } else { None };
            events.push(Event::Energies { step: frame.step, time: frame.t, terms, ns_per_day });
        }
        let read = reader.position() - known;
        self.energies_read += read as u64;
        keep(&mut self.energies_end, &new[..read]);
        Ok(frames > 0 && self.energies_read < length)
    }

    /// Finds the last step told that is still in the file, and starts to read it again.
    fn cut(&mut self, events: &mut Vec<Event>) -> ControlResult<()> {
        (self.names, self.energies_read, self.energies_end) = (Vec::new(), 0, Vec::new());
        self.speed_from = None;
        let bytes = match std::fs::read(&self.energies) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(failed("read", &self.energies)(e)),
        };
        let mut there = 0;
        if let Ok(mut reader) = EdrReader::new(&bytes) {
            // A damaged rest is found by the next look.
            while let Ok(Some(frame)) = reader.next_frame() {
                if self.told.get(there).is_some_and(|t| t.0 == frame.step) {
                    there += 1;
                }
            }
        }
        if there < self.told.len() {
            self.told.truncate(there);
            let last = self.told.last();
            events.push(Event::Cut { step: last.map(|t| t.0), time: last.map(|t| t.1) });
        }
        Ok(())
    }
}

fn speed(from: &mut Option<(f64, Instant)>, frame: &EdrFrame) -> Option<f64> {
    let Some((time, clock)) = *from else {
        *from = Some((frame.t, Instant::now()));
        return None;
    };
    let days = clock.elapsed().as_secs_f64() / 86400.0;
    // Frames that are found together say nothing about the speed.
    (days > 1e-6 && frame.t > time).then(|| (frame.t - time) / 1000.0 / days)
}

/// Which frames of a trajectory are asked for: those of steps `from..=to`, and of these the
/// first and every `stride`-th after it.
#[derive(Debug, Clone, Copy)]
pub struct FrameRange {
    /// First step.
    pub from: i64,
    /// Last step.
    pub to: i64,
    /// Distance between frames.
    pub stride: usize,
}

/// Gives the frames of the compressed trajectory at `path` to `send`, as `/frames` sends them,
/// until it returns `false`. A frame that is being written ends the file.
///
/// # Errors
/// `NotFound` if there is no trajectory, `Internal` if it is damaged.
pub fn frames(
    path: &Path,
    range: FrameRange,
    mut send: impl FnMut(Vec<u8>) -> bool,
) -> ControlResult<()> {
    let mut file = File::open(path)
        .map_err(|_| ControlError::NotFound("the job has no compressed trajectory".to_owned()))?;
    let wrong = |e| ControlError::Internal(format!("{}: {e}", path.display()));
    let (mut offset, mut in_range) = (0, 0_usize);
    loop {
        let read = |file: &mut File, length: usize| {
            let mut bytes = Vec::new();
            file.seek(SeekFrom::Start(offset))?;
            file.take(length as u64).read_to_end(&mut bytes)?;
            Ok::<_, std::io::Error>(bytes)
        };
        let head = read(&mut file, xtc::FRAME_INFO_BYTES).map_err(failed("read", path))?;
        let info = match xtc::frame_info(&head) {
            Ok(info) => info,
            Err(_) if head.len() < xtc::FRAME_INFO_BYTES => return Ok(()),
            Err(e) => return Err(wrong(e)),
        };
        let step = i64::from(info.step);
        if step > range.to {
            return Ok(());
        }
        if step >= range.from {
            if in_range.is_multiple_of(range.stride.max(1)) {
                let bytes = read(&mut file, info.len).map_err(failed("read", path))?;
                if bytes.len() < info.len {
                    return Ok(());
                }
                let frame = xtc::read_frame(&mut XdrReader::new(&bytes), None).map_err(wrong)?;
                if frame.is_some_and(|frame| !send(encode(&frame))) {
                    return Ok(());
                }
            }
            in_range += 1;
        }
        offset += info.len as u64;
    }
}

/// A frame as [`FRAME_MAGIC`] describes it.
fn encode(frame: &xtc::XtcFrame) -> Vec<u8> {
    let mut out = Vec::with_capacity(60 + 12 * frame.x.len());
    out.extend(FRAME_MAGIC);
    out.extend(i64::from(frame.step).to_le_bytes());
    out.extend(f64::from(frame.time).to_le_bytes());
    out.extend(frame.box_.as_flattened().iter().flat_map(|v| v.to_le_bytes()));
    // XTC has 32 bits for the number.
    out.extend((frame.x.len() as u32).to_le_bytes());
    out.extend(frame.x.as_flattened().iter().flat_map(|v| v.to_le_bytes()));
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use gmx_io::edr::EdrFile;

    /// Energies with frames at these steps, in the bytes of a file.
    fn energies(steps: &[i64]) -> Vec<u8> {
        let mut file = EdrFile::from_bytes(
            &std::fs::read(gmx_testkit::refdata::path("runs/md-vrescale.edr")).unwrap(),
        )
        .unwrap();
        let first = file.frames[0].clone();
        file.frames = steps
            .iter()
            .map(|&step| EdrFrame { step, t: 0.5 * step as f64, ..first.clone() })
            .collect();
        file.to_bytes().unwrap()
    }

    #[test]
    fn a_run_that_goes_on_from_a_checkpoint() {
        let dir = std::env::temp_dir().join(format!("gmx-control-watch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |steps: &[i64], log: &str| {
            std::fs::write(dir.join("run.edr"), energies(steps)).unwrap();
            std::fs::write(dir.join("run.log"), log).unwrap();
        };
        // What a client has: a cut takes back, all else is added.
        let (mut steps, mut log) = (Vec::new(), String::new());
        let mut watcher = Watcher::new(&dir, None);
        let mut look = |cuts: usize| {
            let mut found = 0;
            for event in watcher.poll().unwrap() {
                match event {
                    Event::Energies { step, time, .. } => {
                        assert_eq!(time, 0.5 * step as f64);
                        steps.push(step);
                    }
                    Event::Cut { step, time } => {
                        assert_eq!(time, step.map(|s| 0.5 * s as f64));
                        steps.retain(|&s| Some(s) <= step);
                        found += 1;
                    }
                    Event::Log { text, again } => {
                        if again {
                            log.clear();
                        }
                        log.push_str(&text);
                    }
                    other => panic!("{other:?}"),
                }
            }
            assert_eq!(found, cuts);
            (steps.clone(), log.clone())
        };
        assert_eq!(look(0), (vec![], String::new()));
        write(&[0, 10, 20, 25], "start\nstop at 25\nhalf a li");
        assert_eq!(look(0), (vec![0, 10, 20, 25], "start\nstop at 25\n".into()));
        assert_eq!(look(0).0.len(), 4);
        // Longer than before at the next look, but the last step has gone.
        write(&[0, 10, 20, 30, 40, 50], "start\ngoes on\nand so on\n");
        assert_eq!(look(1), (vec![0, 10, 20, 30, 40, 50], "start\ngoes on\nand so on\n".into()));
        // Shorter, and then the same again.
        write(&[0, 10], "start\n");
        assert_eq!(look(1), (vec![0, 10], "start\n".into()));
        write(&[0, 10, 20], "start\nmore\n");
        assert_eq!(look(0), (vec![0, 10, 20], "start\nmore\n".into()));
        write(&[5], "");
        assert_eq!(look(1), (vec![5], String::new()));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
