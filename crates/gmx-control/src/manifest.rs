// SPDX-License-Identifier: LGPL-2.1-or-later
//! The manifest of a run: everything needed to say what was run, with what, and what came
//! out — and enough to run it again.
//!
//! §7.1 of `docs/gui-spec.md`. The point of it is traceability by content: every file it
//! names is named by its BLAKE3 hash, so a result can be traced back to exactly the bytes
//! that made it, and a run can be submitted again from the manifest alone.
//!
//! What this build does not know, the manifest says it does not know, rather than leaving
//! the field out and letting a reader assume. The checks are the clearest case: a run
//! input file arrives here already built, so this server ran no checks over the settings
//! that made it, and the manifest says exactly that.

use crate::api::{
    Artefact, Job, Manifest, ManifestChecks, ManifestFile, ManifestParams, ManifestTiming,
    ManifestWorkflow, MaxwarnOverride,
};
use crate::conductor::Conductor;
use crate::store::Store;
use crate::{ControlError, ControlResult};

/// What the `schema` field says. A reader that does not know this name should stop rather
/// than guess at the fields.
pub const SCHEMA: &str = "gromacs-rs/manifest/1";

/// The manifest of a job.
///
/// # Errors
/// `NotFound` when there is no such job, and those of the store.
pub fn of_job(
    store: &Store,
    conductor: &Conductor,
    id: i64,
    simd: &str,
    version: &str,
) -> ControlResult<Manifest> {
    let job = store.job(id)?;
    let input = store.artefact(&job.tpr).ok();
    let bytes =
        input.as_ref().and_then(|path| std::fs::metadata(path).ok()).map_or(0, |meta| meta.len());
    let inputs = vec![ManifestFile {
        name: "run.tpr".to_owned(),
        role: "tpr".to_owned(),
        blake3: job.tpr.clone(),
        bytes,
    }];
    let produced = job
        .outputs
        .iter()
        .map(|out| ManifestFile {
            name: out.name.clone(),
            role: role_of(&out.name).to_owned(),
            blake3: out.artefact.hash.clone(),
            bytes: out.artefact.size,
        })
        .collect();
    let workflow = workflow_of(conductor, id);
    let maxwarn = workflow.as_ref().and_then(|w| w.maxwarn.clone()).unwrap_or_default();
    Ok(Manifest {
        schema: SCHEMA.to_owned(),
        gromacs_rs_version: version.to_owned(),
        engine_blake3: job.engine.clone(),
        platform: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        simd: simd.to_owned(),
        devices: Vec::new(),
        inputs,
        params: ManifestParams {
            name: job.name.clone(),
            threads: job.threads,
            nsteps: job.nsteps,
            timestep: job.timestep.clone(),
            atoms: job.atoms,
            parent: job.parent,
        },
        checks: checks_of(&job),
        maxwarn_overrides: maxwarn,
        workflow: workflow.map(|w| w.detail),
        produced,
        timing: ManifestTiming {
            created: job.created,
            started: job.started,
            ended: job.ended,
            steps: job.nsteps,
            ns_per_day: None,
        },
    })
}

/// What a manifest says about the checks that were run.
///
/// This build submits a run input file that something else built, so it ran no check over
/// the settings inside it. Saying `"not run here"` is the whole point: a manifest that
/// left the field out would read, to anyone skimming it, as though the checks had passed.
fn checks_of(job: &Job) -> ManifestChecks {
    let post_run = match job.error.as_deref() {
        None => "the program ended without an error".to_owned(),
        Some(error) => format!("the program failed: {error}"),
    };
    ManifestChecks {
        mdp_validation: "not run here: the control plane is given a run input file, not \
                         the settings that made it. `gmx grompp` checked them when it \
                         made the file"
            .to_owned(),
        structure: "not run here: the structure is inside the run input file".to_owned(),
        post_run,
    }
}

/// What a file of a run is for, by its name.
fn role_of(name: &str) -> &'static str {
    match name.rsplit('.').next().unwrap_or_default() {
        "edr" => "energies",
        "log" => "log",
        "trr" | "xtc" => "trajectory",
        "cpt" => "checkpoint",
        "gro" | "pdb" => "structure",
        _ => "other",
    }
}

/// The workflow a job belongs to, when it belongs to one.
struct Belongs {
    detail: ManifestWorkflow,
    maxwarn: Option<Vec<MaxwarnOverride>>,
}

fn workflow_of(conductor: &Conductor, job: i64) -> Option<Belongs> {
    let (stored, workflow, step) = conductor.workflow_of_job(job)?;
    let parameters = workflow.progress.plan.answers.clone();
    Some(Belongs {
        detail: ManifestWorkflow {
            pack: stored.pack,
            id: stored.id,
            version: workflow.progress.plan.pack.clone(),
            step,
            parameters,
        },
        maxwarn: workflow.maxwarn.map(|one| vec![one]),
    })
}

/// Reads a manifest and says what would be submitted to run it again.
///
/// Nothing is guessed at: the run input file must be in this store, by the hash the
/// manifest names. When it is not, the error names that hash, because that is what has to
/// be fetched for the run to be reproduced.
///
/// # Errors
/// `BadRequest` when the manifest is of a schema this build does not know or names no run
/// input file; `NotFound` when the file it names is not here.
pub fn resubmit_of(store: &Store, manifest: &Manifest) -> ControlResult<crate::api::NewJob> {
    if manifest.schema != SCHEMA {
        return Err(ControlError::BadRequest(format!(
            "this is a `{}` manifest; this build knows `{SCHEMA}`",
            manifest.schema
        )));
    }
    let Some(input) = manifest.inputs.iter().find(|f| f.role == "tpr") else {
        return Err(ControlError::BadRequest(
            "this manifest names no run input file, so there is nothing to run".to_owned(),
        ));
    };
    store.artefact(&input.blake3).map_err(|_| {
        ControlError::NotFound(format!(
            "the run input file {} is not in this store; the run cannot be reproduced \
             without the bytes themselves",
            input.blake3
        ))
    })?;
    Ok(crate::api::NewJob {
        name: manifest.params.name.clone(),
        tpr: input.blake3.clone(),
        threads: manifest.params.threads,
        nsteps: (manifest.params.nsteps >= 0).then_some(manifest.params.nsteps),
    })
}

/// Puts the manifest into the store as a file of its own, so that it has a hash like
/// everything else and can be fetched again unchanged.
///
/// # Errors
/// Those of the store.
pub fn keep(store: &Store, manifest: &Manifest) -> ControlResult<Artefact> {
    let text = serde_json::to_vec_pretty(manifest)
        .map_err(|e| ControlError::Internal(format!("cannot write JSON: {e}")))?;
    store.put(&text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{ManifestFile, ManifestParams};

    fn manifest() -> Manifest {
        Manifest {
            schema: SCHEMA.to_owned(),
            gromacs_rs_version: "0.1.0".to_owned(),
            engine_blake3: "e".repeat(64),
            platform: "linux x86_64".to_owned(),
            simd: "AVX2".to_owned(),
            devices: Vec::new(),
            inputs: vec![ManifestFile {
                name: "run.tpr".to_owned(),
                role: "tpr".to_owned(),
                blake3: "a".repeat(64),
                bytes: 10,
            }],
            params: ManifestParams {
                name: "a run".to_owned(),
                threads: Some(2),
                nsteps: 50,
                timestep: "0.002".to_owned(),
                atoms: 648,
                parent: None,
            },
            checks: ManifestChecks {
                mdp_validation: "not run here".to_owned(),
                structure: "not run here".to_owned(),
                post_run: "the program ended without an error".to_owned(),
            },
            maxwarn_overrides: Vec::new(),
            workflow: None,
            produced: Vec::new(),
            timing: ManifestTiming {
                created: 1,
                started: Some(2),
                ended: Some(3),
                steps: 50,
                ns_per_day: None,
            },
        }
    }

    #[test]
    fn a_manifest_of_another_schema_is_refused_rather_than_read_hopefully() {
        let store = scratch();
        let mut other = manifest();
        other.schema = "something/else/9".to_owned();
        let error = resubmit_of(&store, &other).expect_err("another schema");
        assert!(matches!(error, ControlError::BadRequest(_)), "{error}");
    }

    #[test]
    fn a_manifest_with_no_run_input_file_is_refused() {
        let store = scratch();
        let mut empty = manifest();
        empty.inputs.clear();
        assert!(matches!(resubmit_of(&store, &empty), Err(ControlError::BadRequest(_))));
    }

    #[test]
    fn a_run_input_file_this_store_has_not_got_is_named_in_the_error() {
        let store = scratch();
        let error = resubmit_of(&store, &manifest()).expect_err("not here");
        let ControlError::NotFound(said) = error else { panic!("expected NotFound") };
        assert!(said.contains(&"a".repeat(64)), "{said}");
    }

    #[test]
    fn a_manifest_whose_file_is_here_says_what_to_submit() {
        let store = scratch();
        let kept = store.put(b"pretend run input").expect("a file");
        let mut one = manifest();
        one.inputs[0].blake3 = kept.hash.clone();
        let new = resubmit_of(&store, &one).expect("a job");
        assert_eq!(
            (new.tpr, new.name, new.threads, new.nsteps),
            (kept.hash, "a run".to_owned(), Some(2), Some(50))
        );
    }

    #[test]
    fn a_run_with_no_end_asks_for_no_end_when_it_is_run_again() {
        let store = scratch();
        let kept = store.put(b"pretend run input").expect("a file");
        let mut one = manifest();
        one.inputs[0].blake3 = kept.hash;
        one.params.nsteps = -1;
        assert_eq!(resubmit_of(&store, &one).expect("a job").nsteps, None);
    }

    #[test]
    fn a_manifest_kept_in_the_store_comes_back_as_it_was() {
        let store = scratch();
        let kept = keep(&store, &manifest()).expect("kept");
        let path = store.artefact(&kept.hash).expect("the file");
        let read: Manifest =
            serde_json::from_slice(&std::fs::read(path).expect("read")).expect("a manifest");
        assert_eq!(read, manifest());
    }

    #[test]
    fn what_a_file_is_for_is_told_by_its_name() {
        assert_eq!(role_of("run.edr"), "energies");
        assert_eq!(role_of("run.xtc"), "trajectory");
        assert_eq!(role_of("run.cpt"), "checkpoint");
        assert_eq!(role_of("notes"), "other");
    }

    /// A store in a directory of this test's own. It is left behind when the test ends,
    /// in the system's temporary directory, which is where such things belong.
    fn scratch() -> Store {
        let name = format!("gmx-manifest-{}-{:?}", std::process::id(), std::thread::current().id());
        let root =
            std::env::temp_dir().join(name.replace(|c: char| !c.is_alphanumeric() && c != '-', ""));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("a directory");
        // A store must belong to its owner alone, as the store itself checks.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))
                .expect("a directory of our own");
        }
        Store::open(&root).expect("a store")
    }
}
