// Generated from the `serde` types of `gmx-control` by `cargo xtask ui types`. Do not edit.
/**
 * What an analysis measured.
 */
export type AnalysisAnswer = {
  /**
   * What was measured: `rmsd`.
   */
  id: string;
  /**
   * What it is called on a screen.
   */
  title: string;
  /**
   * What the x axis is.
   */
  x_name: string;
  /**
   * Its unit, or empty.
   */
  x_unit: string;
  /**
   * The lines.
   */
  series: Array<AnalysisSeries>;
  /**
   * What the numbers are, and what they are not. Shown beside the chart, not hidden.
   */
  notes: Array<string>;
  /**
   * How many frames it took.
   */
  frames: number;
  /**
   * How many atoms the selection chose.
   */
  atoms: number;
  /**
   * What the selection could not answer squarely.
   */
  warnings: Array<string>;
};

/**
 * One analysis this build can run, and what it needs to be told.
 */
export type AnalysisKind = {
  /**
   * Its name in a request: `rmsd`.
   */
  id: string;
  /**
   * What it is called on a screen.
   */
  title: string;
  /**
   * What it measures, in one line.
   */
  summary: string;
  /**
   * Which fields of [`NewAnalysis`] beyond `selection` it uses: `second`, `axis`,
   * `bins`, `cutoff`.
   */
  uses: Array<string>;
};

/**
 * One line of a chart, or one column of a table.
 */
export type AnalysisSeries = {
  /**
   * What it is.
   */
  name: string;
  /**
   * The unit of its values, or empty where there is none.
   */
  unit: string;
  /**
   * The values, as pairs of x and y.
   */
  points: Array<[number, number]>;
};

/**
 * A file in the store.
 */
export type Artefact = {
  /**
   * BLAKE3 hash of the content, 64 hexadecimal digits.
   */
  hash: string;
  /**
   * Size in bytes.
   */
  size: number;
};

/**
 * Something that happened in a run.
 */
export type Event =
  | {
      type: "state";
      /**
       * The state.
       */
      state: JobState;
    }
  | {
      type: "energies";
      /**
       * The step.
       */
      step: number;
      /**
       * Its time in ps.
       */
      time: number;
      /**
       * All terms of the energy file.
       */
      terms: Array<Term>;
      /**
       * Speed since the client connected, once it can be measured.
       */
      ns_per_day: number | null;
    }
  | {
      type: "cut";
      /**
       * The last step that still counts; `None` if none does.
       */
      step: number | null;
      /**
       * Its time in ps.
       */
      time: number | null;
    }
  | {
      type: "log";
      /**
       * Complete lines.
       */
      text: string;
      /**
       * These are the first lines of a log that was cut in the same way, and not more lines.
       */
      again: boolean;
    }
  | {
      type: "problem";
      /**
       * The reason.
       */
      error: string;
    };

/**
 * A request to go on from the last checkpoint of a job as a new one.
 */
export type Fork = {
  /**
   * Name; that of the first job if missing.
   */
  name: string | null;
  /**
   * Threads; as the first job if missing.
   */
  threads: number | null;
  /**
   * Number of steps, counted from the start of the first job, if it changes.
   */
  nsteps: number | null;
};

/**
 * A request to run again exactly what a manifest describes.
 */
export type FromManifest = {
  /**
   * The manifest, as it was given out.
   */
  manifest: Manifest;
  /**
   * What to call the new run; the old name if missing.
   */
  name: string | null;
};

/**
 * A job. Times are seconds since 1970.
 */
export type Job = {
  /**
   * Its number.
   */
  id: number;
  /**
   * Its name.
   */
  name: string;
  /**
   * Where it is.
   */
  state: JobState;
  /**
   * Hash of the run input file.
   */
  tpr: string;
  /**
   * Hash of the program that runs it.
   */
  engine: string;
  /**
   * Threads; `None` for all of the machine.
   */
  threads: number | null;
  /**
   * Number of atoms.
   */
  atoms: number;
  /**
   * Number of steps from the start; -1 for no end.
   */
  nsteps: number;
  /**
   * Length of a step as text (ps), so that it stays as it is.
   */
  timestep: string;
  /**
   * The job whose checkpoint this one started from.
   */
  parent: number | null;
  /**
   * When it was submitted.
   */
  created: number;
  /**
   * When it was started last.
   */
  started: number | null;
  /**
   * When it ended.
   */
  ended: number | null;
  /**
   * What the program said when it failed.
   */
  error: string | null;
  /**
   * The files it wrote, once it has ended.
   */
  outputs: Array<Output>;
};

/**
 * Where a job is on its way.
 */
export type JobState = "queued" | "running" | "finished" | "cancelled" | "failed" | "interrupted";

/**
 * Everything needed to say what a run was, and enough to run it again. See §7.1 of
 * `docs/gui-spec.md`.
 */
export type Manifest = {
  /**
   * What shape this manifest is: `gromacs-rs/manifest/1`.
   */
  schema: string;
  /**
   * The version of the program that wrote it.
   */
  gromacs_rs_version: string;
  /**
   * BLAKE3 of the program that ran the job.
   */
  engine_blake3: string;
  /**
   * The operating system and the architecture it ran on.
   */
  platform: string;
  /**
   * The widest vectors the kernels used.
   */
  simd: string;
  /**
   * The accelerators it used; empty when it used none.
   */
  devices: Array<string>;
  /**
   * The files that went in.
   */
  inputs: Array<ManifestFile>;
  /**
   * What it was asked for, and what that came to.
   */
  params: ManifestParams;
  /**
   * What was checked, and what was not checked here.
   */
  checks: ManifestChecks;
  /**
   * Every time a warning was allowed past zero, with the reason given for it.
   */
  maxwarn_overrides: Array<MaxwarnOverride>;
  /**
   * The workflow it was a step of, when it was.
   */
  workflow: ManifestWorkflow | null;
  /**
   * The files that came out.
   */
  produced: Array<ManifestFile>;
  /**
   * When it ran, and how far.
   */
  timing: ManifestTiming;
};

/**
 * What was checked, in words. A field that says "not run here" means exactly that.
 */
export type ManifestChecks = {
  /**
   * What was checked about the settings of the run.
   */
  mdp_validation: string;
  /**
   * What was checked about the structure.
   */
  structure: string;
  /**
   * What is known about how it ended.
   */
  post_run: string;
};

/**
 * A file a manifest names, by its content.
 */
export type ManifestFile = {
  /**
   * What it is called.
   */
  name: string;
  /**
   * What it is for: `tpr`, `energies`, `log`, `trajectory`, `checkpoint`, `structure`.
   */
  role: string;
  /**
   * BLAKE3 of its content.
   */
  blake3: string;
  /**
   * Its size in bytes.
   */
  bytes: number;
};

/**
 * What a run was asked for, and what that came to.
 */
export type ManifestParams = {
  /**
   * What it was called.
   */
  name: string;
  /**
   * Threads; `None` for all of the machine.
   */
  threads: number | null;
  /**
   * Steps from the start; -1 for no end.
   */
  nsteps: number;
  /**
   * Length of a step (ps), as text.
   */
  timestep: string;
  /**
   * Atoms in the system.
   */
  atoms: number;
  /**
   * The job whose checkpoint it started from.
   */
  parent: number | null;
};

/**
 * When a run ran, and how far it got.
 */
export type ManifestTiming = {
  /**
   * When it was submitted.
   */
  created: number;
  /**
   * When it was last started.
   */
  started: number | null;
  /**
   * When it ended.
   */
  ended: number | null;
  /**
   * Steps it was asked for.
   */
  steps: number;
  /**
   * Nanoseconds a day, when it was measured. Never guessed at: `None` means nobody
   * measured it, not that it was slow.
   */
  ns_per_day: number | null;
};

/**
 * The workflow a run was a step of.
 */
export type ManifestWorkflow = {
  /**
   * The pack, by its id.
   */
  pack: string;
  /**
   * The workflow's number on this server.
   */
  id: number;
  /**
   * The pack the plan came from, as the plan recorded it.
   */
  version: string;
  /**
   * Which step of the plan it was.
   */
  step: string;
  /**
   * The answers the workflow was started with.
   */
  parameters: { [key in string]: string };
};

/**
 * Raising `-maxwarn`, and the reason a person typed for it.
 */
export type MaxwarnOverride = {
  /**
   * How many warnings are to be allowed past zero.
   */
  count: number;
  /**
   * Why, in the words of whoever asked for it. Not optional, and not a tick box.
   */
  justification: string;
  /**
   * Who asked. The server does not know its people, so this is what the client said.
   */
  who: string | null;
};

/**
 * A request to measure something over the frames of a job.
 */
export type NewAnalysis = {
  /**
   * The job whose trajectory is measured.
   */
  job: number;
  /**
   * What to measure: the `id` of an [`AnalysisKind`].
   */
  kind: string;
  /**
   * The atoms to measure, in the selection language.
   */
  selection: string;
  /**
   * The other group, for an analysis that needs two.
   */
  second: string | null;
  /**
   * First step to take, if not the first written.
   */
  from: number | null;
  /**
   * Last step to take.
   */
  to: number | null;
  /**
   * Take one frame in this many.
   */
  stride: number | null;
  /**
   * The axis a profile is taken along: `x`, `y` or `z`.
   */
  axis: string | null;
  /**
   * How many bins a profile or a function has.
   */
  bins: number | null;
  /**
   * How far a function reaches, in nm.
   */
  cutoff: number | null;
};

/**
 * A request to run something.
 */
export type NewJob = {
  /**
   * What people call it.
   */
  name: string;
  /**
   * Hash of the run input file (`.tpr`), which must be in the store.
   */
  tpr: string;
  /**
   * Threads; all of the machine if missing.
   */
  threads: number | null;
  /**
   * Number of steps in place of the one in the file.
   */
  nsteps: number | null;
};

/**
 * A request for the plan of a pack.
 */
export type NewPlan = {
  /**
   * The pack: `B5`.
   */
  pack: string;
  /**
   * The answers, by parameter name. What is missing is taken from the defaults.
   */
  answers: { [key in string]: string };
};

/**
 * A selection to evaluate over the system of a job or of a file in the store.
 */
export type NewSelection = {
  /**
   * The selection, in the language of [`gmx_select`].
   */
  text: string;
  /**
   * The job whose system it is evaluated over.
   */
  job: number | null;
  /**
   * Hash of a file in the store, when the selection is not over a job.
   */
  structure: string | null;
  /**
   * Which atoms the indices count: `all` (the default) or `trajectory`, the atoms a
   * frame of the compressed trajectory holds.
   */
  atoms: string | null;
  /**
   * First step at or after which a frame of the trajectory is taken for the
   * coordinates; those of the run input file if missing.
   */
  frame: number | null;
  /**
   * Most indices to answer with; the rest are left out and `truncated` says so.
   */
  limit: number | null;
};

/**
 * A request to start a workflow: the pack, the answers, and a run input file for each
 * step that is to be run.
 *
 * This build makes no run input files, so a step it is to run must be given one. A step
 * with no file is skipped when it comes up, with that said in the open rather than the
 * workflow quietly doing less than the plan showed.
 */
export type NewWorkflow = {
  /**
   * The pack, by its id: `B5`.
   */
  pack: string;
  /**
   * What to call this run of it; the pack's name if missing.
   */
  name: string | null;
  /**
   * The answers, by parameter name.
   */
  answers: { [key in string]: string };
  /**
   * A run input file for a step, by the step's id in the plan (`run.2`), each the hash
   * of a file in the store.
   */
  inputs: { [key in string]: string };
  /**
   * Threads for every job it submits; all of the machine if missing.
   */
  threads: number | null;
  /**
   * Why a warning was raised past zero, when one was. Without this, raising it is
   * refused: see §7.3 of the specification.
   */
  maxwarn: MaxwarnOverride | null;
};

/**
 * One term of a run's energy file, with what it did over the run.
 */
export type ObservedTerm = {
  /**
   * Its name in the energy file.
   */
  name: string;
  /**
   * Its unit.
   */
  unit: string;
  /**
   * Time in ps and the value, thinned for a chart.
   */
  points: Array<[number, number]>;
  /**
   * Its mean over the run.
   */
  mean: number | null;
  /**
   * How far the last tenth sits from the tenth before it, as a fraction of its range:
   * a hint that it had not settled, not a test of equilibration.
   */
  drift: number | null;
  /**
   * Whether it changed at all.
   */
  moved: boolean;
};

/**
 * A file that a job wrote.
 */
export type Output = {
  /**
   * Its name.
   */
  name: string;
  /**
   * BLAKE3 hash of the content, 64 hexadecimal digits.
   */
  hash: string;
  /**
   * Size in bytes.
   */
  size: number;
};

/**
 * One question a pack's wizard asks.
 */
export type PackParameter = {
  /**
   * How a step refers to it.
   */
  name: string;
  /**
   * `integer`, `number`, `text`, `choice`, `flag`, `atoms` or `file`.
   */
  kind: string;
  /**
   * The question.
   */
  label: string;
  /**
   * One or two lines under it.
   */
  help: string | null;
  /**
   * The answer when none is given.
   */
  default: string | null;
  /**
   * Smallest value, for a number.
   */
  min: number | null;
  /**
   * Largest value, for a number.
   */
  max: number | null;
  /**
   * What a choice may take.
   */
  choices: Array<string>;
  /**
   * The unit, shown beside the field.
   */
  unit: string | null;
};

/**
 * Something a pack needs that is not in this program.
 */
export type PackRequirement = {
  /**
   * `forcefield`, `tool` or `data`.
   */
  kind: string;
  /**
   * Its name.
   */
  name: string;
  /**
   * What it is needed for.
   */
  why: string;
  /**
   * Where it comes from.
   */
  from: string | null;
};

/**
 * One step of a plan.
 */
export type PlannedStep = {
  /**
   * `run`, or `run.3` when the step repeats.
   */
  id: string;
  /**
   * The step of the pack it came from.
   */
  step: string;
  /**
   * What it is called.
   */
  label: string;
  /**
   * `build`, `prepare`, `run`, `analyse`, `report` or `manual`.
   */
  kind: string;
  /**
   * The steps that must be done before it.
   */
  after: Array<string>;
  /**
   * What it does, in a sentence.
   */
  note: string | null;
  /**
   * Its settings, with the answers filled in.
   */
  options: { [key in string]: string };
  /**
   * What it needs that this build may not have.
   */
  needs: Array<string>;
  /**
   * Why this build cannot run it, when it cannot.
   */
  blocked: string | null;
};

/**
 * Why a request failed.
 */
export type Problem = {
  /**
   * The reason.
   */
  error: string;
};

/**
 * What a selection chose.
 */
export type Selected = {
  /**
   * Whether the selection could be read and answered; when not, `error` says why and
   * the indices are empty. A selection that is still being typed is not an error of
   * the request, so this answer has status 200 either way.
   */
  ok: boolean;
  /**
   * Why it could not be read, in a sentence.
   */
  error: string | null;
  /**
   * Where in the text the trouble is, in bytes.
   */
  start: number;
  /**
   * One past the last byte of the trouble.
   */
  end: number;
  /**
   * How many atoms were chosen.
   */
  count: number;
  /**
   * How many atoms the system has.
   */
  total: number;
  /**
   * The chosen atoms, counted from 0 in the order of the system.
   */
  indices: Array<number>;
  /**
   * Whether the indices were cut short by `limit`.
   */
  truncated: boolean;
  /**
   * What the evaluator could not answer exactly.
   */
  warnings: Array<string>;
};

/**
 * The machine and the program.
 */
export type System = {
  /**
   * Version of the server.
   */
  version: string;
  /**
   * Operating system.
   */
  os: string;
  /**
   * Architecture of the processor.
   */
  arch: string;
  /**
   * Number of threads that the machine runs at the same time.
   */
  threads: number;
  /**
   * Widest vectors that the kernels use.
   */
  simd: string;
  /**
   * BLAKE3 hash of the program that runs jobs.
   */
  engine: string;
  /**
   * Jobs that may run at the same time.
   */
  max_running: number;
};

/**
 * An energy, temperature or pressure.
 */
export type Term = {
  /**
   * Its name in the energy file.
   */
  name: string;
  /**
   * Its unit.
   */
  unit: string;
  /**
   * Its value; `null` stands for one that is not a number.
   */
  value: number | null;
};

/**
 * One word of the selection language, for completion and for help.
 */
export type Word = {
  /**
   * The word itself.
   */
  word: string;
  /**
   * What kind of word it is: `class`, `property`, `number`, `operator`, `by`,
   * `distance` or `everything`.
   */
  kind: string;
  /**
   * One line on what it selects.
   */
  help: string;
};

/**
 * A workflow with its steps and where each one stands.
 */
export type WorkflowDetail = {
  /**
   * The workflow itself.
   */
  workflow: WorkflowSummary;
  /**
   * The answers it was started with.
   */
  answers: { [key in string]: string };
  /**
   * What the result does not mean.
   */
  caveats: Array<string>;
  /**
   * What the plan needs and this build has not.
   */
  missing: Array<string>;
  /**
   * The steps, in the order of the plan.
   */
  steps: Array<WorkflowStep>;
};

/**
 * A workflow pack: one of the sequences of steps the domain work is made of.
 */
export type WorkflowPack = {
  /**
   * Short identifier: `B1`, `H5`.
   */
  id: string;
  /**
   * What it is called.
   */
  name: string;
  /**
   * `cosmetics` or `healthcare`.
   */
  domain: string;
  /**
   * What it does.
   */
  summary: string;
  /**
   * What it reports.
   */
  reports: Array<string>;
  /**
   * What the result does **not** mean.
   */
  caveats: Array<string>;
  /**
   * Roughly what it costs.
   */
  cost: string;
  /**
   * The observable the pack itself was checked against.
   */
  reference: string | null;
  /**
   * Force fields, programs and data it needs.
   */
  requires: Array<PackRequirement>;
  /**
   * What the person is asked, in order.
   */
  parameters: Array<PackParameter>;
  /**
   * How many steps it has, before any repeat is expanded.
   */
  steps: number;
  /**
   * What it needs that this build has not.
   */
  missing: Array<string>;
};

/**
 * What a pack would do with those answers.
 */
export type WorkflowPlan = {
  /**
   * The pack it came from.
   */
  pack: string;
  /**
   * Its name.
   */
  name: string;
  /**
   * The answers, with the defaults filled in.
   */
  answers: { [key in string]: string };
  /**
   * The steps, in an order that respects what comes before what.
   */
  steps: Array<PlannedStep>;
  /**
   * What the plan needs and this build has not.
   */
  missing: Array<string>;
  /**
   * What the result does not mean.
   */
  caveats: Array<string>;
  /**
   * How many of the steps this build can run.
   */
  runnable: number;
};

/**
 * One step of a workflow, and where it stands.
 */
export type WorkflowStep = {
  /**
   * Its id in the plan: `run.2`.
   */
  id: string;
  /**
   * What it is called.
   */
  label: string;
  /**
   * `build`, `prepare`, `run`, `analyse`, `report` or `manual`.
   */
  kind: string;
  /**
   * The steps that must be done before it.
   */
  after: Array<string>;
  /**
   * What it does, in a sentence, and — for a step a file was given for — that it does
   * not wait for the steps that would have made that file.
   */
  note: string | null;
  /**
   * `waiting`, `running`, `done`, `failed` or `skipped`.
   */
  state: string;
  /**
   * The job that ran it, when one did.
   */
  job: number | null;
  /**
   * Why it failed or was skipped.
   */
  why: string | null;
  /**
   * Its settings, with the answers filled in.
   */
  options: { [key in string]: string };
};

/**
 * A workflow as it stands, without its steps.
 */
export type WorkflowSummary = {
  /**
   * Its number.
   */
  id: number;
  /**
   * The pack it came from.
   */
  pack: string;
  /**
   * What it is called.
   */
  name: string;
  /**
   * `running`, `finished` or `stopped`.
   */
  standing: string;
  /**
   * When it was started, in seconds since the epoch.
   */
  created: number;
  /**
   * When it ended, if it has.
   */
  ended: number | null;
  /**
   * How many steps are done.
   */
  done: number;
  /**
   * How many steps the plan has.
   */
  total: number;
};
