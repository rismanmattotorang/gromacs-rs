// SPDX-License-Identifier: LGPL-2.1-or-later
// Mol* embedded directly (SPECS §10: no wrapper package), behind an interface of ours,
// so that a change in Mol* is confined to this file.

import type { Frame as MolFrame } from "molstar/lib/mol-model/structure/coordinates";
import { Coordinates, Time } from "molstar/lib/mol-model/structure/coordinates";
import { PluginConfig } from "molstar/lib/mol-plugin/config";
import {
  PluginStateTransform,
  PluginStateObject as SO,
} from "molstar/lib/mol-plugin-state/objects";
import { StateTransforms } from "molstar/lib/mol-plugin-state/transforms";
import { createPluginUI } from "molstar/lib/mol-plugin-ui";
import type { PluginUIContext } from "molstar/lib/mol-plugin-ui/context";
import { renderReact18 } from "molstar/lib/mol-plugin-ui/react18";
import { DefaultPluginUISpec } from "molstar/lib/mol-plugin-ui/spec";
import { MolScriptBuilder as MS } from "molstar/lib/mol-script/language/builder";
import type { Expression } from "molstar/lib/mol-script/language/expression";
import { StateSelection } from "molstar/lib/mol-state";
import { ParamDefinition as PD } from "molstar/lib/mol-util/param-definition";
import type { Frame } from "../api/frames";
import { toCoordinates } from "./coordinates";
import { colouringOf, representationOf } from "./representations";

/**
 * The atoms at `indices` as a Mol* expression. Indices are turned into ranges first: a
 * selection is nearly always whole residues or molecules, so a handful of ranges stands
 * for thousands of atoms, and an expression of ranges is both smaller and faster than a
 * set of every index.
 */
function expressionOf(indices: number[]): Expression {
  const sorted = [...indices].sort((a, b) => a - b);
  const ranges: [number, number][] = [];
  for (const index of sorted) {
    const last = ranges[ranges.length - 1];
    if (last && index === last[1] + 1) last[1] = index;
    else if (!last || index !== last[1]) ranges.push([index, index]);
  }
  const source = MS.struct.atomProperty.core.sourceIndex();
  const tests = ranges.map(([from, to]) =>
    from === to ? MS.core.rel.eq([source, from]) : MS.core.rel.inRange([source, from, to]),
  );
  return MS.struct.generator.atomGroups({
    "atom-test": tests.length === 1 ? tests[0] : MS.core.logic.or(tests),
  });
}

/** Our frames as a state object, so that the live trajectory is an ordinary Mol* node. */
/** A trajectory of no atoms, as the default of the parameter below: `Coordinates.create`
 *  reads the first frame, so an empty list cannot stand there. */
function noFrames(): Coordinates {
  const empty: MolFrame = {
    elementCount: 0,
    time: Time(0, "ps"),
    x: [],
    y: [],
    z: [],
    xyzOrdering: { isIdentity: true },
  };
  return Coordinates.create([empty], Time(0, "ps"), Time(0, "ps"));
}

export const StudioCoordinates = PluginStateTransform.BuiltIn({
  name: "studio-coordinates",
  display: { name: "Frames from gmx-control" },
  from: SO.Root,
  to: SO.Molecule.Coordinates,
  params: {
    coordinates: PD.Value<Coordinates>(noFrames(), { isHidden: true }),
    label: PD.Text("trajectory", { isHidden: true }),
  },
})({
  apply({ params }) {
    return new SO.Molecule.Coordinates(params.coordinates, {
      label: params.label,
      description: `${params.coordinates.frames.length} frames`,
    });
  },
});

/** What a viewer holds while a structure is loaded. */
export interface Loaded {
  /** How many frames the trajectory has now. */
  frames: number;
  /** Which frame is shown. */
  index: number;
}

/**
 * One viewer. Owns a Mol* plugin, the structure and the live trajectory.
 *
 * The parts of Mol*'s own interface that would duplicate ours (its left panel, its
 * sequence view) are off: Studio's controls, selections and charts drive it instead,
 * and two sets of controls over one scene is how a front end becomes confusing.
 */
export class Viewer {
  private plugin: PluginUIContext | null = null;
  private coordinatesRef: string | null = null;
  /** The model read from the structure file, the topology of the trajectory. */
  private staticModelRef: string | null = null;
  /** The model that follows the trajectory, once there is one. */
  private modelRef: string | null = null;
  private structureRef: string | null = null;
  private frames: Frame[] = [];
  /** Changes to the state tree happen one at a time. */
  private queue: Promise<void> = Promise.resolve();

  /** Starts Mol* inside `target`. */
  async mount(target: HTMLElement): Promise<void> {
    if (this.plugin) return;
    const spec = DefaultPluginUISpec();
    this.plugin = await createPluginUI({
      target,
      render: renderReact18,
      spec: {
        ...spec,
        layout: {
          initial: {
            isExpanded: false,
            showControls: false,
            controlsDisplay: "reactive",
          },
        },
        config: [
          // Studio's own controls drive the scene; two sets of controls over one scene
          // is how a front end becomes confusing (docs/gui-spec.md §4.4).
          [PluginConfig.Viewport.ShowAnimation, false],
          [PluginConfig.Viewport.ShowTrajectoryControls, false],
          [PluginConfig.Viewport.ShowScreenshotControls, false],
          [PluginConfig.Viewport.ShowSelectionMode, false],
          [PluginConfig.Viewport.ShowControls, false],
          [PluginConfig.Viewport.ShowSettings, false],
          [PluginConfig.Viewport.ShowExpand, false],
        ],
      },
    });
  }

  /** Lets go of the plugin and its WebGL context. */
  dispose(): void {
    this.plugin?.dispose();
    this.plugin = null;
    this.coordinatesRef = null;
    this.staticModelRef = null;
    this.modelRef = null;
    this.structureRef = null;
    this.frames = [];
  }

  get ready(): boolean {
    return this.plugin !== null;
  }

  /** The plugin, for the few places that need Mol* itself. */
  get context(): PluginUIContext | null {
    return this.plugin;
  }

  /** Loads a structure given as GRO text, replacing whatever was there. */
  async loadStructure(text: string, label: string): Promise<void> {
    const plugin = this.plugin;
    if (!plugin) throw new Error("the viewer is not mounted");
    await plugin.clear();
    this.frames = [];
    this.coordinatesRef = null;
    this.modelRef = null;
    this.structureRef = null;
    const data = await plugin.builders.data.rawData({ data: text, label });
    const trajectory = await plugin.builders.structure.parseTrajectory(data, "gro");
    const model = await plugin.builders.structure.createModel(trajectory);
    this.staticModelRef = model.ref;
    const structure = await plugin.builders.structure.createStructure(model);
    this.structureRef = structure.ref;
    await this.draw(structure.ref);
  }

  /**
   * Draws a structure the way PyMOL's default does: a cartoon over what is polymer and
   * sticks over everything else.
   *
   * Mol*'s own presets build components from selection queries and draw nothing at all
   * when none of them matches — which is what happens to a slab of lipids, a micelle or
   * any other system that is not a protein with a ligand. Studio therefore asks for the
   * representations itself, over the whole structure, so that a scene is never silently
   * empty.
   */
  private async draw(structureRef: string): Promise<void> {
    const plugin = this.plugin;
    if (!plugin) return;
    const representation = plugin.builders.structure.representation;
    await representation.addRepresentation(structureRef, {
      type: "ball-and-stick",
      typeParams: { sizeFactor: 0.25 },
      color: "element-symbol",
    });
    const polymer = await plugin.builders.structure.tryCreateComponentStatic(
      structureRef,
      "polymer",
    );
    if (polymer) {
      await representation.addRepresentation(polymer, { type: "cartoon" });
    }
    plugin.managers.camera.reset();
  }

  /**
   * Replaces the trajectory with these frames and shows `index`.
   *
   * The first batch builds the chain: our coordinates, a trajectory of the loaded model
   * and those coordinates, a model at one index, and the structure drawn from it. Later
   * batches change the coordinates of that same node, so Mol* keeps the representation,
   * the camera and the selection and only the positions change.
   *
   * Frames arrive while a batch is still being applied, so the work is queued: two
   * builders over one state tree is how a node loses its parent.
   */
  async setFrames(frames: Frame[], index: number): Promise<void> {
    this.queue = this.queue
      .then(() => this.applyFrames(frames, index))
      .catch((e: unknown) => {
        console.error("the viewer could not take the frames", e);
      });
    return this.queue;
  }

  private async applyFrames(frames: Frame[], index: number): Promise<void> {
    const plugin = this.plugin;
    const staticModel = this.staticModelRef;
    if (!plugin || !staticModel || frames.length === 0) return;
    this.frames = frames;
    const coordinates = toCoordinates(frames);
    if (this.coordinatesRef && this.modelRef) {
      const update = plugin.state.data.build();
      update.to(this.coordinatesRef).update({ coordinates, label: "trajectory" });
      update.to(this.modelRef).update(StateTransforms.Model.ModelFromTrajectory, (old) => ({
        ...old,
        modelIndex: Math.max(0, Math.min(index, frames.length - 1)),
      }));
      await update.commit();
      return;
    }
    const build = plugin.state.data.build();
    const coordinatesNode = build
      .toRoot()
      .apply(StudioCoordinates, { coordinates, label: "trajectory" });
    const model = build
      .toRoot()
      .apply(StateTransforms.Model.TrajectoryFromModelAndCoordinates, {
        modelRef: staticModel,
        coordinatesRef: coordinatesNode.ref,
      })
      .apply(StateTransforms.Model.ModelFromTrajectory, {
        modelIndex: Math.max(0, Math.min(index, frames.length - 1)),
      });
    const structure = model.apply(StateTransforms.Model.StructureFromModel);
    await build.commit();
    this.coordinatesRef = coordinatesNode.ref;
    this.modelRef = model.ref;
    // The structure made at load time is replaced by the one that follows the
    // trajectory, so that only one structure is drawn.
    const old = this.structureRef;
    this.structureRef = structure.ref;
    if (old) await plugin.state.data.build().delete(old).commit();
    await this.draw(structure.ref);
  }

  /** Shows one frame of the trajectory. */
  async showFrame(index: number): Promise<void> {
    const plugin = this.plugin;
    const modelRef = this.modelRef;
    if (!plugin || !modelRef || this.frames.length === 0) return;
    const clamped = Math.max(0, Math.min(index, this.frames.length - 1));
    this.queue = this.queue
      .then(() =>
        plugin.state.data
          .build()
          .to(modelRef)
          .update(StateTransforms.Model.ModelFromTrajectory, (old) => ({
            ...old,
            modelIndex: clamped,
          }))
          .commit(),
      )
      .catch((e: unknown) => {
        console.error("the viewer could not show that frame", e);
      });
    return this.queue;
  }

  /** Turns a representation on or off, with PyMOL's name for it. */
  async show(name: string, on = true): Promise<void> {
    const plugin = this.plugin;
    const structure = this.structureRef;
    if (!plugin || !structure) return;
    const representation = representationOf(name);
    if (!representation) throw new Error(`there is no representation called '${name}'`);
    if (!on) {
      await this.hideAll();
      return;
    }
    await plugin.builders.structure.representation.addRepresentation(structure, {
      type: representation.type as never,
      typeParams: representation.params as never,
    });
  }

  /**
   * Draws the atoms at `indices` — the answer of `/v1/select` over the same set of atoms
   * the viewer was given — as `representation`, in their own component so that they can
   * be hidden again on their own.
   *
   * The indices count the atoms of the structure in file order, which is what Mol* calls
   * the source index, so no name or residue number has to agree between the two.
   */
  async showSelection(
    label: string,
    indices: number[],
    representationName = "sticks",
    colouring?: string,
  ): Promise<number> {
    const plugin = this.plugin;
    const structure = this.structureRef;
    if (!plugin || !structure || indices.length === 0) return 0;
    const representation = representationOf(representationName);
    if (!representation)
      throw new Error(`there is no representation called '${representationName}'`);
    const expression = expressionOf(indices);
    const key = `gmx-selection-${label}`;
    const component = await plugin.builders.structure.tryCreateComponentFromExpression(
      structure,
      expression,
      key,
      { label },
    );
    if (!component) return 0;
    await plugin.builders.structure.representation.addRepresentation(component, {
      type: representation.type as never,
      typeParams: representation.params as never,
      color: (colouring ? colouringOf(colouring) : undefined) as never,
    });
    return indices.length;
  }

  /** Clears every representation, as PyMOL's `hide everything` does. */
  async hideAll(): Promise<void> {
    const plugin = this.plugin;
    if (!plugin) return;
    const drawn = plugin.state.data.select(
      StateSelection.Generators.ofType(SO.Molecule.Structure.Representation3D),
    );
    if (drawn.length === 0) return;
    const build = plugin.state.data.build();
    for (const cell of drawn) build.delete(cell.transform.ref);
    await build.commit();
  }

  /** Changes the colouring of everything that is drawn, with PyMOL's name for it. */
  async colour(name: string): Promise<void> {
    const plugin = this.plugin;
    const theme = colouringOf(name);
    if (!plugin || !theme) throw new Error(`there is no colouring called '${name}'`);
    const drawn = plugin.state.data.select(
      StateSelection.Generators.ofType(SO.Molecule.Structure.Representation3D),
    );
    const build = plugin.state.data.build();
    for (const cell of drawn) {
      build.to(cell.transform.ref).update((old: Record<string, unknown>) => ({
        ...old,
        colorTheme: { name: theme, params: {} },
      }));
    }
    await build.commit();
  }

  /** Points the camera at everything. */
  resetCamera(): void {
    this.plugin?.managers.camera.reset();
  }

  /** Where the camera stands now, as plain data, or `null` before there is a canvas. */
  camera(): Record<string, unknown> | null {
    const snapshot = this.plugin?.canvas3d?.camera.getSnapshot();
    if (!snapshot) return null;
    // Through JSON, so that what is stored is data and not a live object of Mol*'s.
    return JSON.parse(JSON.stringify(snapshot)) as Record<string, unknown>;
  }

  /** Puts the camera back where a scene says it stood. */
  setCamera(camera: Record<string, unknown> | null): void {
    const canvas = this.plugin?.canvas3d;
    if (!canvas || !camera) return;
    canvas.camera.setState(camera as never);
    canvas.requestDraw();
  }

  /** A picture of what is on screen, as a PNG blob. */
  async snapshot(): Promise<Blob | null> {
    const canvas = this.plugin?.canvas3d;
    if (!canvas) return null;
    const image = await this.plugin?.helpers.viewportScreenshot?.getImageDataUri();
    if (!image) return null;
    const response = await fetch(image);
    return await response.blob();
  }
}
