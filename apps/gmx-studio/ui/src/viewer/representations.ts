// SPDX-License-Identifier: LGPL-2.1-or-later
// PyMOL's vocabulary over Mol*'s representations.
//
// The words are PyMOL's, because that is what the people who will use this already have
// in their fingers: `show cartoon`, `show sticks`, `show surface`. The drawing is Mol*'s.
// Nothing of PyMOL's code is used; this is a table of names and defaults (see
// docs/gui-spec.md §4.2 for why).

/** What a representation is called in PyMOL, and what draws it in Mol*. */
export interface Representation {
  /** PyMOL's name, as typed in `show …`. */
  readonly name: string;
  /** Mol*'s representation type. */
  readonly type: string;
  /** Mol*'s size and other parameters for a PyMOL-like look. */
  readonly params?: Record<string, unknown>;
  /** Shown in the controls. */
  readonly label: string;
}

export const representations: Representation[] = [
  { name: "lines", type: "line", label: "Lines" },
  { name: "sticks", type: "ball-and-stick", label: "Sticks", params: { sizeFactor: 0.3 } },
  { name: "spheres", type: "spacefill", label: "Spheres" },
  {
    name: "nb_spheres",
    type: "spacefill",
    label: "Non-bonded spheres",
    params: { sizeFactor: 0.2 },
  },
  { name: "ribbon", type: "putty", label: "Ribbon" },
  { name: "cartoon", type: "cartoon", label: "Cartoon" },
  { name: "surface", type: "molecular-surface", label: "Surface" },
  {
    name: "mesh",
    type: "gaussian-surface",
    label: "Mesh",
    params: { visuals: ["gaussian-surface-wireframe"] },
  },
  { name: "dots", type: "point", label: "Dots" },
  { name: "cell", type: "cartoon", label: "Cell" },
];

/** The representation PyMOL calls `name`, if there is one. */
export function representationOf(name: string): Representation | undefined {
  return representations.find((r) => r.name === name.toLowerCase());
}

/**
 * Colour themes, with PyMOL's names. `chainbows` and `spectrum` are PyMOL's; the Mol*
 * themes under them do the same job.
 */
export const colourings: { name: string; theme: string; label: string }[] = [
  { name: "element", theme: "element-symbol", label: "By element" },
  { name: "chainbows", theme: "chain-id", label: "By chain" },
  { name: "spectrum", theme: "sequence-id", label: "Rainbow along the sequence" },
  { name: "ss", theme: "secondary-structure", label: "By secondary structure" },
  { name: "b", theme: "uncertainty", label: "By B factor" },
  { name: "molecule", theme: "model-index", label: "By molecule" },
  { name: "hydrophobicity", theme: "hydrophobicity", label: "By hydrophobicity" },
];

/** The theme PyMOL calls `name`, if there is one. */
export function colouringOf(name: string): string | undefined {
  return colourings.find((c) => c.name === name.toLowerCase())?.theme;
}

/**
 * Presets: a name and the representations it turns on. PyMOL's presets are command
 * sequences, and so are these; the sequences are run through the same command parser the
 * command bar uses, so a preset can do nothing a person could not type.
 */
export const presets: { name: string; label: string; commands: string[] }[] = [
  {
    name: "default",
    label: "Default",
    commands: ["hide everything", "show cartoon, polymer", "show sticks, organic", "color element"],
  },
  {
    name: "publication",
    label: "Publication",
    commands: [
      "hide everything",
      "show cartoon, polymer",
      "show sticks, organic",
      "color chainbows, polymer",
    ],
  },
  {
    name: "ligand_sites",
    label: "Ligand sites",
    commands: [
      "hide everything",
      "show sticks, organic",
      "show surface, byres (polymer within 5 of organic)",
      "color element, organic",
    ],
  },
  {
    name: "membrane",
    label: "Membrane",
    commands: ["hide everything", "show sticks, lipid", "show cartoon, polymer", "color molecule"],
  },
  {
    name: "all_atoms",
    label: "Every atom",
    commands: ["hide everything", "show spheres", "color element"],
  },
];
