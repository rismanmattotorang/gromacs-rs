// SPDX-License-Identifier: LGPL-2.1-or-later
// Our frames as Mol*'s coordinates.
//
// The server sends positions in nanometres, as GROMACS writes them; Mol* works in
// ångström. The conversion happens here, once, and nowhere else.

import { Cell } from "molstar/lib/mol-math/geometry/spacegroup/cell";
import { Vec3 } from "molstar/lib/mol-math/linear-algebra";
import type { Frame as MolFrame } from "molstar/lib/mol-model/structure/coordinates";
import { Coordinates, Time } from "molstar/lib/mol-model/structure/coordinates";
import type { Frame } from "../api/frames";

/** Nanometres to ångström. */
const NM = 10;

/** The periodic cell of a frame, in ångström, or none when the box is not a box.
 *
 * The box vectors are handed over as they are, as Mol*'s own XTC reader does; a cell
 * built from lengths and angles needs radians, and degrees there give a matrix that
 * cannot be inverted and a scene that silently stays empty.
 *
 * A box with a zero vector or a number that is not finite is no cell: a run in vacuum has
 * none, and that is ordinary.
 */
function cellOf(frame: Frame): Cell | undefined {
  const c = frame.cell;
  if (c.length < 9 || !c.every((value) => Number.isFinite(value))) return undefined;
  const a = Vec3.create((c[0] ?? 0) * NM, (c[1] ?? 0) * NM, (c[2] ?? 0) * NM);
  const b = Vec3.create((c[3] ?? 0) * NM, (c[4] ?? 0) * NM, (c[5] ?? 0) * NM);
  const cv = Vec3.create((c[6] ?? 0) * NM, (c[7] ?? 0) * NM, (c[8] ?? 0) * NM);
  if ([a, b, cv].some((v) => !(Vec3.magnitude(v) > 0))) return undefined;
  return Cell.fromBasis(a, b, cv);
}

/** One of our frames as one of Mol*'s. */
export function toMolFrame(frame: Frame): MolFrame {
  const count = frame.positions.length / 3;
  const x = new Float32Array(count);
  const y = new Float32Array(count);
  const z = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    x[i] = (frame.positions[i * 3] ?? 0) * NM;
    y[i] = (frame.positions[i * 3 + 1] ?? 0) * NM;
    z[i] = (frame.positions[i * 3 + 2] ?? 0) * NM;
  }
  const cell = cellOf(frame);
  return {
    elementCount: count,
    time: Time(frame.time, "ps"),
    x,
    y,
    z,
    ...(cell ? { cell } : {}),
    xyzOrdering: { isIdentity: true },
  };
}

/** A trajectory's coordinates from the frames we have so far. */
export function toCoordinates(frames: Frame[]): Coordinates {
  const first = frames[0];
  const second = frames[1];
  const delta = first && second ? second.time - first.time : 0;
  return Coordinates.create(
    frames.map(toMolFrame),
    Time(delta, "ps"),
    Time(first?.time ?? 0, "ps"),
  );
}
