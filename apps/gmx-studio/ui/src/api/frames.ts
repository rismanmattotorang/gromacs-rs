// SPDX-License-Identifier: LGPL-2.1-or-later
// The binary frame format of `GET /v1/jobs/{id}/frames`, defined by
// `crates/gmx-control/src/api.rs` (`FRAME_MAGIC`). Little-endian throughout:
//
//   "GFR1" | step: i64 | time: f64 | box: 9 × f32 (nm) | atoms: u32 | x,y,z: 3 × atoms × f32

/** One frame of a trajectory, as the server sends it. */
export interface Frame {
  /** The step it was written at. */
  step: number;
  /** Its time in ps. */
  time: number;
  /** The box vectors in nm, one after the other: ax ay az bx by bz cx cy cz. */
  cell: Float32Array;
  /** Positions in nm, x y z of each atom. */
  positions: Float32Array;
}

const MAGIC = 0x47_46_52_31; // "GFR1" read as a big-endian u32
/** Bytes before the positions: magic, step, time, box, atom count. */
const HEADER = 4 + 8 + 8 + 9 * 4 + 4;

/** What a frame of `atoms` atoms occupies. */
export function frameBytes(atoms: number): number {
  return HEADER + atoms * 3 * 4;
}

/**
 * Reads the frame that begins at `offset`.
 *
 * Returns `null` when fewer bytes than a whole frame are there, so that a caller feeding
 * a stream can wait for more. Throws when the bytes are there but are not a frame, which
 * is a defect and not a slow network.
 */
export function readFrame(view: DataView, offset = 0): { frame: Frame; end: number } | null {
  if (view.byteLength - offset < HEADER) return null;
  if (view.getUint32(offset, false) !== MAGIC) {
    throw new Error(`not a frame at byte ${offset}: the four bytes 'GFR1' are missing`);
  }
  const step = Number(view.getBigInt64(offset + 4, true));
  const time = view.getFloat64(offset + 12, true);
  const cell = new Float32Array(9);
  for (let i = 0; i < 9; i++) cell[i] = view.getFloat32(offset + 20 + i * 4, true);
  const atoms = view.getUint32(offset + 56, true);
  const end = offset + frameBytes(atoms);
  if (view.byteLength < end) return null;
  // A copy, not a view: the caller keeps frames while the buffer behind them is reused.
  const positions = new Float32Array(atoms * 3);
  const base = offset + HEADER;
  for (let i = 0; i < positions.length; i++) {
    positions[i] = view.getFloat32(base + i * 4, true);
  }
  return { frame: { step, time, cell, positions }, end };
}

/** Reads every whole frame in `bytes`, and says how many bytes were left over. */
export function readFrames(bytes: Uint8Array): { frames: Frame[]; rest: number } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const frames: Frame[] = [];
  let at = 0;
  for (;;) {
    const read = readFrame(view, at);
    if (read === null) break;
    frames.push(read.frame);
    at = read.end;
  }
  return { frames, rest: bytes.byteLength - at };
}

/**
 * Turns a stream of bytes into frames as they arrive, keeping what is left of a frame
 * that is not yet complete.
 */
export class FrameReader {
  private held = new Uint8Array(0);

  /** Frames completed by these bytes. */
  push(chunk: Uint8Array): Frame[] {
    const bytes = new Uint8Array(this.held.byteLength + chunk.byteLength);
    bytes.set(this.held);
    bytes.set(chunk, this.held.byteLength);
    const { frames, rest } = readFrames(bytes);
    this.held = rest === 0 ? new Uint8Array(0) : bytes.slice(bytes.byteLength - rest);
    return frames;
  }

  /** Bytes of an unfinished frame that are still held. */
  get pending(): number {
    return this.held.byteLength;
  }
}
