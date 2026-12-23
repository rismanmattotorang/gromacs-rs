// SPDX-License-Identifier: LGPL-2.1-or-later
import { describe, expect, it } from "vitest";
import { FrameReader, frameBytes, readFrame, readFrames } from "./frames";

/** Writes a frame exactly as `gmx-control::watch::frames` does. */
function writeFrame(step: number, time: number, cell: number[], xyz: number[]): Uint8Array {
  const atoms = xyz.length / 3;
  const bytes = new Uint8Array(frameBytes(atoms));
  const view = new DataView(bytes.buffer);
  bytes.set(new TextEncoder().encode("GFR1"), 0);
  view.setBigInt64(4, BigInt(step), true);
  view.setFloat64(12, time, true);
  cell.forEach((value, i) => {
    view.setFloat32(20 + i * 4, value, true);
  });
  view.setUint32(56, atoms, true);
  xyz.forEach((value, i) => {
    view.setFloat32(60 + i * 4, value, true);
  });
  return bytes;
}

const CELL = [2, 0, 0, 0, 3, 0, 0, 0, 4];

describe("the frame format", () => {
  it("reads a frame the server wrote", () => {
    const bytes = writeFrame(500, 1.25, CELL, [0.1, 0.2, 0.3, 1, 1, 1]);
    const view = new DataView(bytes.buffer);
    const read = readFrame(view, 0);
    expect(read).not.toBeNull();
    if (!read) return;
    expect(read.frame.step).toBe(500);
    expect(read.frame.time).toBeCloseTo(1.25);
    expect(read.frame.positions.length).toBe(6);
    expect(read.frame.positions[0]).toBeCloseTo(0.1, 5);
    expect([...read.frame.cell]).toEqual(CELL);
    expect(read.end).toBe(bytes.byteLength);
  });

  it("waits rather than guessing when a frame is cut short", () => {
    const bytes = writeFrame(0, 0, CELL, [1, 2, 3]);
    const short = bytes.slice(0, bytes.byteLength - 4);
    const view = new DataView(short.buffer, short.byteOffset, short.byteLength);
    expect(readFrame(view, 0)).toBeNull();
  });

  it("refuses bytes that are not a frame", () => {
    const bytes = new Uint8Array(80);
    const view = new DataView(bytes.buffer);
    expect(() => readFrame(view, 0)).toThrow(/GFR1/);
  });

  it("reads several frames and says what is left over", () => {
    const a = writeFrame(0, 0, CELL, [0, 0, 0]);
    const b = writeFrame(10, 0.02, CELL, [1, 1, 1]);
    const all = new Uint8Array(a.byteLength + b.byteLength + 3);
    all.set(a);
    all.set(b, a.byteLength);
    const { frames, rest } = readFrames(all);
    expect(frames.map((f) => f.step)).toEqual([0, 10]);
    expect(rest).toBe(3);
  });

  it("joins frames split across chunks, as a network splits them", () => {
    const a = writeFrame(1, 0.1, CELL, [0, 0, 0, 1, 1, 1]);
    const b = writeFrame(2, 0.2, CELL, [2, 2, 2, 3, 3, 3]);
    const all = new Uint8Array(a.byteLength + b.byteLength);
    all.set(a);
    all.set(b, a.byteLength);
    const reader = new FrameReader();
    const got: number[] = [];
    for (let at = 0; at < all.byteLength; at += 17) {
      for (const frame of reader.push(all.slice(at, at + 17))) got.push(frame.step);
    }
    expect(got).toEqual([1, 2]);
    expect(reader.pending).toBe(0);
  });

  it("copies the positions, so that a reused buffer cannot change a kept frame", () => {
    const bytes = writeFrame(1, 0, CELL, [5, 6, 7]);
    const reader = new FrameReader();
    const [frame] = reader.push(bytes);
    bytes.fill(0);
    expect(frame?.positions[0]).toBeCloseTo(5, 5);
  });
});
