// The mesh a training host makes (host/mesh.py): a binary .ply with
// position, normal and colour per vertex, then triangles.

import type { BuiltMesh } from "./process.ts";

const SIZE: Record<string, number> = { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 };

/** "Vertical axis: x y z" written by Brush in a splat's .ply header. */
export function plyUp(bytes: Uint8Array): [number, number, number] | null {
  const head = new TextDecoder().decode(bytes.subarray(0, 4096));
  const m = /Vertical axis:\s*(\S+)\s+(\S+)\s+(\S+)/.exec(head);
  const v = m ? [+m[1], +m[2], +m[3]] : null;
  return v && v.every(Number.isFinite) && Math.hypot(...v) > 0 ? (v as [number, number, number]) : null;
}

/**
 * Reads a triangle mesh from a binary little-endian .ply: float x y z (and
 * nx ny nz), uchar red green blue, faces as lists of three indices. It is
 * another machine's output: anything else is an error, not a guess.
 */
export function readMeshPly(bytes: Uint8Array): BuiltMesh {
  const mark = "end_header\n";
  const text = new TextDecoder("latin1").decode(bytes.subarray(0, Math.min(bytes.length, 8192)));
  const end = text.indexOf(mark);
  if (!text.startsWith("ply\n") || end < 0) throw new Error("the mesh is not a .ply file");
  if (!/^format binary_little_endian 1\.0$/m.test(text.slice(0, end))) throw new Error("the mesh .ply is not binary little-endian");
  let vertices = 0, faces = 0, element = "";
  const props: { name: string; type: string; offset: number }[] = [];
  let stride = 0, list: [string, string] | null = null;
  for (const line of text.slice(0, end).split("\n")) {
    const w = line.trim().split(/\s+/);
    if (w[0] === "element") {
      element = w[1];
      if (element === "vertex") vertices = Number(w[2]);
      else if (element === "face") faces = Number(w[2]);
      else throw new Error(`the mesh .ply has an element this app doesn't read: ${element}`);
    } else if (w[0] === "property" && element === "vertex") {
      if (!(w[1] in SIZE)) throw new Error(`the mesh .ply has a vertex property this app doesn't read: ${line.trim()}`);
      props.push({ name: w[2], type: w[1], offset: stride });
      stride += SIZE[w[1]];
    } else if (w[0] === "property" && element === "face") {
      if (w[1] !== "list" || list || !(w[2] in SIZE) || !(w[3] in SIZE)) throw new Error(`the mesh .ply has a face property this app doesn't read: ${line.trim()}`);
      list = [w[2], w[3]];
    }
  }
  const at = (name: string, kind: "float" | "uchar") => {
    const p = props.find((q) => q.name === name);
    if (!p) return -1;
    if (kind === "float" ? !["float", "float32"].includes(p.type) : !["uchar", "uint8"].includes(p.type)) throw new Error(`the mesh .ply has ${name} as ${p.type}`);
    return p.offset;
  };
  const xyz = ["x", "y", "z"].map((n) => at(n, "float")), nrm = ["nx", "ny", "nz"].map((n) => at(n, "float")), rgb = ["red", "green", "blue"].map((n) => at(n, "uchar"));
  if (!Number.isInteger(vertices) || !Number.isInteger(faces) || vertices < 3 || faces < 1 || xyz.includes(-1)) throw new Error("the mesh .ply has no vertices or no triangles");
  if (!list || SIZE[list[0]] !== 1 || SIZE[list[1]] !== 4) throw new Error("the mesh .ply's triangles aren't lists of 32-bit indices");
  const start = new TextEncoder().encode(text.slice(0, end + mark.length)).length;
  if (bytes.length < start + vertices * stride + faces * 13) throw new Error("the mesh .ply is cut short");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const positions = new Float32Array(3 * vertices), normals = new Float32Array(3 * vertices), colors = new Float32Array(3 * vertices).fill(0.7);
  for (let v = 0; v < vertices; v++) {
    const o = start + v * stride;
    for (let k = 0; k < 3; k++) {
      const x = dv.getFloat32(o + xyz[k], true);
      if (!Number.isFinite(x)) throw new Error("the mesh .ply has a vertex that isn't a number");
      positions[3 * v + k] = x;
      if (nrm[k] >= 0) normals[3 * v + k] = dv.getFloat32(o + nrm[k], true);
      if (rgb[k] >= 0) colors[3 * v + k] = dv.getUint8(o + rgb[k]) / 255;
    }
  }
  const indices = new Uint32Array(3 * faces);
  let o = start + vertices * stride;
  for (let f = 0; f < faces; f++, o += 13) {
    if (dv.getUint8(o) !== 3) throw new Error("the mesh .ply has a face that isn't a triangle");
    for (let k = 0; k < 3; k++) {
      const i = dv.getUint32(o + 1 + 4 * k, true);
      if (i >= vertices) throw new Error("the mesh .ply has a triangle past its last vertex");
      indices[3 * f + k] = i;
    }
  }
  if (nrm.includes(-1)) {
    // Area-weighted, from the triangles.
    for (let f = 0; f < indices.length; f += 3) {
      const [a, b, c] = [indices[f] * 3, indices[f + 1] * 3, indices[f + 2] * 3];
      const e = [0, 1, 2].map((k) => positions[b + k] - positions[a + k]), g = [0, 1, 2].map((k) => positions[c + k] - positions[a + k]);
      const n = [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]];
      for (const i of [a, b, c]) for (let k = 0; k < 3; k++) normals[i + k] += n[k];
    }
  }
  for (let v = 0; v < normals.length; v += 3) {
    const l = Math.hypot(normals[v], normals[v + 1], normals[v + 2]) || 1;
    for (let k = 0; k < 3; k++) normals[v + k] /= l;
  }
  return { positions, normals, colors, indices };
}
