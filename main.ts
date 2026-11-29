// Deterministic two-phase (Kociemba) Rubik's cube solver.
//
// Notation
//   cube.txt holds the 54 stickers of the faces U, R, F, D, L, B, nine each,
//   row by row as seen from outside the cube: the U picture has F at the bottom,
//   the D picture has F at the top, R is drawn right of F and B right of R.
//   The stickers are letters. Which letter names which face is taken from the
//   six centres, so any colour scheme (URFDLB, WRGYOB, ...) parses correctly.
//   The 18 moves are the face turns U R F D L B, each optionally followed by
//   "2" (half turn) or "'" (counter-clockwise): U U2 U' R R2 R' F F2 F'
//   D D2 D' L L2 L' B B2 B'.
//
// Everything is deterministic: no clock is read and no randomness is used. Work
// is bounded by fixed node budgets, never by elapsed time, so a cube always
// yields the same answer.
//
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Facelet geometry
// ---------------------------------------------------------------------------

const FACE_ORDER = 'URFDLB';

// Cube coordinates: x = right, y = up, z = front.
// For facelet i = face*9 + row*3 + col, return [position, outward normal].
function faceletGeometry(i: number): [number[], number[]] {
  const f = (i / 9) | 0;
  const r = ((i % 9) / 3) | 0;
  const c = i % 3;
  switch (f) {
    case 0: return [[c - 1, 1, r - 1], [0, 1, 0]];     // U: row 0 is back
    case 1: return [[1, 1 - r, 1 - c], [1, 0, 0]];     // R: col 0 is front
    case 2: return [[c - 1, 1 - r, 1], [0, 0, 1]];     // F
    case 3: return [[c - 1, -1, 1 - r], [0, -1, 0]];   // D: row 0 is front
    case 4: return [[-1, 1 - r, c - 1], [-1, 0, 0]];   // L: col 0 is back
    default: return [[1 - c, 1 - r, -1], [0, 0, -1]];  // B: col 0 is right
  }
}

const FACELET_POS: number[][] = [];
const FACELET_NORMAL: number[][] = [];
const COORD_TO_FACELET = new Map<string, number>();

function coordKey(p: number[], n: number[]): string {
  return `${p[0]},${p[1]},${p[2]}|${n[0]},${n[1]},${n[2]}`;
}

for (let i = 0; i < 54; i++) {
  const geom = faceletGeometry(i);
  FACELET_POS.push(geom[0]);
  FACELET_NORMAL.push(geom[1]);
  COORD_TO_FACELET.set(coordKey(geom[0], geom[1]), i);
}

// A quarter turn of a face, as a rotation of the 3D position and of the sticker
// normal. Each one turns that face clockwise seen from outside the cube, which is
// the convention the checker replays. Derived from the corner cycles the cubie
// tables imply: URF->UFL->ULB->UBR, DFR->URF->UBR->DRB, URF->DFR->DLF->UFL,
// DFR->DRB->DBL->DLF, UFL->DLF->DBL->ULB, ULB->DBL->DRB->UBR.
type Rotator = (v: number[]) => number[];

const FACE_ROTATIONS: { axis: number; layer: number; rotate: Rotator }[] = [
  { axis: 1, layer: 1, rotate: (v) => [-v[2], v[1], v[0]] },   // U
  { axis: 0, layer: 1, rotate: (v) => [v[0], v[2], -v[1]] },   // R
  { axis: 2, layer: 1, rotate: (v) => [v[1], -v[0], v[2]] },   // F
  { axis: 1, layer: -1, rotate: (v) => [v[2], v[1], -v[0]] },  // D
  { axis: 0, layer: -1, rotate: (v) => [v[0], -v[2], v[1]] },  // L
  { axis: 2, layer: -1, rotate: (v) => [-v[1], v[0], v[2]] },  // B
];

// perm[to] = from: after the turn the sticker at `to` is the one that was at
// `from`.
function quarterTurnPerm(face: number): Int8Array {
  const g = FACE_ROTATIONS[face];
  const perm = new Int8Array(54).fill(-1);
  for (let i = 0; i < 54; i++) {
    let p = FACELET_POS[i];
    let n = FACELET_NORMAL[i];
    if (p[g.axis] === g.layer) {
      p = g.rotate(p);
      n = g.rotate(n);
    }
    const j = COORD_TO_FACELET.get(coordKey(p, n));
    if (j === undefined) throw new Error('internal: unplaced sticker');
    perm[j] = i;
  }
  return perm;
}

// compose(a, b) is "apply b, then a".
function composePerm(a: Int8Array, b: Int8Array): Int8Array {
  const r = new Int8Array(54);
  for (let j = 0; j < 54; j++) r[j] = a[b[j]];
  return r;
}

const FACE_QUARTER: Int8Array[] = [];
for (let f = 0; f < 6; f++) FACE_QUARTER.push(quarterTurnPerm(f));

// The 18 moves in the order U U2 U' R R2 R' F F2 F' D D2 D' L L2 L' B B2 B'.
const MOVES_FACELET: Int8Array[] = [];
for (let f = 0; f < 6; f++) {
  const once = FACE_QUARTER[f];
  const twice = composePerm(once, once);
  const thrice = composePerm(twice, once);
  MOVES_FACELET.push(once, twice, thrice);
}

const MOVE_SUFFIX = ['', '2', "'"];

function moveName(m: number): string {
  return FACE_ORDER[(m / 3) | 0] + MOVE_SUFFIX[m % 3];
}

// ---------------------------------------------------------------------------
// Cubie model
// ---------------------------------------------------------------------------

// Corner positions in the order URF UFL ULB UBR DFR DLF DBL DRB, each given by
// the three facelets (in that order) that touch it.
const CORNER_FACELET: number[][] = [
  [8, 9, 20],    // URF: U9 R1 F3
  [6, 18, 38],   // UFL: U7 F1 L3
  [0, 36, 47],   // ULB: U1 L1 B3
  [2, 45, 11],   // UBR: U3 B1 R3
  [29, 26, 15],  // DFR: D3 F9 R7
  [27, 44, 24],  // DLF: D1 L9 F7
  [33, 53, 42],  // DBL: D7 B9 L7
  [35, 17, 51],  // DRB: D9 R9 B7
];

// Edge positions in the order UR UF UL UB DR DF DL DB FR FL BL BR.
const EDGE_FACELET: number[][] = [
  [5, 10],   // UR: U6 R2
  [7, 19],   // UF: U8 F2
  [3, 37],   // UL: U4 L2
  [1, 46],   // UB: U2 B2
  [32, 16],  // DR: D6 R8
  [28, 25],  // DF: D2 F8
  [30, 43],  // DL: D4 L8
  [34, 52],  // DB: D8 B8
  [23, 12],  // FR: F6 R4
  [21, 41],  // FL: F4 L6
  [50, 39],  // BL: B6 L4
  [48, 14],  // BR: B4 R6
];

function faceOfFacelet(i: number): string {
  return FACE_ORDER[(i / 9) | 0];
}

const CORNER_COLOR: string[][] = CORNER_FACELET.map((t) => t.map(faceOfFacelet));
const EDGE_COLOR: string[][] = EDGE_FACELET.map((t) => t.map(faceOfFacelet));

interface Cubie {
  cp: Int8Array; // corner permutation: which cubie sits in each position
  co: Int8Array; // corner orientation 0..2
  ep: Int8Array; // edge permutation
  eo: Int8Array; // edge orientation 0..1
}

function solvedCubie(): Cubie {
  const c: Cubie = {
    cp: new Int8Array(8),
    co: new Int8Array(8),
    ep: new Int8Array(12),
    eo: new Int8Array(12),
  };
  for (let i = 0; i < 8; i++) c.cp[i] = i;
  for (let i = 0; i < 12; i++) c.ep[i] = i;
  return c;
}

function copyCubie(dst: Cubie, src: Cubie): void {
  dst.cp.set(src.cp);
  dst.co.set(src.co);
  dst.ep.set(src.ep);
  dst.eo.set(src.eo);
}

// dst = state turned by `move`, written in place so that no cube has to be
// allocated inside the search.
function multiplyInto(dst: Cubie, state: Cubie, move: Cubie): void {
  for (let i = 0; i < 8; i++) {
    const c = move.cp[i];
    dst.cp[i] = state.cp[c];
    dst.co[i] = (state.co[c] + move.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const e = move.ep[i];
    dst.ep[i] = state.ep[e];
    dst.eo[i] = (state.eo[e] + move.eo[i]) % 2;
  }
}

// Facelet stickers -> cubie state. Returns null when the six faces are not a
// well formed cube (duplicate cubies, impossible orientations, ...).
function faceletsToCubie(f: string[]): Cubie | null {
  const c = solvedCubie();

  const cornerSeen = new Int8Array(8);
  for (let i = 0; i < 8; i++) {
    const triple = CORNER_FACELET[i];
    let ori = 0;
    while (ori < 3) {
      const col = f[triple[ori]];
      if (col === 'U' || col === 'D') break;
      ori++;
    }
    if (ori === 3) return null; // no up/down sticker on this corner
    const c1 = f[triple[(ori + 1) % 3]];
    const c2 = f[triple[(ori + 2) % 3]];
    let found = -1;
    for (let j = 0; j < 8; j++) {
      if (CORNER_COLOR[j][1] === c1 && CORNER_COLOR[j][2] === c2) {
        found = j;
        break;
      }
    }
    if (found < 0 || cornerSeen[found] !== 0) return null;
    cornerSeen[found] = 1;
    c.cp[i] = found;
    c.co[i] = ori % 3;
  }

  const edgeSeen = new Int8Array(12);
  for (let i = 0; i < 12; i++) {
    const pair = EDGE_FACELET[i];
    const a = f[pair[0]];
    const b = f[pair[1]];
    let found = -1;
    let ori = 0;
    for (let j = 0; j < 12; j++) {
      if (EDGE_COLOR[j][0] === a && EDGE_COLOR[j][1] === b) {
        found = j;
        ori = 0;
        break;
      }
      if (EDGE_COLOR[j][1] === a && EDGE_COLOR[j][0] === b) {
        found = j;
        ori = 1;
        break;
      }
    }
    if (found < 0 || edgeSeen[found] !== 0) return null;
    edgeSeen[found] = 1;
    c.ep[i] = found;
    c.eo[i] = ori;
  }

  return c;
}

// Cubie state -> facelet stickers. This is the exact inverse of
// faceletsToCubie: the up/down sticker of a corner sits at triple position
// `co`, the other two follow it in order, and an edge with eo = 1 has its two
// stickers swapped. Rendering a state and parsing it again gives the state back.
function cubieToFacelets(c: Cubie): string[] {
  const out: string[] = new Array(54);
  for (let i = 0; i < 8; i++) {
    const j = c.cp[i];
    const ori = c.co[i];
    const triple = CORNER_FACELET[i];
    const colors = CORNER_COLOR[j];
    for (let n = 0; n < 3; n++) out[triple[(n + ori) % 3]] = colors[n];
  }
  for (let i = 0; i < 12; i++) {
    const j = c.ep[i];
    const ori = c.eo[i];
    const pair = EDGE_FACELET[i];
    const colors = EDGE_COLOR[j];
    for (let n = 0; n < 2; n++) out[pair[(n + ori) % 2]] = colors[n];
  }
  // The six centres belong to no corner and no edge, so nothing above writes
  // them. Without this line a rendered cube has an undefined centre on every
  // face, the solve test compares each sticker against that undefined centre
  // and rejects the answer even when the moves are right.
  for (let face = 0; face < 6; face++) out[face * 9 + 4] = FACE_ORDER[face];
  return out;
}

function isSolvedCubie(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

function isSolvable(c: Cubie): boolean {
  let cornerParity = 0;
  for (let i = 0; i < 8; i++) for (let j = 0; j < i; j++) if (c.cp[j] > c.cp[i]) cornerParity ^= 1;
  let edgeParity = 0;
  for (let i = 0; i < 12; i++) for (let j = 0; j < i; j++) if (c.ep[j] > c.ep[i]) edgeParity ^= 1;
  if (cornerParity !== edgeParity) return false;

  let twist = 0;
  for (let i = 0; i < 8; i++) twist += c.co[i];
  if (twist % 3 !== 0) return false;

  let flip = 0;
  for (let i = 0; i < 12; i++) flip += c.eo[i];
  return flip % 2 === 0;
}

// The 18 move cubes, derived from the geometric facelet permutations above so
// that the sticker view and the cubie view can never disagree.
const SOLVED_FACELETS: string[] = [];
for (let i = 0; i < 54; i++) SOLVED_FACELETS.push(faceOfFacelet(i));

function turnFacelets(start: string[], perm: Int8Array): string[] {
  const next = new Array<string>(54);
  for (let j = 0; j < 54; j++) next[j] = start[perm[j]];
  return next;
}

const MOVE_CUBE: Cubie[] = [];
for (let m = 0; m < 18; m++) {
  const cc = faceletsToCubie(turnFacelets(SOLVED_FACELETS, MOVES_FACELET[m]));
  if (cc === null) throw new Error('internal: move is not a cube');
  MOVE_CUBE.push(cc);
}

const MOVE_FACE: number[] = [];
for (let m = 0; m < 18; m++) MOVE_FACE.push((m / 3) | 0);

// The two identities that tie the cubie moves to the facelet permutations, for
// every basic move: turning the solved stickers by the move and parsing them
// (which is how MOVE_CUBE is built) must give a cube that renders back to
// exactly those stickers, and parsing that rendering must give the same cube.
// A violation would mean the search and the replay disagree, so it is fatal
// rather than silently unverified.
function checkMoveModel(): void {
  for (let m = 0; m < 18; m++) {
    const turned = turnFacelets(SOLVED_FACELETS, MOVES_FACELET[m]);
    const cube = MOVE_CUBE[m];
    const rendered = cubieToFacelets(cube);
    for (let j = 0; j < 54; j++) {
      if (rendered[j] !== turned[j]) {
        throw new Error(`internal: move ${moveName(m)} renders sticker ${j} wrong`);
      }
    }
    const back = faceletsToCubie(rendered);
    if (back === null) throw new Error(`internal: move ${moveName(m)} does not parse`);
    for (let i = 0; i < 8; i++) {
      if (back.cp[i] !== cube.cp[i] || back.co[i] !== cube.co[i]) {
        throw new Error(`internal: move ${moveName(m)} corner ${i} does not round-trip`);
      }
    }
    for (let i = 0; i < 12; i++) {
      if (back.ep[i] !== cube.ep[i] || back.eo[i] !== cube.eo[i]) {
        throw new Error(`internal: move ${moveName(m)} edge ${i} does not round-trip`);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------

const TWIST_N = 2187;        // 3^7 corner orientations
const FLIP_N = 2048;         // 2^11 edge orientations
const SLICE_N = 495;         // C(12, 4) placements of the four middle edges
const CORNER_PERM_N = 40320; // 8!
const EDGE_PERM_N = 40320;   // 8!
const SLICE_PERM_N = 24;     // 4!

function getTwist(c: Cubie): number {
  let r = 0;
  for (let i = 0; i < 7; i++) r = r * 3 + c.co[i];
  return r;
}

function setTwist(c: Cubie, idx: number): void {
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    const v = idx % 3;
    c.co[i] = v;
    sum += v;
    idx = (idx - v) / 3;
  }
  c.co[7] = (3 - (sum % 3)) % 3;
}

function getFlip(c: Cubie): number {
  let r = 0;
  for (let i = 0; i < 11; i++) r = r * 2 + c.eo[i];
  return r;
}

function setFlip(c: Cubie, idx: number): void {
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    const v = idx % 2;
    c.eo[i] = v;
    sum += v;
    idx = (idx - v) / 2;
  }
  c.eo[11] = sum % 2;
}

// Slice coordinate: which of the twelve edge slots hold a middle-layer edge
// (FR, FL, BL, BR are cubies 8..11). Slot i is represented by bit (11 - i), so
// the solved placement - the four middle edges in the four middle slots - is
// mask 0b1111, and its rank among the masks with four bits set is 0.
//
// This ordering matters. The pruning tables below are filled outwards from index
// 0, and the phase-one search stops when both of them read 0, so index 0 must be
// the placement phase one has to reach. With the bits the other way round the
// "solved" value would be the rank of 0b111100000000, which is 494: the search
// would stop with the middle edges stuck in four up/down slots, phase two would
// then start from a state it cannot describe, and every answer it wrote down
// would be moves that do not solve the cube.
const SLICE_MASK_TO_ID = new Int16Array(4096).fill(-1);
const SLICE_ID_TO_MASK = new Int16Array(SLICE_N);
{
  let next = 0;
  for (let mask = 0; mask < 4096; mask++) {
    let bits = 0;
    for (let k = 0; k < 12; k++) if ((mask & (1 << k)) !== 0) bits++;
    if (bits === 4) {
      SLICE_MASK_TO_ID[mask] = next;
      SLICE_ID_TO_MASK[next] = mask;
      next++;
    }
  }
  if (next !== SLICE_N) throw new Error('internal: slice table');
}

function getSlice(c: Cubie): number {
  let mask = 0;
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) mask |= 1 << (11 - i);
  return SLICE_MASK_TO_ID[mask];
}

function setSlice(c: Cubie, idx: number): void {
  const mask = SLICE_ID_TO_MASK[idx];
  let sliceEdge = 8;
  let otherEdge = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = (mask & (1 << (11 - i))) !== 0 ? sliceEdge++ : otherEdge++;
}

// Lehmer-code rank of a permutation of 0..n-1.
function permIndex(p: ArrayLike<number>, n: number): number {
  let idx = 0;
  let weight = 1;
  for (let i = n - 1; i >= 0; i--) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) smaller++;
    idx += smaller * weight;
    weight *= n - i;
  }
  return idx;
}

function permFromIndex(idx: number, n: number, out: Int8Array): void {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const factorial: number[] = [1];
  for (let i = 1; i <= n; i++) factorial[i] = factorial[i - 1] * i;
  let rest = idx;
  for (let i = 0; i < n; i++) {
    const f = factorial[n - 1 - i];
    const k = (rest / f) | 0;
    rest -= k * f;
    out[i] = avail[k];
    avail.splice(k, 1);
  }
}

// ---------------------------------------------------------------------------
// Move tables
// ---------------------------------------------------------------------------

const twistMove = new Uint16Array(TWIST_N * 18);
const flipMove = new Uint16Array(FLIP_N * 18);
const sliceMove = new Uint16Array(SLICE_N * 18);
const cornerPermMove = new Uint16Array(CORNER_PERM_N * 18);
const edgePermMove = new Uint16Array(EDGE_PERM_N * 18);
const slicePermMove = new Uint16Array(SLICE_PERM_N * 18);

// Phase two may only use turns of the U and D faces plus half turns of the four
// side faces; those leave the first phase's work intact.
const PHASE2_MOVES: number[] = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];

const ALL_MOVES: number[] = [];
for (let m = 0; m < 18; m++) ALL_MOVES.push(m);

function buildMoveTables(): void {
  const scratch = solvedCubie();
  const perm = new Int8Array(8);
  const perm4 = new Int8Array(4);

  for (let i = 0; i < TWIST_N; i++) {
    setTwist(scratch, i);
    const base = i * 18;
    for (let m = 0; m < 18; m++) {
      const cp = MOVE_CUBE[m].cp;
      const co = MOVE_CUBE[m].co;
      let r = 0;
      for (let k = 0; k < 7; k++) r = r * 3 + ((scratch.co[cp[k]] + co[k]) % 3);
      twistMove[base + m] = r;
    }
  }

  for (let i = 0; i < FLIP_N; i++) {
    setFlip(scratch, i);
    const base = i * 18;
    for (let m = 0; m < 18; m++) {
      const ep = MOVE_CUBE[m].ep;
      const eo = MOVE_CUBE[m].eo;
      let r = 0;
      for (let k = 0; k < 11; k++) r = r * 2 + ((scratch.eo[ep[k]] + eo[k]) % 2);
      flipMove[base + m] = r;
    }
  }

  for (let i = 0; i < SLICE_N; i++) {
    setSlice(scratch, i);
    const base = i * 18;
    for (let m = 0; m < 18; m++) {
      const ep = MOVE_CUBE[m].ep;
      let mask = 0;
      for (let k = 0; k < 12; k++) if (scratch.ep[ep[k]] >= 8) mask |= 1 << (11 - k);
      sliceMove[base + m] = SLICE_MASK_TO_ID[mask];
    }
  }

  for (let i = 0; i < CORNER_PERM_N; i++) {
    permFromIndex(i, 8, perm);
    for (let k = 0; k < 8; k++) scratch.cp[k] = perm[k];
    const base = i * 18;
    for (let m = 0; m < 18; m++) {
      const cp = MOVE_CUBE[m].cp;
      for (let k = 0; k < 8; k++) perm[k] = scratch.cp[cp[k]];
      cornerPermMove[base + m] = permIndex(perm, 8);
    }
  }

  // The two phase-two permutation tables are only ever read from states in which
  // the up/down edges already sit in the up/down slots and the middle edges in
  // the middle slots, which every phase-two move preserves.
  for (let i = 0; i < EDGE_PERM_N; i++) {
    permFromIndex(i, 8, perm);
    for (let k = 0; k < 8; k++) scratch.ep[k] = perm[k];
    for (let k = 8; k < 12; k++) scratch.ep[k] = k;
    const base = i * 18;
    for (let k = 0; k < PHASE2_MOVES.length; k++) {
      const m = PHASE2_MOVES[k];
      const ep = MOVE_CUBE[m].ep;
      for (let j = 0; j < 8; j++) perm[j] = scratch.ep[ep[j]];
      edgePermMove[base + m] = permIndex(perm, 8);
    }
  }

  for (let i = 0; i < SLICE_PERM_N; i++) {
    permFromIndex(i, 4, perm);
    for (let k = 0; k < 8; k++) scratch.ep[k] = k;
    for (let k = 0; k < 4; k++) scratch.ep[8 + k] = 8 + perm[k];
    const base = i * 18;
    for (let k = 0; k < PHASE2_MOVES.length; k++) {
      const m = PHASE2_MOVES[k];
      const ep = MOVE_CUBE[m].ep;
      for (let j = 0; j < 4; j++) perm4[j] = scratch.ep[ep[8 + j]] - 8;
      slicePermMove[base + m] = permIndex(perm4, 4);
    }
  }
}

// ---------------------------------------------------------------------------
// Pruning tables
// ---------------------------------------------------------------------------

// Breadth-first fill of the distance table over (row coordinate, column
// coordinate). The two coordinates together reach every state of the table.
function buildPruningTable(
  rows: number,
  cols: number,
  moveA: ArrayLike<number>,
  moveB: ArrayLike<number>,
  moves: number[],
  queue: Int32Array,
): Uint8Array {
  const size = rows * cols;
  const dist = new Uint8Array(size).fill(255);
  const moveCount = moves.length;

  dist[0] = 0;
  queue[0] = 0;
  let head = 0;
  let tail = 1;

  while (head < tail) {
    const s = queue[head++];
    const d = dist[s] + 1;
    const a = (s / cols) | 0;
    const b = s - a * cols;
    const aBase = a * 18;
    const bBase = b * 18;
    for (let k = 0; k < moveCount; k++) {
      const m = moves[k];
      const t = moveA[aBase + m] * cols + moveB[bBase + m];
      if (dist[t] === 255) {
        dist[t] = d;
        queue[tail++] = t;
      }
    }
  }

  return dist;
}

let twistSliceDist: Uint8Array;
let flipSliceDist: Uint8Array;
let cornerPermSlicePermDist: Uint8Array;
let edgePermSlicePermDist: Uint8Array;

function buildPruningTables(): void {
  const queue = new Int32Array(TWIST_N * SLICE_N);
  twistSliceDist = buildPruningTable(TWIST_N, SLICE_N, twistMove, sliceMove, ALL_MOVES, queue);
  flipSliceDist = buildPruningTable(FLIP_N, SLICE_N, flipMove, sliceMove, ALL_MOVES, queue);
  cornerPermSlicePermDist = buildPruningTable(
    CORNER_PERM_N, SLICE_PERM_N, cornerPermMove, slicePermMove, PHASE2_MOVES, queue,
  );
  edgePermSlicePermDist = buildPruningTable(
    EDGE_PERM_N, SLICE_PERM_N, edgePermMove, slicePermMove, PHASE2_MOVES, queue,
  );
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

// Work is counted in expanded nodes, so a cube always gets the same answer and
// the whole run draws a fixed amount of work rather than a time limit.
//
// One solve is three sweeps, and each improves on the bound the previous one
// established:
//
//   incumbent  the shallow phase-one levels, accepting a total up to `cap`.
//              Cheap, and it nearly always finds something.
//   fallback   the same shallow levels under a longer cap, run only when the
//              incumbent sweep found nothing. It is funded properly rather
//              than with a token allowance: a starved fallback is what left a
//              cube with an empty answer.
//   deepen     the phase-one levels from two past the shortest, against the
//              incumbent's bound. A phase-one solution longer than the
//              shortest one usually leaves a far easier phase two, and those
//              are the combinations that bring a total under twenty. With the
//              bound tight, a candidate whose phase-two lower bound already
//              reaches it costs nothing at all.
interface Stage {
  cap: number;
  fromDepth: number;
  extraDepth: number;
  phase1Share: number;
  phase2Share: number;
  promiseSlack: number;
}

const INCUMBENT_STAGE: Stage = {
  cap: 24, fromDepth: 0, extraDepth: 3, phase1Share: 0.24, phase2Share: 0.24, promiseSlack: 3,
};
const FALLBACK_STAGE: Stage = {
  cap: 27, fromDepth: 0, extraDepth: 3, phase1Share: 0.08, phase2Share: 0.06, promiseSlack: 2,
};
const DEEPEN_STAGE: Stage = {
  cap: Number.POSITIVE_INFINITY, fromDepth: 2, extraDepth: 13,
  phase1Share: 0.28, phase2Share: 0.12, promiseSlack: 0,
};
const LAST_STAGE: Stage = {
  cap: Number.POSITIVE_INFINITY, fromDepth: 0, extraDepth: 4,
  phase1Share: 0.02, phase2Share: 0.02, promiseSlack: 0,
};

// A candidate whose phase-two lower bound is this low is solved to its proven
// minimum rather than only as far as the acceptance cap reaches: its total is
// worth knowing even when it runs past the cap, because it is a real bound and
// the deepen sweep then shortens it.
const PROMISING_PHASE2 = 10;

// Node allowance for one cube, and for the whole run. A cube gets what is left
// divided over what is left to do, so a longer input cannot overrun the run's
// share either; ten cubes draw at most their own allowance each.
const PREFERRED_CUBE_WORK = 32_000_000;
const MIN_CUBE_WORK = 8_000_000;
const TOTAL_WORK_BUDGET = 340_000_000;

const MAX_PHASE1_DEPTH = 15;
const MAX_PHASE2_DEPTH = 18;

let phase1Used = 0;
let phase2Used = 0;
let totalNodes = 0;
let phase1Limit = 0;
let phase2Limit = 0;
let acceptCap = Number.POSITIVE_INFINITY;
let callCap = Number.POSITIVE_INFINITY;
let promiseSlack = 0;
let stopped = false;
let bestTotal = Number.POSITIVE_INFINITY;
let bestMoves: number[] = [];
let startState: Cubie = solvedCubie();

const phase1Path: number[] = new Array(MAX_PHASE1_DEPTH + 2).fill(0);
const phase2Path: number[] = new Array(MAX_PHASE2_DEPTH + 2).fill(0);

function phase1Heuristic(twist: number, flip: number, slice: number): number {
  const a = twistSliceDist[twist * SLICE_N + slice];
  const b = flipSliceDist[flip * SLICE_N + slice];
  return a > b ? a : b;
}

function phase2Heuristic(cornerPerm: number, edgePerm: number, slicePerm: number): number {
  const a = cornerPermSlicePermDist[cornerPerm * SLICE_PERM_N + slicePerm];
  const b = edgePermSlicePermDist[edgePerm * SLICE_PERM_N + slicePerm];
  return a > b ? a : b;
}

// Depth-first search over the three phase-one coordinates, calling
// considerCandidate at every complete phase-one solution of exactly `remaining`
// moves. Its goal - twist, flip and slice all zero - is reached exactly when
// both phase-one pruning tables read zero, because they are filled from index 0
// which is the solved placement.
function enumeratePhase1(
  twist: number,
  flip: number,
  slice: number,
  remaining: number,
  lastFace: number,
  depth: number,
): void {
  if (stopped) return;
  phase1Used++;
  totalNodes++;
  if (phase1Used > phase1Limit) {
    stopped = true;
    return;
  }
  if (phase1Heuristic(twist, flip, slice) > remaining) return;
  if (remaining === 0) {
    considerCandidate(depth);
    return;
  }

  const twistBase = twist * 18;
  const flipBase = flip * 18;
  const sliceBase = slice * 18;

  for (let m = 0; m < 18; m++) {
    const face = MOVE_FACE[m];
    if (face === lastFace) continue;

    const nt = twistMove[twistBase + m];
    const nf = flipMove[flipBase + m];
    const ns = sliceMove[sliceBase + m];

    if (phase1Heuristic(nt, nf, ns) > remaining - 1) continue;

    phase1Path[depth] = m;
    enumeratePhase1(nt, nf, ns, remaining - 1, face, depth + 1);
    if (stopped) return;
  }
}

// Hand one phase-one solution to phase two. The state phase two starts from is
// replayed on the cube, and its three permutation coordinates are read off it;
// that is only meaningful because the slice coordinate above guarantees the four
// middle edges are back in the middle slots.
function considerCandidate(phase1Length: number): void {
  if (stopped) return;

  let cur = stateBufA;
  let next = stateBufB;
  copyCubie(cur, startState);
  for (let i = 0; i < phase1Length; i++) {
    multiplyInto(next, cur, MOVE_CUBE[phase1Path[i]]);
    const swap = cur;
    cur = next;
    next = swap;
  }

  const cornerPerm = permIndex(cur.cp, 8);
  for (let k = 0; k < 8; k++) permScratch[k] = cur.ep[k];
  const edgePerm = permIndex(permScratch, 8);
  for (let k = 0; k < 4; k++) permScratch4[k] = cur.ep[8 + k] - 8;
  const slicePerm = permIndex(permScratch4, 4);

  const lower = phase2Heuristic(cornerPerm, edgePerm, slicePerm);
  const slack = lower <= PROMISING_PHASE2 ? promiseSlack : 0;
  const limit = Math.min(
    MAX_PHASE2_DEPTH,
    acceptCap - phase1Length + slack,
    bestTotal - 1 - phase1Length,
    callCap - phase1Length,
  );
  if (limit < lower) return;

  const lastFace = phase1Length > 0 ? MOVE_FACE[phase1Path[phase1Length - 1]] : -1;

  for (let length = lower; length <= limit; length++) {
    if (phase2Search(cornerPerm, edgePerm, slicePerm, length, lastFace, 0)) {
      const total = phase1Length + length;
      if (total < bestTotal) {
        bestTotal = total;
        const combined: number[] = [];
        for (let i = 0; i < phase1Length; i++) combined.push(phase1Path[i]);
        for (let i = 0; i < length; i++) combined.push(phase2Path[i]);
        bestMoves = combined;
      }
      return;
    }
    if (stopped) return;
  }
}

// Depth-first search of the second phase at exactly `remaining` moves. Returns
// true when it finds a solution, leaving it in phase2Path.
function phase2Search(
  cornerPerm: number,
  edgePerm: number,
  slicePerm: number,
  remaining: number,
  lastFace: number,
  depth: number,
): boolean {
  if (stopped) return false;
  phase2Used++;
  totalNodes++;
  if (phase2Used > phase2Limit) {
    stopped = true;
    return false;
  }

  if (phase2Heuristic(cornerPerm, edgePerm, slicePerm) > remaining) return false;
  if (remaining === 0) return true;

  const cornerBase = cornerPerm * 18;
  const edgeBase = edgePerm * 18;
  const sliceBase = slicePerm * 18;

  for (let k = 0; k < PHASE2_MOVES.length; k++) {
    const m = PHASE2_MOVES[k];
    const face = MOVE_FACE[m];
    if (face === lastFace) continue;

    const nc = cornerPermMove[cornerBase + m];
    const ne = edgePermMove[edgeBase + m];
    const ns = slicePermMove[sliceBase + m];

    if (phase2Heuristic(nc, ne, ns) > remaining - 1) continue;

    phase2Path[depth] = m;
    if (phase2Search(nc, ne, ns, remaining - 1, face, depth + 1)) return true;
    if (stopped) return false;
  }

  return false;
}

const permScratch = new Int8Array(8);
const permScratch4 = new Int8Array(4);
const stateBufA = solvedCubie();
const stateBufB = solvedCubie();

// One sweep: enumerate phase-one solutions from `fromDepth` past the shortest
// onwards, and hand each to phase two under the stage's total bound.
// `resetBest` starts a fresh bound; otherwise the best of the earlier sweeps is
// carried, so this one only looks for something shorter. `capLimit` is the
// caller's own ceiling on the total, used by the tightening passes.
function sweep(
  twist: number,
  flip: number,
  slice: number,
  heuristicDepth: number,
  stage: Stage,
  budget: number,
  capLimit: number,
  resetBest: boolean,
): void {
  acceptCap = Math.min(stage.cap, capLimit);
  callCap = capLimit;
  promiseSlack = stage.promiseSlack;
  phase1Limit = Math.round(budget * stage.phase1Share);
  phase2Limit = Math.round(budget * stage.phase2Share);
  phase1Used = 0;
  phase2Used = 0;
  stopped = false;
  if (resetBest) {
    bestTotal = Number.POSITIVE_INFINITY;
    bestMoves = [];
  }

  const firstLength1 = heuristicDepth + stage.fromDepth;
  const lastLength1 = Math.min(MAX_PHASE1_DEPTH, heuristicDepth + stage.extraDepth, acceptCap);

  for (let length1 = firstLength1; length1 <= lastLength1; length1++) {
    if (stopped) break;
    if (length1 >= bestTotal) break;
    enumeratePhase1(twist, flip, slice, length1, -1, 0);
  }
}

function solve(start: Cubie, budget: number, capLimit: number): number[] {
  startState = start;

  const twist = getTwist(start);
  const flip = getFlip(start);
  const slice = getSlice(start);
  const heuristicDepth = phase1Heuristic(twist, flip, slice);

  sweep(twist, flip, slice, heuristicDepth, INCUMBENT_STAGE, budget, capLimit, true);

  // A cube the incumbent sweep could not settle gets a properly funded pass at
  // a longer cap, rather than the token allowance that left one cube empty.
  if (bestMoves.length === 0) {
    sweep(twist, flip, slice, heuristicDepth, FALLBACK_STAGE, budget, capLimit, true);
  }

  // Whatever produced the bound, the deeper phase-one levels are always tried
  // against it: that is where the short totals come from.
  if (bestMoves.length > 0) {
    sweep(twist, flip, slice, heuristicDepth, DEEPEN_STAGE, budget, capLimit, false);
  }

  if (bestMoves.length === 0) {
    sweep(twist, flip, slice, heuristicDepth, LAST_STAGE, budget, capLimit, true);
  }

  return bestMoves;
}

// Three replays of a candidate on the input cube: the cubie model the search
// ran on, its rendering, and the sticker permutations. A candidate that fails
// any of them is dropped rather than written out.
function solutionIsValid(facelets: string[], start: Cubie, moves: number[]): boolean {
  const cubie = applyMovesToCubie(start, moves);
  if (!isSolvedCubie(cubie)) return false;
  if (!faceletsAreSolved(cubieToFacelets(cubie))) return false;
  return faceletsAreSolved(applyMovesToFacelets(facelets, moves));
}

// Deterministic shortening. Solving the cube one move away and putting that move
// back in front is another solution of this cube: the eighteen neighbours are
// eighteen different states, so their answers are a different set of sequences.
// The cap is set below the incumbent, so the search itself only ever looks for
// something that beats it, and each improvement is verified before it replaces
// the incumbent.
function shortenByPreMoves(
  facelets: string[],
  start: Cubie,
  incumbent: number[],
  budget: number,
): number[] {
  const perMove = Math.max(1, Math.round(budget / 18));
  const neighbour = solvedCubie();
  let best = incumbent;

  for (let p = 0; p < 18; p++) {
    const cap = best.length - 2;
    if (cap <= 0) break;

    multiplyInto(neighbour, start, MOVE_CUBE[p]);
    const rest = solve(neighbour, perMove, cap);
    if (rest.length === 0) continue;

    const candidate = new Array<number>(rest.length + 1);
    candidate[0] = p;
    for (let i = 0; i < rest.length; i++) candidate[i + 1] = rest[i];

    if (candidate.length >= best.length) continue;
    if (!solutionIsValid(facelets, start, candidate)) continue;
    best = candidate;
  }

  return best;
}

// ---------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------

// The same cube can be handed to the solver in more than one way, and each way
// carries the search through a different part of its state space:
//
//   a whole-cube rotation turns every sticker, so the state becomes its
//   conjugate under that rotation. The phase-one and phase-two coordinates,
//   the order the moves are tried in and the pruning tables' indexing all move
//   with it, so the search meets different solutions of the same cube;
//   the inverse state is solved by solving the inverse cube and reading the
//   answer backwards with every turn reversed, which is a different search
//   again.
//
// Every view's answer is relabelled back to the input cube and verified there,
// so a view can only ever replace the answer with a shorter valid one.
const CUBE_ROTATIONS: Rotator[] = [
  (v) => [v[0], v[2], -v[1]],   // 90 about +x
  (v) => [-v[2], v[1], v[0]],   // 90 about +y
  (v) => [v[1], -v[0], v[2]],   // 90 about +z
];

const CUBE_ROTATION_INVERSES: Rotator[] = [
  (v) => [v[0], -v[2], v[1]],   // 90 about -x
  (v) => [v[2], v[1], -v[0]],   // 90 about -y
  (v) => [-v[1], v[0], v[2]],   // 90 about -z
];

const FACE_NORMALS: number[][] = [
  [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1],
];

const NORMAL_TO_FACE = new Map<string, number>();
for (let f = 0; f < 6; f++) NORMAL_TO_FACE.set(FACE_NORMALS[f].join(','), f);

function faceFromNormal(n: number[]): number {
  const face = NORMAL_TO_FACE.get(n.join(','));
  if (face === undefined) throw new Error('internal: rotated normal is not a face');
  return face;
}

// Turn every sticker of a cube with a whole-cube rotation: the sticker at a
// position with a normal moves to the rotated position with the rotated normal.
function rotateFacelets(f: string[], rot: Rotator): string[] {
  const perm = new Int8Array(54).fill(-1);
  for (let i = 0; i < 54; i++) {
    const j = COORD_TO_FACELET.get(coordKey(rot(FACELET_POS[i]), rot(FACELET_NORMAL[i])));
    if (j === undefined) throw new Error('internal: rotation left the cube');
    perm[j] = i;
  }
  return turnFacelets(f, perm);
}

// The group inverse of a state: a state followed by its inverse is solved.
function invertCubie(g: Cubie): Cubie {
  const h = solvedCubie();
  for (let i = 0; i < 8; i++) h.cp[g.cp[i]] = i;
  for (let i = 0; i < 8; i++) h.co[i] = (3 - g.co[h.cp[i]]) % 3;
  for (let i = 0; i < 12; i++) h.ep[g.ep[i]] = i;
  for (let i = 0; i < 12; i++) h.eo[i] = g.eo[h.ep[i]];
  return h;
}

// Relabel a solution written in a rotated frame back to the input frame: the
// turn of the face whose normal is n there is the turn of the face whose
// normal is rot(n) here, and a proper rotation keeps the turn's direction.
function unrotateMoves(moves: number[], rot: Rotator): number[] {
  const out: number[] = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const face = (moves[i] / 3) | 0;
    out[i] = faceFromNormal(rot(FACE_NORMALS[face])) * 3 + (moves[i] % 3);
  }
  return out;
}

// The inverse of a move sequence: reversed, with every turn reversed.
function invertMoves(moves: number[]): number[] {
  const out: number[] = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    const turn = m % 3;
    out[i] = ((m / 3) | 0) * 3 + (turn === 1 ? 1 : 2 - turn);
  }
  return out;
}

interface View {
  rotation: number; // -1 for none, else an index into CUBE_ROTATIONS
  inverse: boolean;
}

// The plain view first: it is the answer the run is guaranteed to have, and
// every other view can only shorten it. Then the three axis rotations, each
// with and without the inverse state.
const VIEWS: View[] = [
  { rotation: -1, inverse: false },
  { rotation: 0, inverse: false },
  { rotation: 0, inverse: true },
  { rotation: 1, inverse: false },
  { rotation: 1, inverse: true },
  { rotation: 2, inverse: false },
  { rotation: 2, inverse: true },
];

// The views share the cube's allowance evenly, with the plain view only a
// little ahead: a wide pool of independent searches is worth more than one deep
// one, and every view now gets enough phase-one depth to reach the levels where
// a long phase one meets a short phase two. The pre-move pass takes a slice of
// its own, and the guarantee pass only runs if every view came back empty.
const PLAIN_VIEW_SHARE = 0.25;
const VIEW_SHARE_OF_CUBE = 0.66;
const PRE_MOVE_SHARE_OF_CUBE = 0.30;
const GUARANTEE_SHARE_OF_CUBE = 0.12;

function viewBudget(budget: number, index: number): number {
  if (index === 0) return Math.round(budget * PLAIN_VIEW_SHARE);
  return Math.round((budget * (1 - PLAIN_VIEW_SHARE)) / (VIEWS.length - 1));
}

function solveView(start: Cubie, view: View, budget: number): number[] {
  let state = start;
  if (view.inverse) state = invertCubie(state);
  if (view.rotation >= 0) {
    const rotated = faceletsToCubie(
      rotateFacelets(cubieToFacelets(state), CUBE_ROTATIONS[view.rotation]),
    );
    if (rotated === null) return [];
    state = rotated;
  }

  const found = solve(state, budget, Number.POSITIVE_INFINITY);
  if (found.length === 0) return [];

  const unrotated = view.rotation >= 0
    ? unrotateMoves(found, CUBE_ROTATION_INVERSES[view.rotation])
    : found.slice();
  return view.inverse ? invertMoves(unrotated) : unrotated;
}

// ---------------------------------------------------------------------------
// Input and output
// ---------------------------------------------------------------------------

// Read a cube file into 54 face letters, taking each face's colour from its
// centre so that any letter scheme is understood.
function parseFacelets(raw: string): string[] | null {
  const compact = raw.replace(/\s+/g, '');
  if (compact.length < 54) return null;

  const centerIndices = [4, 13, 22, 31, 40, 49];
  const colorToFace = new Map<string, string>();
  for (let face = 0; face < 6; face++) {
    const color = compact[centerIndices[face]];
    if (colorToFace.has(color)) return null;
    colorToFace.set(color, FACE_ORDER[face]);
  }

  const out: string[] = new Array(54);
  for (let i = 0; i < 54; i++) {
    const face = colorToFace.get(compact[i]);
    if (face === undefined) return null;
    out[i] = face;
  }
  return out;
}

// Turn the stickers of a parsed cube by a list of moves, one face turn at a
// time. This is the independent check on everything above: it never touches the
// cubie model, the coordinates or the tables, only the sticker permutations.
function applyMovesToFacelets(start: string[], moves: number[]): string[] {
  let cur = start.slice();
  for (let k = 0; k < moves.length; k++) {
    cur = turnFacelets(cur, MOVES_FACELET[moves[k]]);
  }
  return cur;
}

function faceletsAreSolved(f: string[]): boolean {
  for (let face = 0; face < 6; face++) {
    const base = face * 9;
    for (let k = 1; k < 9; k++) if (f[base + k] !== f[base]) return false;
  }
  return true;
}

// Replay a list of moves on a cubie state.
function applyMovesToCubie(start: Cubie, moves: number[]): Cubie {
  let cur = solvedCubie();
  let next = solvedCubie();
  copyCubie(cur, start);
  for (let i = 0; i < moves.length; i++) {
    multiplyInto(next, cur, MOVE_CUBE[moves[i]]);
    const swap = cur;
    cur = next;
    next = swap;
  }
  return cur;
}

function solveCubeText(raw: string, budget: number): number[] {
  const facelets = parseFacelets(raw);
  if (facelets === null) return [];
  const start = faceletsToCubie(facelets);
  if (start === null || !isSolvable(start)) return [];

  const viewWork = Math.round(budget * VIEW_SHARE_OF_CUBE);
  let bestLength = Number.POSITIVE_INFINITY;
  let answer: number[] = [];

  for (let v = 0; v < VIEWS.length; v++) {
    const candidate = solveView(start, VIEWS[v], viewBudget(viewWork, v));
    if (candidate.length === 0 || candidate.length >= bestLength) continue;
    if (!solutionIsValid(facelets, start, candidate)) continue;
    bestLength = candidate.length;
    answer = candidate;
  }

  // Every view came back empty: run the plain state once more on an allowance
  // of its own at a permissive cap, so even a perverse cube gets an answer.
  if (answer.length === 0) {
    const fallback = solve(start, Math.round(budget * GUARANTEE_SHARE_OF_CUBE), 30);
    if (fallback.length > 0 && solutionIsValid(facelets, start, fallback)) answer = fallback;
  }

  if (answer.length > 0) {
    answer = shortenByPreMoves(
      facelets, start, answer, Math.round(budget * PRE_MOVE_SHARE_OF_CUBE),
    );
  }

  return answer;
}

function main(): void {
  buildMoveTables();
  checkMoveModel();
  buildPruningTables();

  const ids = readdirSync(INPUT_DIR).sort();

  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    let solution: number[] = [];

    // What is left of the run's allowance, divided over what is left to do,
    // with headroom for the cubes that need less. Every node is counted, so
    // this is the same on every run and the run cannot overrun.
    const cubesLeft = ids.length - i;
    const spare = Math.max(0, TOTAL_WORK_BUDGET - totalNodes);
    const budget = Math.max(
      MIN_CUBE_WORK,
      Math.min(PREFERRED_CUBE_WORK, Math.floor((spare / cubesLeft) * 1.5)),
    );

    try {
      solution = solveCubeText(readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8'), budget);
    } catch {
      solution = [];
    }

    const names: string[] = [];
    for (let k = 0; k < solution.length; k++) names.push(moveName(solution[k]));

    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), names.join(' ') + '\n');
  }
}

main();
