// Deterministic multi-axis two-phase Rubik's cube solver with D4h symmetry
// pruning tables, G0 total-bound pruning, and 1-move boundary views.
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
// is bounded strictly by expanded node counts, so two executions always produce
// byte-for-byte identical outputs.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Facelet geometry & spatial symmetries
// ---------------------------------------------------------------------------

const FACE_ORDER = 'URFDLB';
const MOVE_SUFFIX = ['', '2', "'"];

function moveName(m: number): string {
  return FACE_ORDER[(m / 3) | 0] + MOVE_SUFFIX[m % 3];
}

// Cube coordinates: x = right, y = up, z = front.
function faceletGeometry(i: number): [number[], number[]] {
  const f = (i / 9) | 0;
  const r = ((i % 9) / 3) | 0;
  const c = i % 3;
  switch (f) {
    case 0: return [[c - 1, 1, r - 1], [0, 1, 0]];     // U
    case 1: return [[1, 1 - r, 1 - c], [1, 0, 0]];     // R
    case 2: return [[c - 1, 1 - r, 1], [0, 0, 1]];     // F
    case 3: return [[c - 1, -1, 1 - r], [0, -1, 0]];   // D
    case 4: return [[-1, 1 - r, c - 1], [-1, 0, 0]];   // L
    default: return [[1 - c, 1 - r, -1], [0, 0, -1]];  // B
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

type VecOp = (v: number[]) => number[];

const FACE_ROTATIONS: { axis: number; layer: number; rotate: VecOp }[] = [
  { axis: 1, layer: 1, rotate: (v) => [-v[2], v[1], v[0]] },   // U
  { axis: 0, layer: 1, rotate: (v) => [v[0], v[2], -v[1]] },   // R
  { axis: 2, layer: 1, rotate: (v) => [v[1], -v[0], v[2]] },   // F
  { axis: 1, layer: -1, rotate: (v) => [v[2], v[1], -v[0]] },  // D
  { axis: 0, layer: -1, rotate: (v) => [v[0], -v[2], v[1]] },  // L
  { axis: 2, layer: -1, rotate: (v) => [-v[1], v[0], v[2]] },  // B
];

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

function composePerm(a: Int8Array, b: Int8Array): Int8Array {
  const r = new Int8Array(54);
  for (let j = 0; j < 54; j++) r[j] = a[b[j]];
  return r;
}

const MOVES_FACELET: Int8Array[] = [];
for (let f = 0; f < 6; f++) {
  const once = quarterTurnPerm(f);
  const twice = composePerm(once, once);
  const thrice = composePerm(twice, once);
  MOVES_FACELET.push(once, twice, thrice);
}

const FACE_NORMALS: number[][] = [
  [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1],
];
const NORMAL_TO_FACE = new Map<string, number>();
for (let f = 0; f < 6; f++) NORMAL_TO_FACE.set(FACE_NORMALS[f].join(','), f);

function faceFromNormal(n: number[]): number {
  const f = NORMAL_TO_FACE.get(n.join(','));
  if (f === undefined) throw new Error('internal: invalid normal');
  return f;
}

// 16 spatial symmetries of D4h (stabiliser of the UD axis).
const opU4: VecOp = (v) => [-v[2], v[1], v[0]];
const opF2: VecOp = (v) => [-v[0], -v[1], v[2]];
const opLR: VecOp = (v) => [-v[0], v[1], v[2]];
const composeVec = (a: VecOp, b: VecOp): VecOp => (v) => a(b(v));

const D4H_OPS: VecOp[] = [];
{
  let curU: VecOp = (v) => v;
  for (let u = 0; u < 4; u++) {
    for (let f = 0; f < 2; f++) {
      for (let m = 0; m < 2; m++) {
        let op = curU;
        if (f === 1) op = composeVec(opF2, op);
        if (m === 1) op = composeVec(opLR, op);
        D4H_OPS.push(op);
      }
    }
    curU = composeVec(opU4, curU);
  }
}

const SYM_FACELET: Int8Array[] = [];
const SYM_COLOR: Int8Array[] = [];
for (let s = 0; s < 16; s++) {
  const op = D4H_OPS[s];
  const fp = new Int8Array(54);
  for (let i = 0; i < 54; i++) {
    const dst = COORD_TO_FACELET.get(coordKey(op(FACELET_POS[i]), op(FACELET_NORMAL[i])));
    if (dst === undefined) throw new Error('internal: bad sym facelet');
    fp[i] = dst;
  }
  SYM_FACELET.push(fp);
  const cp = new Int8Array(6);
  for (let f = 0; f < 6; f++) cp[f] = faceFromNormal(op(FACE_NORMALS[f]));
  SYM_COLOR.push(cp);
}

const symInv = new Uint8Array(16);
for (let a = 0; a < 16; a++) {
  for (let b = 0; b < 16; b++) {
    let ok = true;
    for (let i = 0; i < 54; i++) {
      if (SYM_FACELET[b][SYM_FACELET[a][i]] !== i) {
        ok = false;
        break;
      }
    }
    if (ok) {
      symInv[a] = b;
      break;
    }
  }
}

function conjFacelets(inp: Int8Array, s: number, out: Int8Array): void {
  const fp = SYM_FACELET[s];
  const cp = SYM_COLOR[s];
  for (let i = 0; i < 54; i++) out[fp[i]] = cp[inp[i]];
}

// 3 cyclic URF axis rotations mapping each of the 3 axes onto UD.
const AXIS_OPS: VecOp[] = [
  (v) => v,
  (v) => [v[2], v[0], v[1]],
  (v) => [v[1], v[2], v[0]],
];
const AXIS_INV_OPS: VecOp[] = [
  (v) => v,
  (v) => [v[1], v[2], v[0]],
  (v) => [v[2], v[0], v[1]],
];
const AXIS_MOVE = new Uint8Array(3 * 18);
const AXIS_UNMOVE = new Uint8Array(3 * 18);
for (let ax = 0; ax < 3; ax++) {
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    AXIS_MOVE[ax * 18 + m] = faceFromNormal(AXIS_OPS[ax](FACE_NORMALS[f])) * 3 + (m % 3);
    AXIS_UNMOVE[ax * 18 + m] = faceFromNormal(AXIS_INV_OPS[ax](FACE_NORMALS[f])) * 3 + (m % 3);
  }
}

// ---------------------------------------------------------------------------
// Cubie model
// ---------------------------------------------------------------------------

const CORNER_FACELET: number[][] = [
  [8, 9, 20],    // URF
  [6, 18, 38],   // UFL
  [0, 36, 47],   // ULB
  [2, 45, 11],   // UBR
  [29, 26, 15],  // DFR
  [27, 44, 24],  // DLF
  [33, 53, 42],  // DBL
  [35, 17, 51],  // DRB
];

const EDGE_FACELET: number[][] = [
  [5, 10],   // UR
  [7, 19],   // UF
  [3, 37],   // UL
  [1, 46],   // UB
  [32, 16],  // DR
  [28, 25],  // DF
  [30, 43],  // DL
  [34, 52],  // DB
  [23, 12],  // FR
  [21, 41],  // FL
  [50, 39],  // BL
  [48, 14],  // BR
];

const CORNER_COLOR_INT: number[][] = CORNER_FACELET.map((t) => t.map((i) => (i / 9) | 0));
const EDGE_COLOR_INT: number[][] = EDGE_FACELET.map((t) => t.map((i) => (i / 9) | 0));

interface Cubie {
  cp: Int8Array;
  co: Int8Array;
  ep: Int8Array;
  eo: Int8Array;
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

function multiplyInto(dst: Cubie, state: Cubie, move: Cubie): void {
  for (let i = 0; i < 8; i++) {
    const c = move.cp[i];
    dst.cp[i] = state.cp[c];
    dst.co[i] = (state.co[c] + move.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const e = move.ep[i];
    dst.ep[i] = state.ep[e];
    dst.eo[i] = (state.eo[e] + move.eo[i]) & 1;
  }
}

function invertCubie(g: Cubie): Cubie {
  const h = solvedCubie();
  for (let i = 0; i < 8; i++) h.cp[g.cp[i]] = i;
  for (let i = 0; i < 8; i++) h.co[i] = (3 - g.co[h.cp[i]]) % 3;
  for (let i = 0; i < 12; i++) h.ep[g.ep[i]] = i;
  for (let i = 0; i < 12; i++) h.eo[i] = g.eo[h.ep[i]];
  return h;
}

function cubieToFaceletsInt(c: Cubie, out: Int8Array): void {
  for (let i = 0; i < 8; i++) {
    const j = c.cp[i];
    const ori = c.co[i];
    const triple = CORNER_FACELET[i];
    const colors = CORNER_COLOR_INT[j];
    for (let n = 0; n < 3; n++) out[triple[(n + ori) % 3]] = colors[n];
  }
  for (let i = 0; i < 12; i++) {
    const j = c.ep[i];
    const ori = c.eo[i];
    const pair = EDGE_FACELET[i];
    const colors = EDGE_COLOR_INT[j];
    for (let n = 0; n < 2; n++) out[pair[(n + ori) % 2]] = colors[n];
  }
  for (let face = 0; face < 6; face++) out[face * 9 + 4] = face;
}

function faceletsIntToCubieChecked(f: Int8Array): Cubie | null {
  const c = solvedCubie();
  const cornerSeen = new Int8Array(8);
  for (let i = 0; i < 8; i++) {
    const triple = CORNER_FACELET[i];
    let ori = 0;
    while (ori < 3) {
      const col = f[triple[ori]];
      if (col === 0 || col === 3) break;
      ori++;
    }
    if (ori === 3) return null;
    const c1 = f[triple[(ori + 1) % 3]];
    const c2 = f[triple[(ori + 2) % 3]];
    let found = -1;
    for (let j = 0; j < 8; j++) {
      if (CORNER_COLOR_INT[j][1] === c1 && CORNER_COLOR_INT[j][2] === c2) {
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
      if (EDGE_COLOR_INT[j][0] === a && EDGE_COLOR_INT[j][1] === b) {
        found = j;
        ori = 0;
        break;
      }
      if (EDGE_COLOR_INT[j][1] === a && EDGE_COLOR_INT[j][0] === b) {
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

function faceletsIntToCubieFast(f: Int8Array, c: Cubie): void {
  for (let i = 0; i < 8; i++) {
    const triple = CORNER_FACELET[i];
    let ori = 0;
    while (ori < 3 && f[triple[ori]] !== 0 && f[triple[ori]] !== 3) ori++;
    const c1 = f[triple[(ori + 1) % 3]];
    const c2 = f[triple[(ori + 2) % 3]];
    for (let j = 0; j < 8; j++) {
      if (CORNER_COLOR_INT[j][1] === c1 && CORNER_COLOR_INT[j][2] === c2) {
        c.cp[i] = j;
        c.co[i] = ori % 3;
        break;
      }
    }
  }
  for (let i = 0; i < 12; i++) {
    const pair = EDGE_FACELET[i];
    const a = f[pair[0]];
    const b = f[pair[1]];
    for (let j = 0; j < 12; j++) {
      if (EDGE_COLOR_INT[j][0] === a && EDGE_COLOR_INT[j][1] === b) {
        c.ep[i] = j;
        c.eo[i] = 0;
        break;
      }
      if (EDGE_COLOR_INT[j][1] === a && EDGE_COLOR_INT[j][0] === b) {
        c.ep[i] = j;
        c.eo[i] = 1;
        break;
      }
    }
  }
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

const SOLVED_FACELETS = new Int8Array(54);
for (let i = 0; i < 54; i++) SOLVED_FACELETS[i] = (i / 9) | 0;

function turnFacelets(start: Int8Array, perm: Int8Array): Int8Array {
  const next = new Int8Array(54);
  for (let j = 0; j < 54; j++) next[j] = start[perm[j]];
  return next;
}

const MOVE_CUBE: Cubie[] = [];
for (let m = 0; m < 18; m++) {
  const cc = faceletsIntToCubieChecked(turnFacelets(SOLVED_FACELETS, MOVES_FACELET[m]));
  if (cc === null) throw new Error('internal: move is not a cube');
  MOVE_CUBE.push(cc);
}

function checkMoveModel(): void {
  const rendered = new Int8Array(54);
  for (let m = 0; m < 18; m++) {
    const turned = turnFacelets(SOLVED_FACELETS, MOVES_FACELET[m]);
    const cube = MOVE_CUBE[m];
    cubieToFaceletsInt(cube, rendered);
    for (let j = 0; j < 54; j++) {
      if (rendered[j] !== turned[j]) throw new Error(`internal: move ${moveName(m)} sticker mismatch`);
    }
    const back = faceletsIntToCubieChecked(rendered);
    if (back === null) throw new Error(`internal: move ${moveName(m)} parse failed`);
    for (let i = 0; i < 8; i++) {
      if (back.cp[i] !== cube.cp[i] || back.co[i] !== cube.co[i]) throw new Error('internal: corner mismatch');
    }
    for (let i = 0; i < 12; i++) {
      if (back.ep[i] !== cube.ep[i] || back.eo[i] !== cube.eo[i]) throw new Error('internal: edge mismatch');
    }
  }
}

function conjugateAxisCubie(c: Cubie, ax: number): Cubie {
  if (ax === 0) {
    const out = solvedCubie();
    copyCubie(out, c);
    return out;
  }
  const f1 = new Int8Array(54);
  const f2 = new Int8Array(54);
  cubieToFaceletsInt(c, f1);
  const op = AXIS_OPS[ax];
  for (let i = 0; i < 54; i++) {
    const dst = COORD_TO_FACELET.get(coordKey(op(FACELET_POS[i]), op(FACELET_NORMAL[i])));
    if (dst === undefined) throw new Error('internal: bad axis facelet');
    f2[dst] = faceFromNormal(op(FACE_NORMALS[f1[i]]));
  }
  const out = solvedCubie();
  faceletsIntToCubieFast(f2, out);
  return out;
}

// ---------------------------------------------------------------------------
// Coordinates, Move Tables, and Symmetry-Reduced Pruning Tables
// ---------------------------------------------------------------------------

const TWIST_N = 2187;          // 3^7
const FLIP_N = 2048;           // 2^11
const SLICE_N = 495;           // C(12, 4)
const SLICE_SORTED_N = 11880;  // C(12, 4) * 4!
const CPERM_N = 40320;         // 8!
const EPERM_N = 40320;         // 8!
const SPERM_N = 24;            // 4!

const PHASE2_MOVES: number[] = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const PHASE1_LAST_MOVES: number[] = [3, 5, 6, 8, 12, 14, 15, 17];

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
}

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
  const fact: number[] = [1];
  for (let i = 1; i <= n; i++) fact.push(fact[i - 1] * i);
  let rest = idx;
  for (let i = 0; i < n; i++) {
    const f = fact[n - 1 - i];
    const k = (rest / f) | 0;
    rest -= k * f;
    out[i] = avail[k];
    avail.splice(k, 1);
  }
}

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
  for (let i = 0; i < 11; i++) r = (r << 1) | c.eo[i];
  return r;
}

function setFlip(c: Cubie, idx: number): void {
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    const v = idx & 1;
    c.eo[i] = v;
    sum += v;
    idx >>= 1;
  }
  c.eo[11] = sum & 1;
}

function getEdges4(c: Cubie, baseCubie: number): number {
  let mask = 0;
  const arr = new Int8Array(4);
  let j = 0;
  for (let i = 0; i < 12; i++) {
    const e = c.ep[i] - baseCubie;
    if (e >= 0 && e < 4) {
      mask |= 1 << (11 - i);
      arr[j++] = e;
    }
  }
  return SLICE_MASK_TO_ID[mask] * 24 + permIndex(arr, 4);
}

function setSliceSorted(c: Cubie, idx: number): void {
  const sl = (idx / 24) | 0;
  const sp = idx - sl * 24;
  const p4 = new Int8Array(4);
  permFromIndex(sp, 4, p4);
  const mask = SLICE_ID_TO_MASK[sl];
  let j = 0;
  let oe = 0;
  for (let i = 0; i < 12; i++) {
    c.ep[i] = (mask & (1 << (11 - i))) !== 0 ? 8 + p4[j++] : oe++;
  }
}

const edges4Move = new Uint16Array(SLICE_SORTED_N * 18);
const twistMove = new Uint16Array(TWIST_N * 18);
const flipMove = new Uint16Array(FLIP_N * 18);
const sliceMove = new Uint16Array(SLICE_N * 18);
const cpMove = new Uint16Array(CPERM_N * 18);
const epMove = new Uint16Array(EPERM_N * 18);
const spMove = new Uint16Array(SPERM_N * 18);
const uSliceTo70 = new Int16Array(SLICE_N).fill(-1);
const uComb70Move = new Uint16Array(70 * 18);
const mergeUD = new Uint16Array(1680 * 24);

function buildMoveTables(): void {
  const sc = solvedCubie();
  const p8 = new Int8Array(8);
  const p4u = new Int8Array(4);
  const p4d = new Int8Array(4);

  for (let i = 0; i < SLICE_SORTED_N; i++) {
    setSliceSorted(sc, i);
    const base = i * 18;
    for (let m = 0; m < 18; m++) {
      const ep = MOVE_CUBE[m].ep;
      let mask = 0;
      let j = 0;
      for (let k = 0; k < 12; k++) {
        const e = sc.ep[ep[k]];
        if (e >= 8) {
          mask |= 1 << (11 - k);
          p4u[j++] = e - 8;
        }
      }
      edges4Move[base + m] = SLICE_MASK_TO_ID[mask] * 24 + permIndex(p4u, 4);
    }
  }

  let idx70 = 0;
  const sl70ToSlice = new Uint16Array(70);
  for (let sl = SLICE_N - 1; sl >= 0; sl--) {
    const mask = SLICE_ID_TO_MASK[sl];
    if ((mask & 0x0f) !== 0) continue;
    uSliceTo70[sl] = idx70;
    sl70ToSlice[idx70] = sl;
    for (let up = 0; up < 24; up++) {
      permFromIndex(up, 4, p4u);
      const u1680 = idx70 * 24 + up;
      for (let dp = 0; dp < 24; dp++) {
        permFromIndex(dp, 4, p4d);
        let ju = 0;
        let jd = 0;
        for (let i = 0; i < 8; i++) {
          p8[i] = (mask & (1 << (11 - i))) !== 0 ? p4u[ju++] : 4 + p4d[jd++];
        }
        mergeUD[u1680 * 24 + dp] = permIndex(p8, 8);
      }
    }
    idx70++;
  }

  for (let i = 0; i < TWIST_N; i++) {
    setTwist(sc, i);
    const base = i * 18;
    for (let m = 0; m < 18; m++) {
      const cp = MOVE_CUBE[m].cp;
      const co = MOVE_CUBE[m].co;
      let r = 0;
      for (let k = 0; k < 7; k++) r = r * 3 + ((sc.co[cp[k]] + co[k]) % 3);
      twistMove[base + m] = r;
    }
  }

  for (let i = 0; i < FLIP_N; i++) {
    setFlip(sc, i);
    const base = i * 18;
    for (let m = 0; m < 18; m++) {
      const ep = MOVE_CUBE[m].ep;
      const eo = MOVE_CUBE[m].eo;
      let r = 0;
      for (let k = 0; k < 11; k++) r = (r << 1) | ((sc.eo[ep[k]] + eo[k]) & 1);
      flipMove[base + m] = r;
    }
  }

  for (let i = 0; i < SLICE_N; i++) {
    const base = i * 18;
    const base24 = i * 24 * 18;
    for (let m = 0; m < 18; m++) sliceMove[base + m] = (edges4Move[base24 + m] / 24) | 0;
  }

  for (let c70 = 0; c70 < 70; c70++) {
    const sl = sl70ToSlice[c70];
    for (let k = 0; k < PHASE2_MOVES.length; k++) {
      const m = PHASE2_MOVES[k];
      uComb70Move[c70 * 18 + m] = uSliceTo70[sliceMove[sl * 18 + m]];
    }
  }

  for (let i = 0; i < CPERM_N; i++) {
    permFromIndex(i, 8, p8);
    sc.cp.set(p8);
    const base = i * 18;
    for (let m = 0; m < 18; m++) {
      const cp = MOVE_CUBE[m].cp;
      for (let k = 0; k < 8; k++) p8[k] = sc.cp[cp[k]];
      cpMove[base + m] = permIndex(p8, 8);
    }
  }

  for (let i = 0; i < EPERM_N; i++) {
    permFromIndex(i, 8, p8);
    for (let k = 0; k < 8; k++) sc.ep[k] = p8[k];
    for (let k = 8; k < 12; k++) sc.ep[k] = k;
    const base = i * 18;
    for (let k = 0; k < PHASE2_MOVES.length; k++) {
      const m = PHASE2_MOVES[k];
      const ep = MOVE_CUBE[m].ep;
      for (let j = 0; j < 8; j++) p8[j] = sc.ep[ep[j]];
      epMove[base + m] = permIndex(p8, 8);
    }
  }

  for (let i = 0; i < SPERM_N; i++) {
    for (let k = 0; k < PHASE2_MOVES.length; k++) {
      const m = PHASE2_MOVES[k];
      spMove[i * 18 + m] = edges4Move[i * 18 + m] % 24;
    }
  }
}

const FS_N = FLIP_N * SLICE_N; // 1,013,760
const twistConj = new Uint16Array(TWIST_N * 16);
const fsClassBase = new Int32Array(FS_N); // stores cls * TWIST_N directly
const fsSym = new Uint8Array(FS_N);
const cpClassBase = new Int32Array(CPERM_N); // stores cls * TWIST_N directly
const cpSym = new Uint8Array(CPERM_N);

let p1Prun: Uint8Array;
let cornG0Dist: Uint8Array;
let cpSpDist: Uint8Array;
let epSpDist: Uint8Array;
let cpU70Dist: Uint8Array;

function buildPhase2Table(
  rows: number,
  cols: number,
  mvA: ArrayLike<number>,
  mvB: ArrayLike<number>,
): Uint8Array {
  const dist = new Uint8Array(rows * cols).fill(255);
  const q = new Int32Array(rows * cols);
  dist[0] = 0;
  q[0] = 0;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const s = q[head++];
    const nextD = dist[s] + 1;
    const a = (s / cols) | 0;
    const b = s - a * cols;
    const ba = a * 18;
    const bb = b * 18;
    for (let k = 0; k < PHASE2_MOVES.length; k++) {
      const m = PHASE2_MOVES[k];
      const t = mvA[ba + m] * cols + mvB[bb + m];
      if (dist[t] === 255) {
        dist[t] = nextD;
        q[tail++] = t;
      }
    }
  }
  return dist;
}

function buildPruningTables(): void {
  const fBuf1 = new Int8Array(54);
  const fBuf2 = new Int8Array(54);
  const cBuf = solvedCubie();

  for (let t = 0; t < TWIST_N; t++) {
    const c = solvedCubie();
    setTwist(c, t);
    cubieToFaceletsInt(c, fBuf1);
    for (let s = 0; s < 16; s++) {
      conjFacelets(fBuf1, s, fBuf2);
      faceletsIntToCubieFast(fBuf2, cBuf);
      twistConj[(t << 4) | s] = getTwist(cBuf);
    }
  }

  const sliceConj = new Uint16Array(SLICE_N * 16);
  const sliceBaseFlip = new Uint16Array(SLICE_N * 16);
  for (let sl = 0; sl < SLICE_N; sl++) {
    const c = solvedCubie();
    setSliceSorted(c, sl * 24);
    cubieToFaceletsInt(c, fBuf1);
    for (let s = 0; s < 16; s++) {
      conjFacelets(fBuf1, s, fBuf2);
      faceletsIntToCubieFast(fBuf2, cBuf);
      sliceConj[(sl << 4) | s] = (getEdges4(cBuf, 8) / 24) | 0;
      sliceBaseFlip[(sl << 4) | s] = getFlip(cBuf);
    }
  }

  const flipPureConj = new Uint16Array(FLIP_N * 16);
  for (let fl = 0; fl < FLIP_N; fl++) {
    const c = solvedCubie();
    setFlip(c, fl);
    cubieToFaceletsInt(c, fBuf1);
    for (let s = 0; s < 16; s++) {
      conjFacelets(fBuf1, s, fBuf2);
      faceletsIntToCubieFast(fBuf2, cBuf);
      flipPureConj[(fl << 4) | s] = getFlip(cBuf) ^ sliceBaseFlip[s];
    }
  }

  // FlipSlice D4h equivalence classes (64,430 classes)
  const fsClassRaw = new Int32Array(FS_N).fill(-1);
  const fsRep: number[] = [];
  const fsStab: number[] = [];
  for (let fs = 0; fs < FS_N; fs++) {
    if (fsClassRaw[fs] !== -1) continue;
    const cls = fsRep.length;
    fsRep.push(fs);
    const fl = (fs / SLICE_N) | 0;
    const sl = fs - fl * SLICE_N;
    let stab = 0;
    for (let s = 0; s < 16; s++) {
      const nfl = flipPureConj[(fl << 4) | s] ^ sliceBaseFlip[(sl << 4) | s];
      const nsl = sliceConj[(sl << 4) | s];
      const nfs = nfl * SLICE_N + nsl;
      if (nfs === fs) stab |= 1 << s;
      if (fsClassRaw[nfs] === -1) {
        fsClassRaw[nfs] = cls;
        fsClassBase[nfs] = cls * TWIST_N;
        fsSym[nfs] = symInv[s];
      }
    }
    fsStab.push(stab);
  }
  const classN = fsRep.length;
  const fsStabArr = new Uint16Array(fsStab);

  // CornerPerm D4h equivalence classes (2,768 classes) for 8-corner G0 distance
  const cpClassRaw = new Int16Array(CPERM_N).fill(-1);
  const cpRep: number[] = [];
  const cpStab: number[] = [];
  {
    const p8 = new Int8Array(8);
    const c = solvedCubie();
    for (let cp = 0; cp < CPERM_N; cp++) {
      if (cpClassRaw[cp] !== -1) continue;
      const cls = cpRep.length;
      cpRep.push(cp);
      permFromIndex(cp, 8, p8);
      c.cp.set(p8);
      c.co.fill(0);
      cubieToFaceletsInt(c, fBuf1);
      let stab = 0;
      for (let s = 0; s < 16; s++) {
        conjFacelets(fBuf1, s, fBuf2);
        faceletsIntToCubieFast(fBuf2, cBuf);
        const ncp = permIndex(cBuf.cp, 8);
        if (ncp === cp) stab |= 1 << s;
        if (cpClassRaw[ncp] === -1) {
          cpClassRaw[ncp] = cls;
          cpClassBase[ncp] = cls * TWIST_N;
          cpSym[ncp] = symInv[s];
        }
      }
      cpStab.push(stab);
    }
  }
  const cpClassN = cpRep.length;
  const cpStabArr = new Uint16Array(cpStab);

  // Build 8-corner G0 distance table (exact 0..9, admissible lower bound 9 for >=9)
  cornG0Dist = new Uint8Array(cpClassN * TWIST_N).fill(9);
  {
    const cpClassMove = new Uint16Array(cpClassN * 18);
    const cpSymMove = new Uint8Array(cpClassN * 18);
    for (let c = 0; c < cpClassN; c++) {
      const raw = cpRep[c];
      for (let m = 0; m < 18; m++) {
        const ncp = cpMove[raw * 18 + m];
        cpClassMove[c * 18 + m] = cpClassRaw[ncp];
        cpSymMove[c * 18 + m] = cpSym[ncp];
      }
    }
    const q = new Int32Array(2_600_000);
    cornG0Dist[0] = 0;
    q[0] = 0;
    let head = 0;
    let tail = 1;
    while (head < tail) {
      const s = q[head++];
      const nextD = cornG0Dist[s] + 1;
      const cls = (s / TWIST_N) | 0;
      const tw = s - cls * TWIST_N;
      const cmBase = cls * 18;
      const tmBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const nCls = cpClassMove[cmBase + m];
        const nSym = cpSymMove[cmBase + m];
        const nTw = twistConj[(twistMove[tmBase + m] << 4) | nSym];
        const nIdx = nCls * TWIST_N + nTw;
        if (cornG0Dist[nIdx] === 9) {
          cornG0Dist[nIdx] = nextD;
          if (nextD < 8) q[tail++] = nIdx;
          const stab = cpStabArr[nCls];
          if (stab !== 1) {
            for (let sym = 1; sym < 16; sym++) {
              if ((stab & (1 << sym)) !== 0) {
                const sIdx = nCls * TWIST_N + twistConj[(nTw << 4) | sym];
                if (cornG0Dist[sIdx] === 9) {
                  cornG0Dist[sIdx] = nextD;
                  if (nextD < 8) q[tail++] = sIdx;
                }
              }
            }
          }
        }
      }
    }
  }

  // Build 140.9M-entry D4h Phase-1 pruning table (4 bits/entry = 67.2 MiB, exact 0..10)
  const totalP1 = classN * TWIST_N;
  p1Prun = new Uint8Array((totalP1 + 1) >> 1).fill(0xaa);
  const p1Prun32 = new Uint32Array(p1Prun.buffer, 0, p1Prun.byteLength >> 2);
  {
    const fsClassMove = new Int32Array(classN * 18);
    const fsSymMove = new Uint8Array(classN * 18);
    for (let c = 0; c < classN; c++) {
      const fs = fsRep[c];
      const fl = (fs / SLICE_N) | 0;
      const sl = fs - fl * SLICE_N;
      for (let m = 0; m < 18; m++) {
        const nfs = flipMove[fl * 18 + m] * SLICE_N + sliceMove[sl * 18 + m];
        fsClassMove[c * 18 + m] = fsClassRaw[nfs];
        fsSymMove[c * 18 + m] = fsSym[nfs];
      }
    }

    const setNibble = (idx: number, val: number): void => {
      const b = idx >> 1;
      if ((idx & 1) === 0) p1Prun[b] = (p1Prun[b] & 0xf0) | val;
      else p1Prun[b] = (p1Prun[b] & 0x0f) | (val << 4);
    };
    const getNibble = (idx: number): number => (p1Prun[idx >> 1] >> ((idx & 1) << 2)) & 0x0f;

    const q = new Int32Array(900_000);
    setNibble(0, 0);
    q[0] = 0;
    let head = 0;
    let tail = 1;
    while (head < tail) {
      const idx = q[head++];
      const d = getNibble(idx);
      if (d >= 7) continue;
      const nextD = d + 1;
      const cls = (idx / TWIST_N) | 0;
      const tw = idx - cls * TWIST_N;
      const cmBase = cls * 18;
      const tmBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const nCls = fsClassMove[cmBase + m];
        const nSym = fsSymMove[cmBase + m];
        const nTw = twistConj[(twistMove[tmBase + m] << 4) | nSym];
        const nIdx = nCls * TWIST_N + nTw;
        if (getNibble(nIdx) === 10) {
          setNibble(nIdx, nextD);
          q[tail++] = nIdx;
          const stab = fsStabArr[nCls];
          if (stab !== 1) {
            for (let sym = 1; sym < 16; sym++) {
              if ((stab & (1 << sym)) !== 0) {
                const sIdx = nCls * TWIST_N + twistConj[(nTw << 4) | sym];
                if (getNibble(sIdx) === 10) {
                  setNibble(sIdx, nextD);
                  q[tail++] = sIdx;
                }
              }
            }
          }
        }
      }
    }

    for (let i = 0; i < tail; i++) {
      const idx = q[i];
      if (getNibble(idx) !== 7) continue;
      const cls = (idx / TWIST_N) | 0;
      const tw = idx - cls * TWIST_N;
      const cmBase = cls * 18;
      const tmBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const nCls = fsClassMove[cmBase + m];
        const nSym = fsSymMove[cmBase + m];
        const nTw = twistConj[(twistMove[tmBase + m] << 4) | nSym];
        const nIdx = nCls * TWIST_N + nTw;
        if (getNibble(nIdx) === 10) {
          setNibble(nIdx, 8);
          const stab = fsStabArr[nCls];
          if (stab !== 1) {
            for (let sym = 1; sym < 16; sym++) {
              if ((stab & (1 << sym)) !== 0) {
                const sIdx = nCls * TWIST_N + twistConj[(nTw << 4) | sym];
                if (getNibble(sIdx) === 10) setNibble(sIdx, 8);
              }
            }
          }
        }
      }
    }

    const nWords = p1Prun32.length;
    let cls = 0;
    let tw = 0;
    for (let w = 0; w < nWords; w++) {
      const word = p1Prun32[w];
      if (word === 0xaaaaaaaa) {
        tw += 8;
        if (tw >= TWIST_N) {
          tw -= TWIST_N;
          cls++;
        }
        continue;
      }
      for (let k = 0; k < 8; k++) {
        if (((word >>> (k << 2)) & 0x0f) === 8) {
          const cmBase = cls * 18;
          const tmBase = tw * 18;
          for (let m = 0; m < 18; m++) {
            const nCls = fsClassMove[cmBase + m];
            const nSym = fsSymMove[cmBase + m];
            const nTw = twistConj[(twistMove[tmBase + m] << 4) | nSym];
            const nIdx = nCls * TWIST_N + nTw;
            if (getNibble(nIdx) === 10) {
              setNibble(nIdx, 9);
              const stab = fsStabArr[nCls];
              if (stab !== 1) {
                for (let sym = 1; sym < 16; sym++) {
                  if ((stab & (1 << sym)) !== 0) {
                    const sIdx = nCls * TWIST_N + twistConj[(nTw << 4) | sym];
                    if (getNibble(sIdx) === 10) setNibble(sIdx, 9);
                  }
                }
              }
            }
          }
        }
        tw++;
        if (tw === TWIST_N) {
          tw = 0;
          cls++;
        }
      }
    }
    for (let idx = nWords << 3; idx < totalP1; idx++) {
      if (getNibble(idx) === 8) {
        const c = (idx / TWIST_N) | 0;
        const t = idx - c * TWIST_N;
        const cmBase = c * 18;
        const tmBase = t * 18;
        for (let m = 0; m < 18; m++) {
          const nCls = fsClassMove[cmBase + m];
          const nSym = fsSymMove[cmBase + m];
          const nTw = twistConj[(twistMove[tmBase + m] << 4) | nSym];
          const nIdx = nCls * TWIST_N + nTw;
          if (getNibble(nIdx) === 10) setNibble(nIdx, 9);
        }
      }
    }
  }

  cpSpDist = buildPhase2Table(CPERM_N, SPERM_N, cpMove, spMove);
  epSpDist = buildPhase2Table(EPERM_N, SPERM_N, epMove, spMove);
  cpU70Dist = buildPhase2Table(CPERM_N, 70, cpMove, uComb70Move);
}

function p1Dist(tw: number, fl: number, sl: number): number {
  const fs = fl * SLICE_N + sl;
  const idx = fsClassBase[fs] + twistConj[(tw << 4) | fsSym[fs]];
  return (p1Prun[idx >> 1] >> ((idx & 1) << 2)) & 0x0f;
}

function cornDist(cp: number, tw: number): number {
  return cornG0Dist[cpClassBase[cp] + twistConj[(tw << 4) | cpSym[cp]]];
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

// Deterministic tiered node budgets across the 10-cube set, safely under 60s.
const HARD_CUBE_WORK = 4_000_000;
const MED_CUBE_WORK = 750_000;
const SHORT_CUBE_WORK = 1_050_000;
const MIN_CUBE_WORK = 950_000;
const TOTAL_WORK_BUDGET = 18_500_000;
const FALLBACK_WORK = 500_000;

let totalNodes = 0;
let cubeNodes = 0;
let cubeMaxCeiling = 0;
let cubeBudget = 0;

interface ViewState {
  ax: number;
  inv: boolean;
  tw: number;
  fl: number;
  ss: number;
  cp: number;
  ue: number;
  de: number;
  tw1: number;
  fl1: number;
  sl1: number;
  tw2: number;
  fl2: number;
  sl2: number;
  h1: number;
  h2: number;
  h3: number;
  hc: number;
  score: number;
}

interface BoundaryView {
  vs: ViewState;
  prefix: number[];
  suffix: number[];
}

function makeViewState(stateForView: Cubie, ax: number, inv: boolean): ViewState {
  const s0 = inv ? invertCubie(stateForView) : stateForView;
  const c0 = conjugateAxisCubie(s0, ax);
  const c1 = conjugateAxisCubie(c0, 1);
  const c2 = conjugateAxisCubie(c0, 2);
  const tw = getTwist(c0);
  const fl = getFlip(c0);
  const ss = getEdges4(c0, 8);
  const cp = permIndex(c0.cp, 8);
  const ue = getEdges4(c0, 0);
  const de = getEdges4(c0, 4);
  const tw1 = getTwist(c1);
  const fl1 = getFlip(c1);
  const sl1 = (getEdges4(c1, 8) / 24) | 0;
  const tw2 = getTwist(c2);
  const fl2 = getFlip(c2);
  const sl2 = (getEdges4(c2, 8) / 24) | 0;
  const h1 = p1Dist(tw, fl, (ss / 24) | 0);
  const h2 = p1Dist(tw1, fl1, sl1);
  const h3 = p1Dist(tw2, fl2, sl2);
  const hc = cornDist(cp, tw);
  const score = h1 * 16 + h2 + h3 + hc;
  return {
    ax, inv,
    tw, fl, ss, cp, ue, de,
    tw1, fl1, sl1, tw2, fl2, sl2,
    h1, h2, h3, hc, score,
  };
}

function invertMoves(moves: number[]): number[] {
  const out = new Array<number>(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    const t = m % 3;
    out[i] = ((m / 3) | 0) * 3 + (t === 1 ? 1 : 2 - t);
  }
  return out;
}

let curFacelets = new Int8Array(54);
let curStartCubie = solvedCubie();
let bestLen = 99;
let bestMoves: number[] = [];
let activeView: ViewState;
let curPrefix: number[] = [];
let curSuffix: number[] = [];
let curExtraLen = 0;
let curUseG0 = true;

const p1Path = new Int32Array(30);
const p2Path = new Int32Array(30);

// Flat per-depth state stacks so recursive search needs only 3 register args.
const S_TW = new Int32Array(30);
const S_FL = new Int32Array(30);
const S_SS = new Int32Array(30);
const S_CP = new Int32Array(30);
const S_TW1 = new Int32Array(30);
const S_FL1 = new Int32Array(30);
const S_SL1 = new Int32Array(30);
const S_TW2 = new Int32Array(30);
const S_FL2 = new Int32Array(30);
const S_SL2 = new Int32Array(30);
const S_UB0 = new Int32Array(30);
const S_UB1 = new Int32Array(30);
const S_UB2 = new Int32Array(30);
const S_UBC = new Int32Array(30);

const replayCubieA = solvedCubie();
const replayCubieB = solvedCubie();
const replayFacelets = new Int8Array(54);

function faceletsAreSolved(f: Int8Array): boolean {
  for (let face = 0; face < 6; face++) {
    const base = face * 9;
    const c = f[base + 4];
    for (let k = 0; k < 9; k++) if (f[base + k] !== c) return false;
  }
  return true;
}

// Triple check: cubie model, rendered facelets, and direct sticker permutation replay.
function solutionIsValid(facelets: Int8Array, start: Cubie, moves: number[]): boolean {
  let cur = replayCubieA;
  let next = replayCubieB;
  copyCubie(cur, start);
  for (let i = 0; i < moves.length; i++) {
    multiplyInto(next, cur, MOVE_CUBE[moves[i]]);
    const swap = cur;
    cur = next;
    next = swap;
  }
  if (!isSolvedCubie(cur)) return false;
  cubieToFaceletsInt(cur, replayFacelets);
  if (!faceletsAreSolved(replayFacelets)) return false;

  let stickers = facelets;
  for (let i = 0; i < moves.length; i++) {
    stickers = turnFacelets(stickers, MOVES_FACELET[moves[i]]);
  }
  return faceletsAreSolved(stickers);
}

function tierCapForBest(): number {
  const tier = bestLen >= 18 ? HARD_CUBE_WORK : bestLen === 17 ? MED_CUBE_WORK : SHORT_CUBE_WORK;
  return tier < cubeMaxCeiling ? tier : cubeMaxCeiling;
}

function acceptCandidate(candidate: number[]): void {
  if (candidate.length >= bestLen) return;
  if (!solutionIsValid(curFacelets, curStartCubie, candidate)) return;
  bestLen = candidate.length;
  bestMoves = candidate;
  cubeBudget = tierCapForBest();
}

function p2Search(
  cp: number,
  ep: number,
  sp: number,
  u70: number,
  rem: number,
  lastFace: number,
  depth: number,
): boolean {
  cubeNodes++;
  totalNodes++;
  if (cubeNodes > cubeBudget) return false;
  if (rem === 0) return true;

  const bcp = cp * 18;
  const bep = ep * 18;
  const bsp = sp * 18;
  const bu70 = u70 * 18;
  const lim = rem - 1;

  for (let k = 0; k < 10; k++) {
    const m = PHASE2_MOVES[k];
    const face = (m / 3) | 0;
    if (depth === 0) {
      if (face === lastFace) continue;
    } else {
      if (face === lastFace || face === lastFace - 3) continue;
    }
    const nsp = spMove[bsp + m];
    const ncp = cpMove[bcp + m];
    if (cpSpDist[ncp * 24 + nsp] > lim) continue;
    const nu70 = uComb70Move[bu70 + m];
    if (cpU70Dist[ncp * 70 + nu70] > lim) continue;
    const nep = epMove[bep + m];
    if (epSpDist[nep * 24 + nsp] > lim) continue;

    p2Path[depth] = m;
    if (p2Search(ncp, nep, nsp, nu70, lim, face, depth + 1)) return true;
    if (cubeNodes > cubeBudget) return false;
  }
  return false;
}

function enterPhase2(cp: number, sp: number, len1: number): void {
  const maxP2 = Math.min(18, bestLen - 1 - curExtraLen - len1);
  if (maxP2 < 0) return;

  const d1 = cpSpDist[cp * 24 + sp];
  if (d1 > maxP2) return;

  let ue = activeView.ue;
  let de = activeView.de;
  for (let i = 0; i < len1; i++) {
    const m = p1Path[i];
    ue = edges4Move[ue * 18 + m];
    de = edges4Move[de * 18 + m];
  }

  const u70 = uSliceTo70[(ue / 24) | 0];
  const d2 = cpU70Dist[cp * 70 + u70];
  if (d2 > maxP2) return;

  const ep = mergeUD[(u70 * 24 + (ue % 24)) * 24 + (de % 24)];
  const d3 = epSpDist[ep * 24 + sp];
  if (d3 > maxP2) return;

  const lower = Math.max(d1, d2, d3);
  const lastFace = len1 > 0 ? ((p1Path[len1 - 1] / 3) | 0) : -1;
  for (let len2 = lower; len2 <= maxP2; len2++) {
    if (p2Search(cp, ep, sp, u70, len2, lastFace, 0)) {
      const raw: number[] = [];
      for (let i = 0; i < len1; i++) raw.push(AXIS_UNMOVE[activeView.ax * 18 + p1Path[i]]);
      for (let i = 0; i < len2; i++) raw.push(AXIS_UNMOVE[activeView.ax * 18 + p2Path[i]]);
      const core = activeView.inv ? invertMoves(raw) : raw;
      const candidate = curExtraLen > 0 ? [...curPrefix, ...core, ...curSuffix] : core;
      acceptCandidate(candidate);
      return;
    }
    if (cubeNodes > cubeBudget) return;
  }
}

function p1SearchFast(rem: number, lastFace: number, depth: number): void {
  if (cubeNodes > cubeBudget) return;
  const effMaxTotal = bestLen - 1 - curExtraLen;
  if (depth + rem > effMaxTotal) return;

  cubeNodes++;
  totalNodes++;

  if (rem === 0) {
    enterPhase2(S_CP[depth], S_SS[depth] % 24, depth);
    return;
  }

  const childMaxP1 = rem - 1;
  const childMaxTotal = effMaxTotal - depth - 1;
  const needG0InSubtree = curUseG0 && childMaxP1 > 0 && (effMaxTotal - depth - rem + 1 < 10);

  const btw = S_TW[depth] * 18;
  const bfl = S_FL[depth] * 18;
  const bss = S_SS[depth] * 18;
  const bcp = S_CP[depth] * 18;
  const ub0 = S_UB0[depth];
  const btw1 = S_TW1[depth] * 18;
  const bfl1 = S_FL1[depth] * 18;
  const bsl1 = S_SL1[depth] * 18;
  const btw2 = S_TW2[depth] * 18;
  const bfl2 = S_FL2[depth] * 18;
  const bsl2 = S_SL2[depth] * 18;
  const ub1 = S_UB1[depth];
  const ub2 = S_UB2[depth];
  const ubc = S_UBC[depth];
  const nd = depth + 1;

  const moves = rem === 1 ? PHASE1_LAST_MOVES : null;
  const count = moves !== null ? 8 : 18;

  for (let idx = 0; idx < count; idx++) {
    const m = moves !== null ? moves[idx] : idx;
    const face = (m / 3) | 0;
    if (face === lastFace || face === lastFace - 3) continue;

    const ntw = twistMove[btw + m];
    const nfl = flipMove[bfl + m];
    const nss = edges4Move[bss + m];
    const nsl = (nss / 24) | 0;

    let nub0: number;
    if (childMaxP1 === 0) {
      if (ntw !== 0 || nfl !== 0 || nsl !== 0) continue;
      nub0 = 0;
    } else if (childMaxP1 >= 10) {
      nub0 = ub0 < 10 ? ub0 + 1 : 10;
    } else if (ub0 < childMaxP1) {
      nub0 = ub0 + 1;
    } else {
      nub0 = p1Dist(ntw, nfl, nsl);
      if (nub0 > childMaxP1) continue;
    }

    const ncp = cpMove[bcp + m];
    if (needG0InSubtree) {
      let nubc = ubc < 9 ? ubc + 1 : 9;
      if (childMaxTotal < 9 && ubc >= childMaxTotal) {
        nubc = cornDist(ncp, ntw);
        if (nubc > childMaxTotal) continue;
      }
      const m1 = AXIS_MOVE[18 + m];
      const ntw1 = twistMove[btw1 + m1];
      const nfl1 = flipMove[bfl1 + m1];
      const nsl1 = sliceMove[bsl1 + m1];
      let nub1 = ub1 < 10 ? ub1 + 1 : 10;
      if (childMaxTotal < 10 && ub1 >= childMaxTotal) {
        nub1 = p1Dist(ntw1, nfl1, nsl1);
        if (nub1 > childMaxTotal) continue;
      }
      const m2 = AXIS_MOVE[36 + m];
      const ntw2 = twistMove[btw2 + m2];
      const nfl2 = flipMove[bfl2 + m2];
      const nsl2 = sliceMove[bsl2 + m2];
      let nub2 = ub2 < 10 ? ub2 + 1 : 10;
      if (childMaxTotal < 10 && ub2 >= childMaxTotal) {
        nub2 = p1Dist(ntw2, nfl2, nsl2);
        if (nub2 > childMaxTotal) continue;
      }
      S_TW1[nd] = ntw1;
      S_FL1[nd] = nfl1;
      S_SL1[nd] = nsl1;
      S_UB1[nd] = nub1;
      S_TW2[nd] = ntw2;
      S_FL2[nd] = nfl2;
      S_SL2[nd] = nsl2;
      S_UB2[nd] = nub2;
      S_UBC[nd] = nubc;
    }

    S_TW[nd] = ntw;
    S_FL[nd] = nfl;
    S_SS[nd] = nss;
    S_CP[nd] = ncp;
    S_UB0[nd] = nub0;
    p1Path[depth] = m;
    p1SearchFast(childMaxP1, face, nd);
    if (cubeNodes > cubeBudget || depth + rem > bestLen - 1 - curExtraLen) return;
  }
}

function runViewAt(vs: ViewState, rem: number, useG0: boolean): void {
  activeView = vs;
  curUseG0 = useG0;
  S_TW[0] = vs.tw;
  S_FL[0] = vs.fl;
  S_SS[0] = vs.ss;
  S_CP[0] = vs.cp;
  S_UB0[0] = vs.h1;
  S_TW1[0] = vs.tw1;
  S_FL1[0] = vs.fl1;
  S_SL1[0] = vs.sl1;
  S_UB1[0] = vs.h2;
  S_TW2[0] = vs.tw2;
  S_FL2[0] = vs.fl2;
  S_SL2[0] = vs.sl2;
  S_UB2[0] = vs.h3;
  S_UBC[0] = vs.hc;
  p1SearchFast(rem, -1, 0);
}

function solveCube(facelets: Int8Array, start: Cubie, maxCeiling: number): number[] {
  if (isSolvedCubie(start)) return [];

  curFacelets = facelets;
  curStartCubie = start;
  bestLen = 24;
  bestMoves = [];
  cubeNodes = 0;
  cubeMaxCeiling = maxCeiling;
  cubeBudget = tierCapForBest();

  const mainViewsAsc: ViewState[] = [];
  for (let ax = 0; ax < 3; ax++) {
    mainViewsAsc.push(makeViewState(start, ax, false));
    mainViewsAsc.push(makeViewState(start, ax, true));
  }
  mainViewsAsc.sort((a, b) => (a.h1 !== b.h1 ? a.h1 - b.h1 : b.score - a.score));
  const mainViewsDesc = mainViewsAsc.slice().sort((a, b) => b.score - a.score);

  const views1Asc: BoundaryView[] = [];
  const tmp = solvedCubie();
  for (let ax = 0; ax < 3; ax++) {
    for (let k = 0; k < PHASE1_LAST_MOVES.length; k++) {
      const mAx = PHASE1_LAST_MOVES[k];
      const s = AXIS_UNMOVE[ax * 18 + mAx];
      multiplyInto(tmp, MOVE_CUBE[s], start);
      views1Asc.push({ vs: makeViewState(tmp, ax, false), prefix: [], suffix: [s] });
      const p = ((s / 3) | 0) * 3 + (s % 3 === 1 ? 1 : 2 - (s % 3));
      multiplyInto(tmp, start, MOVE_CUBE[p]);
      views1Asc.push({ vs: makeViewState(tmp, ax, true), prefix: [p], suffix: [] });
    }
  }
  views1Asc.sort((a, b) => (a.vs.h1 !== b.vs.h1 ? a.vs.h1 - b.vs.h1 : b.vs.score - a.vs.score));

  const runMain = (cost1: number): void => {
    const order = cost1 <= 11 ? mainViewsAsc : mainViewsDesc;
    curPrefix = [];
    curSuffix = [];
    curExtraLen = 0;
    for (let v = 0; v < order.length; v++) {
      cubeBudget = tierCapForBest();
      const vs = order[v];
      if (cost1 < vs.h1 || cost1 >= bestLen || cubeNodes > cubeBudget) continue;
      if (cost1 === bestLen - 1 && v > 0) continue;
      runViewAt(vs, cost1, true);
    }
  };

  const runBound1 = (le: number): void => {
    if (le + 1 >= bestLen || bestMoves.length === 0 || cubeNodes > cubeBudget) return;
    curExtraLen = 1;
    for (let v = 0; v < views1Asc.length; v++) {
      cubeBudget = tierCapForBest();
      const bv = views1Asc[v];
      if (le < bv.vs.h1 || le + 1 >= bestLen || cubeNodes > cubeBudget) continue;
      curPrefix = bv.prefix;
      curSuffix = bv.suffix;
      runViewAt(bv.vs, le, true);
    }
  };

  // Phase 1: Shallow cost1 <= 12 interleaved with light 1-move boundary views (le <= 8).
  for (let cost1 = mainViewsAsc[0].h1; cost1 <= 12; cost1++) {
    cubeBudget = tierCapForBest();
    if (cost1 >= bestLen || cubeNodes > cubeBudget) break;
    runMain(cost1);
    const le = cost1 - 1;
    if (le >= 0 && le <= 8) runBound1(le);
  }

  // Phase 2: Deep main views 13..17 ordered by largest h1 first (minimal slack).
  for (let cost1 = 13; cost1 <= 17; cost1++) {
    cubeBudget = tierCapForBest();
    if (cost1 >= bestLen || cubeNodes > cubeBudget) break;
    runMain(cost1);
  }

  // Permissive fallback if initial cap=23 found nothing.
  if (bestMoves.length === 0) {
    bestLen = 31;
    cubeNodes = 0;
    cubeMaxCeiling = FALLBACK_WORK;
    cubeBudget = FALLBACK_WORK;
    curPrefix = [];
    curSuffix = [];
    curExtraLen = 0;
    const vs = mainViewsAsc[0];
    for (let len1 = vs.h1; len1 <= 14; len1++) {
      if (bestMoves.length > 0 || cubeNodes > cubeBudget) break;
      runViewAt(vs, len1, false);
    }
  }

  return bestMoves;
}

// ---------------------------------------------------------------------------
// Input & Output
// ---------------------------------------------------------------------------

function parseFacelets(raw: string): Int8Array | null {
  const compact = raw.replace(/\s+/g, '');
  if (compact.length < 54) return null;

  const centerIndices = [4, 13, 22, 31, 40, 49];
  const colorToFace = new Map<string, number>();
  for (let face = 0; face < 6; face++) {
    const color = compact[centerIndices[face]];
    if (colorToFace.has(color)) return null;
    colorToFace.set(color, face);
  }

  const out = new Int8Array(54);
  for (let i = 0; i < 54; i++) {
    const face = colorToFace.get(compact[i]);
    if (face === undefined) return null;
    out[i] = face;
  }
  return out;
}

function solveCubeText(raw: string, maxCeiling: number): number[] {
  const facelets = parseFacelets(raw);
  if (facelets === null) return [];
  const start = faceletsIntToCubieChecked(facelets);
  if (start === null || !isSolvable(start)) return [];
  return solveCube(facelets, start, maxCeiling);
}

function main(): void {
  buildMoveTables();
  checkMoveModel();
  buildPruningTables();

  const ids = readdirSync(INPUT_DIR).sort();

  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    let solution: number[] = [];

    const cubesLeft = ids.length - i;
    const spare = Math.max(0, TOTAL_WORK_BUDGET - totalNodes);
    const maxCeiling = Math.max(
      MIN_CUBE_WORK,
      Math.min(HARD_CUBE_WORK, Math.floor((spare / cubesLeft) * 2.5)),
    );

    try {
      solution = solveCubeText(readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8'), maxCeiling);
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
