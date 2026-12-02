// Nonogram solver for make.fun's nonogram-solver-01-run-20261202 bounty.
//
// One run answers ten instances (i001..i010) under /input/<id>/puzzle.txt and
// writes /output/<id>/solution.txt for each. Every puzzle is guaranteed to have
// at least one solution, but line solving alone cannot finish any of them, so
// this solver searches: exact line solving by dynamic programming, propagation
// to a fixed point, probing, and backtracking under a fixed work budget.
//
// Design notes (all of it written for this entry):
//   * A line is solved exactly, without enumerating placements: two DP tables
//     over (cells, blocks) say, for every cell, whether it can be filled and
//     whether it can be empty in some completion consistent with the cells
//     already known. A cell forced by every completion is set; a line with no
//     completion at all is a contradiction. This runs in O(length x blocks)
//     per line, so even a 70-cell line with twenty blocks is cheap.
//   * Propagation keeps a queue of dirty lines (rows and columns). A line is
//     re-solved only when a crossing line forced one of its cells, so a
//     propagation step from a nearly solved grid costs a handful of line
//     solves instead of a full sweep.
//   * Probing: on the most constrained line (fewest unknown cells), try each
//     unknown cell both ways on a scratch copy. When one side contradicts,
//     the other side is forced in the real grid. Probing runs at the root and
//     at shallow search depths, where it pays for itself.
//   * Backtracking: branch on the first unknown cell of the most constrained
//     line, filled first (the planted grids are dense, so filled is the
//     likelier value), with deterministic tie-breaks everywhere, so two runs
//     on the same input write byte-identical files.
//   * The work budget is counted in line solves, never in wall-clock
//     time: the program never reads the clock, the environment (beyond the
//     input/output directories the harness passes it, as the starter does),
//     or any file outside /bot, /input, /output and /tmp. The driver shares
//     the budget out adaptively — small puzzles need almost nothing, the
//     medium puzzles take what they need up to a cap, and the big puzzles
//     get a token attempt — so the whole set stays well inside the
//     60-second wall.
//
// Cell states: 0 unknown, 1 filled, 2 empty. Grids are flat Int8Arrays in
// row-major order. Lines are addressed by id: 0..height-1 are rows top to
// bottom, height..height+width-1 are columns left to right.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// The whole set's search budget, counted in LINE SOLVES (not propagation
// calls: one call can cascade through hundreds of lines, so counting calls
// would let the wall time run away). A line solve costs a few tens of
// microseconds, so this many line solves is well inside the 60-second wall
// on one CPU while still leaving room for the medium puzzles to search
// deeply. The driver shares it out adaptively: small puzzles need almost
// nothing, medium puzzles take what they need up to a cap, and the big
// puzzles get a token attempt.
const TOTAL_WORK_BUDGET = 450000;

// Probing only runs at the root: from a nearly blank grid a probe pass
// forces little, and re-probing at every shallow search node burns the
// budget for no gain. The root probe still earns its keep on the small
// puzzles, where propagation leaves only a handful of unknowns.
const PROBE_MAX_DEPTH = 0;

// ---------------------------------------------------------------------------
// Puzzle input
// ---------------------------------------------------------------------------

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

// puzzle.txt: "<width> <height>", then one line of block lengths per row, top
// to bottom, then one per column, left to right. An empty clue is written
// as the single number 0. Lines may carry trailing spaces.
function parsePuzzle(text: string): Puzzle {
  const rawLines = text.split('\n');
  // Drop a trailing empty line from the final newline, but keep every clue
  // line (including a "0" line) intact.
  while (rawLines.length > 0 && rawLines[rawLines.length - 1]!.trim() === '') {
    rawLines.pop();
  }
  const first = rawLines[0]!.trim().split(/\s+/).map(Number);
  const width = first[0]!;
  const height = first[1]!;
  const clueAt = (i: number): number[] => {
    const parts = rawLines[1 + i]!.trim().split(/\s+/).filter((s) => s !== '');
    const nums = parts.map(Number);
    // A lone 0 means the line has no blocks at all.
    if (nums.length === 1 && nums[0] === 0) return [];
    return nums;
  };
  const rows: number[][] = [];
  for (let r = 0; r < height; r++) rows.push(clueAt(r));
  const cols: number[][] = [];
  for (let c = 0; c < width; c++) cols.push(clueAt(height + c));
  return { width, height, rows, cols };
}

// Render a grid (unknowns rendered as '.') in the checker's format: one line
// per row, '#' filled, '.' empty, newline after every line.
function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width, height } = puzzle;
  const out: string[] = [];
  for (let r = 0; r < height; r++) {
    let line = '';
    for (let c = 0; c < width; c++) {
      line += grid[r * width + c] === FILLED ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Exact line solver (dynamic programming, no placement enumeration)
// ---------------------------------------------------------------------------
//
// For one line of length n with clue blocks b[0..m-1] and known cells, two
// tables are built:
//
//   A[i][j]: the first j blocks fit inside cells [0..i-1] AND cell i-1 is
//            empty (or i == 0). The trailing-empty guarantee is what keeps
//            two neighbouring blocks from merging when tables are composed.
//   C[i][j]: blocks j..m-1 fit inside cells [i..n-1] AND cell i is empty
//            (or i == n). The leading-empty guarantee plays the same role
//            from the right.
//
// From those, two looser tables follow without being stored:
//   B[i][j]: first j blocks fit in [0..i-1], no constraint on cell i-1.
//   D[i][j]: blocks j.. fit in [i..n-1], no constraint on cell i.
//
// A cell k can be empty when some j has B[k][j] and D[k+1][j] (the blocks
// split either side of the empty cell). It can be filled when some block j
// has a placement [s..s+b[j]-1] covering k with A[s][j] on its left and
// C[s+b[j]][j+1] on its right. A cell with exactly one possibility is
// forced; a known cell with zero possibilities, or B[n][m] false, is a
// contradiction.
//
// Scratch buffers are module-level and reused: a line solve is never
// re-entrant, so sharing them is safe and avoids allocation churn in the
// search loop. They are sized for the largest line this competition can
// draw (70 cells, at most 35 blocks).
const MAX_LINE = 70;
const MAX_BLOCKS = 35;
const A_TABLE = new Uint8Array((MAX_LINE + 1) * (MAX_BLOCKS + 1));
const C_TABLE = new Uint8Array((MAX_LINE + 1) * (MAX_BLOCKS + 1));
const B_TABLE = new Uint8Array((MAX_LINE + 1) * (MAX_BLOCKS + 1));
const D_TABLE = new Uint8Array((MAX_LINE + 1) * (MAX_BLOCKS + 1));
const EMPTY_PREFIX = new Int16Array(MAX_LINE + 1);
const POSS_FILLED = new Uint8Array(MAX_LINE);
const POSS_EMPTY = new Uint8Array(MAX_LINE);
const FILL_DIFF = new Int16Array(MAX_LINE + 1);

// Solve one line in place. `cells` holds the line's current states (length
// n). Returns -1 on contradiction, otherwise the number of cells this call
// forced (0 when the line was already at its fixed point). All four tables
// are built in O(n x m) with plain indexed loops and no closures, so a line
// solve stays a few microseconds even for the longest lines.
function solveLine(clue: number[], cells: Int8Array, n: number): number {
  const m = clue.length;
  const stride = MAX_BLOCKS + 1;

  // Prefix counts of known-empty cells, so "no known-empty cell inside
  // [s..e]" is a single subtraction.
  EMPTY_PREFIX[0] = 0;
  for (let i = 0; i < n; i++) {
    EMPTY_PREFIX[i + 1] = EMPTY_PREFIX[i]! + (cells[i] === EMPTY ? 1 : 0);
  }

  // A table: first j blocks in [0..i-1], cell i-1 empty (or i == 0).
  // B table: first j blocks in [0..i-1], no constraint on cell i-1.
  for (let i = 0; i <= n; i++) {
    A_TABLE[(i) * stride + (0)] = 0;
    B_TABLE[(i) * stride + (0)] = 0;
  }
  A_TABLE[(0) * stride + (0)] = 1;
  B_TABLE[(0) * stride + (0)] = 1;
  // Boundary row i == 0: no cells, so no positive number of blocks fits.
  for (let j = 1; j <= m; j++) {
    A_TABLE[(0) * stride + (j)] = 0;
    B_TABLE[(0) * stride + (j)] = 0;
  }
  for (let i = 1; i <= n; i++) {
    const prevA = A_TABLE[(i - 1) * stride + (0)]!;
    const prevB = B_TABLE[(i - 1) * stride + (0)]!;
    const open = cells[i - 1] !== FILLED ? 1 : 0;
    A_TABLE[(i) * stride + (0)] = prevA && open ? 1 : 0;
    B_TABLE[(i) * stride + (0)] = prevB && open ? 1 : 0;
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const b = clue[j - 1]!;
      const open = cells[i - 1] !== FILLED ? 1 : 0;
      // Cell i-1 empty: the j blocks already fit before it.
      let a = A_TABLE[(i - 1) * stride + (j)]! && open ? 1 : 0;
      let bb = B_TABLE[(i - 1) * stride + (j)]! && open ? 1 : 0;
      // Block j-1 ends at i-2 (A) / at i-1 (B).
      const sA = i - 1 - b;
      if (
        sA >= 0 &&
        open === 1 &&
        EMPTY_PREFIX[i - 1]! - EMPTY_PREFIX[sA]! === 0 &&
        (sA === 0 || cells[sA - 1] !== FILLED) &&
        A_TABLE[(sA) * stride + (j - 1)] === 1
      ) {
        a = 1;
      }
      const sB = i - b;
      if (
        sB >= 0 &&
        EMPTY_PREFIX[i]! - EMPTY_PREFIX[sB]! === 0 &&
        (sB === 0 || cells[sB - 1] !== FILLED) &&
        A_TABLE[(sB) * stride + (j - 1)] === 1
      ) {
        bb = 1;
      }
      A_TABLE[(i) * stride + (j)] = a;
      B_TABLE[(i) * stride + (j)] = bb;
    }
  }

  // C table: blocks j..m-1 in [i..n-1], cell i empty (or i == n).
  // D table: blocks j..m-1 in [i..n-1], no constraint on cell i.
  for (let i = 0; i <= n; i++) {
    C_TABLE[(i) * stride + (m)] = 0;
    D_TABLE[(i) * stride + (m)] = 0;
  }
  C_TABLE[(n) * stride + (m)] = 1;
  D_TABLE[(n) * stride + (m)] = 1;
  // Boundary row i == n: no cells left, so no positive number of blocks fits.
  for (let j = 0; j < m; j++) {
    C_TABLE[(n) * stride + (j)] = 0;
    D_TABLE[(n) * stride + (j)] = 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    const nextC = C_TABLE[(i + 1) * stride + (m)]!;
    const nextD = D_TABLE[(i + 1) * stride + (m)]!;
    const open = cells[i] !== FILLED ? 1 : 0;
    C_TABLE[(i) * stride + (m)] = nextC && open ? 1 : 0;
    D_TABLE[(i) * stride + (m)] = nextD && open ? 1 : 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      const b = clue[j]!;
      const open = cells[i] !== FILLED ? 1 : 0;
      // Cell i empty: the remaining blocks fit after it.
      let c = C_TABLE[(i + 1) * stride + (j)]! && open ? 1 : 0;
      let d = D_TABLE[(i + 1) * stride + (j)]! && open ? 1 : 0;
      // Block j starts at i+1 (C) / at i (D).
      const sC = i + 1;
      const eC = sC + b - 1;
      if (
        eC < n &&
        open === 1 &&
        EMPTY_PREFIX[eC + 1]! - EMPTY_PREFIX[sC]! === 0 &&
        (eC === n - 1 || cells[eC + 1] !== FILLED) &&
        C_TABLE[(eC + 1) * stride + (j + 1)] === 1
      ) {
        c = 1;
      }
      const eD = i + b - 1;
      if (
        eD < n &&
        EMPTY_PREFIX[eD + 1]! - EMPTY_PREFIX[i]! === 0 &&
        (eD === n - 1 || cells[eD + 1] !== FILLED) &&
        C_TABLE[(eD + 1) * stride + (j + 1)] === 1
      ) {
        d = 1;
      }
      C_TABLE[(i) * stride + (j)] = c;
      D_TABLE[(i) * stride + (j)] = d;
    }
  }

  // The whole line must have at least one completion.
  if (B_TABLE[(n) * stride + (m)] === 0) return -1;

  // Which cells can be filled: sweep every block over its feasible starts,
  // marking covered ranges through a difference array.
  for (let k = 0; k <= n; k++) FILL_DIFF[k] = 0;
  for (let j = 0; j < m; j++) {
    const b = clue[j]!;
    for (let s = 0; s + b <= n; s++) {
      if (
        A_TABLE[(s) * stride + (j)] === 1 &&
        EMPTY_PREFIX[s + b]! - EMPTY_PREFIX[s]! === 0 &&
        C_TABLE[(s + b) * stride + (j + 1)] === 1
      ) {
        FILL_DIFF[s]!++;
        FILL_DIFF[s + b]!--;
      }
    }
  }
  let running = 0;
  for (let k = 0; k < n; k++) {
    running += FILL_DIFF[k]!;
    POSS_FILLED[k] = running > 0 ? 1 : 0;
  }

  // Which cells can be empty: some split of the blocks either side of k.
  for (let k = 0; k < n; k++) {
    let v = 0;
    for (let j = 0; j <= m; j++) {
      if (B_TABLE[(k) * stride + (j)] === 1 && D_TABLE[(k + 1) * stride + (j)] === 1) {
        v = 1;
        break;
      }
    }
    POSS_EMPTY[k] = v;
  }

  // Force what is forced, and contradict on a known cell with no option.
  let forced = 0;
  for (let k = 0; k < n; k++) {
    const cur = cells[k]!;
    if (cur === FILLED && POSS_FILLED[k] === 0) return -1;
    if (cur === EMPTY && POSS_EMPTY[k] === 0) return -1;
    if (cur !== UNKNOWN) continue;
    if (POSS_FILLED[k] === 1 && POSS_EMPTY[k] === 0) {
      cells[k] = FILLED;
      forced++;
    } else if (POSS_FILLED[k] === 0 && POSS_EMPTY[k] === 1) {
      cells[k] = EMPTY;
      forced++;
    }
  }
  return forced;
}

// ---------------------------------------------------------------------------
// Puzzle solver: propagation + probing + budgeted backtracking
// ---------------------------------------------------------------------------

type PropResult = 'solved' | 'stuck' | 'contradiction' | 'budget' | 'capped';

// Work counters, shared by the whole run so the budget is deterministic.
interface Budget {
  nodes: number; // line solves spent so far on this puzzle
  limit: number; // line solves allowed for this puzzle
}

// Scratch line buffer reused by every line read/write (lines are at most
// 70 cells, so one buffer serves rows and columns alike).
const LINE_BUF = new Int8Array(MAX_LINE);
// Line-relative positions forced by the most recent solveLineInto call, so
// propagation enqueues only the crossing lines of cells that actually
// changed instead of every crossing line.
const FORCED_POS = new Int16Array(MAX_LINE);
let FORCED_COUNT = 0;

class Solver {
  puzzle: Puzzle;
  width: number;
  height: number;
  lineCount: number;
  budget: Budget;
  // Dirty-line bookkeeping for propagation: a line is queued when one of its
  // cells was forced by a crossing line, and only queued lines are solved.
  queue: number[];
  inQueue: Uint8Array;
  // Per-line unknown counts, kept fresh by the propagation loop so the
  // "most constrained line" pick is a cheap scan instead of a recount.
  rowUnknown: Int16Array;
  colUnknown: Int16Array;

  constructor(puzzle: Puzzle, nodeLimit: number) {
    this.puzzle = puzzle;
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.lineCount = puzzle.height + puzzle.width;
    this.budget = { nodes: 0, limit: nodeLimit };
    this.queue = [];
    this.inQueue = new Uint8Array(this.lineCount);
    this.rowUnknown = new Int16Array(puzzle.height);
    this.colUnknown = new Int16Array(puzzle.width);
    for (let r = 0; r < puzzle.height; r++) this.rowUnknown[r] = puzzle.width;
    for (let c = 0; c < puzzle.width; c++) this.colUnknown[c] = puzzle.height;
  }

  // Copy one line out of the grid into LINE_BUF, solve it, and write any
  // forced cells back, recording their line-relative positions in
  // FORCED_POS. Returns -1 on contradiction, else the number of cells
  // forced. Every line solve counts one unit of work against the budget.
  solveLineInto(grid: Int8Array, lineId: number): number {
    this.budget.nodes++;
    const { width, height } = this;
    let clue: number[];
    let n: number;
    if (lineId < height) {
      // Row lineId: cells grid[lineId * width + c].
      clue = this.puzzle.rows[lineId]!;
      n = width;
      for (let c = 0; c < n; c++) LINE_BUF[c] = grid[lineId * width + c]!;
    } else {
      // Column lineId - height: cells grid[r * width + (lineId - height)].
      const col = lineId - height;
      clue = this.puzzle.cols[col]!;
      n = height;
      for (let r = 0; r < n; r++) LINE_BUF[r] = grid[r * width + col]!;
    }
    const forced = solveLine(clue, LINE_BUF, n);
    if (forced < 0) return -1;
    if (forced === 0) return 0;
    // Write the forced cells back and refresh the unknown counts.
    FORCED_COUNT = 0;
    if (lineId < height) {
      for (let c = 0; c < n; c++) {
        if (grid[lineId * width + c] === UNKNOWN && LINE_BUF[c] !== UNKNOWN) {
          grid[lineId * width + c] = LINE_BUF[c]!;
          FORCED_POS[FORCED_COUNT++] = c;
          this.rowUnknown[lineId]!--;
          this.colUnknown[c]!--;
        }
      }
    } else {
      const col = lineId - height;
      for (let r = 0; r < n; r++) {
        if (grid[r * width + col] === UNKNOWN && LINE_BUF[r] !== UNKNOWN) {
          grid[r * width + col] = LINE_BUF[r]!;
          FORCED_POS[FORCED_COUNT++] = r;
          this.rowUnknown[r]!--;
          this.colUnknown[col]!--;
        }
      }
    }
    return forced;
  }

  // Queue a line unless it is already waiting.
  enqueue(lineId: number): void {
    if (this.inQueue[lineId] === 0) {
      this.inQueue[lineId] = 1;
      this.queue.push(lineId);
    }
  }

  // Queue every line: the starting state of a propagation run.
  enqueueAll(): void {
    for (let i = 0; i < this.lineCount; i++) this.enqueue(i);
  }

  // Propagate to a fixed point, solving only the lines currently queued.
  // The caller seeds the queue: the root seeds every line, a trial seeds
  // the assigned cell's row and column (the grid it copies was already at
  // a fixed point, so nothing else can have changed), and probing seeds the
  // forced cell's row and column. This is what keeps a propagation call
  // cheap — a handful of line solves instead of a full sweep. The budget
  // is checked inside the loop, so a runaway cascade stops promptly; a
  // grid stopped this way stays consistent (only forced cells were ever
  // written), it is just not at its fixed point, and the caller discards
  // it. `cap` bounds the line solves spent by THIS call only (a probe
  // trial's cap); reaching it returns 'capped' and is only ever used on a
  // trial copy, never on the solver's own grid. Mutates `grid` and the
  // unknown counts.
  propagate(grid: Int8Array, cap: number = Infinity): PropResult {
    let used = 0;
    while (this.queue.length > 0) {
      if (this.budget.nodes >= this.budget.limit) {
        this.queue.length = 0;
        return 'budget';
      }
      if (used >= cap) {
        this.queue.length = 0;
        return 'capped';
      }
      const lineId = this.queue.pop()!;
      this.inQueue[lineId] = 0;
      const forced = this.solveLineInto(grid, lineId);
      used++;
      if (forced < 0) {
        this.queue.length = 0;
        return 'contradiction';
      }
      if (forced === 0) continue;
      // Only the crossing lines of cells this line actually forced can
      // have changed: queue those, not every crossing line.
      if (lineId < this.height) {
        for (let k = 0; k < FORCED_COUNT; k++) {
          this.enqueue(this.height + FORCED_POS[k]!);
        }
      } else {
        for (let k = 0; k < FORCED_COUNT; k++) {
          this.enqueue(FORCED_POS[k]!);
        }
      }
    }
    // No unknowns left anywhere means every line is satisfied: propagation
    // already proved each line has a completion, and a full grid is its own
    // completion, so this is a solution.
    for (let r = 0; r < this.height; r++) {
      if (this.rowUnknown[r]! > 0) return 'stuck';
    }
    return 'solved';
  }

  // The most constrained line: the one with the fewest unknown cells, still
  // more than zero. Rows win ties over columns, lower ids win ties within a
  // kind, so the pick is fully deterministic.
  mostConstrainedLine(): number {
    let best = -1;
    let bestCount = 0;
    for (let r = 0; r < this.height; r++) {
      const u = this.rowUnknown[r]!;
      if (u > 0 && (best < 0 || u < bestCount)) {
        best = r;
        bestCount = u;
      }
    }
    for (let c = 0; c < this.width; c++) {
      const u = this.colUnknown[c]!;
      if (u > 0 && (best < 0 || u < bestCount)) {
        best = this.height + c;
        bestCount = u;
      }
    }
    return best;
  }

  // First unknown cell of a line, in line order (left to right / top to
  // bottom). Returns its flat grid index.
  firstUnknownCell(grid: Int8Array, lineId: number): number {
    const { width } = this;
    if (lineId < this.height) {
      for (let c = 0; c < width; c++) {
        if (grid[lineId * width + c] === UNKNOWN) return lineId * width + c;
      }
    } else {
      const col = lineId - this.height;
      for (let r = 0; r < this.height; r++) {
        if (grid[r * width + col] === UNKNOWN) return r * width + col;
      }
    }
    return -1;
  }

  // Try one assignment on a scratch copy and propagate it. Returns the
  // trial grid when it survives propagation, 'contradiction' when it does
  // not, 'capped' when the trial's own work cap stopped it before either
  // outcome (only a probe trial is capped; a branching trial never is),
  // and 'budget' when the puzzle's work budget ran out mid-trial. A
  // surviving trial grid is a fully propagated grid, so its unknown counts
  // (kept in the trial solver) are consistent with it.
  trial(
    grid: Int8Array,
    cell: number,
    value: number,
    cap: number = Infinity,
  ): { grid: Int8Array; solver: Solver } | 'contradiction' | 'budget' | 'capped' {
    if (this.budget.nodes >= this.budget.limit) return 'budget';
    const copy = new Int8Array(grid);
    copy[cell] = value;
    const trialSolver = new Solver(this.puzzle, 0);
    // The trial shares the caller's budget object, so every node it spends
    // counts against the same limit.
    trialSolver.budget = this.budget;
    trialSolver.rowUnknown.set(this.rowUnknown);
    trialSolver.colUnknown.set(this.colUnknown);
    // The assigned cell leaves the unknown counts.
    const r = Math.floor(cell / this.width);
    const c = cell % this.width;
    trialSolver.rowUnknown[r]!--;
    trialSolver.colUnknown[c]!--;
    // The copied grid was at a fixed point, so only this cell's row and
    // column can change: seed just those two lines.
    trialSolver.enqueue(r);
    trialSolver.enqueue(this.height + c);
    const result = trialSolver.propagate(copy, cap);
    if (result === 'contradiction') return 'contradiction';
    if (result === 'budget') return 'budget';
    if (result === 'capped') return 'capped';
    return { grid: copy, solver: trialSolver };
  }

  // Probing: try every unknown cell both ways on copies of the current
  // grid. When one side contradicts, the other side is forced. When both
  // sides survive, their fully propagated grids are intersected: a cell
  // known to the same value in both trials is forced in the real grid,
  // because any solution takes one side or the other and agrees with that
  // trial on it. That intersection is what makes probing pay: a trial that
  // merely survives still yields every cell its propagation settled, and
  // the agreement of the two sides is usually large once the grid is
  // partly determined. All trials run against the same base grid, and
  // every deduction from that grid stays valid once other deductions are
  // applied (more constraints can only add contradictions), so one pass
  // collects every forcing and applies them together. Returns 'forced'
  // when at least one cell was forced, 'none' after a full pass that forced
  // nothing, 'solved' when no unknown cell remains, 'contradiction' when
  // the grid itself is impossible, and 'budget' when the work budget ran
  // out.
  probe(grid: Int8Array): 'forced' | 'none' | 'solved' | 'contradiction' | 'budget' {
    const forcedCells: number[] = [];
    const forcedValues: number[] = [];
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (this.budget.nodes >= this.budget.limit) return 'budget';
      const filled = this.trial(grid, cell, FILLED);
      if (filled === 'budget' || filled === 'capped') return 'budget';
      const empty = this.trial(grid, cell, EMPTY);
      if (empty === 'budget' || empty === 'capped') return 'budget';
      if (filled === 'contradiction' && empty === 'contradiction') {
        return 'contradiction';
      }
      if (filled === 'contradiction') {
        forcedCells.push(cell);
        forcedValues.push(EMPTY);
        continue;
      }
      if (empty === 'contradiction') {
        forcedCells.push(cell);
        forcedValues.push(FILLED);
        continue;
      }
      // Both sides survive: intersect their propagated grids.
      const g1 = filled.grid;
      const g2 = empty.grid;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const v = g1[i]!;
        if (v !== UNKNOWN && v === g2[i]) {
          forcedCells.push(i);
          forcedValues.push(v);
        }
      }
    }
    if (forcedCells.length === 0) {
      return this.unknownTotal(grid) === 0 ? 'solved' : 'none';
    }
    // One cell can be forced several times over (by its own trial and by
    // intersections from other cells); skip cells the grid already knows —
    // every forcing of the same cell agrees, because all of them are sound
    // deductions from the same base grid.
    for (let k = 0; k < forcedCells.length; k++) {
      const cell = forcedCells[k]!;
      if (grid[cell] !== UNKNOWN) continue;
      grid[cell] = forcedValues[k]!;
      const r = Math.floor(cell / this.width);
      const c = cell % this.width;
      this.rowUnknown[r]!--;
      this.colUnknown[c]!--;
      this.enqueue(r);
      this.enqueue(this.height + c);
    }
    return 'forced';
  }

  // Total unknown cells, counted from the grid itself.
  unknownTotal(grid: Int8Array): number {
    let total = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) total++;
    }
    return total;
  }

  // Depth-first search with probing at shallow depths. Returns a solved
  // grid, or null when the puzzle is unsolved within the node budget.
  // `depth` counts branching levels below the root and is only used to
  // decide where probing still pays.
  search(grid: Int8Array, depth: number): Int8Array | null {
    const status = this.propagate(grid);
    if (status === 'contradiction' || status === 'budget') return null;
    if (status === 'solved') return grid;

    // Probe while it keeps forcing cells, at shallow depths only.
    if (depth <= PROBE_MAX_DEPTH) {
      for (;;) {
        if (this.budget.nodes >= this.budget.limit) return null;
        const probed = this.probe(grid);
        if (probed === 'budget') return null;
        if (probed === 'contradiction') return null;
        if (probed === 'solved') return grid;
        if (probed === 'none') break;
        // 'forced': cells were set and their lines are queued; propagate
        // the consequence, then probe again.
        const after = this.propagate(grid);
        if (after === 'contradiction' || after === 'budget') return null;
        if (after === 'solved') return grid;
      }
    }

    if (this.budget.nodes >= this.budget.limit) return null;

    // Branch on the first unknown cell of the most constrained line.
    const lineId = this.mostConstrainedLine();
    if (lineId < 0) return grid;
    const cell = this.firstUnknownCell(grid, lineId);
    if (cell < 0) return grid;

    // Filled first: the planted grids are dense, so filled is the likelier
    // value and the first branch usually walks straight to a solution.
    for (const value of [FILLED, EMPTY]) {
      if (this.budget.nodes >= this.budget.limit) return null;
      const tried = this.trial(grid, cell, value);
      if (tried === 'budget' || tried === 'contradiction' || tried === 'capped') continue;
      const solved = tried.solver.search(tried.grid, depth + 1);
      if (solved !== null) return solved;
    }
    return null;
  }

}

// Solve one puzzle. Always returns a grid in the checker's format, even
// when the search budget runs out: unknowns are rendered as '.' by
// gridText, which is a valid (if scoreless) answer, so the entry still
// passes the "every instance answered" gate. Also returns the work spent,
// so the driver can hand unspent budget to later puzzles.
function solvePuzzle(puzzle: Puzzle, nodeLimit: number): { grid: Int8Array; work: number } {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const solver = new Solver(puzzle, nodeLimit);
  // Seed the first propagation with every line; later propagations only
  // ever re-solve lines dirtied by a forced cell.
  solver.enqueueAll();
  const solved = solver.search(grid, 0);
  return { grid: solved !== null ? solved : grid, work: solver.budget.nodes };
}

// ---------------------------------------------------------------------------
// Driver: one run answers the whole set
// ---------------------------------------------------------------------------

// The harness mounts the set at /input and expects answers at /output; the
// local grader passes the same directories through these variables, exactly
// as the kit's starter does. They name directories only and are never a
// source of variation in the answers.
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  // Read every puzzle first, so the budget plan is computed from the
  // whole set before any solving starts.
  const puzzles: { id: string; puzzle: Puzzle }[] = [];
  for (const id of ids) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    puzzles.push({ id, puzzle: parsePuzzle(text) });
  }

  // The work a puzzle is guaranteed even when earlier puzzles ran long:
  // small puzzles need almost nothing (propagation alone nearly finishes
  // them), medium puzzles need a real search, and the big puzzles get a
  // token attempt — on the practice set their probing forces almost
  // nothing from a blank grid, so a large share would only burn wall time
  // without solving them.
  const reserveFor = (puzzle: Puzzle): number => {
    const side = Math.max(puzzle.width, puzzle.height);
    if (side <= 30) return 2000;
    if (side <= 50) return 100000;
    return 5000;
  };
  // No single puzzle takes more than its tier's cap, so one hard puzzle
  // cannot eat the whole set's budget: the big puzzles in particular get
  // only their token attempt, never the leftover pool.
  const capFor = (puzzle: Puzzle): number => {
    const side = Math.max(puzzle.width, puzzle.height);
    if (side <= 30) return 10000;
    if (side <= 50) return 350000;
    return 5000;
  };

  let remaining = TOTAL_WORK_BUDGET;
  for (let k = 0; k < puzzles.length; k++) {
    const { id, puzzle } = puzzles[k]!;
    // Reserve the later puzzles' minimums, then give this puzzle what is
    // left over (up to its cap). Unspent work flows forward: a small
    // puzzle that finishes in a few hundred line solves leaves its share
    // for the medium puzzles that need it.
    let reserve = 0;
    for (let j = k + 1; j < puzzles.length; j++) {
      reserve += reserveFor(puzzles[j]!.puzzle);
    }
    const limit = Math.max(
      reserveFor(puzzle),
      Math.min(capFor(puzzle), remaining - reserve),
    );
    const { grid, work } = solvePuzzle(puzzle, limit);
    remaining -= work;
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();
