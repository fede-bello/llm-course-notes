import type { Letter, QuestionData, SetId } from '../content/types';
import { LETTERS, SET_IDS } from '../content/types';

export const PREFIX = 'llmnotes:v1:';
export const KEYS = {
  progress: `${PREFIX}progress`,
  examActive: `${PREFIX}exam:active`,
  examHistory: `${PREFIX}exam:history`,
  prefs: `${PREFIX}prefs`,
} as const;

export const HISTORY_MAX = 20;

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface ProgressEntry {
  hash: string;
  last: Letter | null;
  correct: boolean;
  revealed: boolean;
  attempts: number;
  at: string;
}
export type Progress = Record<string, ProgressEntry>;

export interface Split {
  course: number;
  hw2: number;
}

export interface ActiveExam {
  v: 1;
  id: string;
  seed: number;
  ids: string[];
  /** Aligned with `ids`. */
  hashes: string[];
  answers: Record<string, Letter>;
  flagged: string[];
  startedAt: number;
  durationMs: number;
  n: number;
  split: Split;
  /** HW2 questions the 25% format asked for; missing in exams stored before it was added. */
  hw2Target?: number;
  current: number;
  updatedAt: number;
}

export interface PartResult {
  asked: number;
  correct: number;
  /** Points available for this part, 10 * asked / n. */
  outOf: number;
  points: number;
}

export interface SetResult {
  set: SetId;
  asked: number;
  correct: number;
}

export interface HistoryEntry {
  v: 1;
  id: string;
  at: string;
  startedAt: number;
  elapsedMs: number;
  durationMs: number;
  n: number;
  score: number;
  correct: number;
  blank: number;
  split: Split;
  course: PartResult;
  hw2: PartResult;
  perSet: SetResult[];
  ids: string[];
  answers: Record<string, Letter>;
  /** Hash of each scored question when it was scored; missing in older entries (unknown). */
  hashes?: Record<string, string>;
  /** Split the exam started with, before any question was removed. */
  plannedSplit?: Split;
  hw2Target?: number;
  removed: string[];
  timedOut: boolean;
}

export interface Prefs {
  theme?: 'light' | 'dark';
  practice?: { sets?: string[]; query?: string; only?: string; official?: boolean; shuffle?: boolean; seed?: number };
  exam?: { includeOfficial?: boolean };
  [key: string]: unknown;
}

class MemoryStorage implements StorageLike {
  private map = new Map<string, string>();
  getItem(key: string) {
    return this.map.has(key) ? (this.map.get(key) as string) : null;
  }
  setItem(key: string, value: string) {
    this.map.set(key, value);
  }
  removeItem(key: string) {
    this.map.delete(key);
  }
}

/**
 * Wraps localStorage (or a given backend). Falls back to memory when the backend is missing,
 * throws on access, or runs out of quota; `persistent` then turns false so the UI can say so.
 */
export class QuizStore {
  persistent: boolean;
  private backend: StorageLike;

  constructor(backend?: StorageLike | null) {
    const candidate = backend === undefined ? defaultBackend() : backend;
    if (candidate && probe(candidate)) {
      this.backend = candidate;
      this.persistent = true;
    } else {
      this.backend = new MemoryStorage();
      this.persistent = false;
    }
  }

  readJSON(key: string): unknown {
    let raw: string | null;
    try {
      raw = this.backend.getItem(key);
    } catch {
      return undefined;
    }
    if (raw == null) return undefined;
    try {
      return JSON.parse(raw);
    } catch {
      return undefined;
    }
  }

  writeJSON(key: string, value: unknown): void {
    const raw = JSON.stringify(value);
    try {
      this.backend.setItem(key, raw);
    } catch {
      this.fallBackToMemory();
      this.backend.setItem(key, raw);
    }
  }

  remove(key: string): void {
    try {
      this.backend.removeItem(key);
    } catch {
      /* nothing to remove from a broken backend */
    }
  }

  private fallBackToMemory() {
    const mem = new MemoryStorage();
    for (const key of Object.values(KEYS)) {
      try {
        const v = this.backend.getItem(key);
        if (v != null) mem.setItem(key, v);
      } catch {
        /* unreadable, skip */
      }
    }
    this.backend = mem;
    this.persistent = false;
  }

  // Progress

  loadProgress(questions?: readonly Pick<QuestionData, 'id' | 'hash'>[]): Progress {
    const raw = this.readJSON(KEYS.progress);
    const out: Progress = {};
    if (!isRecord(raw)) return out;
    const hashes = questions ? new Map(questions.map((q) => [q.id, q.hash])) : null;
    for (const [id, entry] of Object.entries(raw)) {
      if (!isProgressEntry(entry)) continue;
      const current = hashes?.get(id);
      if (current !== undefined && current !== entry.hash) continue;
      out[id] = entry;
    }
    return out;
  }

  /** Re-reads storage before writing so concurrent tabs do not clobber each other's entries. */
  updateProgress(mutate: (p: Progress) => Progress): Progress {
    const next = mutate(this.loadProgress());
    this.writeJSON(KEYS.progress, next);
    return next;
  }

  resetProgress(): void {
    this.remove(KEYS.progress);
  }

  // Exam

  loadActiveExam(): ActiveExam | null {
    const raw = this.readJSON(KEYS.examActive);
    return isActiveExam(raw) ? raw : null;
  }

  saveActiveExam(exam: ActiveExam): void {
    this.writeJSON(KEYS.examActive, exam);
  }

  clearActiveExam(): void {
    this.remove(KEYS.examActive);
  }

  hasHistory(id: string): boolean {
    return this.loadHistory().some((h) => h.id === id);
  }

  loadHistory(): HistoryEntry[] {
    const raw = this.readJSON(KEYS.examHistory);
    if (!Array.isArray(raw)) return [];
    return raw.filter(isHistoryEntry);
  }

  /** Newest first, capped at HISTORY_MAX; an entry with an id already stored is ignored. */
  pushHistory(entry: HistoryEntry): HistoryEntry[] {
    const current = this.loadHistory();
    if (current.some((h) => h.id === entry.id)) return current;
    const next = [entry, ...current].slice(0, HISTORY_MAX);
    this.writeJSON(KEYS.examHistory, next);
    return next;
  }

  // Prefs (shared with the theme toggle, so always merged)

  loadPrefs(): Prefs {
    const raw = this.readJSON(KEYS.prefs);
    return isRecord(raw) ? (raw as Prefs) : {};
  }

  updatePrefs(patch: Partial<Prefs>): Prefs {
    const next = { ...this.loadPrefs(), ...patch };
    this.writeJSON(KEYS.prefs, next);
    return next;
  }
}

function defaultBackend(): StorageLike | null {
  try {
    return typeof window !== 'undefined' ? window.localStorage : null;
  } catch {
    return null;
  }
}

function probe(backend: StorageLike): boolean {
  const key = `${PREFIX}probe`;
  try {
    backend.setItem(key, '1');
    backend.removeItem(key);
    return true;
  } catch {
    return false;
  }
}

// Pure progress updates

export function recordAnswer(progress: Progress, q: Pick<QuestionData, 'id' | 'hash' | 'answer'>, choice: Letter, now = new Date()): Progress {
  const prev = progress[q.id];
  return {
    ...progress,
    [q.id]: {
      hash: q.hash,
      last: choice,
      correct: choice === q.answer,
      revealed: false,
      attempts: (prev?.hash === q.hash ? prev.attempts : 0) + 1,
      at: now.toISOString(),
    },
  };
}

export function recordReveal(progress: Progress, q: Pick<QuestionData, 'id' | 'hash'>, now = new Date()): Progress {
  const prev = progress[q.id];
  return {
    ...progress,
    [q.id]: {
      hash: q.hash,
      last: null,
      correct: false,
      revealed: true,
      attempts: (prev?.hash === q.hash ? prev.attempts : 0) + 1,
      at: now.toISOString(),
    },
  };
}

// Validation of stored data (anything else is dropped silently)

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}
const isLetter = (v: unknown): v is Letter => typeof v === 'string' && (LETTERS as readonly string[]).includes(v);
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isStrArray = (v: unknown): v is string[] => Array.isArray(v) && v.every((x) => typeof x === 'string');
const isAnswers = (v: unknown): v is Record<string, Letter> => isRecord(v) && Object.values(v).every(isLetter);
const isSplit = (v: unknown): v is Split => isRecord(v) && isNum(v.course) && isNum(v.hw2);
const isPart = (v: unknown): v is PartResult =>
  isRecord(v) && isNum(v.asked) && isNum(v.correct) && isNum(v.outOf) && isNum(v.points);
const isSetResult = (v: unknown): v is SetResult =>
  isRecord(v) && typeof v.set === 'string' && (SET_IDS as readonly string[]).includes(v.set) && isNum(v.asked) && isNum(v.correct);
const isStrRecord = (v: unknown): v is Record<string, string> => isRecord(v) && Object.values(v).every((x) => typeof x === 'string');
const optional = <T>(v: unknown, check: (x: unknown) => x is T): boolean => v === undefined || check(v);

function isProgressEntry(v: unknown): v is ProgressEntry {
  return (
    isRecord(v) &&
    typeof v.hash === 'string' &&
    (v.last === null || isLetter(v.last)) &&
    typeof v.correct === 'boolean' &&
    typeof v.revealed === 'boolean' &&
    isNum(v.attempts) &&
    typeof v.at === 'string'
  );
}

export function isActiveExam(v: unknown): v is ActiveExam {
  return (
    isRecord(v) &&
    v.v === 1 &&
    typeof v.id === 'string' &&
    isNum(v.seed) &&
    isStrArray(v.ids) &&
    isStrArray(v.hashes) &&
    v.hashes.length === v.ids.length &&
    isAnswers(v.answers) &&
    isStrArray(v.flagged) &&
    isNum(v.startedAt) &&
    isNum(v.durationMs) &&
    isNum(v.n) &&
    isSplit(v.split) &&
    optional(v.hw2Target, isNum) &&
    isNum(v.current) &&
    isNum(v.updatedAt)
  );
}

export function isHistoryEntry(v: unknown): v is HistoryEntry {
  return (
    isRecord(v) &&
    v.v === 1 &&
    typeof v.id === 'string' &&
    typeof v.at === 'string' &&
    isNum(v.startedAt) &&
    isNum(v.elapsedMs) &&
    isNum(v.durationMs) &&
    isNum(v.n) &&
    isNum(v.score) &&
    isNum(v.correct) &&
    isNum(v.blank) &&
    isSplit(v.split) &&
    isPart(v.course) &&
    isPart(v.hw2) &&
    Array.isArray(v.perSet) &&
    v.perSet.every(isSetResult) &&
    isStrArray(v.ids) &&
    isAnswers(v.answers) &&
    optional(v.hashes, isStrRecord) &&
    optional(v.plannedSplit, isSplit) &&
    optional(v.hw2Target, isNum) &&
    isStrArray(v.removed) &&
    typeof v.timedOut === 'boolean'
  );
}
