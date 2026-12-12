import type { Letter, QuestionData } from '../content/types';
import { HW2_SHARE, type SampleResult } from './sample';
import { scoreExam } from './score';
import { type ActiveExam, type HistoryEntry, type Progress, type QuizStore, recordAnswer } from './storage';

/** Counts move in steps of 4 so the 75/25 split is exact and the parts are worth 7.5 and 2.5. */
export const COUNT_STEP = 4;
export const DEFAULT_COUNT = 40;
export const MIN_COUNT = 12;
export const MAX_COUNT = 80;
export const MIN_PER_QUESTION = 1.5;
export const MIN_MINUTES = 5;
export const MAX_MINUTES = 240;

export const minutesFor = (n: number): number => Math.round(n * MIN_PER_QUESTION);

/** Nearest multiple of COUNT_STEP within [MIN_COUNT, MAX_COUNT]. */
export const snapCount = (v: number): number =>
  Math.min(MAX_COUNT, Math.max(MIN_COUNT, Math.round(v / COUNT_STEP) * COUNT_STEP));

export function createExam(args: {
  sample: SampleResult;
  byId: ReadonlyMap<string, QuestionData>;
  seed: number;
  durationMs: number;
  now: number;
}): ActiveExam {
  const { sample, byId, seed, durationMs, now } = args;
  return {
    v: 1,
    id: `${now.toString(36)}-${seed.toString(36)}`,
    seed,
    ids: sample.ids,
    hashes: sample.ids.map((id) => byId.get(id)?.hash ?? ''),
    answers: {},
    flagged: [],
    startedAt: now,
    durationMs,
    n: sample.ids.length,
    split: sample.split,
    hw2Target: sample.plan.hw2Target,
    current: 0,
    updatedAt: now,
  };
}

export const deadlineOf = (exam: Pick<ActiveExam, 'startedAt' | 'durationMs'>): number => exam.startedAt + exam.durationMs;

export const remainingMs = (exam: Pick<ActiveExam, 'startedAt' | 'durationMs'>, now: number): number =>
  Math.max(0, deadlineOf(exam) - now);

export const isExpired = (exam: Pick<ActiveExam, 'startedAt' | 'durationMs'>, now: number): boolean =>
  now >= deadlineOf(exam);

/** Splits stored ids into those still present with the same hash and those removed or edited by a deploy. */
export function reconcileExam(
  exam: Pick<ActiveExam, 'ids' | 'hashes'>,
  byId: ReadonlyMap<string, QuestionData>,
): { ids: string[]; removed: string[] } {
  const ids: string[] = [];
  const removed: string[] = [];
  exam.ids.forEach((id, i) => {
    const q = byId.get(id);
    if (q && q.hash === exam.hashes[i]) ids.push(id);
    else removed.push(id);
  });
  return { ids, removed };
}

/** Ids whose question is gone or was edited since the exam started: shown as not scored. */
export const staleIds = (exam: Pick<ActiveExam, 'ids' | 'hashes'>, byId: ReadonlyMap<string, QuestionData>): Set<string> =>
  new Set(reconcileExam(exam, byId).removed);

/** The question was edited after this attempt was scored; false when unknown (entries stored before hashes). */
export function changedSince(entry: Pick<HistoryEntry, 'hashes'>, q: Pick<QuestionData, 'id' | 'hash'>): boolean {
  const h = entry.hashes?.[q.id];
  return h !== undefined && h !== q.hash;
}

/** The HW2 pool was too small for the 25% share when the exam was drawn (removals during the exam do not count). */
export function hw2Shortfall(entry: Pick<HistoryEntry, 'n' | 'split' | 'plannedSplit' | 'hw2Target' | 'removed'>): boolean {
  if (entry.hw2Target !== undefined) return (entry.plannedSplit ?? entry.split).hw2 < entry.hw2Target;
  return entry.removed.length === 0 && entry.split.hw2 < Math.round(entry.n * HW2_SHARE);
}

export function finalizeExam(
  exam: ActiveExam,
  byId: ReadonlyMap<string, QuestionData>,
  now: number,
  timedOut: boolean,
): HistoryEntry {
  const { ids, removed } = reconcileExam(exam, byId);
  const answers: Record<string, Letter> = {};
  for (const id of ids) if (exam.answers[id]) answers[id] = exam.answers[id];
  const s = scoreExam(ids, answers, byId);
  const hashes: Record<string, string> = {};
  const kept = new Set(ids);
  exam.ids.forEach((id, i) => {
    if (kept.has(id)) hashes[id] = exam.hashes[i];
  });
  return {
    v: 1,
    id: exam.id,
    at: new Date(now).toISOString(),
    startedAt: exam.startedAt,
    elapsedMs: Math.min(Math.max(0, now - exam.startedAt), exam.durationMs),
    durationMs: exam.durationMs,
    n: s.n,
    score: s.score,
    correct: s.correct,
    blank: s.blank,
    split: { course: s.course.asked, hw2: s.hw2.asked },
    course: s.course,
    hw2: s.hw2,
    perSet: s.perSet,
    ids,
    answers,
    hashes,
    plannedSplit: exam.split,
    hw2Target: exam.hw2Target ?? Math.round(exam.n * HW2_SHARE),
    removed,
    timedOut,
  };
}

export type SubmitOutcome =
  | { kind: 'scored'; entry: HistoryEntry; history: HistoryEntry[] }
  /** Another tab already scored it. */
  | { kind: 'already'; entry: HistoryEntry }
  /** Discarded or replaced in another tab; `active` is what storage holds now. */
  | { kind: 'gone'; active: ActiveExam | null };

/** Scores the stored exam at most once across tabs: re-reads storage first, so progress is never applied twice. */
export function submitStoredExam(
  store: QuizStore,
  examId: string,
  byId: ReadonlyMap<string, QuestionData>,
  now: number,
  timedOut: boolean,
): SubmitOutcome {
  const stored = store.loadActiveExam();
  const done = store.loadHistory().find((h) => h.id === examId);
  if (done) {
    if (stored?.id === examId) store.clearActiveExam();
    return { kind: 'already', entry: done };
  }
  if (!stored || stored.id !== examId) return { kind: 'gone', active: stored };
  const entry = finalizeExam(stored, byId, Math.min(now, deadlineOf(stored)), timedOut);
  const history = store.pushHistory(entry);
  store.updateProgress((p) => applyResultToProgress(p, entry, byId));
  store.clearActiveExam();
  return { kind: 'scored', entry, history };
}

export type SaveOutcome = { kind: 'saved' } | Exclude<SubmitOutcome, { kind: 'scored' }>;

/** Writes a change to the running exam only if storage still holds that exam and it was not scored elsewhere. */
export function saveExamChange(store: QuizStore, exam: ActiveExam): SaveOutcome {
  const done = store.loadHistory().find((h) => h.id === exam.id);
  if (done) return { kind: 'already', entry: done };
  const stored = store.loadActiveExam();
  if (!stored || stored.id !== exam.id) return { kind: 'gone', active: stored };
  store.saveActiveExam(exam);
  return { kind: 'saved' };
}

/** Exam answers count as practice attempts; blank questions are left untouched. */
export function applyResultToProgress(
  progress: Progress,
  entry: Pick<HistoryEntry, 'ids' | 'answers' | 'at'>,
  byId: ReadonlyMap<string, QuestionData>,
): Progress {
  let next = progress;
  const at = new Date(entry.at);
  for (const id of entry.ids) {
    const q = byId.get(id);
    const a = entry.answers[id];
    if (q && a) next = recordAnswer(next, q, a, at);
  }
  return next;
}

export interface TestParams {
  n: number;
  minutes: number;
  seed?: number;
}

/** `?n=8&minutes=1&seed=1` (or `count=`) starts an exam directly, bypassing the form's minimums. */
export function parseTestParams(params: URLSearchParams): TestParams | null {
  const rawN = params.get('n') ?? params.get('count');
  if (rawN === null) return null;
  const n = Number(rawN);
  if (!Number.isFinite(n) || n < 1) return null;
  const rawMin = params.get('minutes');
  const minutes = rawMin === null ? minutesFor(n) : Number(rawMin);
  if (!Number.isFinite(minutes) || minutes <= 0) return null;
  const rawSeed = params.get('seed');
  const seed = rawSeed === null ? undefined : Number(rawSeed);
  return { n: Math.floor(n), minutes, seed: seed !== undefined && Number.isFinite(seed) ? Math.floor(seed) : undefined };
}

/** mm:ss, rounding up so the clock reads 00:00 only once time is really up. */
export function formatClock(ms: number): string {
  const total = Math.max(0, Math.ceil(ms / 1000));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}
