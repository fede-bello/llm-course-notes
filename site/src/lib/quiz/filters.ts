import { compareSets, type QuestionData, type SetId } from '../content/types';
import { mulberry32, parsePracticeSeed, shuffle } from './prng';
import { parseSetParam } from './sets';
import type { Progress, ProgressEntry } from './storage';

export type OnlyFilter = 'all' | 'wrong' | 'unseen';

export interface PracticeFilters {
  /** Empty means every set. */
  sets: SetId[];
  query: string;
  only: OnlyFilter;
  /** Only the practice questions written by the teachers. */
  official: boolean;
  shuffle: boolean;
  seed: number;
}

export const DEFAULT_FILTERS: PracticeFilters = { sets: [], query: '', only: 'all', official: false, shuffle: false, seed: 1 };

export type QuestionStatus = 'correct' | 'wrong' | 'revealed' | 'unseen';

export function statusOf(entry: ProgressEntry | undefined): QuestionStatus {
  if (!entry) return 'unseen';
  if (entry.correct) return 'correct';
  return entry.revealed ? 'revealed' : 'wrong';
}

export function normalizeText(s: string): string {
  return s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase();
}

/** Every whitespace-separated term of the query must appear in the topic or the stem. */
export function matchesQuery(q: Pick<QuestionData, 'topicText' | 'stemText'>, query: string): boolean {
  const terms = normalizeText(query).split(/\s+/).filter(Boolean);
  if (terms.length === 0) return true;
  const hay = normalizeText(`${q.topicText}\n${q.stemText}`);
  return terms.every((t) => hay.includes(t));
}

export function matchesOnly(entry: ProgressEntry | undefined, only: OnlyFilter): boolean {
  if (only === 'wrong') return entry !== undefined && !entry.correct;
  if (only === 'unseen') return entry === undefined;
  return true;
}

/**
 * Applies set, text and progress filters, then the order. Shuffling happens on the full list
 * before filtering, so narrowing a filter keeps the relative order stable.
 */
export function filterQuestions(
  questions: readonly QuestionData[],
  filters: PracticeFilters,
  progress: Progress,
): QuestionData[] {
  const ordered = filters.shuffle ? shuffle(questions, mulberry32(filters.seed)) : questions.slice();
  const sets = new Set(filters.sets);
  return ordered.filter(
    (q) =>
      (sets.size === 0 || sets.has(q.set)) &&
      (!filters.official || q.official === true) &&
      matchesOnly(progress[q.id], filters.only) &&
      matchesQuery(q, filters.query),
  );
}

export interface ProgressStats {
  total: number;
  answered: number;
  right: number;
  missed: number;
}

export function progressStats(questions: readonly QuestionData[], progress: Progress): ProgressStats {
  let answered = 0;
  let right = 0;
  for (const q of questions) {
    const e = progress[q.id];
    if (!e) continue;
    answered++;
    if (e.correct) right++;
  }
  return { total: questions.length, answered, right, missed: answered - right };
}

/**
 * Reads `?set=04,08&q=dpo&only=wrong&official=1&shuffle=1&seed=42`; returns null when no filter parameter is
 * present. A valid `seed` turns shuffle on by itself.
 */
export function parseFilterParams(params: URLSearchParams): Partial<PracticeFilters> | null {
  const out: Partial<PracticeFilters> = {};
  let any = false;
  const setValues = params.getAll('set').flatMap((v) => v.split(','));
  if (setValues.length > 0) {
    any = true;
    const sets = setValues.map(parseSetParam).filter((s): s is SetId => s !== null);
    out.sets = [...new Set(sets)].sort(compareSets);
  }
  const q = params.get('q');
  if (q !== null) {
    any = true;
    out.query = q;
  }
  const only = params.get('only');
  if (only !== null) {
    any = true;
    out.only = only === 'wrong' || only === 'unseen' ? only : 'all';
  }
  const official = params.get('official');
  if (official !== null) {
    any = true;
    out.official = official === '1' || official === 'true';
  }
  const sh = params.get('shuffle');
  if (sh !== null) {
    any = true;
    out.shuffle = sh === '1' || sh === 'true';
  }
  const seed = parsePracticeSeed(params.get('seed') ?? '');
  if (seed !== null) {
    any = true;
    out.seed = seed;
    out.shuffle ??= true;
  }
  return any ? out : null;
}

export function serializeFilterParams(f: PracticeFilters): string {
  const params = new URLSearchParams();
  if (f.sets.length > 0) params.set('set', [...f.sets].sort(compareSets).join(','));
  if (f.query.trim()) params.set('q', f.query.trim());
  if (f.only !== 'all') params.set('only', f.only);
  if (f.official) params.set('official', '1');
  if (f.shuffle) {
    params.set('shuffle', '1');
    params.set('seed', String(f.seed));
  }
  return params.toString().replace(/%2C/g, ',');
}
