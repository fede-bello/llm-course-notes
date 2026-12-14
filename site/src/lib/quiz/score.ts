import { compareSets, type Letter, type QuestionData, type SetId } from '../content/types';
import { isHw2 } from './sets';
import type { PartResult, SetResult } from './storage';

export interface ExamScore {
  n: number;
  correct: number;
  blank: number;
  /** Out of 10. */
  score: number;
  course: PartResult;
  hw2: PartResult;
  /** Weakest first: lowest share correct, then most asked, then set order. */
  perSet: SetResult[];
}

/** `ids` must already exclude questions missing from the current data (see reconcileExam). */
export function scoreExam(
  ids: readonly string[],
  answers: Readonly<Record<string, Letter>>,
  byId: ReadonlyMap<string, QuestionData>,
): ExamScore {
  const n = ids.length;
  let correct = 0;
  let blank = 0;
  const course = { asked: 0, correct: 0 };
  const hw2 = { asked: 0, correct: 0 };
  const sets = new Map<SetId, SetResult>();
  for (const id of ids) {
    const q = byId.get(id);
    if (!q) continue;
    const a = answers[id];
    const ok = a !== undefined && a === q.answer;
    if (a === undefined) blank++;
    if (ok) correct++;
    const part = isHw2(q) ? hw2 : course;
    part.asked++;
    if (ok) part.correct++;
    const s = sets.get(q.set) ?? { set: q.set, asked: 0, correct: 0 };
    s.asked++;
    if (ok) s.correct++;
    sets.set(q.set, s);
  }
  const pts = (k: number) => (n === 0 ? 0 : (10 * k) / n);
  const part = (p: { asked: number; correct: number }): PartResult => ({
    asked: p.asked,
    correct: p.correct,
    outOf: pts(p.asked),
    points: pts(p.correct),
  });
  return {
    n,
    correct,
    blank,
    score: pts(correct),
    course: part(course),
    hw2: part(hw2),
    perSet: sortWeakestFirst([...sets.values()]),
  };
}

export function sortWeakestFirst(rows: SetResult[]): SetResult[] {
  return rows.slice().sort((a, b) => {
    const ra = a.asked === 0 ? 1 : a.correct / a.asked;
    const rb = b.asked === 0 ? 1 : b.correct / b.asked;
    return ra - rb || b.asked - a.asked || compareSets(a.set, b.set);
  });
}

/** Two decimals: 7.25, 10.00. */
export const formatScore = (x: number): string => x.toFixed(2);

/** Up to two decimals without trailing zeros: 7.5, 2.5, 3.33. */
export const formatOutOf = (x: number): string => String(Number(x.toFixed(2)));
