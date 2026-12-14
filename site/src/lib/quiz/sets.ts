import type { QuestionData, SetId } from '../content/types';

export const HW2_SET: SetId = '08';

export const isHw2 = (q: Pick<QuestionData, 'set'>): boolean => q.set === HW2_SET;

/** Short label used on chips, cards and tables: "04", "HW2", "Cross". Set 10 reads "08", the session it covers. */
export function setLabel(set: SetId): string {
  if (set === '08') return 'HW2';
  if (set === '09') return 'Cross';
  return set === '10' ? '08' : set;
}

/** Accepts "04", "4", "hw2", "cross" (query strings are typed by hand). "08" is the HW2 set, as in links shared before session 8. */
export function parseSetParam(raw: string): SetId | null {
  const v = raw.trim().toLowerCase();
  if (v === 'hw2') return '08';
  if (v === 'cross') return '09';
  if (/^\d{1,2}$/.test(v)) {
    const n = Number(v);
    if (n >= 1 && n <= 10) return String(n).padStart(2, '0') as SetId;
  }
  return null;
}

/** 1-based position of each question inside its set, in payload order. */
export function numberInSet(questions: readonly QuestionData[]): Map<string, number> {
  const counters = new Map<SetId, number>();
  const out = new Map<string, number>();
  for (const q of questions) {
    const n = (counters.get(q.set) ?? 0) + 1;
    counters.set(q.set, n);
    out.set(q.id, n);
  }
  return out;
}

/** Card label prefix: "Set 04", "HW2", "Cross". */
export const setPrefix = (set: SetId): string => (set === '08' || set === '09' ? setLabel(set) : `Set ${setLabel(set)}`);
