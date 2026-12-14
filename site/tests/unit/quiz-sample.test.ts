import { describe, expect, it } from 'vitest';
import { mulberry32, shuffle } from '../../src/lib/quiz/prng';
import { examPool, planSplit, poolSizes, sampleExam, spreadEvenly } from '../../src/lib/quiz/sample';
import { makeBank, makeQuestion } from './quizHelpers';

const countBySet = (ids: string[]) =>
  ids.reduce<Record<string, number>>((acc, id) => ((acc[id.slice(0, 2)] = (acc[id.slice(0, 2)] ?? 0) + 1), acc), {});

describe('prng', () => {
  it('is deterministic per seed', () => {
    const a = mulberry32(42);
    const b = mulberry32(42);
    expect([a(), a(), a()]).toEqual([b(), b(), b()]);
    expect(mulberry32(1)()).not.toBe(mulberry32(2)());
  });
  it('shuffle keeps the elements and does not mutate', () => {
    const xs = [1, 2, 3, 4, 5, 6];
    const s = shuffle(xs, mulberry32(3));
    expect([...s].sort()).toEqual(xs);
    expect(xs).toEqual([1, 2, 3, 4, 5, 6]);
  });
});

describe('planSplit', () => {
  it('uses the fixed 25% HW2 share', () => {
    expect(planSplit(40, { course: 375, hw2: 44 })).toMatchObject({ n: 40, course: 30, hw2: 10, reduced: false });
    expect(planSplit(10, { course: 375, hw2: 44 })).toMatchObject({ course: 7, hw2: 3 });
    expect(planSplit(8, { course: 375, hw2: 44 })).toMatchObject({ course: 6, hw2: 2 });
  });
  it('moves missing HW2 slots to the course', () => {
    expect(planSplit(40, { course: 375, hw2: 0 })).toMatchObject({ course: 40, hw2: 0, hw2Target: 10 });
    expect(planSplit(40, { course: 375, hw2: 4 })).toMatchObject({ course: 36, hw2: 4, hw2Target: 10 });
  });
  it('reduces n when the pool is too small', () => {
    expect(planSplit(40, { course: 20, hw2: 5 })).toMatchObject({ n: 25, requested: 40, reduced: true, course: 20, hw2: 5 });
  });
});

describe('spreadEvenly', () => {
  it('spreads 30 over 8 pools as six 4s and two 3s', () => {
    const counts = spreadEvenly(30, [42, 40, 43, 61, 44, 58, 40, 47], mulberry32(7));
    expect(counts.reduce((a, b) => a + b)).toBe(30);
    expect(counts.filter((c) => c === 4)).toHaveLength(6);
    expect(counts.filter((c) => c === 3)).toHaveLength(2);
  });
  it('caps pools by size and redistributes the leftover', () => {
    const counts = spreadEvenly(12, [1, 10, 10], mulberry32(1));
    expect(counts[0]).toBe(1);
    expect(counts.reduce((a, b) => a + b)).toBe(12);
    expect(Math.abs(counts[1] - counts[2])).toBeLessThanOrEqual(1);
  });
  it('stops when every pool is full', () => {
    expect(spreadEvenly(10, [2, 3], mulberry32(1))).toEqual([2, 3]);
  });
});

describe('sampleExam', () => {
  const bank = makeBank();

  it('default exam: 30 course over the 9 course sets, session 8 included, and 10 HW2', () => {
    const r = sampleExam(bank, { n: 40, seed: 1 });
    expect(r.ids).toHaveLength(40);
    expect(new Set(r.ids).size).toBe(40);
    expect(r.split).toEqual({ course: 30, hw2: 10 });
    const c = countBySet(r.ids);
    expect(c['08']).toBe(10);
    const course = ['01', '02', '03', '04', '05', '06', '07', '10', '09'].map((s) => c[s]);
    expect(course.every((x) => x === 3 || x === 4)).toBe(true);
    expect(r.perSet).toEqual(c);
  });

  it('leaves the official questions out on request', () => {
    const extra = (['02', '04', '06', '10'] as const).flatMap((set) => Array.from({ length: 60 }, (_, i) => makeQuestion(set, 200 + i, { official: true })));
    const withOfficial = [...extra, ...bank];
    const byId = new Map(withOfficial.map((q) => [q.id, q]));
    const officialIn = (opts: Parameters<typeof sampleExam>[1]) => sampleExam(withOfficial, opts).ids.filter((id) => byId.get(id)!.official).length;
    for (let seed = 1; seed < 20; seed++) {
      expect(officialIn({ n: 80, seed })).toBeGreaterThan(0);
      expect(officialIn({ n: 80, seed, includeOfficial: false })).toBe(0);
    }
    expect(sampleExam(withOfficial, { n: 40, seed: 3, includeOfficial: false }).ids).toEqual(sampleExam(bank, { n: 40, seed: 3 }).ids);
    expect(poolSizes(examPool(withOfficial, false))).toEqual(poolSizes(bank));
  });

  it('is deterministic per seed and differs across seeds', () => {
    expect(sampleExam(bank, { n: 40, seed: 5 }).ids).toEqual(sampleExam(bank, { n: 40, seed: 5 }).ids);
    expect(sampleExam(bank, { n: 40, seed: 5 }).ids).not.toEqual(sampleExam(bank, { n: 40, seed: 6 }).ids);
  });

  it('never samples proposed questions', () => {
    const withProposed = [...bank, ...Array.from({ length: 50 }, (_, i) => makeQuestion('09', 100 + i, { status: 'proposed' }))];
    for (let seed = 1; seed < 20; seed++) {
      const r = sampleExam(withProposed, { n: 80, seed });
      expect(r.ids.some((id) => Number(id.split('-q')[1]) >= 100 && id.startsWith('09'))).toBe(false);
    }
  });

  it('falls back to course questions when HW2 is short', () => {
    const noHw2 = bank.filter((q) => q.set !== '08');
    const r = sampleExam(noHw2, { n: 40, seed: 2 });
    expect(r.ids).toHaveLength(40);
    expect(r.split).toEqual({ course: 40, hw2: 0 });
    expect(r.plan.hw2Target).toBe(10);
    const few = [...noHw2, ...bank.filter((q) => q.set === '08').slice(0, 3)];
    const r2 = sampleExam(few, { n: 40, seed: 2 });
    expect(r2.split).toEqual({ course: 37, hw2: 3 });
    expect(countBySet(r2.ids)['08']).toBe(3);
  });

  it('reduces n when the pool is smaller', () => {
    const small = makeBank({ '01': 3, '02': 2, '08': 1 });
    const r = sampleExam(small, { n: 40, seed: 1 });
    expect(r.ids).toHaveLength(6);
    expect(r.plan.reduced).toBe(true);
  });

  it('caps small course pools and fills from the others', () => {
    const lopsided = makeBank({ '01': 1, '02': 30, '03': 30, '08': 20 });
    const r = sampleExam(lopsided, { n: 40, seed: 3 });
    const c = countBySet(r.ids);
    expect(c['01']).toBe(1);
    expect(c['02'] + c['03']).toBe(29);
    expect(c['08']).toBe(10);
  });

  it('prefers unseen, then wrong, then the rest', () => {
    const pool = makeBank({ '01': 10, '08': 4 });
    const progress: Record<string, { hash: string; last: 'A'; correct: boolean; revealed: boolean; attempts: number; at: string }> = {};
    for (let i = 1; i <= 7; i++) progress[`01-q${i}`] = { hash: `h01${i}`, last: 'A', correct: i > 2, revealed: false, attempts: 1, at: '' };
    // Unseen: q8 to q10. Wrong: q1, q2. Right: q3 to q7.
    const r = sampleExam(pool, { n: 8, seed: 4, preferUnseen: true, progress });
    const course = r.ids.filter((id) => id.startsWith('01')).sort();
    expect(r.split.course).toBe(6);
    expect(course).toEqual(expect.arrayContaining(['01-q8', '01-q9', '01-q10', '01-q1', '01-q2']));
    expect(course).toHaveLength(6);
  });

  it('treats progress with a stale hash as unseen', () => {
    const pool = makeBank({ '01': 4, '08': 0 });
    const progress = {
      '01-q1': { hash: 'old', last: 'A' as const, correct: true, revealed: false, attempts: 1, at: '' },
      '01-q2': { hash: 'h012', last: 'A' as const, correct: true, revealed: false, attempts: 1, at: '' },
      '01-q3': { hash: 'h013', last: 'A' as const, correct: true, revealed: false, attempts: 1, at: '' },
      '01-q4': { hash: 'h014', last: 'A' as const, correct: true, revealed: false, attempts: 1, at: '' },
    };
    expect(sampleExam(pool, { n: 1, seed: 9, preferUnseen: true, progress }).ids).toEqual(['01-q1']);
  });
});
