import { describe, expect, it } from 'vitest';
import {
  COUNT_STEP,
  DEFAULT_COUNT,
  MAX_COUNT,
  MIN_COUNT,
  applyResultToProgress,
  changedSince,
  createExam,
  finalizeExam,
  formatClock,
  hw2Shortfall,
  isExpired,
  minutesFor,
  parseTestParams,
  reconcileExam,
  remainingMs,
  saveExamChange,
  snapCount,
  staleIds,
  submitStoredExam,
} from '../../src/lib/quiz/exam';
import { planSplit, sampleExam } from '../../src/lib/quiz/sample';
import { KEYS, QuizStore } from '../../src/lib/quiz/storage';
import { makeBank, memoryBackend } from './quizHelpers';

const bank = makeBank({ '01': 10, '02': 10, '09': 10, '08': 10 });
const byId = new Map(bank.map((q) => [q.id, q]));
const start = Date.UTC(2026, 11, 11, 10, 0, 0);

function newExam(n = 8, durationMs = 60_000) {
  return createExam({ sample: sampleExam(bank, { n, seed: 1 }), byId, seed: 1, durationMs, now: start });
}

describe('exam lifecycle', () => {
  it('creates an exam with hashes aligned to ids', () => {
    const e = newExam();
    expect(e.n).toBe(8);
    expect(e.split).toEqual({ course: 6, hw2: 2 });
    expect(e.hashes).toEqual(e.ids.map((id) => byId.get(id)!.hash));
  });

  it('computes time from the deadline, not from ticks', () => {
    const e = newExam(8, 60_000);
    expect(remainingMs(e, start + 15_500)).toBe(44_500);
    expect(isExpired(e, start + 59_999)).toBe(false);
    expect(isExpired(e, start + 60_000)).toBe(true);
    expect(remainingMs(e, start + 3_600_000)).toBe(0);
  });

  it('drops questions removed or edited during the exam', () => {
    const e = newExam();
    const [gone, edited] = e.ids;
    const current = new Map(byId);
    current.delete(gone);
    current.set(edited, { ...byId.get(edited)!, hash: 'edited' });
    expect(reconcileExam(e, current)).toEqual({ ids: e.ids.slice(2), removed: [gone, edited] });
    const answers = Object.fromEntries(e.ids.map((id) => [id, byId.get(id)!.answer]));
    const r = finalizeExam({ ...e, answers }, current, start + 30_000, false);
    expect(r.n).toBe(6);
    expect(r.score).toBe(10);
    expect(r.removed).toEqual([gone, edited]);
    expect(Object.keys(r.answers)).toHaveLength(6);
  });

  it('finalizes with a score snapshot and caps elapsed time at the duration', () => {
    const e = newExam();
    const answers = { [e.ids[0]]: byId.get(e.ids[0])!.answer };
    const r = finalizeExam({ ...e, answers }, byId, start + 999_999, true);
    expect(r).toMatchObject({ id: e.id, n: 8, correct: 1, blank: 7, score: 1.25, timedOut: true, elapsedMs: 60_000 });
    expect(r.course.asked + r.hw2.asked).toBe(8);
  });

  it('writes answered exam questions into progress', () => {
    const e = newExam();
    const answers = { [e.ids[0]]: byId.get(e.ids[0])!.answer };
    const r = finalizeExam({ ...e, answers }, byId, start + 1000, false);
    const p = applyResultToProgress({}, r, byId);
    expect(Object.keys(p)).toEqual([e.ids[0]]);
    expect(p[e.ids[0]].correct).toBe(true);
  });
});

describe('questions edited during or after an exam', () => {
  it('marks a question whose hash changed mid-exam as stale, not only a removed one', () => {
    const e = newExam();
    const current = new Map(byId);
    current.set(e.ids[1], { ...byId.get(e.ids[1])!, hash: 'edited' });
    current.delete(e.ids[2]);
    expect([...staleIds(e, current)]).toEqual([e.ids[1], e.ids[2]]);
    expect(staleIds(e, byId).size).toBe(0);
  });

  it('stores the scored hash of each question and flags later edits in review', () => {
    const e = newExam();
    const r = finalizeExam(e, byId, start + 1000, false);
    expect(r.hashes).toEqual(Object.fromEntries(e.ids.map((id) => [id, byId.get(id)!.hash])));
    const q = byId.get(e.ids[0])!;
    expect(changedSince(r, q)).toBe(false);
    expect(changedSince(r, { ...q, hash: 'edited' })).toBe(true);
    expect(changedSince({}, { ...q, hash: 'edited' })).toBe(false);
  });

  it('keeps hw2Target and the planned split, so removals do not fake an HW2 shortfall', () => {
    const e = newExam(8);
    expect(e.hw2Target).toBe(2);
    const hw2Id = e.ids.find((id) => byId.get(id)!.set === '08')!;
    const current = new Map(byId);
    current.delete(hw2Id);
    const r = finalizeExam(e, current, start + 1000, false);
    expect(r).toMatchObject({ n: 7, split: { course: 6, hw2: 1 }, plannedSplit: { course: 6, hw2: 2 }, hw2Target: 2 });
    expect(hw2Shortfall(r)).toBe(false);

    const small = makeBank({ '01': 10, '08': 1 });
    const smallById = new Map(small.map((q) => [q.id, q]));
    const s = createExam({ sample: sampleExam(small, { n: 8, seed: 1 }), byId: smallById, seed: 1, durationMs: 60_000, now: start });
    expect(hw2Shortfall(finalizeExam(s, smallById, start + 1000, false))).toBe(true);
  });

  it('falls back to the old rule for entries stored without hw2Target', () => {
    const r = finalizeExam(newExam(8), byId, start + 1000, false);
    const { hw2Target: _t, plannedSplit: _p, ...legacy } = r;
    expect(hw2Shortfall(legacy)).toBe(false);
    expect(hw2Shortfall({ ...legacy, split: { course: 7, hw2: 1 } })).toBe(true);
    expect(hw2Shortfall({ ...legacy, split: { course: 7, hw2: 1 }, removed: ['x'] })).toBe(false);
  });
});

describe('several tabs on one storage', () => {
  const tabs = () => {
    const be = memoryBackend();
    return { be, a: new QuizStore(be), b: new QuizStore(be) };
  };

  it('scores an exam once and applies progress once when both tabs submit', () => {
    const { a, b } = tabs();
    const e = newExam();
    a.saveActiveExam({ ...e, answers: { [e.ids[0]]: 'A' } });
    const first = submitStoredExam(a, e.id, byId, start + 1000, false);
    expect(first.kind).toBe('scored');
    const progressAfterFirst = a.loadProgress();
    expect(Object.values(progressAfterFirst).map((p) => p.attempts)).toEqual([1]);
    const second = submitStoredExam(b, e.id, byId, start + 2000, true);
    expect(second).toEqual({ kind: 'already', entry: (first as { entry: unknown }).entry });
    expect(b.loadProgress()).toEqual(progressAfterFirst);
    expect(b.loadHistory()).toHaveLength(1);
  });

  it('does not score again when the active key was restored after scoring', () => {
    const { a, b } = tabs();
    const e = newExam();
    a.saveActiveExam({ ...e, answers: { [e.ids[0]]: 'A' } });
    submitStoredExam(a, e.id, byId, start + 1000, false);
    b.saveActiveExam(e);
    expect(submitStoredExam(b, e.id, byId, start + 2000, false).kind).toBe('already');
    expect(b.loadActiveExam()).toBeNull();
    expect(Object.values(b.loadProgress()).map((p) => p.attempts)).toEqual([1]);
  });

  it('skips a change to an exam another tab scored or replaced', () => {
    const { a, b } = tabs();
    const e = newExam();
    a.saveActiveExam(e);
    expect(saveExamChange(b, { ...e, current: 3 })).toEqual({ kind: 'saved' });
    submitStoredExam(a, e.id, byId, start + 1000, false);
    expect(saveExamChange(b, { ...e, current: 4 }).kind).toBe('already');
    expect(b.loadActiveExam()).toBeNull();

    const other = { ...newExam(), id: 'other' };
    a.saveActiveExam(other);
    expect(saveExamChange(b, { ...e, id: 'mine' })).toEqual({ kind: 'gone', active: other });
    expect(b.loadActiveExam()).toEqual(other);
    a.clearActiveExam();
    expect(saveExamChange(b, { ...e, id: 'mine' })).toEqual({ kind: 'gone', active: null });
    expect(submitStoredExam(b, 'mine', byId, start, false)).toEqual({ kind: 'gone', active: null });
  });

  it('reports a storage loss that happens during the exam', () => {
    const be = memoryBackend();
    const store = new QuizStore(be);
    const e = newExam();
    store.saveActiveExam(e);
    expect(store.persistent).toBe(true);
    be.setItem = () => {
      throw new Error('QuotaExceededError');
    };
    expect(saveExamChange(store, { ...e, current: 1 })).toEqual({ kind: 'saved' });
    expect(store.persistent).toBe(false);
    expect(store.loadActiveExam()?.current).toBe(1);
    expect(be.map.get(KEYS.examActive)).toBeDefined();
  });
});

describe('question count', () => {
  it('moves in steps of 4 so the split is exactly 75/25', () => {
    expect(COUNT_STEP).toBe(4);
    for (const n of [MIN_COUNT, DEFAULT_COUNT, MAX_COUNT]) expect(n % COUNT_STEP).toBe(0);
    expect([10, 13, 14, 41, 42, 79, 200].map(snapCount)).toEqual([12, 12, 16, 40, 44, 80, 80]);
    for (let n = MIN_COUNT; n <= MAX_COUNT; n += COUNT_STEP) {
      const plan = planSplit(n, { course: 1000, hw2: 1000 });
      expect(plan.hw2 * 3).toBe(plan.course);
      expect((10 * plan.course) / n).toBe(7.5);
    }
  });
});

describe('helpers', () => {
  it('parses the test hooks', () => {
    expect(parseTestParams(new URLSearchParams('n=8&minutes=1&seed=3'))).toEqual({ n: 8, minutes: 1, seed: 3 });
    expect(parseTestParams(new URLSearchParams('count=4&minutes=0.5'))).toEqual({ n: 4, minutes: 0.5, seed: undefined });
    expect(parseTestParams(new URLSearchParams('count=4'))).toEqual({ n: 4, minutes: 6, seed: undefined });
    expect(parseTestParams(new URLSearchParams('minutes=4'))).toBeNull();
    expect(parseTestParams(new URLSearchParams('n=zero'))).toBeNull();
  });
  it('formats the clock rounding up', () => {
    expect(formatClock(0)).toBe('00:00');
    expect(formatClock(1)).toBe('00:01');
    expect(formatClock(60_000)).toBe('01:00');
    expect(formatClock(3_600_000)).toBe('60:00');
    expect(formatClock(-5)).toBe('00:00');
  });
  it('defaults to 1.5 minutes per question', () => {
    expect(minutesFor(40)).toBe(60);
    expect(minutesFor(25)).toBe(38);
  });
});
