import { describe, expect, it, vi } from 'vitest';
import {
  DEFAULT_FILTERS,
  filterQuestions,
  matchesQuery,
  parseFilterParams,
  progressStats,
  serializeFilterParams,
  statusOf,
} from '../../src/lib/quiz/filters';
import { parsePracticeSeed, rollPracticeSeed } from '../../src/lib/quiz/prng';
import { numberInSet, parseSetParam, setLabel, setPrefix } from '../../src/lib/quiz/sets';
import { recordAnswer, recordReveal } from '../../src/lib/quiz/storage';
import fixture from '../fixtures/questions.json';
import type { QuestionsPayload } from '../../src/lib/content/types';
import { makeBank, makeQuestion } from './quizHelpers';

const payload = fixture as unknown as QuestionsPayload;

describe('text filter', () => {
  it('matches every term in topic or stem, ignoring case and accents', () => {
    const q = { topicText: 'DPO reference model', stemText: 'What role does $\\pi_{\\text{ref}}$ play? Nathanaël' };
    expect(matchesQuery(q, 'dpo')).toBe(true);
    expect(matchesQuery(q, 'DPO role')).toBe(true);
    expect(matchesQuery(q, 'pi_')).toBe(true);
    expect(matchesQuery(q, 'nathanael')).toBe(true);
    expect(matchesQuery(q, 'dpo grpo')).toBe(false);
    expect(matchesQuery(q, '   ')).toBe(true);
  });
  it('works on the fixture', () => {
    const hits = filterQuestions(payload.questions, { ...DEFAULT_FILTERS, query: 'codon' }, {});
    expect(hits.map((q) => q.id)).toContain('08-finding-the-codon-length');
  });
});

describe('filterQuestions', () => {
  const bank = makeBank({ '01': 5, '04': 5, '08': 5 });
  const byId = new Map(bank.map((q) => [q.id, q]));
  let progress = recordAnswer({}, byId.get('01-q1')!, byId.get('01-q1')!.answer);
  progress = recordAnswer(progress, byId.get('01-q2')!, byId.get('01-q2')!.answer === 'A' ? 'B' : 'A');
  progress = recordReveal(progress, byId.get('04-q1')!);

  it('filters by sets', () => {
    expect(filterQuestions(bank, { ...DEFAULT_FILTERS, sets: ['01', '08'] }, {})).toHaveLength(10);
    expect(filterQuestions(bank, DEFAULT_FILTERS, {})).toHaveLength(15);
  });
  it('only wrong includes revealed; only unseen excludes anything answered', () => {
    expect(filterQuestions(bank, { ...DEFAULT_FILTERS, only: 'wrong' }, progress).map((q) => q.id)).toEqual(['01-q2', '04-q1']);
    expect(filterQuestions(bank, { ...DEFAULT_FILTERS, only: 'unseen' }, progress)).toHaveLength(12);
  });
  it('only official combines with the other filters', () => {
    const mixed = [makeQuestion('04', 90, { id: 'official-21', official: true }), ...bank, makeQuestion('10', 91, { id: 'official-33', official: true })];
    const ids = (patch: Partial<typeof DEFAULT_FILTERS>) => filterQuestions(mixed, { ...DEFAULT_FILTERS, official: true, ...patch }, progress).map((q) => q.id);
    expect(ids({})).toEqual(['official-21', 'official-33']);
    expect(ids({ sets: ['10'] })).toEqual(['official-33']);
    expect(ids({ sets: ['01'] })).toEqual([]);
    expect(ids({ only: 'wrong' })).toEqual([]);
    expect(ids({ only: 'unseen' })).toHaveLength(2);
    expect(ids({ shuffle: true, seed: 3 }).sort()).toEqual(['official-21', 'official-33']);
    expect(filterQuestions(mixed, DEFAULT_FILTERS, {})).toHaveLength(mixed.length);
  });
  it('shuffles deterministically and keeps relative order when narrowing', () => {
    const a = filterQuestions(bank, { ...DEFAULT_FILTERS, shuffle: true, seed: 3 }, {});
    const b = filterQuestions(bank, { ...DEFAULT_FILTERS, shuffle: true, seed: 3 }, {});
    expect(a.map((q) => q.id)).toEqual(b.map((q) => q.id));
    expect(a.map((q) => q.id)).not.toEqual(bank.map((q) => q.id));
    const narrowed = filterQuestions(bank, { ...DEFAULT_FILTERS, shuffle: true, seed: 3, sets: ['04'] }, {});
    expect(narrowed.map((q) => q.id)).toEqual(a.filter((q) => q.set === '04').map((q) => q.id));
  });
  it('never touches the options', () => {
    const a = filterQuestions(bank, { ...DEFAULT_FILTERS, shuffle: true, seed: 9 }, {});
    for (const q of a) expect(q.options.map((o) => o.key)).toEqual(['A', 'B', 'C', 'D']);
  });
  it('computes stats and statuses', () => {
    expect(progressStats(bank, progress)).toEqual({ total: 15, answered: 3, right: 1, missed: 2 });
    expect(statusOf(progress['01-q1'])).toBe('correct');
    expect(statusOf(progress['01-q2'])).toBe('wrong');
    expect(statusOf(progress['04-q1'])).toBe('revealed');
    expect(statusOf(undefined)).toBe('unseen');
  });
});

describe('query string', () => {
  it('parses and serializes', () => {
    expect(parseFilterParams(new URLSearchParams(''))).toBeNull();
    expect(parseFilterParams(new URLSearchParams('set=04&only=wrong'))).toEqual({ sets: ['04'], only: 'wrong' });
    expect(parseFilterParams(new URLSearchParams('set=8,hw2,cross,4,99&q=dpo&shuffle=1'))).toEqual({
      sets: ['04', '08', '09'],
      query: 'dpo',
      shuffle: true,
    });
    expect(serializeFilterParams({ sets: ['08', '04'], query: ' dpo ', only: 'unseen', official: false, shuffle: true, seed: 4 })).toBe(
      'set=04,08&q=dpo&only=unseen&shuffle=1&seed=4',
    );
    expect(serializeFilterParams(DEFAULT_FILTERS)).toBe('');
  });
  it('reads and writes official=1, and keeps set 10 before HW2', () => {
    expect(parseFilterParams(new URLSearchParams('official=1'))).toEqual({ official: true });
    expect(parseFilterParams(new URLSearchParams('official=0'))).toEqual({ official: false });
    expect(serializeFilterParams({ ...DEFAULT_FILTERS, official: true, sets: ['08', '10', '02'] })).toBe('set=02,10,08&official=1');
    expect(parseFilterParams(new URLSearchParams('set=cross,hw2,10,7'))).toEqual({ sets: ['07', '10', '08', '09'] });
  });
  it('reads a shared seed, which turns shuffle on, and ignores invalid ones', () => {
    expect(parseFilterParams(new URLSearchParams('seed=42'))).toEqual({ shuffle: true, seed: 42 });
    expect(parseFilterParams(new URLSearchParams('shuffle=0&seed=42'))).toEqual({ shuffle: false, seed: 42 });
    for (const bad of ['0', '10000', '-3', '1.5', 'x', '']) {
      expect(parseFilterParams(new URLSearchParams({ seed: bad }))).toBeNull();
    }
  });
  it('rolls seeds in range that never repeat the previous one', () => {
    const random = vi.spyOn(Math, 'random');
    for (const r of [0, 0.5, 0.99999]) {
      random.mockReturnValue(r);
      const first = rollPracticeSeed();
      const next = rollPracticeSeed(first);
      expect(next).not.toBe(first);
      for (const s of [first, next]) expect(parsePracticeSeed(String(s))).toBe(s);
    }
    random.mockRestore();
  });
  it('labels and numbers sets', () => {
    expect(setLabel('08')).toBe('HW2');
    expect(setLabel('09')).toBe('Cross');
    expect(setLabel('04')).toBe('04');
    expect(setLabel('10')).toBe('08');
    expect(setPrefix('10')).toBe('Set 08');
    expect(setPrefix('08')).toBe('HW2');
    expect(parseSetParam('x')).toBeNull();
    const nums = numberInSet(payload.questions);
    expect(nums.get('08-a-tempting-but-wrong-criterion')).toBe(2);
  });
});
