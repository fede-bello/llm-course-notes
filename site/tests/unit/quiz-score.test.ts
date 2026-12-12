import { describe, expect, it } from 'vitest';
import type { Letter } from '../../src/lib/content/types';
import { formatOutOf, formatScore, scoreExam } from '../../src/lib/quiz/score';
import { makeBank } from './quizHelpers';

const bank = makeBank({ '01': 4, '04': 4, '08': 4 });
const byId = new Map(bank.map((q) => [q.id, q]));
const right = (id: string) => byId.get(id)!.answer;
const wrong = (id: string): Letter => (right(id) === 'A' ? 'B' : 'A');

describe('scoreExam', () => {
  it('scores out of 10 with the default 30/10 split giving 7.5 and 2.5', () => {
    const big = makeBank({ '01': 15, '02': 15, '08': 10 });
    const m = new Map(big.map((q) => [q.id, q]));
    const ids = big.map((q) => q.id);
    const answers = Object.fromEntries(ids.map((id) => [id, m.get(id)!.answer]));
    const s = scoreExam(ids, answers, m);
    expect(s.score).toBe(10);
    expect(s.course.outOf).toBe(7.5);
    expect(s.hw2.outOf).toBe(2.5);
  });

  it('handles a non-default split, blanks and wrong answers', () => {
    const ids = ['01-q1', '01-q2', '01-q3', '04-q1', '04-q2', '08-q1', '08-q2', '08-q3'];
    const answers: Record<string, Letter> = {
      '01-q1': right('01-q1'),
      '01-q2': right('01-q2'),
      '01-q3': wrong('01-q3'),
      '04-q1': wrong('04-q1'),
      '08-q1': right('08-q1'),
      '08-q2': wrong('08-q2'),
    };
    const s = scoreExam(ids, answers, byId);
    expect(s).toMatchObject({ n: 8, correct: 3, blank: 2, score: 3.75 });
    expect(s.course).toEqual({ asked: 5, correct: 2, outOf: 6.25, points: 2.5 });
    expect(s.hw2).toEqual({ asked: 3, correct: 1, outOf: 3.75, points: 1.25 });
    expect(s.perSet).toEqual([
      { set: '04', asked: 2, correct: 0 },
      { set: '08', asked: 3, correct: 1 },
      { set: '01', asked: 3, correct: 2 },
    ]);
  });

  it('breaks ties by most asked, then set id', () => {
    const ids = ['01-q1', '04-q1', '04-q2', '08-q1'];
    const s = scoreExam(ids, {}, byId);
    expect(s.perSet.map((r) => r.set)).toEqual(['04', '01', '08']);
  });

  it('returns zero on an empty exam', () => {
    expect(scoreExam([], {}, byId).score).toBe(0);
  });

  it('formats', () => {
    expect(formatScore(7.25)).toBe('7.25');
    expect(formatScore(10)).toBe('10.00');
    expect(formatOutOf(7.5)).toBe('7.5');
    expect(formatOutOf(10 / 3)).toBe('3.33');
  });
});
