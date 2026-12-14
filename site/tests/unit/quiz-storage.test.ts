import { describe, expect, it } from 'vitest';
import { createExam, finalizeExam, reconcileExam } from '../../src/lib/quiz/exam';
import { sampleExam } from '../../src/lib/quiz/sample';
import { HISTORY_MAX, KEYS, QuizStore, isHistoryEntry, recordAnswer, recordReveal } from '../../src/lib/quiz/storage';
import { makeBank, makeQuestion, memoryBackend } from './quizHelpers';

const bank = makeBank({ '01': 6, '02': 6, '08': 4 });
const byId = new Map(bank.map((q) => [q.id, q]));
const q1 = byId.get('01-q1')!;

describe('QuizStore', () => {
  it('uses versioned keys', () => {
    expect(Object.values(KEYS)).toEqual([
      'llmnotes:v1:progress',
      'llmnotes:v1:exam:active',
      'llmnotes:v1:exam:history',
      'llmnotes:v1:prefs',
    ]);
  });

  it('round trips progress and drops entries whose hash changed', () => {
    const be = memoryBackend();
    const store = new QuizStore(be);
    store.updateProgress((p) => recordAnswer(recordAnswer(p, q1, 'A'), byId.get('01-q2')!, 'C'));
    expect(Object.keys(store.loadProgress(bank))).toEqual(['01-q1', '01-q2']);
    const edited = bank.map((q) => (q.id === '01-q1' ? { ...q, hash: 'changed' } : q));
    expect(Object.keys(store.loadProgress(edited))).toEqual(['01-q2']);
  });

  it('drops corrupt JSON and malformed entries silently', () => {
    const be = memoryBackend();
    be.map.set(KEYS.progress, '{not json');
    be.map.set(KEYS.examActive, JSON.stringify({ v: 2, id: 'x' }));
    be.map.set(KEYS.examHistory, JSON.stringify([{ v: 1 }, 'junk']));
    be.map.set(KEYS.prefs, '[]');
    const store = new QuizStore(be);
    expect(store.loadProgress()).toEqual({});
    expect(store.loadActiveExam()).toBeNull();
    expect(store.loadHistory()).toEqual([]);
    expect(store.loadPrefs()).toEqual({});
    be.map.set(KEYS.progress, JSON.stringify({ a: { hash: 'h', last: 'Z', correct: true, revealed: false, attempts: 1, at: '' }, b: 3 }));
    expect(store.loadProgress()).toEqual({});
  });

  it('falls back to memory when the backend throws', () => {
    const broken = {
      getItem: () => {
        throw new Error('denied');
      },
      setItem: () => {
        throw new Error('denied');
      },
      removeItem: () => {
        throw new Error('denied');
      },
    };
    const store = new QuizStore(broken);
    expect(store.persistent).toBe(false);
    store.updateProgress((p) => recordAnswer(p, q1, 'A'));
    expect(Object.keys(store.loadProgress())).toEqual(['01-q1']);
    expect(new QuizStore(null).persistent).toBe(false);
  });

  it('switches to memory on a quota error and keeps working', () => {
    const be = memoryBackend();
    const store = new QuizStore(be);
    store.updatePrefs({ theme: 'dark' });
    be.setItem = () => {
      throw new Error('QuotaExceededError');
    };
    store.updateProgress((p) => recordAnswer(p, q1, 'B'));
    expect(store.persistent).toBe(false);
    expect(store.loadProgress()['01-q1'].last).toBe('B');
    expect(store.loadPrefs().theme).toBe('dark');
  });

  it('merges prefs instead of overwriting the theme', () => {
    const store = new QuizStore(memoryBackend());
    store.updatePrefs({ theme: 'dark' });
    store.updatePrefs({ practice: { sets: ['04'] } });
    expect(store.loadPrefs()).toEqual({ theme: 'dark', practice: { sets: ['04'] } });
  });

  it('stores the active exam and history, newest first, capped and without duplicates', () => {
    const store = new QuizStore(memoryBackend());
    const exam = createExam({ sample: sampleExam(bank, { n: 8, seed: 1 }), byId, seed: 1, durationMs: 60_000, now: 1000 });
    store.saveActiveExam(exam);
    expect(store.loadActiveExam()).toEqual(exam);
    store.clearActiveExam();
    expect(store.loadActiveExam()).toBeNull();
    for (let i = 0; i < HISTORY_MAX + 5; i++) store.pushHistory(finalizeExam({ ...exam, id: `e${i}` }, byId, 2000 + i, false));
    const h = store.loadHistory();
    expect(h).toHaveLength(HISTORY_MAX);
    expect(h[0].id).toBe(`e${HISTORY_MAX + 4}`);
    store.pushHistory(finalizeExam({ ...exam, id: `e${HISTORY_MAX + 4}` }, byId, 9999, false));
    expect(store.loadHistory()).toHaveLength(HISTORY_MAX);
  });
});

describe('stored history validation', () => {
  const exam = createExam({ sample: sampleExam(bank, { n: 8, seed: 1 }), byId, seed: 1, durationMs: 60_000, now: 1000 });
  const good = finalizeExam(exam, byId, 2000, false);

  it('keeps valid entries, including ones stored before hashes and hw2Target existed', () => {
    const be = memoryBackend();
    const { hashes: _h, plannedSplit: _p, hw2Target: _t, ...legacy } = good;
    be.map.set(KEYS.examHistory, JSON.stringify([good, { ...legacy, id: 'old' }]));
    expect(new QuizStore(be).loadHistory().map((h) => h.id)).toEqual([good.id, 'old']);
    expect(isHistoryEntry(legacy)).toBe(true);
  });

  it('drops entries with a corrupt perSet element or malformed optional fields', () => {
    const be = memoryBackend();
    be.map.set(
      KEYS.examHistory,
      JSON.stringify([
        { ...good, id: 'a', perSet: [{ set: '01', asked: 1, correct: 1 }, null] },
        { ...good, id: 'b', perSet: [{ set: '42', asked: 1, correct: 0 }] },
        { ...good, id: 'c', perSet: [{ set: '01', asked: '1', correct: 0 }] },
        { ...good, id: 'd', hashes: { x: 3 } },
        { ...good, id: 'e', hw2Target: 'two' },
        { ...good, id: 'ok' },
      ]),
    );
    expect(new QuizStore(be).loadHistory().map((h) => h.id)).toEqual(['ok']);
  });

  it('reads an active exam stored before hw2Target existed', () => {
    const be = memoryBackend();
    const { hw2Target: _t, ...legacy } = exam;
    be.map.set(KEYS.examActive, JSON.stringify(legacy));
    expect(new QuizStore(be).loadActiveExam()).toEqual(legacy);
    be.map.set(KEYS.examActive, JSON.stringify({ ...exam, hw2Target: null }));
    expect(new QuizStore(be).loadActiveExam()).toBeNull();
  });
});

describe('data stored before official questions and session 8', () => {
  it('loads progress, exam, history and prefs against a bank that has them', () => {
    const be = memoryBackend();
    const exam = createExam({ sample: sampleExam(bank, { n: 8, seed: 1 }), byId, seed: 1, durationMs: 60_000, now: 1000 });
    const past = finalizeExam({ ...exam, id: 'past' }, byId, 2000, false);
    be.map.set(KEYS.progress, JSON.stringify(recordAnswer({}, q1, 'A')));
    be.map.set(KEYS.examActive, JSON.stringify(exam));
    be.map.set(KEYS.examHistory, JSON.stringify([past]));
    be.map.set(KEYS.prefs, JSON.stringify({ theme: 'dark', practice: { sets: ['01'], query: '', only: 'all', shuffle: false, seed: 5 } }));
    const now = [makeQuestion('02', 90, { id: 'official-01', official: true }), ...bank, ...makeBank({ '10': 5 })];
    const nowById = new Map(now.map((q) => [q.id, q]));
    const store = new QuizStore(be);
    expect(Object.keys(store.loadProgress(now))).toEqual(['01-q1']);
    expect(store.loadActiveExam()).toEqual(exam);
    expect(reconcileExam(exam, nowById).removed).toEqual([]);
    expect(store.loadHistory()).toEqual([past]);
    expect(store.updatePrefs({ exam: { includeOfficial: false } })).toMatchObject({ theme: 'dark', practice: { sets: ['01'] }, exam: { includeOfficial: false } });
  });

  it('keeps a history entry with session 8 in its breakdown', () => {
    const with10 = makeBank({ '10': 10, '08': 4 });
    const map = new Map(with10.map((q) => [q.id, q]));
    const exam = createExam({ sample: sampleExam(with10, { n: 8, seed: 1 }), byId: map, seed: 1, durationMs: 60_000, now: 1000 });
    const entry = finalizeExam(exam, map, 2000, false);
    expect(entry.course.asked).toBe(6);
    expect(entry.perSet.map((s) => s.set)).toEqual(['10', '08']);
    expect(isHistoryEntry(entry)).toBe(true);
  });
});

describe('progress updates', () => {
  it('records answers, reveals and attempts', () => {
    let p = recordAnswer({}, q1, q1.answer === 'A' ? 'B' : 'A');
    expect(p['01-q1']).toMatchObject({ correct: false, revealed: false, attempts: 1 });
    p = recordAnswer(p, q1, q1.answer);
    expect(p['01-q1']).toMatchObject({ correct: true, last: q1.answer, attempts: 2 });
    p = recordReveal(p, q1);
    expect(p['01-q1']).toMatchObject({ correct: false, revealed: true, last: null, attempts: 3 });
    expect(recordAnswer(p, { ...q1, hash: 'new' }, 'A')['01-q1'].attempts).toBe(1);
  });
});
