import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type { QuizSet, SetId } from '../lib/content/types';
import { createExam, isExpired, parseTestParams, saveExamChange, submitStoredExam } from '../lib/quiz/exam';
import { randomSeed } from '../lib/quiz/prng';
import { sampleExam } from '../lib/quiz/sample';
import { type ActiveExam, type HistoryEntry, KEYS, QuizStore } from '../lib/quiz/storage';
import { ExamResults } from './ExamResults';
import { ExamRunner } from './ExamRunner';
import { ExamSetup, type StartOptions } from './ExamSetup';
import { useQuestions } from './useQuestions';
import './quiz.css';

interface Props {
  sets: QuizSet[];
  sessionSlugs: Partial<Record<SetId, string>>;
  repoUrl: string;
}

type View = { kind: 'boot' } | { kind: 'setup' } | { kind: 'running'; exam: ActiveExam } | { kind: 'results'; entry: HistoryEntry };

const RESULT_HASH = /^#result-(.+)$/;

function SetupHead() {
  return (
    <header class="page-head">
      <p class="eyebrow">Exam simulator</p>
      <h1 class="page-head__title">Mock exam</h1>
      <p class="page-head__lede">
        A timed run in the format of the real exam: one question per screen, answers you can change until you submit, and
        a score out of 10 with a breakdown per session at the end.
      </p>
    </header>
  );
}

export default function ExamApp({ sets, sessionSlugs, repoUrl }: Props) {
  const data = useQuestions();
  const storeRef = useRef<QuizStore | null>(null);
  const [view, setView] = useState<View>({ kind: 'boot' });
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [active, setActive] = useState<ActiveExam | null>(null);
  const [persistent, setPersistent] = useState(true);

  const questions = data.status === 'ready' ? data.payload.questions : null;
  const byId = useMemo(() => new Map((questions ?? []).map((q) => [q.id, q])), [questions]);
  const viewRef = useRef(view);
  viewRef.current = view;

  const setHash = (hash: string) =>
    window.history.replaceState(window.history.state, '', `${location.pathname}${location.search}${hash}`);

  const showResults = (entry: HistoryEntry) => {
    window.history.replaceState(window.history.state, '', `${location.pathname}#result-${entry.id}`);
    setView({ kind: 'results', entry });
    scrollTo(0, 0);
  };

  /** After another tab scored, discarded or replaced the exam this tab was running. */
  const follow = (outcome: { kind: 'already'; entry: HistoryEntry } | { kind: 'gone'; active: ActiveExam | null }) => {
    const store = storeRef.current;
    if (store) setHistory(store.loadHistory());
    if (outcome.kind === 'already') {
      setActive(store?.loadActiveExam() ?? null);
      showResults(outcome.entry);
    } else {
      setActive(outcome.active);
      setView({ kind: 'setup' });
    }
  };

  /** Finalizes the stored exam once; if another tab already did, shows that tab's result. */
  const submit = (examId: string, timedOut: boolean) => {
    const store = storeRef.current;
    if (!store || !questions) return;
    const outcome = submitStoredExam(store, examId, byId, Date.now(), timedOut);
    setPersistent(store.persistent);
    if (outcome.kind !== 'scored') {
      follow(outcome);
      return;
    }
    setHistory(outcome.history);
    setActive(null);
    showResults(outcome.entry);
  };

  const start = (opts: StartOptions & { seed?: number }) => {
    const store = storeRef.current;
    if (!store || !questions) return;
    const seed = opts.seed ?? randomSeed();
    const sample = sampleExam(questions, {
      n: opts.n,
      seed,
      preferUnseen: opts.preferUnseen,
      includeOfficial: opts.includeOfficial,
      progress: store.loadProgress(questions),
    });
    const exam = createExam({ sample, byId, seed, durationMs: Math.round(opts.minutes * 60_000), now: Date.now() });
    store.saveActiveExam(exam);
    setPersistent(store.persistent);
    setActive(exam);
    setView({ kind: 'running', exam });
    scrollTo(0, 0);
  };

  const change = (exam: ActiveExam) => {
    const store = storeRef.current;
    if (!store) return;
    const outcome = saveExamChange(store, exam);
    setPersistent(store.persistent);
    if (outcome.kind !== 'saved') {
      follow(outcome);
      return;
    }
    setActive(exam);
    setView({ kind: 'running', exam });
  };

  useEffect(() => {
    storeRef.current = new QuizStore();
    setPersistent(storeRef.current.persistent);
  }, []);

  // Boot once the questions are in: auto-submit an expired exam, resume a running one, honour test hooks.
  useEffect(() => {
    const store = storeRef.current;
    if (!questions || !store) return;
    setHistory(store.loadHistory());
    const stored = store.loadActiveExam();
    setActive(stored);
    if (stored) {
      if (isExpired(stored, Date.now())) submit(stored.id, true);
      else setView({ kind: 'running', exam: stored });
      return;
    }
    const params = new URLSearchParams(location.search);
    const test = parseTestParams(params);
    if (test) {
      window.history.replaceState(window.history.state, '', location.pathname);
      start({ n: test.n, minutes: test.minutes, seed: test.seed, preferUnseen: false, includeOfficial: true });
      return;
    }
    const m = RESULT_HASH.exec(location.hash);
    const entry = m && store.loadHistory().find((h) => h.id === decodeURIComponent(m[1]));
    if (entry) showResults(entry);
    else setView({ kind: 'setup' });
  }, [questions]);

  // Other tabs: follow their writes to the active exam and the history.
  useEffect(() => {
    const store = storeRef.current;
    if (!questions || !store) return;
    const onStorage = (e: StorageEvent) => {
      if (e.key === KEYS.examHistory) setHistory(store.loadHistory());
      if (e.key !== KEYS.examActive && e.key !== null) return;
      const next = store.loadActiveExam();
      const v = viewRef.current;
      setActive(next);
      if (v.kind === 'running') {
        if (next && next.id === v.exam.id) {
          setView({ kind: 'running', exam: { ...next, current: v.exam.current } });
        } else if (next) {
          setView({ kind: 'running', exam: next });
        } else {
          const done = store.loadHistory().find((h) => h.id === v.exam.id);
          if (done) showResults(done);
          else setView({ kind: 'setup' });
        }
      }
    };
    const onHash = () => {
      const m = RESULT_HASH.exec(location.hash);
      if (viewRef.current.kind === 'running') return;
      const entry = m && store.loadHistory().find((h) => h.id === decodeURIComponent(m[1]));
      if (entry) {
        setView({ kind: 'results', entry });
        scrollTo(0, 0);
      } else setView({ kind: 'setup' });
    };
    addEventListener('storage', onStorage);
    addEventListener('hashchange', onHash);
    return () => {
      removeEventListener('storage', onStorage);
      removeEventListener('hashchange', onHash);
    };
  }, [questions]);

  const storageNote = !persistent && (
    <div class="container">
      <p class="notice exam-storage-note">This browser does not let the site save data: a reload ends the exam and results are not kept.</p>
    </div>
  );

  if (data.status === 'error') {
    return (
      <div class="container">
        <SetupHead />
        <div class="notice">
          <span>
            The question bank did not load. Check your connection and{' '}
            <button class="link-btn" type="button" onClick={() => location.reload()}>
              reload the page
            </button>
            .
          </span>
        </div>
      </div>
    );
  }

  if (view.kind === 'running' && questions) {
    return (
      <>
        {storageNote}
        <ExamRunner
          exam={view.exam}
          byId={byId}
          repoUrl={repoUrl}
          onChange={change}
          onSubmit={(timedOut) => submit(view.exam.id, timedOut)}
        />
      </>
    );
  }

  if (view.kind === 'results' && questions) {
    return (
      <ExamResults
        entry={view.entry}
        questions={questions}
        sets={sets}
        sessionSlugs={sessionSlugs}
        repoUrl={repoUrl}
        onNew={() => {
          setHash('');
          setView({ kind: 'setup' });
          scrollTo(0, 0);
        }}
      />
    );
  }

  return (
    <div class="container">
      <SetupHead />
      {storageNote}
      {view.kind === 'setup' && questions ? (
        <ExamSetup
          questions={questions}
          sets={sets}
          history={history}
          includeOfficial={storeRef.current?.loadPrefs().exam?.includeOfficial !== false}
          onIncludeOfficial={(includeOfficial) => storeRef.current?.updatePrefs({ exam: { includeOfficial } })}
          active={active}
          onStart={start}
          onResume={() => {
            const stored = storeRef.current?.loadActiveExam();
            if (stored && !isExpired(stored, Date.now())) setView({ kind: 'running', exam: stored });
            else if (stored) submit(stored.id, true);
          }}
          onDiscard={() => {
            storeRef.current?.clearActiveExam();
            setActive(null);
          }}
        />
      ) : (
        <p class="muted exam-loading" role="status">
          Loading questions…
        </p>
      )}
    </div>
  );
}
