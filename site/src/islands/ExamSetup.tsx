import { useEffect, useState } from 'preact/hooks';
import type { QuestionData, QuizSet } from '../lib/content/types';
import {
  COUNT_STEP,
  DEFAULT_COUNT,
  MAX_COUNT,
  MAX_MINUTES,
  MIN_COUNT,
  MIN_MINUTES,
  formatClock,
  minutesFor,
  remainingMs,
  snapCount,
} from '../lib/quiz/exam';
import { formatScore } from '../lib/quiz/score';
import { examPool, planSplit, poolSizes } from '../lib/quiz/sample';
import type { ActiveExam, HistoryEntry } from '../lib/quiz/storage';
import { ConfirmDialog } from './ConfirmDialog';
import { IconArrowRight, IconCheck, IconClock, IconDoc, IconFlag, IconList } from './icons';
import { EXAM_DATE, longDate } from '../components/site';
import { plural, practiceUrl, shortDay } from './links';

const EXAM_DAY_LABEL = longDate(new Date(`${EXAM_DATE}T00:00:00Z`));

export interface StartOptions {
  n: number;
  minutes: number;
  preferUnseen: boolean;
  includeOfficial: boolean;
}

interface Props {
  questions: QuestionData[];
  sets: QuizSet[];
  history: HistoryEntry[];
  active: ActiveExam | null;
  /** The choice made last time in this browser. */
  includeOfficial: boolean;
  onIncludeOfficial: (include: boolean) => void;
  onStart: (opts: StartOptions) => void;
  onResume: () => void;
  onDiscard: () => void;
}

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

export function ExamSetup({ questions, sets, history, active, onStart, onResume, onDiscard, ...props }: Props) {
  const [n, setN] = useState(DEFAULT_COUNT);
  const [nText, setNText] = useState(String(DEFAULT_COUNT));
  const [minutes, setMinutes] = useState(minutesFor(DEFAULT_COUNT));
  const [minutesText, setMinutesText] = useState(String(minutesFor(DEFAULT_COUNT)));
  const [minutesEdited, setMinutesEdited] = useState(false);
  const [preferUnseen, setPreferUnseen] = useState(true);
  const [includeOfficial, setIncludeOfficial] = useState(props.includeOfficial);
  const [confirm, setConfirm] = useState<'start' | 'discard' | null>(null);
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [active]);

  const sizes = poolSizes(examPool(questions, includeOfficial));
  const lastSession = Math.max(1, ...sets.map((s) => s.session ?? 0));
  const officialCount = questions.filter((q) => q.official && q.status === 'published').length;
  const plan = planSplit(n, sizes);

  const changeN = (raw: string) => {
    setNText(raw);
    const v = Number(raw);
    if (!Number.isFinite(v) || raw === '') return;
    const c = snapCount(v);
    setN(c);
    if (!minutesEdited) {
      setMinutes(minutesFor(c));
      setMinutesText(String(minutesFor(c)));
    }
  };
  const changeMinutes = (raw: string) => {
    setMinutesText(raw);
    setMinutesEdited(true);
    const v = Number(raw);
    if (Number.isFinite(v) && raw !== '') setMinutes(clamp(Math.round(v), MIN_MINUTES, MAX_MINUTES));
  };

  const start = () => onStart({ n: plan.n, minutes, preferUnseen, includeOfficial });

  return (
    <>
      {active && (
        <div class="notice notice--info exam-resume">
          <IconClock />
          <div>
            <strong>You have an exam in progress:</strong> question {active.current + 1} of {active.n},{' '}
            {formatClock(remainingMs(active, now))} left.{' '}
            <button class="link-btn" type="button" onClick={onResume}>
              Resume it
            </button>{' '}
            or{' '}
            <button class="link-btn" type="button" onClick={() => setConfirm('discard')}>
              discard it
            </button>
            .
          </div>
        </div>
      )}
      <div class="exam-setup">
        <form
          class="panel"
          aria-labelledby="setup-title"
          onSubmit={(e) => {
            e.preventDefault();
            if (active) setConfirm('start');
            else start();
          }}
        >
          <h2 class="panel__title" id="setup-title">
            Set up
          </h2>
          <div class="form-row">
            <label for="exam-n">Number of questions</label>
            <div class="form-row__control">
              <input
                class="range"
                type="range"
                min={MIN_COUNT}
                max={MAX_COUNT}
                step={COUNT_STEP}
                value={n}
                aria-label="Number of questions, slider"
                onInput={(e) => changeN(e.currentTarget.value)}
              />
              <input
                class="input input--num"
                id="exam-n"
                type="number"
                min={MIN_COUNT}
                max={MAX_COUNT}
                step={COUNT_STEP}
                value={nText}
                onInput={(e) => changeN(e.currentTarget.value)}
                onBlur={() => setNText(String(n))}
              />
            </div>
            <div class="split-preview" aria-hidden="true">
              <span class="split-preview__course" style={{ flex: plan.course }} />
              <span class="split-preview__hw2" style={{ flex: plan.hw2 }} />
            </div>
            <div class="legend">
              <span class="legend__item">
                <span class="legend__swatch" style={{ background: 'var(--primary)' }} />
                {plan.course} on the course, spread over sessions 1 to {lastSession} and cross-session
              </span>
              <span class="legend__item">
                <span class="legend__swatch" style={{ background: 'var(--accent)' }} />
                {plan.hw2} on HW2 (fixed 25%)
              </span>
            </div>
            {plan.reduced && (
              <p class="form-row__hint">
                Only {plan.n} published questions are available, so the exam will have {plan.n}.
              </p>
            )}
            {plan.hw2 < plan.hw2Target && (
              <p class="form-row__hint">
                Only {plural(sizes.hw2, 'HW2 question')} available: the other {plan.hw2Target - plan.hw2} slots go to the course.
              </p>
            )}
          </div>
          <div class="form-row">
            <label for="exam-minutes">Time limit</label>
            <div class="form-row__control">
              <input
                class="input input--num"
                id="exam-minutes"
                type="number"
                min={MIN_MINUTES}
                max={MAX_MINUTES}
                value={minutesText}
                onInput={(e) => changeMinutes(e.currentTarget.value)}
                onBlur={() => setMinutesText(String(minutes))}
              />
              <span>minutes</span>
            </div>
            <p class="form-row__hint">
              {minutesEdited ? 'Set by you.' : '1.5 minutes per question, follows the count until you edit it.'}
            </p>
          </div>
          <div class="form-row">
            <label class="switch switch--strong">
              Prefer questions I have not seen
              <input type="checkbox" checked={preferUnseen} onChange={(e) => setPreferUnseen(e.currentTarget.checked)} />
            </label>
            <p class="form-row__hint">Unseen first, then the ones you got wrong, then the rest.</p>
          </div>
          {officialCount > 0 && (
            <div class="form-row">
              <label class="switch switch--strong">
                Include official questions
                <input
                  type="checkbox"
                  checked={includeOfficial}
                  onChange={(e) => {
                    setIncludeOfficial(e.currentTarget.checked);
                    props.onIncludeOfficial(e.currentTarget.checked);
                  }}
                />
              </label>
              <p class="form-row__hint">
                {officialCount} practice questions written by the course's teachers. Turn this off to keep them for{' '}
                <a href={practiceUrl({ official: '1' })}>practice on their own</a>.
              </p>
            </div>
          )}
          <div class="form-row">
            <div>
              <button class="btn btn--primary" type="submit" disabled={plan.n === 0}>
                Start the exam <IconArrowRight />
              </button>
            </div>
          </div>
        </form>
        <div class="exam-side">
          <section class="panel" aria-labelledby="real-title">
            <h2 class="panel__title" id="real-title">
              The real exam
            </h2>
            <ul class="format-list">
              <li>
                <IconDoc />
                <span>On paper, multiple choice only, {EXAM_DAY_LABEL} in the afternoon.</span>
              </li>
              <li>
                <IconList />
                <span>75% on the course (any session) and 25% on HW2.</span>
              </li>
              <li>
                <IconCheck />
                <span>No negative marking: a wrong answer scores 0, so answer everything.</span>
              </li>
              <li>
                <IconFlag />
                <span>10 of the 20 points of the course.</span>
              </li>
            </ul>
          </section>
          <section class="panel" aria-labelledby="hist-title">
            <h2 class="panel__title" id="hist-title">
              Past attempts
            </h2>
            {history.length === 0 ? (
              <p class="muted history-empty">No attempts yet. Your scores will be listed here, in this browser only.</p>
            ) : (
              <table class="history">
                <thead>
                  <tr>
                    <th scope="col">Date</th>
                    <th scope="col">Questions</th>
                    <th scope="col">Score</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((h) => (
                    <tr key={h.id}>
                      <td>
                        <a href={`#result-${h.id}`}>{shortDay(new Date(h.at))}</a>
                      </td>
                      <td>{h.n}</td>
                      <td class="score-cell">{formatScore(h.score)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </section>
        </div>
      </div>
      <ConfirmDialog
        open={confirm !== null}
        title={confirm === 'start' ? 'Discard the exam in progress and start a new one?' : 'Discard the exam in progress?'}
        confirmLabel={confirm === 'start' ? 'Discard and start' : 'Discard'}
        cancelLabel="Keep it"
        onCancel={() => setConfirm(null)}
        onConfirm={() => {
          const which = confirm;
          setConfirm(null);
          onDiscard();
          if (which === 'start') start();
        }}
      >
        <p>Its answers are not scored or saved.</p>
      </ConfirmDialog>
    </>
  );
}
