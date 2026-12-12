import type { Ref } from 'preact';
import { useEffect, useRef, useState } from 'preact/hooks';
import type { Letter, QuestionData } from '../lib/content/types';
import { deadlineOf, formatClock, remainingMs, staleIds } from '../lib/quiz/exam';
import { setPrefix } from '../lib/quiz/sets';
import type { ActiveExam } from '../lib/quiz/storage';
import { ConfirmDialog, isBackdropClick } from './ConfirmDialog';
import { QuestionCard } from './QuestionCard';
import { QuestionNav } from './QuestionNav';
import { Timer } from './Timer';
import { IconArrowLeft, IconArrowRight, IconFlag, IconList, IconX } from './icons';
import { plural, reportUrl } from './links';

interface Props {
  exam: ActiveExam;
  byId: ReadonlyMap<string, QuestionData>;
  repoUrl: string;
  onChange: (exam: ActiveExam) => void;
  onSubmit: (timedOut: boolean) => void;
}

export function ExamRunner({ exam, byId, repoUrl, onChange, onSubmit }: Props) {
  const [confirm, setConfirm] = useState(false);
  const [announcement, setAnnouncement] = useState('');
  const sheet = useRef<HTMLDialogElement>(null);
  const top = useRef<HTMLDivElement>(null);
  const focusTarget = useRef<HTMLElement | null>(null);
  const shownIndex = useRef<number | null>(null);

  const total = exam.ids.length;
  const current = Math.min(Math.max(0, exam.current), total - 1);
  const id = exam.ids[current];
  const stale = staleIds(exam, byId);
  const q = stale.has(id) ? undefined : byId.get(id);
  const answered = new Set(Object.keys(exam.answers));
  const flagged = new Set(exam.flagged);
  const answeredCount = exam.ids.filter((x) => answered.has(x)).length;
  const blank = total - answeredCount;

  const update = (patch: Partial<ActiveExam>) => onChange({ ...exam, ...patch, updatedAt: Date.now() });
  const go = (i: number) => {
    update({ current: Math.min(Math.max(0, i), total - 1) });
    sheet.current?.close();
  };
  const select = (choice: Letter) => update({ answers: { ...exam.answers, [id]: choice } });
  const toggleFlag = () =>
    update({ flagged: flagged.has(id) ? exam.flagged.filter((x) => x !== id) : [...exam.flagged, id] });
  const askSubmit = () => {
    sheet.current?.close();
    setConfirm(true);
  };

  useEffect(() => {
    const first = shownIndex.current === null;
    shownIndex.current = current;
    if (first) return;
    focusTarget.current?.focus({ preventScroll: true });
    setAnnouncement(`Question ${current + 1} of ${total}`);
    if (top.current && top.current.getBoundingClientRect().top < 0) top.current.scrollIntoView({ block: 'start' });
  }, [current]);

  const isLast = current === total - 1;

  return (
    <div class="exam-run">
      <div class="exam-header">
        <div class="container exam-header__inner">
          <div>
            <h1 class="exam-header__title">Mock exam</h1>
            <span class="exam-header__count">
              Question {current + 1} of {total}
            </span>
          </div>
          <div class="exam-header__progress">
            <div
              class="progress"
              role="progressbar"
              aria-label="Answered"
              aria-valuemin={0}
              aria-valuemax={total}
              aria-valuenow={answeredCount}
            >
              <div class="progress__bar" style={{ width: `${(100 * answeredCount) / Math.max(1, total)}%` }} />
            </div>
            <span class="exam-header__count">
              {answeredCount} answered · {flagged.size} flagged
            </span>
          </div>
          <Timer deadline={deadlineOf(exam)} onExpire={() => onSubmit(true)} onAnnounce={setAnnouncement} />
          <button class="btn btn--primary btn--sm exam-header__submit" type="button" onClick={askSubmit}>
            Submit
          </button>
          <div class="sr-only" aria-live="polite">
            {announcement}
          </div>
        </div>
      </div>
      <div class="container" ref={top}>
        <div class="exam-layout">
          <section class="exam-question" aria-label="Current question">
            {q ? (
              <QuestionCard
                key={id}
                as="article"
                q={q}
                label={`${setPrefix(q.set)} · Question ${current + 1} of ${total}`}
                reportHref={reportUrl(repoUrl, q)}
                headingRef={focusTarget as Ref<HTMLHeadingElement>}
                mode={{ kind: 'exam', selected: exam.answers[id], onSelect: select }}
              />
            ) : (
              <div class="notice" tabIndex={-1} ref={focusTarget as Ref<HTMLDivElement>}>
                This question was removed or changed while your exam was running. It will not be scored.
              </div>
            )}
            <div class="exam-question__nav">
              <button class="btn btn--outline" type="button" disabled={current === 0} onClick={() => go(current - 1)}>
                <IconArrowLeft /> Previous
              </button>
              <button class="btn btn--outline flag-btn" type="button" aria-pressed={flagged.has(id)} onClick={toggleFlag}>
                <IconFlag /> {flagged.has(id) ? 'Flagged' : 'Flag'}
              </button>
              <span class="spacer" />
              {isLast ? (
                <button class="btn btn--primary" type="button" onClick={askSubmit}>
                  Finish
                </button>
              ) : (
                <button class="btn btn--primary" type="button" onClick={() => go(current + 1)}>
                  Next <IconArrowRight />
                </button>
              )}
            </div>
          </section>
          <QuestionNav
            ids={exam.ids}
            answered={answered}
            flagged={flagged}
            stale={stale}
            current={current}
            onGo={go}
            onSubmit={askSubmit}
          />
        </div>
      </div>
      <div class="exam-bottom-bar">
        <button
          class="btn btn--outline"
          type="button"
          aria-haspopup="dialog"
          onClick={() => sheet.current?.showModal()}
        >
          <IconList /> {answeredCount}/{total} answered
        </button>
        <button class="btn btn--primary" type="button" onClick={askSubmit}>
          Submit
        </button>
      </div>
      <dialog
        ref={sheet}
        class="sheet"
        aria-labelledby="sheet-title"
        onClick={(e) => {
          const d = sheet.current;
          if (d && e.target === d && isBackdropClick(d, e)) d.close();
        }}
      >
        <div class="sheet__bar">
          <span class="sheet__handle" aria-hidden="true" />
          <button class="btn btn--ghost btn--sm sheet__close" type="button" onClick={() => sheet.current?.close()}>
            <IconX /> Close
          </button>
        </div>
        <QuestionNav
          as="div"
          headingId="sheet-title"
          ids={exam.ids}
          answered={answered}
          flagged={flagged}
          stale={stale}
          current={current}
          onGo={go}
          onSubmit={askSubmit}
        />
      </dialog>
      <ConfirmDialog
        open={confirm}
        title={blank > 0 ? `Submit with ${plural(blank, 'question')} unanswered?` : 'Submit your exam?'}
        confirmLabel="Submit now"
        cancelLabel="Keep going"
        onCancel={() => setConfirm(false)}
        onConfirm={() => {
          setConfirm(false);
          onSubmit(false);
        }}
      >
        <p>
          {blank > 0 ? 'No negative marking: blank answers score zero. ' : ''}You still have{' '}
          {formatClock(remainingMs(exam, Date.now()))}.
        </p>
      </ConfirmDialog>
    </div>
  );
}
