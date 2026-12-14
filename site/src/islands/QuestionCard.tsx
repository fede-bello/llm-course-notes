import type { Ref } from 'preact';
import { useId, useState } from 'preact/hooks';
import type { Letter, QuestionData, RefLink } from '../lib/content/types';
import { type QuestionStatus, statusOf } from '../lib/quiz/filters';
import type { ProgressEntry } from '../lib/quiz/storage';
import { IconCheck, IconExternal, IconEye, IconX } from './icons';

type Mode =
  | {
      kind: 'practice';
      entry?: ProgressEntry;
      onCheck: (choice: Letter) => void;
      onReveal: () => void;
    }
  | { kind: 'exam'; selected?: Letter; onSelect: (choice: Letter) => void }
  /** `changed`: the question was edited after the attempt, so the old answer is not marked against it. */
  | { kind: 'review'; chosen?: Letter; changed?: boolean };

interface Props {
  q: QuestionData;
  /** "Set 04 · Q33" or "HW2 · Question 12 of 40". */
  label: string;
  reportHref: string;
  mode: Mode;
  as?: 'li' | 'article';
  headingLevel?: 2 | 3;
  /** Lets the exam move focus to the heading when the question changes. */
  headingRef?: Ref<HTMLHeadingElement>;
}

const html = (h: string) => ({ __html: h });

function StatusBadge({ status }: { status: QuestionStatus | 'blank' }) {
  if (status === 'correct')
    return (
      <span class="badge badge--ok q-card__status">
        <IconCheck />
        Correct
      </span>
    );
  if (status === 'wrong')
    return (
      <span class="badge badge--bad q-card__status">
        <IconX />
        Wrong
      </span>
    );
  if (status === 'revealed')
    return (
      <span class="badge badge--proposed q-card__status">
        <IconEye />
        Revealed
      </span>
    );
  if (status === 'blank') return <span class="badge badge--neutral q-card__status">Blank</span>;
  return null;
}

function Refs({ refs }: { refs: RefLink[] }) {
  const lastUnlinked = refs.findLastIndex((r) => !r.href);
  return (
    <div class="q-explanation__refs">
      Go deeper:{' '}
      <ul role="list">
        {refs.map((r, i) => (
          <li key={i}>
            {r.href ? (
              <a href={r.href} target="_blank" rel="noopener">
                {r.text.slice(0, r.text.lastIndexOf(' ') + 1)}
                {/* The icon never wraps away from the last word. */}
                <span class="q-explanation__refs-end">
                  {r.text.slice(r.text.lastIndexOf(' ') + 1)}
                  <IconExternal />
                </span>
                <span class="sr-only"> (opens in a new tab)</span>
              </a>
            ) : (
              r.text
            )}
            {i === lastUnlinked && ' (not published online)'}
          </li>
        ))}
      </ul>
    </div>
  );
}

export function QuestionCard({ q, label, reportHref, mode, as = 'li', headingLevel = 2, headingRef }: Props) {
  const uid = useId();
  const [selected, setSelected] = useState<Letter | null>(null);
  const [retrying, setRetrying] = useState(false);

  let locked = false;
  let chosen: Letter | null = null;
  let status: QuestionStatus | 'blank' | null = null;
  if (mode.kind === 'practice') {
    if (mode.entry && !retrying) {
      locked = true;
      chosen = mode.entry.last;
      status = statusOf(mode.entry);
    } else chosen = selected;
  } else if (mode.kind === 'exam') {
    chosen = mode.selected ?? null;
  } else {
    locked = true;
    if (!mode.changed) {
      chosen = mode.chosen ?? null;
      status = chosen === null ? 'blank' : chosen === q.answer ? 'correct' : 'wrong';
    }
  }
  const changed = mode.kind === 'review' && mode.changed;

  const Tag = as;
  const Heading = headingLevel === 3 ? 'h3' : 'h2';
  const edge = locked && status && status !== 'blank' ? ` q-card--${status}` : '';
  const pick = (key: Letter) => {
    if (locked) return;
    if (mode.kind === 'exam') mode.onSelect(key);
    else setSelected(key);
  };

  return (
    <Tag class={`q-card${edge}`} aria-labelledby={`${uid}-t`}>
      <div class="q-card__head">
        <span class="q-card__set">{label}</span>
        <Heading
          class="q-card__topic"
          id={`${uid}-t`}
          ref={headingRef}
          tabIndex={headingRef ? -1 : undefined}
          dangerouslySetInnerHTML={html(q.topicHtml)}
        />
        {q.official && mode.kind !== 'exam' && (
          <span class="badge badge--info" title="Written by the course's teachers">
            Official<span class="sr-only"> question, written by the course's teachers</span>
          </span>
        )}
        {q.status === 'proposed' && <span class="badge badge--proposed">Proposed</span>}
        {status && <StatusBadge status={status} />}
        {changed && <span class="badge badge--neutral q-card__status">Changed since this attempt</span>}
      </div>
      <div class="q-card__stem" dangerouslySetInnerHTML={html(q.stemHtml)} />
      <fieldset class={`q-options${locked ? ' q-options--locked' : ''}`}>
        <legend class="sr-only">Options</legend>
        {q.options.map((o) => {
          const isChosen = chosen === o.key;
          const isAnswer = q.answer === o.key;
          let cls = 'q-option';
          let mark = null;
          if (locked) {
            if (isAnswer) {
              cls += ' q-option--correct';
              mark = (
                <span class="q-option__mark">
                  <IconCheck />
                  Correct answer
                </span>
              );
            } else if (isChosen) {
              cls += ' q-option--wrong';
              mark = (
                <span class="q-option__mark">
                  <IconX />
                  Your answer
                </span>
              );
            }
          } else if (isChosen) cls += ' q-option--selected';
          return (
            <label class={cls} key={o.key}>
              <input
                type="radio"
                name={`${uid}-o`}
                value={o.key}
                checked={isChosen}
                disabled={locked}
                onChange={() => pick(o.key)}
              />
              <span class="q-option__key" aria-hidden="true">
                {o.key}
              </span>
              <span class="sr-only">{o.key}.</span>
              <span class="q-option__text" dangerouslySetInnerHTML={html(o.html)} />
              {mark}
            </label>
          );
        })}
      </fieldset>
      {changed && mode.kind === 'review' && (
        <p class="q-card__changed muted">
          {mode.chosen ? `You answered ${mode.chosen} on the earlier version.` : 'You left the earlier version blank.'} It is
          not marked right or wrong here; the correct answer below is the current one.
        </p>
      )}
      <span class="sr-only" role="status">
        {locked && mode.kind === 'practice'
          ? status === 'correct'
            ? 'Correct.'
            : `${status === 'revealed' ? 'Answer revealed' : 'Wrong'}: the answer is ${q.answer}.`
          : ''}
      </span>
      {locked && (
        <div class="q-explanation">
          <p class="q-explanation__label">Explanation</p>
          <div class="q-explanation__body" dangerouslySetInnerHTML={html(q.explanationHtml)} />
          {q.refs && q.refs.length > 0 && <Refs refs={q.refs} />}
          {(q.sourceHtml || q.author) && (
            <p class="q-explanation__source">
              {q.sourceHtml && (
                <>
                  Source: <span dangerouslySetInnerHTML={html(q.sourceHtml)} />
                </>
              )}
              {q.sourceHtml && q.author && ' · '}
              {q.author && <>Contributed by {q.author}</>}
            </p>
          )}
        </div>
      )}
      {mode.kind !== 'exam' && (
        <div class="q-card__actions">
          {mode.kind === 'practice' && !locked && (
            <>
              <button
                class="btn btn--primary"
                type="button"
                disabled={selected === null}
                onClick={() => {
                  if (selected === null) return;
                  setRetrying(false);
                  mode.onCheck(selected);
                }}
              >
                Check
              </button>
              <button
                class="btn btn--ghost"
                type="button"
                onClick={() => {
                  setRetrying(false);
                  mode.onReveal();
                }}
              >
                Reveal answer
              </button>
            </>
          )}
          {mode.kind === 'practice' && locked && (
            <button
              class="btn btn--outline btn--sm"
              type="button"
              onClick={() => {
                setSelected(null);
                setRetrying(true);
              }}
            >
              Try again
            </button>
          )}
          <span class="spacer" />
          <a class="q-card__report" href={reportHref} target="_blank" rel="noopener">
            Report a problem
          </a>
        </div>
      )}
    </Tag>
  );
}
