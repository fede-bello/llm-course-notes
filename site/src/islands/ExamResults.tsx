import { useState } from 'preact/hooks';
import type { QuestionData, QuizSet, SetId } from '../lib/content/types';
import { changedSince, hw2Shortfall } from '../lib/quiz/exam';
import { formatOutOf, formatScore } from '../lib/quiz/score';
import { numberInSet, setLabel, setPrefix } from '../lib/quiz/sets';
import type { HistoryEntry } from '../lib/quiz/storage';
import { QuestionCard } from './QuestionCard';
import { IconClock, IconInfo } from './icons';
import { plural, practiceUrl, reportUrl, shortDay } from './links';

interface Props {
  entry: HistoryEntry;
  questions: QuestionData[];
  sets: QuizSet[];
  sessionSlugs: Partial<Record<SetId, string>>;
  repoUrl: string;
  onNew: () => void;
}

const pct = (a: number, b: number) => (b === 0 ? 0 : Math.round((100 * a) / b));
const level = (p: number) => (p < 60 ? 'low' : p < 80 ? 'mid' : 'high');

export function ExamResults({ entry, questions, sets, sessionSlugs, repoUrl, onNew }: Props) {
  const [wrongOnly, setWrongOnly] = useState(false);
  const byId = new Map(questions.map((q) => [q.id, q]));
  const numbers = numberInSet(questions);
  const reviewIds = entry.ids.filter((id) => byId.has(id));
  const changed = new Set(reviewIds.filter((id) => changedSince(entry, byId.get(id)!)));
  const wrongIds = reviewIds.filter((id) => !changed.has(id) && entry.answers[id] !== byId.get(id)!.answer);
  const shown = wrongOnly ? wrongIds : reviewIds;
  const minutes = Math.max(1, Math.round(entry.elapsedMs / 60_000));
  const shortHw2 = hw2Shortfall(entry);
  const planned = entry.plannedSplit ?? entry.split;
  const setTitle = (id: SetId) => sets.find((s) => s.id === id)?.title ?? '';

  return (
    <div class="container">
      <header class="page-head">
        <p class="eyebrow">
          Mock exam · {shortDay(new Date(entry.at))}, {minutes} min
        </p>
        <h1 class="page-head__title">Results</h1>
      </header>
      {(entry.timedOut || entry.removed.length > 0 || shortHw2 || changed.size > 0) && (
        <div class="results-notes">
          {entry.timedOut && (
            <div class="notice">
              <IconClock />
              <div>
                <strong>Time ran out.</strong> The exam was submitted automatically with the answers you had given.
              </div>
            </div>
          )}
          {entry.removed.length > 0 && (
            <div class="notice notice--info">
              <IconInfo />
              <div>
                {plural(entry.removed.length, 'question was', 'questions were')} removed or changed during your exam
                and {entry.removed.length === 1 ? 'is' : 'are'} not counted: the score is out of the {entry.n} that remain.
              </div>
            </div>
          )}
          {shortHw2 && (
            <div class="notice notice--info">
              <IconInfo />
              <div>
                Not enough HW2 questions were available, so this exam used {planned.course} course and {planned.hw2} HW2
                questions instead of the usual 75/25 split.
              </div>
            </div>
          )}
          {changed.size > 0 && (
            <div class="notice notice--info">
              <IconInfo />
              <div>
                {plural(changed.size, 'question has', 'questions have')} changed since this attempt. The review shows the
                current version, marked "Changed since this attempt", without a right or wrong mark; the score is the one
                given at the time.
              </div>
            </div>
          )}
        </div>
      )}
      <section class="score-hero" aria-label="Score">
        <div>
          <div class="score-hero__label">Score</div>
          <div class="score-hero__value">
            {formatScore(entry.score)}
            <small> / 10</small>
          </div>
          <div class="score-hero__sub">
            {entry.correct} of {entry.n} correct
            {entry.blank > 0 ? ` · ${entry.blank} left blank` : ''}
          </div>
        </div>
        <div class="split-bars">
          {(
            [
              ['Course', entry.course],
              ['HW2', entry.hw2],
            ] as const
          )
            .filter(([, part]) => part.asked > 0)
            .map(([name, part]) => (
              <div key={name}>
                <div class="split-bar__row">
                  <span>
                    {name}, {plural(part.asked, 'question')}
                  </span>
                  <b>
                    {formatScore(part.points)} / {formatOutOf(part.outOf)}
                  </b>
                </div>
                <div class="split-bar__track">
                  <div class="split-bar__fill" style={{ width: `${pct(part.correct, part.asked)}%` }} />
                </div>
              </div>
            ))}
          <div class="score-hero__actions">
            <button class="btn btn--on-gradient btn--sm" type="button" onClick={onNew}>
              New exam
            </button>
            <a class="btn btn--on-gradient-outline btn--sm" href={practiceUrl({ only: 'wrong' })}>
              Practice my wrong answers
            </a>
          </div>
        </div>
      </section>
      <div class="results-grid">
        <section aria-labelledby="bd-title">
          <h2 class="section-title" id="bd-title">
            By set, weakest first
          </h2>
          <table class="breakdown">
            <thead>
              <tr>
                <th scope="col">Set</th>
                <th scope="col">Correct</th>
                <th scope="col" style={{ width: '30%' }}>
                  Share
                </th>
                <th scope="col">
                  <span class="sr-only">Links</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {entry.perSet.map((row) => {
                const p = pct(row.correct, row.asked);
                const slug = sessionSlugs[row.set];
                return (
                  <tr key={row.set}>
                    <td class="breakdown__set">
                      {setLabel(row.set)}
                      <small>{setTitle(row.set)}</small>
                    </td>
                    <td class="breakdown__ratio">
                      {row.correct} / {row.asked}
                    </td>
                    <td class="breakdown__meter">
                      <div class="meter" role="img" aria-label={`${p}% correct`}>
                        <div class={`meter__fill meter__fill--${level(p)}`} style={{ width: `${p}%` }} />
                      </div>
                    </td>
                    <td class="breakdown__links">
                      {slug && <a href={`/sessions/${slug}/`}>Summary</a>}
                      <a href={practiceUrl({ set: row.set, only: 'wrong' })}>Practice wrong ones</a>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>
        <section aria-labelledby="rv-title">
          <div class="review-head">
            <h2 class="section-title review-head__title" id="rv-title">
              Review
            </h2>
            <div class="segmented" role="group" aria-label="Show">
              <button type="button" aria-pressed={!wrongOnly} onClick={() => setWrongOnly(false)}>
                All {reviewIds.length}
              </button>
              <button type="button" aria-pressed={wrongOnly} onClick={() => setWrongOnly(true)}>
                Wrong or blank, {wrongIds.length}
              </button>
            </div>
          </div>
          {shown.length === 0 ? (
            <p class="muted">Nothing to review here: every answer was right.</p>
          ) : (
            <ol class="q-list">
              {shown.map((id) => {
                const q = byId.get(id)!;
                return (
                  <QuestionCard
                    key={id}
                    q={q}
                    label={`${setPrefix(q.set)} · Q${numbers.get(id)}`}
                    reportHref={reportUrl(repoUrl, q)}
                    headingLevel={3}
                    mode={{ kind: 'review', chosen: entry.answers[id], changed: changed.has(id) }}
                  />
                );
              })}
            </ol>
          )}
        </section>
      </div>
    </div>
  );
}
