import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import { compareSets, type QuizSet, type SetId } from '../lib/content/types';
import {
  DEFAULT_FILTERS,
  type OnlyFilter,
  type PracticeFilters,
  filterQuestions,
  parseFilterParams,
  progressStats,
  serializeFilterParams,
} from '../lib/quiz/filters';
import { MAX_PRACTICE_SEED, parsePracticeSeed, rollPracticeSeed } from '../lib/quiz/prng';
import { numberInSet, parseSetParam, setLabel, setPrefix } from '../lib/quiz/sets';
import { KEYS, type Progress, QuizStore, recordAnswer, recordReveal } from '../lib/quiz/storage';
import { ConfirmDialog } from './ConfirmDialog';
import { QuestionCard } from './QuestionCard';
import { IconArrowLeft, IconArrowRight, IconDice, IconGithub, IconSearch } from './icons';
import { plural, practiceUrl, reportUrl, suggestUrl } from './links';
import { useQuestions } from './useQuestions';
import './quiz.css';

const PAGE_SIZE = 20;

interface Props {
  sets: QuizSet[];
  repoUrl: string;
}

function filtersFromPrefs(raw: unknown): Partial<PracticeFilters> {
  if (typeof raw !== 'object' || raw === null) return {};
  const p = raw as Record<string, unknown>;
  const out: Partial<PracticeFilters> = {};
  if (Array.isArray(p.sets)) out.sets = p.sets.map((s) => parseSetParam(String(s))).filter((s): s is SetId => s !== null);
  if (typeof p.query === 'string') out.query = p.query;
  if (p.only === 'wrong' || p.only === 'unseen' || p.only === 'all') out.only = p.only;
  if (typeof p.official === 'boolean') out.official = p.official;
  if (typeof p.shuffle === 'boolean') out.shuffle = p.shuffle;
  const seed = parsePracticeSeed(String(p.seed ?? ''));
  if (seed !== null) out.seed = seed;
  return out;
}

export default function PracticeApp({ sets, repoUrl }: Props) {
  const data = useQuestions();
  const storeRef = useRef<QuizStore | null>(null);
  const [filters, setFilters] = useState<PracticeFilters>(DEFAULT_FILTERS);
  const [restored, setRestored] = useState(false);
  const [progress, setProgress] = useState<Progress>({});
  /** Progress as of the last filter change, so answering a card does not make it vanish under "Only unseen". */
  const [snapshot, setSnapshot] = useState<Progress>({});
  const [page, setPage] = useState(1);
  const [persistent, setPersistent] = useState(true);
  const [confirmReset, setConfirmReset] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const listTop = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);

  const questions = data.status === 'ready' ? data.payload.questions : null;

  useEffect(() => {
    const store = new QuizStore();
    storeRef.current = store;
    setPersistent(store.persistent);
    const fromUrl = parseFilterParams(new URLSearchParams(location.search));
    const fromPrefs = filtersFromPrefs(store.loadPrefs().practice);
    const seed = fromUrl?.seed ?? fromPrefs.seed ?? rollPracticeSeed();
    const typed = searchRef.current?.value ?? '';
    setFilters({ ...DEFAULT_FILTERS, ...(fromUrl ?? fromPrefs), ...(typed ? { query: typed } : {}), seed });
    setRestored(true);
    if (matchMedia('(min-width: 1000px)').matches) setMoreOpen(true);
    const onStorage = (e: StorageEvent) => {
      if (e.key === KEYS.progress || e.key === null) setProgress(store.loadProgress(questionsRef.current ?? undefined));
    };
    addEventListener('storage', onStorage);
    return () => removeEventListener('storage', onStorage);
  }, []);

  const questionsRef = useRef(questions);
  questionsRef.current = questions;

  useEffect(() => {
    if (!questions || !storeRef.current) return;
    const p = storeRef.current.loadProgress(questions);
    setProgress(p);
    setSnapshot(p);
  }, [questions]);

  useEffect(() => {
    if (!restored || !storeRef.current) return;
    const qs = serializeFilterParams(filters);
    history.replaceState(history.state, '', `${location.pathname}${qs ? `?${qs}` : ''}${location.hash}`);
    storeRef.current.updatePrefs({ practice: { ...filters } });
  }, [filters, restored]);

  const update = (patch: Partial<PracticeFilters>) => {
    setFilters((f) => ({ ...f, ...patch }));
    setSnapshot(progress);
    setPage(1);
  };

  const toggleSet = (id: SetId) =>
    update({ sets: filters.sets.includes(id) ? filters.sets.filter((s) => s !== id) : [...filters.sets, id].sort(compareSets) });

  const setOnly = (only: OnlyFilter, on: boolean) => update({ only: on ? only : 'all' });

  const numbers = useMemo(() => (questions ? numberInSet(questions) : new Map<string, number>()), [questions]);
  const matching = useMemo(
    () => (questions ? filterQuestions(questions, filters, snapshot) : []),
    [questions, filters, snapshot],
  );
  const inScope = useMemo(
    () => filterQuestions(questions ?? [], { ...DEFAULT_FILTERS, sets: filters.sets, official: filters.official }, {}),
    [questions, filters.sets, filters.official],
  );
  const countOf = (s: QuizSet) => (filters.official && questions ? questions.filter((q) => q.set === s.id && q.official).length : s.count);
  const stats = progressStats(inScope, progress);
  const pages = Math.max(1, Math.ceil(matching.length / PAGE_SIZE));
  const current = Math.min(page, pages);
  const shown = matching.slice((current - 1) * PAGE_SIZE, current * PAGE_SIZE);

  const save = (fn: (p: Progress) => Progress) => {
    const store = storeRef.current;
    if (!store) return;
    setProgress(store.updateProgress(fn));
    setPersistent(store.persistent);
  };

  const goTo = (p: number) => {
    setPage(p);
    listTop.current?.scrollIntoView({ block: 'start' });
    listTop.current?.focus({ preventScroll: true });
  };

  const scopeLabel =
    filters.sets.length === 0
      ? 'Progress, all sets'
      : filters.sets.length === 1
        ? `${setPrefix(filters.sets[0])} progress`
        : `Progress, ${filters.sets.length} sets`;
  const statsLabel = filters.official ? `${scopeLabel}, official only` : scopeLabel;

  const describe: string[] = [];
  if (filters.sets.length > 0) describe.push(`${filters.sets.length === 1 ? 'set' : 'sets'} ${filters.sets.map(setLabel).join(', ')}`);
  if (filters.query.trim()) describe.push(`"${filters.query.trim()}"`);
  if (filters.official) describe.push('only official');
  if (filters.only === 'wrong') describe.push('only wrong');
  if (filters.only === 'unseen') describe.push('only unseen');

  const singleSet = filters.sets.length === 1 ? sets.find((s) => s.id === filters.sets[0]) : undefined;

  return (
    <div class="practice-layout">
      <aside class="filter-bar" aria-label="Filters" aria-busy={!restored}>
        <fieldset class="filter-group">
          <legend>Sets</legend>
          <div class="chip-row chip-row--scroll">
            {sets.map((s) =>
              // Before hydration a chip is a plain link, so a click still selects the set.
              !restored ? (
                <a key={s.id} class="chip" href={practiceUrl({ set: s.id })} title={s.title}>
                  {setLabel(s.id)}
                  <span class="chip__count">{s.count}</span>
                </a>
              ) : (
              <button
                key={s.id}
                class="chip"
                type="button"
                aria-pressed={filters.sets.includes(s.id)}
                title={s.title}
                onClick={() => toggleSet(s.id)}
              >
                {setLabel(s.id)}
                <span class="chip__count">{countOf(s)}</span>
              </button>
              ),
            )}
          </div>
        </fieldset>
        <div class="filter-group">
          <label class="filter-label" for="q-search">
            Search
          </label>
          <form class="search" action="/practice/" method="get" role="search" onSubmit={(e) => e.preventDefault()}>
            <IconSearch />
            <input
              ref={searchRef}
              class="input"
              id="q-search"
              name="q"
              type="search"
              placeholder="Topic or words in the question"
              value={filters.query}
              onInput={(e) => update({ query: e.currentTarget.value })}
            />
          </form>
        </div>
        <details class="filter-more" open={moreOpen} onToggle={(e) => setMoreOpen(e.currentTarget.open)}>
          <summary>
            <span>Options and progress</span>
            <span class="muted">
              {filters.official ? 'Official · ' : ''}
              {filters.shuffle ? 'Shuffle on · ' : ''}
              {stats.answered}/{stats.total} answered
            </span>
          </summary>
          <div class="filter-more__body">
            <div class="filter-group">
              <label class="switch">
                Only official
                <input type="checkbox" disabled={!restored} checked={filters.official} onChange={(e) => update({ official: e.currentTarget.checked })} />
              </label>
              <label class="switch">
                Only wrong
                <input type="checkbox" disabled={!restored} checked={filters.only === 'wrong'} onChange={(e) => setOnly('wrong', e.currentTarget.checked)} />
              </label>
              <label class="switch">
                Only unseen
                <input type="checkbox" disabled={!restored} checked={filters.only === 'unseen'} onChange={(e) => setOnly('unseen', e.currentTarget.checked)} />
              </label>
              <label class="switch">
                Shuffle
                <input type="checkbox" disabled={!restored} checked={filters.shuffle} onChange={(e) => update({ shuffle: e.currentTarget.checked })} />
              </label>
            </div>
            <div class="filter-group">
              <span class="filter-label">{statsLabel}</span>
              <div class="stats">
                <div class="stat">
                  <div class="stat__value">
                    {stats.answered}
                    <span class="stat__of">/{stats.total}</span>
                  </div>
                  <div class="stat__label">Answered</div>
                </div>
                <div class="stat stat--ok">
                  <div class="stat__value">{stats.right}</div>
                  <div class="stat__label">Right</div>
                </div>
                <div class="stat stat--bad">
                  <div class="stat__value">{stats.missed}</div>
                  <div class="stat__label">Missed</div>
                </div>
              </div>
            </div>
            <div class="filter-actions">
              <button class="link-btn link-btn--danger" type="button" disabled={!restored} onClick={() => setConfirmReset(true)}>
                Reset progress
              </button>
            </div>
            {!persistent && (
              <p class="form-row__hint">This browser does not let the site save data, so progress is lost when you leave.</p>
            )}
          </div>
        </details>
      </aside>
      <section aria-label="Questions">
        <div class="results-bar" ref={listTop} tabIndex={-1}>
          <span role="status">
            {questions ? (
              <>
                <strong>{plural(matching.length, 'question')}</strong> match
                {describe.length > 0 ? ` · ${describe.join(', ')}` : ''}
                {pages > 1 ? ` · page ${current} of ${pages}` : ''}
              </>
            ) : data.status === 'error' ? (
              'Could not load the questions.'
            ) : (
              'Loading questions…'
            )}
          </span>
          <div class="results-bar__actions">
            <button
              class="chip dice-btn"
              type="button"
              disabled={!restored}
              onClick={() => update({ shuffle: true, seed: rollPracticeSeed(filters.seed) })}
            >
              <span key={filters.seed} class={filters.shuffle ? 'dice dice--rolled' : 'dice'}>
                <IconDice />
              </span>
              {filters.shuffle ? 'Reshuffle' : 'Shuffle'}
            </button>
            {filters.shuffle && (
              <label class="seed" title="The same seed always gives the same order">
                Seed
                <input
                  class="input"
                  type="number"
                  inputMode="numeric"
                  min={1}
                  max={MAX_PRACTICE_SEED}
                  value={filters.seed}
                  onChange={(e) => {
                    const seed = parsePracticeSeed(e.currentTarget.value);
                    if (seed === null) e.currentTarget.value = String(filters.seed);
                    else if (seed !== filters.seed) update({ seed });
                  }}
                />
              </label>
            )}
            <a href={suggestUrl(repoUrl)} target="_blank" rel="noopener">
              <IconGithub /> Suggest a question
            </a>
          </div>
        </div>
        {singleSet?.descriptionHtml && (
          <div class="notice notice--info set-note" dangerouslySetInnerHTML={{ __html: singleSet.descriptionHtml }} />
        )}
        {data.status === 'error' && (
          <div class="notice">
            <span>
              The question bank did not load. Check your connection and{' '}
              <button class="link-btn" type="button" onClick={() => location.reload()}>
                reload the page
              </button>
              .
            </span>
          </div>
        )}
        {questions && matching.length === 0 && (
          <div class="panel empty-state">
            <p class="panel__title">No questions match</p>
            <p>
              {filters.only === 'wrong' && inScope.length > 0
                ? 'Nothing answered wrong in this selection yet.'
                : filters.only === 'unseen' && inScope.length > 0
                  ? 'You have seen every question in this selection.'
                  : filters.official && inScope.length === 0
                    ? 'There are no official questions in this selection.'
                    : 'Try other words or fewer filters.'}
            </p>
            <button class="btn btn--outline" type="button" onClick={() => update({ sets: [], query: '', only: 'all', official: false })}>
              Reset filters
            </button>
          </div>
        )}
        {!questions && data.status === 'loading' && <div class="q-skeleton" aria-hidden="true" />}
        <ol class="q-list">
          {shown.map((q) => (
            <QuestionCard
              key={q.id}
              q={q}
              label={`${setPrefix(q.set)} · Q${numbers.get(q.id)}`}
              reportHref={reportUrl(repoUrl, q)}
              mode={{
                kind: 'practice',
                entry: progress[q.id],
                onCheck: (choice) => save((p) => recordAnswer(p, q, choice)),
                onReveal: () => save((p) => recordReveal(p, q)),
              }}
            />
          ))}
        </ol>
        {pages > 1 && (
          <nav class="pager" aria-label="Pages">
            <button class="btn btn--outline btn--sm" type="button" disabled={current <= 1} onClick={() => goTo(current - 1)}>
              <IconArrowLeft /> Previous
            </button>
            <span>
              Page {current} of {pages}
            </span>
            <button class="btn btn--outline btn--sm" type="button" disabled={current >= pages} onClick={() => goTo(current + 1)}>
              Next <IconArrowRight />
            </button>
          </nav>
        )}
      </section>
      <ConfirmDialog
        open={confirmReset}
        title="Reset your practice progress?"
        confirmLabel="Reset progress"
        onCancel={() => setConfirmReset(false)}
        onConfirm={() => {
          storeRef.current?.resetProgress();
          setProgress({});
          setSnapshot({});
          setConfirmReset(false);
        }}
      >
        <p>This clears every answer saved in this browser, for all sets. Exam history is kept.</p>
      </ConfirmDialog>
    </div>
  );
}
