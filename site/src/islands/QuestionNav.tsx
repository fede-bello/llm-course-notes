interface Props {
  ids: string[];
  answered: Set<string>;
  flagged: Set<string>;
  /** Removed or edited by a deploy during the exam: not scored. */
  stale?: Set<string>;
  current: number;
  onGo: (index: number) => void;
  onSubmit: () => void;
  as?: 'nav' | 'div';
  headingId?: string;
}

export function QuestionNav({ ids, answered, flagged, stale, current, onGo, onSubmit, as = 'nav', headingId }: Props) {
  const Tag = as;
  const count = ids.filter((id) => answered.has(id)).length;
  return (
    <Tag class="q-nav" aria-label={as === 'nav' ? 'Questions' : undefined}>
      <p class="q-nav__title" id={headingId}>
        <span>Questions</span>
        <span class="muted">
          {count} of {ids.length} answered
        </span>
      </p>
      <ol class="q-nav__grid">
        {ids.map((id, i) => {
          const a = answered.has(id);
          const f = flagged.has(id);
          const gone = stale?.has(id) ?? false;
          const cls = `q-nav__cell${gone ? ' q-nav__cell--stale' : a ? ' q-nav__cell--answered' : ''}${f ? ' q-nav__cell--flagged' : ''}${i === current ? ' q-nav__cell--current' : ''}`;
          return (
            <li key={id}>
              <button
                class={cls}
                type="button"
                aria-current={i === current ? 'step' : undefined}
                aria-label={`Question ${i + 1}, ${gone ? 'removed or changed, not scored' : a ? 'answered' : 'not answered'}${f ? ', flagged' : ''}`}
                onClick={() => onGo(i)}
              >
                {i + 1}
              </button>
            </li>
          );
        })}
      </ol>
      <div class="q-nav__legend">
        <span>
          <i class="is-answered" />
          Answered
        </span>
        <span>
          <i class="is-flagged" />
          Flagged for review
        </span>
        <span>
          <i class="is-current" />
          Current
        </span>
        {stale && ids.some((id) => stale.has(id)) && (
          <span>
            <i class="is-stale" />
            Removed or changed, not scored
          </span>
        )}
      </div>
      <button class="btn btn--primary" type="button" onClick={onSubmit}>
        Submit exam
      </button>
    </Tag>
  );
}
