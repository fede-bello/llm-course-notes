import { describe, expect, it } from 'vitest';
import { compareIds, idsOf, parseRetired, QUIZ_FILE } from '../../scripts/check-id-stability';

const file = (qs: [string, string][]) =>
  `set: "04"\ntitle: T\nquestions:\n${qs.map(([id, status]) => `  - id: ${id}\n    status: ${status}\n`).join('')}`;

describe('published id stability', () => {
  const base = idsOf('course/quiz/04.yaml', file([['04-a', 'published'], ['04-b', 'published'], ['04-c', 'proposed']]));

  it('passes when every published id is still published', () => {
    const current = idsOf('course/quiz/04.yaml', file([['04-a', 'published'], ['04-b', 'published'], ['04-d', 'proposed']]));
    expect(compareIds(base, current, new Set())).toEqual([]);
  });

  it('fails on a removed, renamed or unpublished id and explains how to retire one', () => {
    const current = idsOf('course/quiz/04.yaml', file([['04-a-renamed', 'published'], ['04-b', 'proposed']]));
    const errors = compareIds(base, current, new Set());
    expect(errors.slice(0, 2)).toEqual([
      'course/quiz/04.yaml: published id "04-a" was removed or renamed',
      'course/quiz/04.yaml: published id "04-b" is no longer published (status proposed)',
    ]);
    expect(errors[2]).toMatch(/edit it in place and keep its id.*retired-question-ids\.txt/);
  });

  it('covers the set files and official.yaml', () => {
    const names = ['04-post-training.yaml', '10-x.yaml', 'official.yaml', 'README.md', 'schema.json', 'official-old.yaml'];
    expect(names.filter((f) => QUIZ_FILE.test(f))).toEqual(['04-post-training.yaml', '10-x.yaml', 'official.yaml']);
  });

  it('accepts a retired id and refuses to reuse one', () => {
    const retired = parseRetired('# comment\n04-a  # duplicate of 04-b\n\n');
    expect([...retired]).toEqual(['04-a']);
    expect(compareIds(base, idsOf('x', file([['04-b', 'published']])), retired)).toEqual([]);
    expect(compareIds(base, idsOf('x', file([['04-a', 'published'], ['04-b', 'published']])), retired)[0]).toBe(
      'x: id "04-a" is retired and cannot be used again; pick a new id',
    );
  });
});
