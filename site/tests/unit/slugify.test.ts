import { describe, expect, it } from 'vitest';
import { questionId, slugify } from '../../src/lib/content/slugify';

describe('slugify', () => {
  it.each([
    ['μP recipe', 'mup-recipe'],
    ['τ-bench', 'tau-bench'],
    ['`<CLS>` versus `<extract>`', 'cls-versus-extract'],
    ['pass@k vs pass^k', 'pass-k-vs-pass-k'],
    ['Where $Z(x)$ goes', 'where-z-x-goes'],
    ['Nathanaël’s notes', 'nathanael-s-notes'],
  ])('%s -> %s', (topic, slug) => {
    expect(slugify(topic)).toBe(slug);
  });

  it('trims on a word boundary', () => {
    expect(slugify('alpha beta gamma delta', 13)).toBe('alpha-beta');
  });

  it('builds ids of at most 60 characters with a numeric suffix on collisions', () => {
    const taken = new Set<string>();
    const a = questionId('07', 'Context engineering', taken);
    taken.add(a);
    expect(a).toBe('07-context-engineering');
    expect(questionId('07', 'Context engineering', taken)).toBe('07-context-engineering-2');
    const long = questionId('09', 'word '.repeat(30), new Set());
    expect(long.length).toBeLessThanOrEqual(60);
    expect(long).toMatch(/^09-word(-word)*$/);
  });
});
