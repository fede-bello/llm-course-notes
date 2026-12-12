import { describe, expect, it } from 'vitest';
import { reportUrl } from '../../src/islands/links';

describe('report link', () => {
  it('prefills the title and body with the question id, set and topic', () => {
    const url = new URL(reportUrl('https://github.com/o/r', { id: '04-dpo-beta', set: '04', topicText: 'DPO beta' }));
    expect(url.pathname).toBe('/o/r/issues/new');
    expect(url.searchParams.get('title')).toBe('Problem with question 04-dpo-beta');
    const body = url.searchParams.get('body')!;
    expect(body).toContain('Question id: `04-dpo-beta` (set 04, topic: DPO beta)');
    expect(body).toContain('What is wrong');
  });
});
