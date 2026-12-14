import fs from 'node:fs';
import { describe, expect, it } from 'vitest';
import { reportUrl } from '../../src/islands/links';
import { COURSE_DIR } from '../../src/lib/content/paths';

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

describe('redirects', () => {
  const { redirects } = JSON.parse(fs.readFileSync(new URL('../../vercel.json', import.meta.url), 'utf8')) as { redirects: { source: string; destination: string }[] };

  // Vercel matches the source strictly: "/x/:path*" misses "/x/", the form our own links had.
  it.each(['', '/', '/cheatsheet', '/cheatsheet/'])('sends the old session 8 URL to the new page (%j)', (end) => {
    const hit = redirects.find((r) => new RegExp(`^${r.source}$`).test(`/sessions/08-advanced-topics${end}`));
    const slug = /^\/sessions\/([^/]+)\/$/.exec(hit?.destination ?? '')?.[1];
    expect(fs.existsSync(`${COURSE_DIR}/summaries/${slug}.md`)).toBe(true);
  });
});
