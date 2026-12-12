import { describe, expect, it } from 'vitest';
import { renderMarkdown } from '../../src/lib/content/renderMarkdown';
import { routeForCourseLink } from '../../src/lib/markdown/rewrite-links';
import { courseFiles, renderCourseFile } from './renderCourse';

describe('question pipeline', () => {
  it('drops raw HTML instead of rendering it', () => {
    const { html } = renderMarkdown('a <script>alert(1)</script> <b>b</b>');
    expect(html).not.toMatch(/<script|<b>/);
  });

  it('renders math at build time and unwraps inline fields', () => {
    const { html, mathErrors } = renderMarkdown('Where $Z(x)$ goes', { inline: true });
    expect(mathErrors).toEqual([]);
    expect(html.startsWith('Where <span class="katex">')).toBe(true);
    expect(html).not.toContain('<p>');
  });

  it('does not apply smart punctuation', () => {
    expect(renderMarkdown('"a" -- b', { inline: true }).html).toBe('"a" -- b');
  });

  it('renders $$...$$ in display mode, as a block on its own line', () => {
    const block = renderMarkdown('Before.\n\n$$a+b$$\n\nAfter $$c$$ here.').html;
    expect(block).toMatch(/<p>Before\.<\/p>\n<span class="katex-display">/);
    expect(block).toMatch(/<p>After <span class="katex-display">/);
  });

  it('drops href and src values that are not http(s) even past the validator', () => {
    const { html } = renderMarkdown('[a](javascript:alert(1)) [b](https://ok.example/) ![c](data:image/png;base64,x) [d](vbscript:x)');
    expect(html).toContain('href="https://ok.example/"');
    expect(html).not.toMatch(/javascript:|vbscript:|data:image/);
    expect(html).toContain('<a>a</a>');
  });

  it('reports KaTeX commands it refused to trust, per render', () => {
    expect(renderMarkdown('$\\href{https://e.com}{x}$').untrustedCommands).toEqual(['\\href']);
    expect(renderMarkdown('$\\url{https://e.com}$ and $\\includegraphics{a.png}$').untrustedCommands).toEqual(['\\url', '\\includegraphics']);
    expect(renderMarkdown('$x^2$').untrustedCommands).toEqual([]);
  });

  it('reports KaTeX parse errors', () => {
    expect(renderMarkdown('$\\frac{a$').mathErrors).toHaveLength(1);
  });
});

describe('summaries and cheat sheets', () => {
  it.each(courseFiles('summaries'))('%s: no preamble, callouts classed, math renders', async (file) => {
    const { html, headings } = await renderCourseFile(file);
    expect(html).not.toContain('<h1');
    expect(headings[0]).toMatchObject({ depth: 2, slug: 'overview', text: 'Overview' });
    expect(html).not.toMatch(/materials\/|Materials used/);
    expect(html).not.toContain('katex-error');
    expect(html).not.toContain('\u2014');
    const beyond = (html.match(/<blockquote class="callout callout-beyond" aria-label="Beyond the course">/g) ?? []).length;
    expect(beyond).toBeGreaterThan(0);
    expect(beyond).toBe((html.match(/<strong>Beyond the course\.<\/strong>/g) ?? []).length);
    expect(html).not.toMatch(/<table(?![^]*?<\/table>\s*<\/div>)/);
  });

  it.each(courseFiles('cheatsheets'))('%s: H1 dropped, intro kept, no private paths', async (file) => {
    const { html } = await renderCourseFile(file);
    expect(html).not.toContain('<h1');
    expect(html.trimStart().startsWith('<p>')).toBe(true);
    expect(html).not.toContain('materials/');
    expect(html).not.toContain('katex-error');
    expect(html).not.toMatch(/href="[^"]*\.md/);
  });

  it('fails on raw HTML, including comments, but not on tokens in code', async () => {
    await expect(renderCourseFile('summaries/99-x.md', '## Overview\n\nSee <b>this</b>.\n')).rejects.toThrow(
      /summaries\/99-x\.md:3 raw HTML "<b>"[^]*put tokens like <eos> in backticks/,
    );
    await expect(renderCourseFile('summaries/99-x.md', '## Overview\n\n<!-- note -->\n')).rejects.toThrow(/raw HTML "<!-- note -->"/);
    await expect(renderCourseFile('summaries/99-x.md', '## Overview\n\nThe `<eos>` token.\n\n```\n<tool_call|>\n```\n')).resolves.toBeTruthy();
  });

  it('links cheat sheets to their summary page', async () => {
    const { html } = await renderCourseFile('cheatsheets/02-transformers.md');
    expect(html).toContain('href="/sessions/02-transformers/"');
  });

  it('wraps display math and tables in scroll containers', async () => {
    const { html } = await renderCourseFile('summaries/02-transformers.md');
    expect(html).toContain('<span class="math-scroll" tabindex="0" role="region" aria-label="Equation"><span class="katex-display">');
    expect(html).toContain('<div class="table-scroll" tabindex="0" role="region" aria-label="Table"><table>');
  });
});

describe('link rewriting', () => {
  it.each([
    ['../summaries/02-transformers.md', '/x/cheatsheets/02-transformers.md', '/sessions/02-transformers/'],
    ['03-pretraining-and-scaling-laws.md#scaling-laws', '/x/summaries/01.md', '/sessions/03-pretraining-and-scaling-laws/#scaling-laws'],
    ['../cheatsheets/05-inference.md', '/x/summaries/01.md', '/sessions/05-inference/cheatsheet/'],
    ['https://example.com/a.md', '/x/summaries/01.md', undefined],
  ])('%s from %s', (href, from, route) => {
    expect(routeForCourseLink(href, from)).toBe(route);
  });
});
