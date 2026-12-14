import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { checkAgainst, htmlIds, indexLocal, localName } from '../../scripts/check-refs';
import { checkMaterials } from '../../scripts/validate-questions';
import { COURSE_DIR, SESSIONS_FILE } from '../../src/lib/content/paths';
import { citableIds, loadMaterials, refLink } from '../../src/lib/content/refs';
import type { RefSource } from '../../src/lib/content/schema';
import { renderSource, resolveSource, summaryHeadings, type SummaryPage } from '../../src/lib/content/sourceLinks';
import { courseFiles, renderCourseFile } from './renderCourse';

const materials = loadMaterials();
const link = (ref: RefSource) => refLink(ref, materials.get(ref.material)!);
const SITE = 'https://nathanael-fijalkow.github.io/LLM-Course';

describe('materials', () => {
  it('lists the ids questions may cite', () => {
    expect(citableIds(materials)).toEqual([
      '01-slides', '02-perspectives', '02-slides', '02-notes', '02-notebook', '03-slides-1', '03-slides-2', '04-slides', '04-notes',
      '04-notebook', '05-slides', '06-slides', '06-notes', '06-notebook', '07-slides', '08-slides', '08-statement',
    ]);
  });

  it('reports a duplicate id', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'materials-'));
    const file = path.join(dir, 'homework.yaml');
    fs.writeFileSync(file, '- { id: 01-slides, kind: statement, label: X, url: null }\n');
    const errors = checkMaterials(SESSIONS_FILE, file);
    expect(errors).toHaveLength(1);
    expect(errors[0]).toMatch(/homework\.yaml:1 duplicate material id "01-slides", already used at course\/sessions\.yaml:\d+$/);
    fs.writeFileSync(file, '- { id: 08-x, kind: statement, label: X, url: null, cite: label }\n');
    expect(checkMaterials(SESSIONS_FILE, file)[0]).toContain('cite and name go together');
    fs.rmSync(dir, { recursive: true });
  });
});

describe('ref links', () => {
  it('opens a PDF at the first page', () => {
    expect(link({ material: '01-slides', pages: '22' })).toEqual({ text: 'Lecture 1 slides, p.\u00a022', href: `${SITE}/david/lecture01.pdf#page=22` });
    expect(link({ material: '03-slides-1', pages: '40-42' })).toEqual({
      text: 'Lecture 3 slides, part 1, pp.\u00a040-42',
      href: `${SITE}/david/lecture03_part1.pdf#page=40`,
    });
  });

  it('opens reveal.js slides at #/id and notes at #id', () => {
    expect(link({ material: '04-slides', anchor: 'the-dpo-loss', label: 'The DPO loss' })).toEqual({
      text: 'Lecture 4 slides: The DPO loss',
      href: `${SITE}/slides/05_post_training.html#/the-dpo-loss`,
    });
    expect(link({ material: '04-notes', anchor: 'kto', label: 'KTO' }).href).toBe(`${SITE}/notes/05_post_training.html#kto`);
  });

  it('links a notebook without a fragment', () => {
    expect(link({ material: '02-notebook', label: 'MiniGPT' })).toEqual({
      text: 'Lecture 2 notebook: MiniGPT',
      href: `${SITE}/notebooks/01_transformers_101.ipynb`,
    });
  });

  it('is plain text without a URL, and a link as soon as there is one', () => {
    const ref = { material: '08-statement', label: 'Part 2, The model' };
    expect(link(ref)).toEqual({ text: 'HW2 statement: Part 2, The model' });
    expect(refLink(ref, { ...materials.get('08-statement')!, url: 'https://e.com/hw2.pdf' }).href).toBe('https://e.com/hw2.pdf');
  });

  it('links the slides of sessions 7 and 8', () => {
    expect(link({ material: '07-slides', pages: '9' })).toEqual({ text: 'Lecture 7 slides, p.\u00a09', href: `${SITE}/david/lecture07_Agents.pdf#page=9` });
    expect(link({ material: '08-slides', anchor: 'the-logit-lens', label: 'The logit lens' })).toEqual({
      text: 'Lecture 8 slides: The logit lens',
      href: `${SITE}/slides/09_mech_interp.html#/the-logit-lens`,
    });
  });
});

describe('source links', () => {
  const page: SummaryPage = {
    slug: '01-x',
    headings: [
      { depth: 2, text: '1. NLP before LLMs', slug: 'one' },
      { depth: 3, text: '1.5 Word2Vec: pre-training the embeddings (slides p. 22 to 26)', slug: 'w2v' },
      { depth: 3, text: '1.6 Transfer learning', slug: 'transfer' },
      { depth: 2, text: '5. Verifiable rewards', slug: 'five' },
      { depth: 3, text: 'DeepSeek R1', slug: 'r1' },
      { depth: 3, text: 'The 6ND rule', slug: '6nd' },
      { depth: 2, text: 'Key takeaways', slug: 'key' },
    ],
  };
  const href = (s: string) => resolveSource(s, (n) => (n === '01' ? page : undefined)).href;

  it.each([
    ['Summary 01, section 1.5 (Word2Vec)', '/sessions/01-x/#w2v'],
    ['Summary 01, section 5 (Verifiable rewards)', '/sessions/01-x/#five'],
    ['Summary 01, section 5 (DeepSeek R1)', '/sessions/01-x/#r1'],
    ['Summary 01, section 5 (The $6ND$ rule)', '/sessions/01-x/#6nd'],
    ['Summary 01, section 5, DeepSeek R1', '/sessions/01-x/#r1'],
    ['Summary 01, section 5 (a title we do not have)', '/sessions/01-x/#five'],
    ['Summary 01, sections 1.5 and 1.6', '/sessions/01-x/#w2v'],
    ['Summary 01, section 1 (Transfer learning; Word2Vec)', '/sessions/01-x/#transfer'],
    ['Summary 01, section 5 (DeepSeek R1, AIME)', '/sessions/01-x/#r1'],
    ['Summary 01, Key takeaways', '/sessions/01-x/#key'],
    ['Summary 01', '/sessions/01-x/'],
    ['Summary 01, something else', '/sessions/01-x/'],
    ['HW2 statement, Part 2', undefined],
  ])('%s', (source, expected) => {
    expect(href(source)).toBe(expected);
  });

  it('links each section of a list and keeps the rest as text', () => {
    const { html, errors } = renderSource('Summary 01, section 1.5 (Word2Vec; more); HW2 statement, Part 2', () => page);
    expect(errors).toEqual([]);
    expect(html).toMatch(/^<a href="\/sessions\/01-x\/#w2v" target="_blank" rel="noopener">Summary 01, section 1\.5 \(Word2Vec; more\)<span class="sr-only">.*<\/span><\/a>; HW2 statement, Part 2$/);
  });

  it('links both sections of "section 1.5 (...) and section 5 (...)"', () => {
    const { html } = renderSource('Summary 01, section 1.5 (Word2Vec) and section 5 (DeepSeek R1)', () => page);
    expect([...html.matchAll(/href="([^"]+)"/g)].map((m) => m[1])).toEqual(['/sessions/01-x/#w2v', '/sessions/01-x/#r1']);
    expect(html).toContain('</a> and <a ');
  });

  it('computes the same heading ids as the site', async () => {
    for (const file of courseFiles('summaries')) {
      const { headings } = await renderCourseFile(file);
      expect(summaryHeadings(path.join(COURSE_DIR, file)).map((h) => h.slug), file).toEqual(headings.map((h) => h.slug));
    }
  });
});

describe('check-refs', () => {
  it('names local files like fetch_materials.sh', () => {
    const name = (id: string) => localName(materials.get(id)!);
    expect(name('01-slides')).toBe('lecture01.pdf');
    expect(name('04-slides')).toBe('05_post_training_slides.html');
    expect(name('04-notes')).toBe('05_post_training_notes.html');
    expect(name('04-notebook')).toBe('05_post_training.ipynb');
    expect(name('07-slides')).toBe('lecture07_agents.pdf');
    expect(name('08-slides')).toBe('09_mech_interp_slides.html');
    expect(name('08-statement')).toBeUndefined();
  });

  it('refuses a folder with two copies of a material', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'local-'));
    const put = (f: string) => {
      fs.mkdirSync(path.dirname(path.join(dir, f)), { recursive: true });
      fs.writeFileSync(path.join(dir, f), '');
    };
    for (const f of ['01/lecture01.pdf', '01/notes.txt', '02/notes.txt']) put(f);
    expect([...indexLocal(dir, materials.values())]).toEqual([['lecture01.pdf', path.join(dir, '01/lecture01.pdf')]]);
    put('_old/lecture01.pdf');
    expect(() => indexLocal(dir, materials.values())).toThrow(/more than one copy[\s\S]*01\/lecture01\.pdf[\s\S]*_old\/lecture01\.pdf/);
    fs.rmSync(dir, { recursive: true });
  });

  it('finds ids, only of sections in slides', () => {
    const html = '<section id="a" class="x"><h2 id="b">B</h2></section><section class="y" id="c&amp;d"><p data-id="no">';
    expect([...htmlIds(html, 'slide')]).toEqual(['a', 'c&d']);
    expect([...htmlIds(html, 'section')]).toEqual(['a', 'b', 'c&d']);
  });

  it('checks pages, anchors and notebook sections', () => {
    const pdf = { material: '01-slides', pages: '77-79' };
    expect(checkAgainst(pdf, { pages: 79 })).toEqual({});
    expect(checkAgainst(pdf, { pages: 78 }).error).toBe('01-slides has 78 pages, the ref says 77-79');
    const slide = { material: '04-slides', anchor: 'x', label: 'X' };
    expect(checkAgainst(slide, { ids: new Set(['x']) })).toEqual({});
    expect(checkAgainst(slide, { ids: new Set(['y']) }).error).toBe('04-slides has no id "x"');
    const notebook = { material: '02-notebook', label: 'A single head' };
    expect(checkAgainst(notebook, { text: 'miniasinglehead' })).toEqual({});
    expect(checkAgainst(notebook, { text: 'mini' }).warning).toContain('does not appear');
  });
});
