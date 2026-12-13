import fs from 'node:fs';
import path from 'node:path';
import type { Root as HastRoot } from 'hast';
import rehypeSlug from 'rehype-slug';
import remarkGfm from 'remark-gfm';
import remarkParse from 'remark-parse';
import remarkRehype from 'remark-rehype';
import { unified, type PluggableList } from 'unified';
import { visit } from 'unist-util-visit';
import { VFile } from 'vfile';
import { remarkPlugins } from '../markdown/index';
import { SUMMARIES_DIR } from './paths';
import { renderMarkdown } from './renderMarkdown';

export interface Heading {
  depth: number;
  text: string;
  slug: string;
}

export interface SummaryPage {
  /** File name without extension, which is also the session slug. */
  slug: string;
  headings: Heading[];
}

const textOf = (node: { value?: unknown; children?: unknown[] }): string =>
  typeof node.value === 'string' ? node.value : (node.children ?? []).map((c) => textOf(c as typeof node)).join('');

/** Headings of a summary with the ids they get on its page (same Markdown plugins as the site). */
export function summaryHeadings(file: string, text = fs.readFileSync(file, 'utf8')): Heading[] {
  const vfile = new VFile({ path: file, value: text });
  const processor = unified()
    .use(remarkParse)
    .use(remarkGfm)
    .use(remarkPlugins as PluggableList)
    .use(remarkRehype)
    .use(rehypeSlug);
  const tree = processor.runSync(processor.parse(vfile), vfile) as HastRoot;
  const headings: Heading[] = [];
  visit(tree, 'element', (el) => {
    const m = /^h([1-6])$/.exec(el.tagName);
    if (m && typeof el.properties.id === 'string') headings.push({ depth: Number(m[1]), text: textOf(el), slug: el.properties.id });
  });
  return headings;
}

const cache = new Map<string, SummaryPage | undefined>();

/** The summary of session `number` ("01"), or undefined when there is none. */
export function loadSummary(number: string): SummaryPage | undefined {
  if (!cache.has(number)) {
    const file = fs.readdirSync(SUMMARIES_DIR).find((f) => f.startsWith(`${number}-`) && f.endsWith('.md'));
    cache.set(number, file ? { slug: file.slice(0, -3), headings: summaryHeadings(path.join(SUMMARIES_DIR, file)) } : undefined);
  }
  return cache.get(number);
}

const sectionNumber = (h: Heading) => /^(\d+(?:\.\d+)*)\.?\s/.exec(h.text)?.[1];
/** Comparable form of a title: no section number, no "(slides p. 22 to 26)", letters and digits only. */
const normalize = (title: string) =>
  title
    .replace(/^\d+(?:\.\d+)*\.?\s+/, '')
    .replace(/\s*\((?:slides?|post)\b[^)]*\)\s*$/, '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, '');

function findTitle(headings: Heading[], title: string): Heading | undefined {
  const t = normalize(title);
  if (t.length < 3) return undefined;
  const exact = headings.filter((h) => normalize(h.text) === t);
  if (exact.length > 0) return exact[0];
  const starts = headings.filter((h) => normalize(h.text).startsWith(t));
  if (starts.length > 0) return starts.length === 1 ? starts[0] : undefined;
  const contains = headings.filter((h) => normalize(h.text).includes(t));
  return t.length >= 5 && contains.length === 1 ? contains[0] : undefined;
}

export interface ResolvedSource {
  href?: string;
  error?: string;
}

/**
 * Resolves "Summary 01, section 1.5 (Word2Vec)" to the page of that session, at the subsection the title names,
 * else at the numbered section, else at the top. "HW2 statement, ..." has no link; anything else is an error.
 */
export function resolveSource(piece: string, summary: (number: string) => SummaryPage | undefined = loadSummary): ResolvedSource {
  const m = /^Summary (\d+)\b[,:]?\s*([\s\S]*)$/i.exec(piece.trim());
  if (!m) {
    if (/^HW2 statement\b/i.test(piece.trim())) return {};
    return { error: `${JSON.stringify(piece.trim())} must name a summary section, like "Summary 04, section 4 (Title)", or "HW2 statement, Part 2"` };
  }
  const page = summary(m[1].padStart(2, '0'));
  if (!page) return { error: `there is no summary ${m[1]}` };
  const base = `/sessions/${page.slug}/`;
  const at = (h: Heading | undefined) => ({ href: h ? `${base}#${encodeURIComponent(h.slug)}` : base });

  const section = /^(?:sections?\s+|§\s*)(\d+(?:\.\d+)*)([\s\S]*)$/i.exec(m[2]);
  if (!section) return at(findTitle(page.headings, m[2]));
  const start = page.headings.findIndex((h) => sectionNumber(h) === section[1]);
  if (start < 0) return { error: `summary ${m[1]} has no section ${section[1]}` };
  const heading = page.headings[start];
  const next = page.headings.findIndex((h, i) => i > start && h.depth <= heading.depth);
  const inside = page.headings.slice(start, next < 0 ? undefined : next);
  const title = section[2].trim().replace(/^[,(:]\s*/, '').replace(/\)?\.?$/, '');
  // "(Muon; Lab: optimizers)" and "(Common workflow patterns, RSA)" go to the first title.
  for (const t of [title, title.split(';')[0], title.split(',')[0]]) {
    const found = findTitle(inside, t);
    if (found) return at(found);
  }
  return at(heading);
}

/** Splits "a; b (c; d)" at the semicolons outside parentheses. */
function splitPieces(source: string): string[] {
  const pieces = [''];
  let depth = 0;
  for (const c of source) {
    if (c === '(') depth++;
    else if (c === ')') depth--;
    if (c === ';' && depth === 0) pieces.push('');
    else pieces[pieces.length - 1] += c;
  }
  return pieces.map((p) => p.trim()).filter(Boolean);
}

/** Renders a source line with every summary section linked to its page. */
export function renderSource(source: string, summary?: (number: string) => SummaryPage | undefined): { html: string; errors: string[] } {
  const errors: string[] = [];
  const linked = (text: string, target: string) => {
    const { href, error } = resolveSource(target, summary);
    if (error) errors.push(error);
    const inner = renderMarkdown(text, { inline: true }).html;
    return href && !inner.includes('<a ') ? `<a href="${href}" target="_blank" rel="noopener">${inner}<span class="sr-only"> (opens in a new tab)</span></a>` : inner;
  };
  const html = splitPieces(source).map((piece) => {
    // "Summary 06, section 2 (MoE) and section 3 (Norms)": the second section belongs to the same summary.
    const prefix = /^Summary \d+/i.exec(piece)?.[0];
    const [first, ...rest] = prefix ? piece.split(/(?<=\)) and (?=section \d)/i) : [piece];
    return [linked(first, first), ...rest.map((r) => linked(r, `${prefix}, ${r}`))].join(' and ');
  });
  return { html: html.join('; '), errors };
}
