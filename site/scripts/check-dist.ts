/**
 * Post-build checks on site/dist (PLAN section 12). Run after `astro build`: `npm run check-dist`.
 * Exits 1 with one line per problem.
 */
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { parse } from 'yaml';
import { compareSets, type QuestionsPayload } from '../src/lib/content/types';

const SITE = path.resolve(import.meta.dirname, '..');
const DIST = path.join(SITE, 'dist');
const COURSE = path.resolve(SITE, process.env.COURSE_DIR ?? '../course');
const SHOW_PROPOSED = process.env.VERCEL_ENV === 'preview';

const problems: string[] = [];
const fail = (msg: string) => problems.push(msg);

function walk(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const p = path.join(dir, name);
    return statSync(p).isDirectory() ? walk(p) : [p];
  });
}

if (!existsSync(DIST)) {
  console.error(`check-dist: ${DIST} does not exist, run npm run build first`);
  process.exit(1);
}

const files = walk(DIST);
const rel = (f: string) => path.relative(DIST, f);
const htmlFiles = files.filter((f) => f.endsWith('.html'));
const textFiles = files.filter((f) => /\.(html|json|js|css|txt|xml|svg)$/.test(f));

// Pages: 5 fixed routes, plus a summary and a cheat sheet per published session and one page per coming-soon session.
interface SessionEntry {
  slug: string;
  status: 'published' | 'coming-soon';
}
const sessions = parse(readFileSync(path.join(COURSE, 'sessions.yaml'), 'utf8')) as SessionEntry[];
const expectedPages = new Set(['index.html', '404.html', 'about/index.html', 'practice/index.html', 'exam/index.html']);
for (const s of sessions) {
  expectedPages.add(`sessions/${s.slug}/index.html`);
  if (s.status === 'published') expectedPages.add(`sessions/${s.slug}/cheatsheet/index.html`);
}
const builtPages = new Set(htmlFiles.map(rel));
for (const p of expectedPages) if (!builtPages.has(p)) fail(`missing page: ${p}`);
for (const p of builtPages) if (!expectedPages.has(p)) fail(`unexpected page: ${p}`);

// Questions payload.
const quizFiles = readdirSync(path.join(COURSE, 'quiz')).filter((f) => f.endsWith('.yaml'));
let publishedInYaml = 0;
let proposedInYaml = 0;
let officialInYaml = 0;
for (const f of quizFiles) {
  const doc = parse(readFileSync(path.join(COURSE, 'quiz', f), 'utf8')) as { questions: { status: string }[] };
  for (const q of doc.questions) {
    if (q.status === 'published') publishedInYaml++;
    else proposedInYaml++;
    if (f === 'official.yaml' && q.status === 'published') officialInYaml++;
  }
}
const payloadFile = path.join(DIST, 'data', 'questions.json');
if (!existsSync(payloadFile)) {
  fail('missing data/questions.json');
} else {
  const payload = JSON.parse(readFileSync(payloadFile, 'utf8')) as QuestionsPayload;
  const published = payload.questions.filter((q) => q.status === 'published').length;
  const proposed = payload.questions.length - published;
  if (published !== publishedInYaml) fail(`data/questions.json has ${published} published questions, course/quiz has ${publishedInYaml}`);
  const expectedProposed = SHOW_PROPOSED ? proposedInYaml : 0;
  if (proposed !== expectedProposed) fail(`data/questions.json has ${proposed} proposed questions, expected ${expectedProposed}`);
  const official = payload.questions.filter((q) => q.official && q.status === 'published').length;
  if (official !== officialInYaml) fail(`data/questions.json has ${official} official questions, official.yaml has ${officialInYaml}`);
  payload.questions.forEach((q, i) => {
    const prev = payload.questions[i - 1];
    if (!prev) return;
    if (compareSets(prev.set, q.set) > 0) fail(`question ${q.id}: set ${q.set} comes after set ${prev.set} in data/questions.json`);
    if (prev.set === q.set && q.official && !prev.official) fail(`question ${q.id}: official questions must come first in their set`);
  });
  for (const q of payload.questions) {
    const html = [q.topicHtml, q.stemHtml, q.explanationHtml, q.sourceHtml ?? '', ...q.options.map((o) => o.html)];
    if (html.some((h) => /<script/i.test(h))) fail(`question ${q.id}: <script in rendered HTML`);
  }
}

// Text checks on every built file.
const EM_DASH = String.fromCharCode(0x2014);
const LINK = /\s(?:href|src)="([^"]+)"/g;
const PRIVATE_PATH = /(^|\/)(materials|assignments)\//;
for (const f of textFiles) {
  const text = readFileSync(f, 'utf8');
  if (text.includes('katex-error')) fail(`${rel(f)}: katex-error`);
  // KaTeX draws commands it does not trust (\href, \htmlId, \url...) as red text instead of failing.
  if (text.includes('mathcolor="#cc0000"')) fail(`${rel(f)}: KaTeX rendered an untrusted command as red text`);
  const dash = text.indexOf(EM_DASH);
  if (dash >= 0) fail(`${rel(f)}: em dash near "${text.slice(Math.max(0, dash - 30), dash + 10).replace(/\s+/g, ' ')}"`);
  if (!f.endsWith('.html')) continue;
  for (const m of text.matchAll(LINK)) {
    const url = m[1];
    const isLocal = !/^[a-z]+:/i.test(url);
    if (PRIVATE_PATH.test(url) || (isLocal && /\.md([#?]|$)/.test(url))) fail(`${rel(f)}: forbidden link ${url}`);
  }
}

// Every HTML page: noindex meta, footer notice, internal links resolve.
const idsByPage = new Map<string, Set<string>>();
const pageText = new Map<string, string>();
for (const f of htmlFiles) {
  const html = readFileSync(f, 'utf8');
  pageText.set(rel(f), html);
  idsByPage.set(rel(f), new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1])));
}

function resolveInternal(urlPath: string): string | null {
  const clean = decodeURIComponent(urlPath);
  const candidates = clean.endsWith('/') ? [`${clean}index.html`] : [clean, `${clean}/index.html`, `${clean}.html`];
  for (const c of candidates) {
    const p = c.replace(/^\//, '');
    if (existsSync(path.join(DIST, p)) && statSync(path.join(DIST, p)).isFile()) return p;
  }
  return null;
}

for (const [page, html] of pageText) {
  if (!/<meta name="robots" content="noindex, nofollow"/.test(html)) fail(`${page}: missing noindex meta`);
  if (!html.includes('site-footer__notice') || !html.includes('Unofficial student notes')) fail(`${page}: missing footer notice`);
  const pageUrl = '/' + page.replace(/index\.html$/, '').replace(/\.html$/, '');
  for (const m of html.matchAll(LINK)) {
    const raw = m[1].replace(/&amp;/g, '&');
    if (/^(https?:|mailto:|data:|javascript:)/.test(raw) || raw.startsWith('//')) continue;
    const url = new URL(raw, `https://x${pageUrl}`);
    const target = url.pathname === pageUrl || url.pathname === '' ? page : resolveInternal(url.pathname);
    if (!target) {
      fail(`${page}: broken link ${raw}`);
      continue;
    }
    if (url.hash && target.endsWith('.html')) {
      const id = decodeURIComponent(url.hash.slice(1));
      if (!idsByPage.get(target)?.has(id)) fail(`${page}: broken anchor ${raw}`);
    }
  }
}

// Links in the question payload: our own pages and anchors exist, official materials are absolute URLs.
if (existsSync(payloadFile)) {
  const payload = JSON.parse(readFileSync(payloadFile, 'utf8')) as QuestionsPayload;
  for (const q of payload.questions) {
    for (const r of q.refs ?? []) if (r.href && !/^https?:\/\//.test(r.href)) fail(`question ${q.id}: ref link ${r.href} is not absolute`);
    for (const [, href] of (q.sourceHtml ?? '').matchAll(/href="(\/[^"]*)"/g)) {
      const url = new URL(href, 'https://x');
      const target = resolveInternal(url.pathname);
      if (!target) fail(`question ${q.id}: broken source link ${href}`);
      else if (url.hash && !idsByPage.get(target)?.has(decodeURIComponent(url.hash.slice(1)))) fail(`question ${q.id}: broken source anchor ${href}`);
    }
  }
}

// One KaTeX version, so the CSS and the server-rendered markup match.
try {
  const out = execFileSync('npm', ['ls', 'katex', '--all', '--parseable', '--long'], { cwd: SITE, encoding: 'utf8' });
  const versions = new Set([...out.matchAll(/katex@([\d.]+)/g)].map((m) => m[1]));
  if (versions.size !== 1) fail(`npm ls katex resolves to ${versions.size} versions: ${[...versions].join(', ')}`);
} catch (e) {
  fail(`npm ls katex failed: ${(e as Error).message.split('\n')[0]}`);
}

if (problems.length) {
  for (const p of problems) console.error(`check-dist: ${p}`);
  console.error(`check-dist: ${problems.length} problem(s)`);
  process.exit(1);
}
console.log(`check-dist: ok (${htmlFiles.length} pages, ${files.length} files)`);
