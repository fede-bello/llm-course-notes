import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type { Node as MdNode, Root as MdastRoot } from 'mdast';
import { visit } from 'unist-util-visit';
import { isScalar, LineCounter, parseDocument, Scalar, type Document } from 'yaml';
import { COURSE_DIR, QUIZ_DIR } from './paths';
import { renderMarkdown, parseMarkdown } from './renderMarkdown';
import { checkRef, checkStandalone, loadMaterials, refLink, type Materials } from './refs';
import { renderSource } from './sourceLinks';
import type { z } from 'zod';
import {
  ID_MAX_LENGTH,
  ID_PATTERN,
  OFFICIAL_COUNT,
  officialHeaderSchema,
  officialQuestionSchema,
  questionSchema,
  quizHeaderSchema,
  type QuestionSource,
} from './schema';
import { compareSets, LETTERS, type Letter, type QuestionData, type QuestionsPayload, type QuizSet, type SetId } from './types';

export interface QuizLoadResult {
  sets: QuizSet[];
  /** Every valid question, proposed included; filter with `status` before publishing. */
  questions: QuestionData[];
  errors: string[];
  warnings: string[];
}

type YamlPath = (string | number)[];

class FileReporter {
  constructor(
    private readonly rel: string,
    private readonly doc: Document | undefined,
    private readonly lines: LineCounter,
    private readonly errors: string[],
    private readonly warnings: string[],
  ) {}

  /** 1-based line of the node at `p`, or of its closest existing ancestor. */
  lineOf(p: YamlPath): number {
    if (!this.doc) return 1;
    for (let n = p.length; n >= 0; n--) {
      const node = this.doc.getIn(p.slice(0, n), true) as { range?: [number, number, number] } | undefined;
      if (node?.range) return this.lines.linePos(node.range[0]).line;
    }
    return 1;
  }

  /** Line of a line inside a block scalar field (`mdLine` is 1-based within the field text). */
  lineInField(p: YamlPath, mdLine: number): number {
    const node = this.doc?.getIn(p, true);
    const base = this.lineOf(p);
    if (isScalar(node) && (node.type === Scalar.BLOCK_LITERAL || node.type === Scalar.BLOCK_FOLDED)) {
      return base + mdLine;
    }
    return base;
  }

  /** True when the scalar at `p` is written as a double-quoted YAML string. */
  isDoubleQuoted(p: YamlPath): boolean {
    const node = this.doc?.getIn(p, true);
    return isScalar(node) && node.type === Scalar.QUOTE_DOUBLE;
  }

  format(line: number, id: string | undefined, msg: string): string {
    return `${this.rel}:${line} ${id ? `[${id}] ` : ''}${msg}`;
  }

  error(line: number, id: string | undefined, msg: string): void {
    this.errors.push(this.format(line, id, msg));
  }

  warn(line: number, id: string | undefined, msg: string): void {
    this.warnings.push(this.format(line, id, msg));
  }
}

const PROSE_DASHES = /--/;
const EM_DASH = '\u2014';
const CONTROL_CHAR = /[\x00-\x08\x0B-\x1F\x7F]/;

const codePoint = (c: string) => `U+${c.codePointAt(0)!.toString(16).toUpperCase().padStart(4, '0')}`;

/** Checks for every text field; the double-quote rule only for Markdown fields, where LaTeX backslashes live. */
function checkText(text: string, fieldPath: YamlPath, fieldName: string, id: string | undefined, rep: FileReporter, markdown = true): void {
  if (markdown && rep.isDoubleQuoted(fieldPath)) {
    rep.error(
      rep.lineOf(fieldPath),
      id,
      `${fieldName} is a double-quoted YAML string, where a backslash starts an escape ("\\theta" becomes a tab and "heta"); write it as a |- block (see "The |- rule" in CONTRIBUTING.md)`,
    );
  }
  const lines = text.split('\n');
  const ctlLine = lines.findIndex((l) => CONTROL_CHAR.test(l));
  if (ctlLine >= 0) {
    const c = CONTROL_CHAR.exec(lines[ctlLine])![0];
    rep.error(rep.lineInField(fieldPath, ctlLine + 1), id, `${fieldName} contains the control character ${codePoint(c)}; write the text as a |- block and remove it`);
  }
}

/** Checks one Markdown field; returns its rendered HTML (inline or block). */
function checkAndRender(
  md: string,
  fieldPath: YamlPath,
  fieldName: string,
  id: string | undefined,
  rep: FileReporter,
  inline: boolean,
): string {
  const at = (node: MdNode | undefined) => rep.lineInField(fieldPath, node?.position?.start.line ?? 1);
  checkText(md, fieldPath, fieldName, id, rep);
  if (md.trim() === '') rep.error(rep.lineOf(fieldPath), id, `${fieldName} is empty`);
  const emLine = md.split('\n').findIndex((l) => l.includes(EM_DASH));
  if (emLine >= 0) rep.error(rep.lineInField(fieldPath, emLine + 1), id, `${fieldName} contains an em dash (U+2014); use a comma, colon or parentheses`);

  const tree: MdastRoot = parseMarkdown(md);
  visit(tree, (node) => {
    switch (node.type) {
      case 'html':
        rep.error(at(node), id, `${fieldName} contains raw HTML ${JSON.stringify(node.value)}; put tokens like <pad> in backticks`);
        break;
      case 'image':
      case 'imageReference':
        rep.error(at(node), id, `${fieldName} contains an image; images are not allowed`);
        break;
      case 'link':
      case 'definition':
        if (!/^https?:\/\//i.test(node.url)) {
          rep.error(at(node), id, `${fieldName} links to ${JSON.stringify(node.url)}; only http(s) URLs are allowed`);
        }
        break;
      case 'text':
        if (PROSE_DASHES.test(node.value)) {
          rep.error(at(node), id, `${fieldName} contains "--" in prose; use a comma, colon or parentheses`);
        }
        break;
    }
  });

  const { html, mathErrors, untrustedCommands } = renderMarkdown(md, { inline });
  for (const e of mathErrors) {
    rep.error(rep.lineOf(fieldPath), id, `${fieldName} has math KaTeX cannot parse: ${e} (write a literal dollar sign as \\$)`);
  }
  for (const c of new Set(untrustedCommands)) {
    rep.error(rep.lineOf(fieldPath), id, `${fieldName} uses ${c} in math, which the site does not render; use a Markdown link or plain text instead`);
  }
  return html;
}

export function questionHash(q: Pick<QuestionSource, 'stem' | 'options' | 'answer'>): string {
  const src = JSON.stringify([q.stem, q.options.A, q.options.B, q.options.C, q.options.D, q.answer]);
  return createHash('sha256').update(src).digest('hex').slice(0, 10);
}

function setKind(set: SetId): Pick<QuizSet, 'kind' | 'session'> {
  if (set === '08') return { kind: 'hw2' };
  if (set === '09') return { kind: 'cross' };
  return { kind: 'session', session: set === '10' ? 8 : Number(set) };
}

/**
 * Official questions keep the teachers' wording, so the checks on style (pointers to the slides, lengths)
 * do not apply to them; everything the site needs to render and score a question still does.
 */
function checkQuestion(q: QuestionSource, i: number, set: SetId, official: boolean, rep: FileReporter, materials: Materials): QuestionData {
  const p: YamlPath = ['questions', i];
  const id = q.id;
  if (official) {
    const n = Number(/^official-(\d\d)$/.exec(id)?.[1]);
    if (!(n >= 1 && n <= OFFICIAL_COUNT)) {
      rep.error(rep.lineOf([...p, 'id']), id, `id must be "official-" and a number from 01 to ${OFFICIAL_COUNT}, as in the teachers' document; new questions go in the other files`);
    }
  } else if (!id.startsWith(`${set}-`)) rep.error(rep.lineOf([...p, 'id']), id, `id must start with "${set}-"`);
  if (!ID_PATTERN.test(id)) rep.error(rep.lineOf([...p, 'id']), id, 'id must be kebab case (lowercase letters, digits and single dashes)');
  if (id.length > ID_MAX_LENGTH) rep.error(rep.lineOf([...p, 'id']), id, `id is ${id.length} characters long, the maximum is ${ID_MAX_LENGTH}`);

  if (!q.explanation.startsWith(`**${q.answer}.**`)) {
    rep.error(rep.lineOf([...p, 'explanation']), id, `explanation must start with "**${q.answer}.**" (the answer)`);
  }
  const seen = new Map<string, Letter>();
  for (const k of LETTERS) {
    const t = q.options[k].trim();
    if (t === '') continue;
    const prev = seen.get(t);
    if (prev) rep.error(rep.lineOf([...p, 'options', k]), id, `option ${k} has the same text as option ${prev}`);
    seen.set(t, k);
  }
  for (const { message, index } of official ? [] : checkStandalone(q.explanation)) {
    rep.error(rep.lineInField([...p, 'explanation'], q.explanation.slice(0, index).split('\n').length), id, message);
  }
  q.refs.forEach((ref, n) => {
    for (const { field, message } of checkRef(ref, materials)) rep.error(rep.lineOf([...p, 'refs', n, field]), id, message);
    for (const field of ['anchor', 'label'] as const) {
      if (ref[field] !== undefined) checkText(ref[field], [...p, 'refs', n, field], `refs ${field}`, id, rep, false);
    }
  });

  const topicHtml = checkAndRender(q.topic, [...p, 'topic'], 'topic', id, rep, true);
  const stemHtml = checkAndRender(q.stem, [...p, 'stem'], 'stem', id, rep, false);
  const options = LETTERS.map((k) => ({ key: k, html: checkAndRender(q.options[k], [...p, 'options', k], `option ${k}`, id, rep, true) }));
  const explanationHtml = checkAndRender(q.explanation, [...p, 'explanation'], 'explanation', id, rep, false);
  checkAndRender(q.source, [...p, 'source'], 'source', id, rep, true);
  const source = renderSource(q.source);
  for (const e of source.errors) rep.error(rep.lineOf([...p, 'source']), id, `source: ${e}`);
  const refs = q.refs.filter((r) => checkRef(r, materials).length === 0).map((r) => refLink(r, materials.get(r.material)!));

  const correctLen = q.options[q.answer].length;
  const longestOther = Math.max(...LETTERS.filter((k) => k !== q.answer).map((k) => q.options[k].length));
  if (!official && correctLen > 1.5 * longestOther) {
    rep.warn(rep.lineOf([...p, 'options', q.answer]), id, `correct option is ${(correctLen / longestOther).toFixed(1)}x the longest distractor; it may give the answer away`);
  }
  if (!official && q.stem.length > 400) rep.warn(rep.lineOf([...p, 'stem']), id, `stem is ${q.stem.length} characters long (over 400)`);

  return {
    id,
    set,
    topicHtml,
    topicText: q.topic,
    stemHtml,
    stemText: q.stem,
    options,
    answer: q.answer,
    explanationHtml,
    refs,
    sourceHtml: source.html,
    ...(q.author !== undefined ? { author: q.author } : {}),
    ...(official ? { official } : {}),
    status: q.status,
    hash: questionHash(q),
  };
}

const ID_LINE = /^\s*-?\s*id:\s*["']?([^"'\s#]+)/;

/** The id of the question whose `id:` line is closest above `line`, if any. */
function nearestQuestionId(text: string, line: number): string | undefined {
  const lines = text.split('\n');
  for (let n = Math.min(line, lines.length) - 1; n >= 0; n--) {
    const m = ID_LINE.exec(lines[n]);
    if (m) return m[1];
  }
  return undefined;
}

export function relToRepo(file: string): string {
  return path.relative(path.dirname(COURSE_DIR), file).split(path.sep).join('/');
}

const valueAt = (root: unknown, p: YamlPath): unknown => p.reduce<unknown>((v, k) => (v as Record<string | number, unknown> | null | undefined)?.[k], root);

/** The only file of official questions; each one names the set it belongs to. */
export const OFFICIAL_FILE = 'official.yaml';

export interface QuizFileResult {
  /** Absent for official.yaml, whose questions go into the sets of the other files. */
  set?: QuizSet;
  /** The source of each valid question, aligned with `questions`. */
  sources: QuestionSource[];
  questions: QuestionData[];
  /** Line of each question id. */
  lines: Map<string, number>;
}

export function loadQuizFile(
  file: string,
  text: string,
  errors: string[],
  warnings: string[],
  materials: Materials = loadMaterials(),
): QuizFileResult | undefined {
  const official = path.basename(file) === OFFICIAL_FILE;
  const lines = new LineCounter();
  const doc = parseDocument(text, { lineCounter: lines, prettyErrors: false });
  const rep = new FileReporter(relToRepo(file), doc, lines, errors, warnings);
  if (doc.errors.length > 0) {
    for (const e of doc.errors) {
      const line = lines.linePos(e.pos[0]).line;
      rep.error(line, nearestQuestionId(text, line), `YAML does not parse: ${e.message.split('\n')[0]}`);
    }
    return undefined;
  }
  const raw = doc.toJS();
  const reportIssues = (issues: z.core.$ZodIssue[], prefix: YamlPath, qid: string | undefined) => {
    for (const issue of issues) {
      const ip = [...prefix, ...(issue.path as YamlPath)];
      const where = ip.length > 0 ? ` (at ${ip.join('.')})` : '';
      let msg = issue.message;
      if (issue.code === 'unrecognized_keys' && !msg.startsWith('options')) msg = `unknown field ${issue.keys.map((k) => `"${k}"`).join(', ')}`;
      if (issue.code === 'invalid_type' && valueAt(raw, ip) === undefined) msg = `missing field "${String(ip[ip.length - 1])}"`;
      rep.error(rep.lineOf(ip), qid, `${msg}${where}`);
    }
  };
  const header = (official ? officialHeaderSchema : quizHeaderSchema).safeParse(raw);
  if (!header.success) reportIssues(header.error.issues, [], undefined);
  const rawQuestions: unknown[] = Array.isArray(raw?.questions) ? raw.questions : [];
  const valid: { q: QuestionSource & { set?: string }; i: number }[] = [];
  rawQuestions.forEach((rq, i) => {
    const parsedQ = (official ? officialQuestionSchema : questionSchema).safeParse(rq);
    if (parsedQ.success) {
      valid.push({ q: parsedQ.data, i });
      return;
    }
    const rid = (rq as { id?: unknown } | null)?.id;
    reportIssues(parsedQ.error.issues, ['questions', i], typeof rid === 'string' ? rid : undefined);
  });
  if (!header.success) return undefined;
  const fileSet = 'set' in header.data ? (header.data.set as SetId) : undefined;
  const prefix = path.basename(file).slice(0, 2);
  if (fileSet && prefix !== fileSet) rep.error(rep.lineOf(['set']), undefined, `set "${fileSet}" does not match the file name prefix "${prefix}"`);

  const questions = valid.map(({ q, i }) => checkQuestion(q, i, fileSet ?? (q.set as SetId), official, rep, materials));
  const { title } = header.data;
  checkText(title, ['title'], 'title', undefined, rep, false);
  const result: QuizFileResult = {
    sources: valid.map((v) => v.q),
    questions,
    lines: new Map(valid.map(({ q, i }) => [q.id, rep.lineOf(['questions', i, 'id'])])),
  };
  if (!fileSet) return result;

  const published = questions.filter((q) => q.status === 'published');
  if (published.length >= 8) {
    for (const k of LETTERS) {
      const share = published.filter((q) => q.answer === k).length / published.length;
      if (share > 0.4) rep.warn(rep.lineOf(['questions']), undefined, `answer ${k} is ${(share * 100).toFixed(0)}% of the published answers in this set (over 40%)`);
    }
  }
  const description = 'description' in header.data ? header.data.description : undefined;
  const descriptionHtml = description !== undefined ? checkAndRender(description, ['description'], 'description', undefined, rep, false) : undefined;
  return {
    ...result,
    set: { id: fileSet, title, ...(descriptionHtml ? { descriptionHtml } : {}), ...setKind(fileSet), count: questions.length },
  };
}

/** The numbered set files in order, then official.yaml if there is one. */
export function quizFiles(dir = QUIZ_DIR): string[] {
  return fs
    .readdirSync(dir)
    .filter((f) => f === OFFICIAL_FILE || /^\d\d-[a-z0-9-]+\.ya?ml$/.test(f))
    .sort()
    .map((f) => path.join(dir, f));
}

/** Reads, validates and renders every quiz file, with the official questions first in their sets. Never throws on content errors: check `errors`. */
export function loadQuiz(dir = QUIZ_DIR): QuizLoadResult {
  const errors: string[] = [];
  const warnings: string[] = [];
  const sets: QuizSet[] = [];
  const questions: QuestionData[] = [];
  const firstSeen = new Map<string, string>();
  const materials = loadMaterials();
  for (const file of quizFiles(dir)) {
    const res = loadQuizFile(file, fs.readFileSync(file, 'utf8'), errors, warnings, materials);
    if (!res) continue;
    for (const q of res.questions) {
      const here = `${relToRepo(file)}:${res.lines.get(q.id)}`;
      const prev = firstSeen.get(q.id);
      if (prev) errors.push(`${here} [${q.id}] duplicate id, already used at ${prev}`);
      else firstSeen.set(q.id, here);
    }
    if (res.set) sets.push(res.set);
    questions.push(...res.questions);
  }
  sets.sort((a, b) => compareSets(a.id, b.id));
  questions.sort((a, b) => compareSets(a.set, b.set) || Number(b.official ?? false) - Number(a.official ?? false));
  for (const s of sets) s.count = questions.filter((q) => q.set === s.id).length;
  for (const id of new Set(questions.map((q) => q.set))) {
    if (!sets.some((s) => s.id === id)) errors.push(`${relToRepo(path.join(dir, OFFICIAL_FILE))}:1 has questions of set "${id}", which has no valid file ${id}-<name>.yaml`);
  }
  return { sets, questions, errors, warnings };
}

/** The public payload: proposed questions only when `showProposed`, sets without questions dropped. */
export function buildPayload(res: Pick<QuizLoadResult, 'sets' | 'questions'>, showProposed: boolean, builtAt = new Date().toISOString()): QuestionsPayload {
  const questions = res.questions.filter((q) => showProposed || q.status === 'published');
  const sets = res.sets
    .map((s) => ({ ...s, count: questions.filter((q) => q.set === s.id).length }))
    .filter((s) => s.count > 0);
  return { version: 1, builtAt, sets, questions };
}
