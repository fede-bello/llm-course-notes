/**
 * Fails when a question id published at a base git ref is no longer published: progress and
 * exam history are keyed on ids, so removing or renaming one silently drops people's data.
 * Usage: npm run check-ids -- <base-ref>     (CI passes origin/main on pull requests, the previous commit on push)
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { parse } from 'yaml';
import { QUIZ_DIR } from '../src/lib/content/paths';

export const RETIRED_FILE = path.join(import.meta.dirname, 'retired-question-ids.txt');
export const QUIZ_FILE = /^(?:\d\d-[a-z0-9-]+\.ya?ml|official\.yaml)$/;

type Ids = Map<string, { file: string; status: string }>;

export function idsOf(file: string, text: string, into: Ids = new Map()): Ids {
  let doc: unknown;
  try {
    doc = parse(text);
  } catch {
    return into;
  }
  const questions = (doc as { questions?: unknown } | null)?.questions;
  if (!Array.isArray(questions)) return into;
  for (const q of questions) {
    if (q && typeof q.id === 'string') into.set(q.id, { file, status: String(q.status) });
  }
  return into;
}

export function parseRetired(text: string): Set<string> {
  return new Set(
    text
      .split('\n')
      .map((l) => l.replace(/#.*/, '').trim())
      .filter(Boolean),
  );
}

const HOW =
  'Published ids are permanent because progress and exam history are stored under them. ' +
  'To fix a question, edit it in place and keep its id. ' +
  `To retire it on purpose, delete it and add its id to site/scripts/${path.basename(RETIRED_FILE)} in the same pull request; ` +
  'a retired id is never reused.';

export function compareIds(base: Ids, current: Ids, retired: Set<string>): string[] {
  const errors: string[] = [];
  for (const [id, was] of base) {
    if (was.status !== 'published' || retired.has(id)) continue;
    const now = current.get(id);
    if (!now) errors.push(`${was.file}: published id "${id}" was removed or renamed`);
    else if (now.status !== 'published') errors.push(`${now.file}: published id "${id}" is no longer published (status ${now.status})`);
  }
  for (const [id, now] of current) {
    if (retired.has(id)) errors.push(`${now.file}: id "${id}" is retired and cannot be used again; pick a new id`);
  }
  if (errors.length > 0) errors.push(HOW);
  return errors;
}

function git(args: string[], cwd: string): string {
  return execFileSync('git', args, { cwd, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, stdio: ['ignore', 'pipe', 'pipe'] });
}

function main(): void {
  const ref = process.argv[2];
  const root = git(['rev-parse', '--show-toplevel'], process.cwd()).trim();
  const quizRel = path.relative(root, QUIZ_DIR).split(path.sep).join('/');
  if (!ref || !/^[\w./~^-]+$/.test(ref)) {
    console.log(`check-ids: no usable base ref (${JSON.stringify(ref ?? '')}), skipped`);
    return;
  }
  try {
    git(['rev-parse', '--verify', '--quiet', `${ref}^{commit}`], root);
  } catch {
    console.log(`check-ids: base ref ${ref} is not available, skipped`);
    return;
  }
  const base: Ids = new Map();
  const listed = git(['ls-tree', '--name-only', `${ref}:${quizRel}`], root).split('\n').filter((f) => QUIZ_FILE.test(f));
  for (const f of listed) idsOf(`${quizRel}/${f}`, git(['show', `${ref}:${quizRel}/${f}`], root), base);

  const current: Ids = new Map();
  for (const f of fs.readdirSync(QUIZ_DIR).filter((x) => QUIZ_FILE.test(x))) {
    idsOf(`${quizRel}/${f}`, fs.readFileSync(path.join(QUIZ_DIR, f), 'utf8'), current);
  }
  const retired = fs.existsSync(RETIRED_FILE) ? parseRetired(fs.readFileSync(RETIRED_FILE, 'utf8')) : new Set<string>();
  const errors = compareIds(base, current, retired);
  for (const e of errors) console.error(`error: ${e}`);
  const published = [...base.values()].filter((v) => v.status === 'published').length;
  console.log(`check-ids: ${published} published ids at ${ref} compared: ${errors.length === 0 ? 'ok' : 'failed'}`);
  if (errors.length > 0) process.exit(1);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
