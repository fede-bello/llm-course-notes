/**
 * Validates course/quiz/*.yaml, course/sessions.yaml and course/quiz/schema.json.
 * Usage: npm run validate              print every error and warning, exit 1 on any error
 *        npm run schema                (re)write course/quiz/schema.json from the zod schema
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { LineCounter, parseDocument } from 'yaml';
import { loadQuiz, quizFiles, relToRepo } from '../src/lib/content/loadQuestions';
import { COURSE_DIR, QUIZ_DIR, QUIZ_SCHEMA_FILE, SESSIONS_FILE } from '../src/lib/content/paths';
import { quizJsonSchema, sessionsFileSchema } from '../src/lib/content/schema';

export function schemaText(): string {
  return `${JSON.stringify(quizJsonSchema(), null, 2)}\n`;
}

export function checkSchemaFile(file = QUIZ_SCHEMA_FILE): string[] {
  const rel = relToRepo(file);
  if (!fs.existsSync(file)) return [`${rel}:1 missing; run npm run schema`];
  return fs.readFileSync(file, 'utf8') === schemaText() ? [] : [`${rel}:1 differs from the zod schema; run npm run schema`];
}

/** Set ids that have a quiz file, whether or not it loads; a broken file is reported by the loader. */
export function quizFileSets(dir = QUIZ_DIR): Set<string> {
  return new Set(quizFiles(dir).map((f) => path.basename(f).slice(0, 2)));
}

export function checkSessions(file = SESSIONS_FILE, quizSets: Set<string> = quizFileSets()): string[] {
  const rel = relToRepo(file);
  const lines = new LineCounter();
  const doc = parseDocument(fs.readFileSync(file, 'utf8'), { lineCounter: lines });
  if (doc.errors.length > 0) return doc.errors.map((e) => `${rel}:${lines.linePos(e.pos[0]).line} YAML does not parse: ${e.message.split('\n')[0]}`);
  const lineOf = (p: (string | number)[]) => {
    for (let n = p.length; n >= 0; n--) {
      const node = doc.getIn(p.slice(0, n), true) as { range?: [number, number, number] } | undefined;
      if (node?.range) return lines.linePos(node.range[0]).line;
    }
    return 1;
  };
  const parsed = sessionsFileSchema.safeParse(doc.toJS());
  if (!parsed.success) {
    return parsed.error.issues.map((i) => `${rel}:${lineOf(i.path as (string | number)[])} ${i.message} (at ${i.path.join('.')})`);
  }
  const errors: string[] = [];
  const slugs = new Set<string>();
  parsed.data.forEach((s, i) => {
    if (slugs.has(s.slug)) errors.push(`${rel}:${lineOf([i, 'slug'])} duplicate slug "${s.slug}"`);
    slugs.add(s.slug);
    for (const key of ['summary', 'cheatsheet'] as const) {
      const value = s[key];
      if (value === null) {
        if (s.status === 'published') errors.push(`${rel}:${lineOf([i, key])} published session "${s.slug}" needs a ${key}`);
        continue;
      }
      const folder = key === 'summary' ? 'summaries' : 'cheatsheets';
      if (value !== `${folder}/${s.slug}.md`) errors.push(`${rel}:${lineOf([i, key])} ${key} must be "${folder}/${s.slug}.md" (the page route comes from the file name)`);
      else if (!fs.existsSync(path.join(COURSE_DIR, value))) errors.push(`${rel}:${lineOf([i, key])} ${key} file ${value} does not exist`);
    }
    if (s.quizSet !== null && !quizSets.has(s.quizSet)) {
      errors.push(`${rel}:${lineOf([i, 'quizSet'])} quiz set "${s.quizSet}" has no file in course/quiz/`);
    }
  });
  return errors;
}

function main(): void {
  if (process.argv.includes('--write-schema')) {
    fs.writeFileSync(QUIZ_SCHEMA_FILE, schemaText());
    console.log(`wrote ${relToRepo(QUIZ_SCHEMA_FILE)}`);
    return;
  }
  const res = loadQuiz(QUIZ_DIR);
  const errors = [...res.errors, ...checkSchemaFile(), ...checkSessions(SESSIONS_FILE, quizFileSets(QUIZ_DIR))];
  for (const w of res.warnings) console.warn(`warning: ${w}`);
  for (const e of errors) console.error(`error: ${e}`);
  const proposed = res.questions.filter((q) => q.status === 'proposed').length;
  console.log(
    `${res.questions.length} questions in ${res.sets.length} sets (${proposed} proposed): ${errors.length} error(s), ${res.warnings.length} warning(s)`,
  );
  if (errors.length > 0) process.exit(1);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
