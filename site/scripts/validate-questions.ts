/**
 * Validates course/quiz/*.yaml, course/sessions.yaml, course/homework.yaml and course/quiz/schema.json.
 * Usage: npm run validate              print every error and warning, exit 1 on any error
 *        npm run schema                (re)write course/quiz/schema.json from the zod schema
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { LineCounter, parseDocument } from 'yaml';
import type { z } from 'zod';
import { loadQuiz, OFFICIAL_FILE, quizFiles, relToRepo } from '../src/lib/content/loadQuestions';
import { COURSE_DIR, HOMEWORK_FILE, QUIZ_DIR, QUIZ_SCHEMA_FILE, SESSIONS_FILE } from '../src/lib/content/paths';
import { citableIds, loadMaterials } from '../src/lib/content/refs';
import { homeworkFileSchema, quizJsonSchema, sessionsFileSchema } from '../src/lib/content/schema';

export function schemaText(): string {
  return `${JSON.stringify(quizJsonSchema(citableIds(loadMaterials())), null, 2)}\n`;
}

export function checkSchemaFile(file = QUIZ_SCHEMA_FILE): string[] {
  const rel = relToRepo(file);
  if (!fs.existsSync(file)) return [`${rel}:1 missing; run npm run schema`];
  return fs.readFileSync(file, 'utf8') === schemaText() ? [] : [`${rel}:1 differs from the zod schema or the material ids; run npm run schema`];
}

/** Set ids that have a quiz file, whether or not it loads; a broken file is reported by the loader. */
export function quizFileSets(dir = QUIZ_DIR): Set<string> {
  return new Set(quizFiles(dir).map((f) => path.basename(f)).filter((f) => f !== OFFICIAL_FILE).map((f) => f.slice(0, 2)));
}

/** Parses and validates one YAML file; `data` is undefined when there are problems. */
function readYaml<T>(file: string, schema: z.ZodType<T>) {
  const rel = relToRepo(file);
  const lines = new LineCounter();
  const doc = parseDocument(fs.readFileSync(file, 'utf8'), { lineCounter: lines });
  const lineOf = (p: (string | number)[]) => {
    for (let n = p.length; n >= 0; n--) {
      const node = doc.getIn(p.slice(0, n), true) as { range?: [number, number, number] } | undefined;
      if (node?.range) return lines.linePos(node.range[0]).line;
    }
    return 1;
  };
  if (doc.errors.length > 0) {
    const problems = doc.errors.map((e) => `${rel}:${lines.linePos(e.pos[0]).line} YAML does not parse: ${e.message.split('\n')[0]}`);
    return { data: undefined, rel, lineOf, problems };
  }
  const parsed = schema.safeParse(doc.toJS());
  const problems = (parsed.error?.issues ?? []).map(
    (i) => `${rel}:${lineOf(i.path as (string | number)[])} ${i.message} (at ${i.path.join('.')})`,
  );
  return { data: parsed.data, rel, lineOf, problems };
}

/** Material ids are unique across sessions.yaml and homework.yaml, and homework.yaml is valid. */
export function checkMaterials(sessionsFile = SESSIONS_FILE, homeworkFile = HOMEWORK_FILE): string[] {
  const sessions = readYaml(sessionsFile, sessionsFileSchema);
  const homework = readYaml(homeworkFile, homeworkFileSchema);
  const at = [
    ...(sessions.data ?? []).flatMap((s, i) => s.materials.map((m, j) => ({ id: m.id, where: `${sessions.rel}:${sessions.lineOf([i, 'materials', j])}` }))),
    ...(homework.data ?? []).map((m, i) => ({ id: m.id, where: `${homework.rel}:${homework.lineOf([i])}` })),
  ];
  const seen = new Map<string, string>();
  const errors = [...homework.problems];
  for (const { id, where } of at) {
    const prev = seen.get(id);
    if (prev) errors.push(`${where} duplicate material id "${id}", already used at ${prev}`);
    else seen.set(id, where);
  }
  return errors;
}

export function checkSessions(file = SESSIONS_FILE, quizSets: Set<string> = quizFileSets()): string[] {
  const { data, rel, lineOf, problems } = readYaml(file, sessionsFileSchema);
  if (!data) return problems;
  const errors: string[] = [];
  const slugs = new Set<string>();
  data.forEach((s, i) => {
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
  const courseErrors = [...checkSessions(SESSIONS_FILE, quizFileSets(QUIZ_DIR)), ...checkMaterials()];
  try {
    loadMaterials();
  } catch {
    for (const e of courseErrors) console.error(`error: ${e}`);
    console.error('The questions were not checked: fix sessions.yaml and homework.yaml first.');
    process.exit(1);
  }
  const res = loadQuiz(QUIZ_DIR);
  const errors = [...res.errors, ...checkSchemaFile(), ...courseErrors];
  for (const w of res.warnings) console.warn(`warning: ${w}`);
  for (const e of errors) console.error(`error: ${e}`);
  const proposed = res.questions.filter((q) => q.status === 'proposed').length;
  const official = res.questions.filter((q) => q.official).length;
  console.log(
    `${res.questions.length} questions in ${res.sets.length} sets (${official} official, ${proposed} proposed): ${errors.length} error(s), ${res.warnings.length} warning(s)`,
  );
  if (errors.length > 0) process.exit(1);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
