/**
 * One-time migration of course/quiz/*.md to course/quiz/*.yaml, kept for reference.
 * Usage: npm run migrate-quiz [-- --check]   (--check only verifies the round trip, writes nothing)
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Document, isScalar, parse as parseYaml, Scalar, visit } from 'yaml';
import { QUIZ_DIR, SESSIONS_FILE } from '../src/lib/content/paths';
import type { QuestionSource, QuizFile as CurrentQuizFile } from '../src/lib/content/schema';
import { questionId } from '../src/lib/content/slugify';
import type { Letter } from '../src/lib/content/types';

/** The format at migration time, before questions had a source and refs. */
export type QuizFile = Omit<CurrentQuizFile, 'questions'> & { questions: Omit<QuestionSource, 'source' | 'refs'>[] };

export interface ParsedQuestion {
  topic: string;
  stem: string;
  options: Record<Letter, string>;
  answer: Letter;
  explanation: string;
}

export interface ParsedQuiz {
  headerLine: string;
  description?: string;
  questions: ParsedQuestion[];
}

const HEADING = /^### Q(\d+)\. (.*)$/gm;
const BLOCK =
  /^([^\n]+(?:\n[^\n]+)*)\n\n- A\. ([^\n]*)\n- B\. ([^\n]*)\n- C\. ([^\n]*)\n- D\. ([^\n]*)\n\n<details><summary>Answer<\/summary>\n\n([^\n]+(?:\n[^\n]+)*)\n<\/details>\n\n?$/;
const CORRECT_LETTERS = /\nCorrect letters: [^\n]*\n$/;

/** The part of a Markdown quiz the round trip reproduces: everything after the H1 line, minus `Correct letters`. */
export function roundTripBody(md: string): string {
  const firstBreak = md.indexOf('\n\n');
  return md.slice(firstBreak + 2).replace(CORRECT_LETTERS, '');
}

export function parseQuizMarkdown(md: string, label = 'quiz'): ParsedQuiz {
  const firstBreak = md.indexOf('\n\n');
  if (firstBreak < 0) throw new Error(`${label}: no header line`);
  const headerLine = md.slice(0, firstBreak);
  if (!CORRECT_LETTERS.test(md)) throw new Error(`${label}: missing final "Correct letters" line`);
  const body = roundTripBody(md);

  const headings = [...body.matchAll(HEADING)];
  if (headings.length === 0) throw new Error(`${label}: no "### Q<n>." headings`);
  const preamble = body.slice(0, headings[0].index);
  let description: string | undefined;
  if (preamble !== '') {
    if (!preamble.endsWith('\n\n') || preamble.trim() === '' || /\n\n[\s\S]*\S/.test(preamble.trimEnd())) {
      throw new Error(`${label}: text before Q1 must be a single paragraph followed by a blank line`);
    }
    description = preamble.slice(0, -2);
  }

  const questions = headings.map((h, i) => {
    const n = Number(h[1]);
    if (n !== i + 1) throw new Error(`${label}: expected Q${i + 1}, found Q${n}`);
    const start = h.index + h[0].length + 1;
    const end = i + 1 < headings.length ? headings[i + 1].index : body.length;
    const m = BLOCK.exec(body.slice(start, end));
    if (!m) throw new Error(`${label} Q${n}: block does not match the expected shape`);
    const [, stem, a, b, c, d, explanation] = m;
    const lead = /^\*\*([A-D])\.\*\*/.exec(explanation);
    if (!lead) throw new Error(`${label} Q${n}: explanation does not start with **<letter>.**`);
    return { topic: h[2], stem, options: { A: a, B: b, C: c, D: d }, answer: lead[1] as Letter, explanation };
  });
  return { headerLine, description, questions };
}

/** Renders the migrated YAML back to the Markdown body (see roundTripBody). */
export function renderQuizMarkdownBody(quiz: Pick<QuizFile, 'description' | 'questions'>): string {
  const blocks = quiz.questions.map(
    (q, i) =>
      `### Q${i + 1}. ${q.topic}\n${q.stem}\n\n` +
      (['A', 'B', 'C', 'D'] as const).map((k) => `- ${k}. ${q.options[k]}\n`).join('') +
      `\n<details><summary>Answer</summary>\n\n${q.explanation}\n</details>\n`,
  );
  return (quiz.description !== undefined ? `${quiz.description}\n\n` : '') + blocks.join('\n');
}

const TEXT_KEYS = new Set(['description', 'topic', 'stem', 'A', 'B', 'C', 'D', 'explanation', 'source']);

export function toQuizYaml(quiz: QuizFile): string {
  const doc = new Document(quiz);
  doc.commentBefore = ' yaml-language-server: $schema=./schema.json';
  visit(doc, {
    Pair(_, pair) {
      if (!isScalar(pair.key) || !isScalar(pair.value)) return;
      const key = String(pair.key.value);
      if (TEXT_KEYS.has(key)) pair.value.type = Scalar.BLOCK_LITERAL;
      if (key === 'set') pair.value.type = Scalar.QUOTE_DOUBLE;
    },
  });
  return doc.toString({ lineWidth: 0, indentSeq: true });
}

const EXTRA_TITLES: Record<string, string> = {
  '08': 'HW2: The Alien Genome (setup, methods and interpretation)',
  '09': 'Cross-session synthesis: questions linking sessions 1 to 7',
};

export function migrateFile(mdPath: string, sessionTitles: Record<string, string>, takenIds: Set<string>): QuizFile {
  const base = path.basename(mdPath, '.md');
  const set = base.slice(0, 2);
  const parsed = parseQuizMarkdown(fs.readFileSync(mdPath, 'utf8'), base);
  const title = sessionTitles[set] ?? EXTRA_TITLES[set];
  if (!title) throw new Error(`${base}: no title for set ${set}`);
  const quiz: QuizFile = {
    set: set as QuizFile['set'],
    title,
    ...(parsed.description !== undefined ? { description: parsed.description } : {}),
    questions: parsed.questions.map((q) => {
      const id = questionId(set, q.topic, takenIds);
      takenIds.add(id);
      return {
        id,
        topic: q.topic,
        status: 'published' as const,
        stem: q.stem,
        options: q.options,
        answer: q.answer,
        explanation: q.explanation,
      };
    }),
  };
  return quiz;
}

function main(): void {
  const checkOnly = process.argv.includes('--check');
  const sessions = parseYaml(fs.readFileSync(SESSIONS_FILE, 'utf8')) as { quizSet: string | null; title: string }[];
  const titles = Object.fromEntries(sessions.filter((s) => s.quizSet).map((s) => [s.quizSet as string, s.title]));
  const mdFiles = fs.readdirSync(QUIZ_DIR).filter((f) => /^\d\d-.*\.md$/.test(f)).sort();
  if (mdFiles.length === 0) throw new Error(`no Markdown quiz files in ${QUIZ_DIR}`);
  const taken = new Set<string>();
  let total = 0;
  for (const f of mdFiles) {
    const mdPath = path.join(QUIZ_DIR, f);
    const quiz = migrateFile(mdPath, titles, taken);
    const yamlText = toQuizYaml(quiz);
    const back = parseYaml(yamlText) as QuizFile;
    const original = roundTripBody(fs.readFileSync(mdPath, 'utf8'));
    if (renderQuizMarkdownBody(back) !== original) throw new Error(`${f}: round trip is not byte-identical`);
    total += quiz.questions.length;
    if (!checkOnly) fs.writeFileSync(mdPath.replace(/\.md$/, '.yaml'), yamlText);
    console.log(`${f}: ${quiz.questions.length} questions, round trip ok`);
    for (const q of quiz.questions) console.log(`  ${q.id}`);
  }
  console.log(`${total} questions in ${mdFiles.length} files${checkOnly ? ' (check only)' : ''}`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
