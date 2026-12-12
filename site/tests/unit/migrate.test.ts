import fs from 'node:fs';
import path from 'node:path';
import { parse as parseYaml } from 'yaml';
import { describe, expect, it } from 'vitest';
import { parseQuizMarkdown, renderQuizMarkdownBody, roundTripBody, toQuizYaml } from '../../scripts/migrate-quiz-md';
import { questionId } from '../../src/lib/content/slugify';
import type { QuizFile } from '../../src/lib/content/schema';

const MD_DIR = path.join(__dirname, '../fixtures/quiz-md');
const mdFiles = fs.readdirSync(MD_DIR).filter((f) => f.endsWith('.md')).sort();

function migrate(md: string, set: string): QuizFile {
  const parsed = parseQuizMarkdown(md, set);
  const taken = new Set<string>();
  return {
    set: set as QuizFile['set'],
    title: 'T',
    ...(parsed.description !== undefined ? { description: parsed.description } : {}),
    questions: parsed.questions.map((q) => {
      const id = questionId(set, q.topic, taken);
      taken.add(id);
      return { id, topic: q.topic, status: 'published' as const, stem: q.stem, options: q.options, answer: q.answer, explanation: q.explanation };
    }),
  };
}

describe('Markdown to YAML migration', () => {
  it('round trips all 419 original questions byte for byte', () => {
    let total = 0;
    for (const f of mdFiles) {
      const md = fs.readFileSync(path.join(MD_DIR, f), 'utf8');
      const quiz = migrate(md, f.slice(0, 2));
      const back = parseYaml(toQuizYaml(quiz)) as QuizFile;
      expect(back).toEqual(quiz);
      expect(renderQuizMarkdownBody(back)).toBe(roundTripBody(md));
      total += quiz.questions.length;
    }
    expect(mdFiles).toHaveLength(9);
    expect(total).toBe(419);
  });

  it('writes every text field as a literal block and quotes the set', () => {
    const md = fs.readFileSync(path.join(MD_DIR, '01-language-models-and-tokenizers.md'), 'utf8');
    const out = toQuizYaml(migrate(md, '01'));
    expect(out.startsWith('# yaml-language-server: $schema=./schema.json\n')).toBe(true);
    expect(out).toContain('set: "01"\n');
    expect(out).toMatch(/\n {6}A: \|-\n {8}`<\|im_start\|>`/);
    expect(out).not.toMatch(/(topic|stem|explanation|[ABCD]): (?!\|-)/);
  });

  it('keeps the HW2 header paragraph as the description', () => {
    const md = fs.readFileSync(path.join(MD_DIR, '08-hw2-alien-genome.md'), 'utf8');
    expect(parseQuizMarkdown(md).description).toMatch(/^These questions test the design of the homework/);
    expect(parseQuizMarkdown(fs.readFileSync(path.join(MD_DIR, '02-transformers.md'), 'utf8')).description).toBeUndefined();
  });

  const good = [
    '# Title (1 questions)',
    '',
    '### Q1. Topic',
    'Stem?',
    '',
    '- A. a',
    '- B. b',
    '- C. c',
    '- D. d',
    '',
    '<details><summary>Answer</summary>',
    '',
    '**B.** Because.',
    '</details>',
    '',
    'Correct letters: A 0, B 1, C 0, D 0.',
    '',
  ].join('\n');

  it('parses a well formed block', () => {
    const q = parseQuizMarkdown(good).questions[0];
    expect(q).toEqual({ topic: 'Topic', stem: 'Stem?', options: { A: 'a', B: 'b', C: 'c', D: 'd' }, answer: 'B', explanation: '**B.** Because.' });
  });

  it.each([
    ['a missing option', good.replace('- D. d\n', ''), /Q1: block does not match/],
    ['a fifth option', good.replace('- D. d\n', '- D. d\n- E. e\n'), /Q1: block does not match/],
    ['an explanation without a letter', good.replace('**B.** Because.', 'Because.'), /Q1: explanation does not start/],
    ['a numbering gap', good.replace('### Q1.', '### Q2.'), /expected Q1, found Q2/],
    ['no Correct letters line', good.replace(/Correct letters[^\n]*\n/, ''), /missing final "Correct letters"/],
  ])('fails loudly on %s', (_name, md, err) => {
    expect(() => parseQuizMarkdown(md)).toThrow(err);
  });
});
