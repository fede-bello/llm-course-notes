import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { checkSchemaFile, checkSessions, schemaText } from '../../scripts/validate-questions';
import { buildPayload, loadQuiz, loadQuizFile, questionHash } from '../../src/lib/content/loadQuestions';
import { QUIZ_DIR, QUIZ_SCHEMA_FILE, SESSIONS_FILE } from '../../src/lib/content/paths';

const FILE = '04-post-training-and-alignment.yaml';

/** A valid file with one question; the stem sits on line 9, option A on line 12. */
function quizYaml(q: Partial<Record<string, string>> = {}, head = 'set: "04"'): string {
  const field = (k: string, v: string) => q[k] ?? v;
  return [
    head,
    'title: Post-training and alignment',
    'questions:',
    `  - id: ${field('id', '04-dpo-reference-model')}`,
    '    topic: |-',
    `      ${field('topic', 'DPO reference model')}`,
    `    status: ${field('status', 'published')}`,
    '    stem: |-',
    `      ${field('stem', 'In DPO, what role does $\\pi_{\\text{ref}}$ play?')}`,
    '    options:',
    '      A: |-',
    `        ${field('A', 'It anchors the policy')}`,
    '      B: |-',
    `        ${field('B', 'It is the reward model')}`,
    '      C: |-',
    `        ${field('C', 'It samples the preference pairs')}`,
    '      D: |-',
    `        ${field('D', 'It is discarded after SFT')}`,
    `    answer: ${field('answer', 'A')}`,
    '    explanation: |-',
    `      ${field('explanation', '**A.** The KL term keeps the policy close to it.')}`,
    ...(q.extra ? [q.extra] : []),
    '',
  ].join('\n');
}

function check(text: string, file = FILE) {
  const errors: string[] = [];
  const warnings: string[] = [];
  const res = loadQuizFile(path.join(QUIZ_DIR, file), text, errors, warnings);
  return { errors, warnings, res };
}

const at = (line: number, msg: string, id = '04-dpo-reference-model') => `course/quiz/${FILE}:${line} [${id}] ${msg}`;

describe('question validator', () => {
  it('accepts a valid file and renders it', () => {
    const { errors, warnings, res } = check(quizYaml());
    expect(errors).toEqual([]);
    expect(warnings).toEqual([]);
    expect(res?.questions[0].stemHtml).toContain('class="katex"');
    expect(res?.questions[0].topicHtml).toBe('DPO reference model');
  });

  it('reports YAML syntax errors with their line', () => {
    const { errors } = check(quizYaml().replace('    answer: A', '    answer: [A'));
    expect(errors[0]).toMatch(new RegExp(`^course/quiz/${FILE}:\\d+ YAML does not parse: `));
  });

  it('rejects an unquoted set with a hint', () => {
    expect(check(quizYaml({}, 'set: 04')).errors).toEqual([`course/quiz/${FILE}:1 set must be a quoted string like "04", not the number 4 (at set)`]);
  });

  it('rejects a set that does not match the file name', () => {
    expect(check(quizYaml({ id: '05-x' }, 'set: "05"')).errors).toEqual([`course/quiz/${FILE}:1 set "05" does not match the file name prefix "04"`]);
  });

  it('rejects an answer that is not a letter', () => {
    expect(check(quizYaml({ answer: 'E' })).errors).toEqual([at(19, 'answer "E" is not one of A, B, C, D (at questions.0.answer)')]);
  });

  it('rejects a missing field', () => {
    const text = quizYaml().replace(/ {4}explanation: \|-\n[^\n]*\n/, '');
    expect(check(text).errors).toEqual([at(4, 'missing field "explanation" (at questions.0.explanation)')]);
  });

  it('rejects an unknown field', () => {
    expect(check(quizYaml({ extra: '    difficulty: hard' })).errors).toEqual([at(4, 'unknown field "difficulty" (at questions.0)')]);
  });

  it('rejects a fifth option', () => {
    const text = quizYaml().replace('    answer: A', '      E: |-\n        Fifth\n    answer: A');
    expect(check(text).errors).toEqual([at(11, 'options must have exactly the keys A, B, C, D (found E) (at questions.0.options)')]);
  });

  it('rejects ids that do not follow the pattern', () => {
    expect(check(quizYaml({ id: '05-dpo' })).errors).toEqual([at(4, 'id must start with "04-"', '05-dpo')]);
    expect(check(quizYaml({ id: '04-DPO_ref' })).errors).toEqual([at(4, 'id must be kebab case (lowercase letters, digits and single dashes)', '04-DPO_ref')]);
    const long = `04-${'a'.repeat(58)}`;
    expect(check(quizYaml({ id: long })).errors).toEqual([at(4, 'id is 61 characters long, the maximum is 60', long)]);
  });

  it('rejects an explanation that does not start with the answer', () => {
    expect(check(quizYaml({ explanation: '**B.** Wrong letter.' })).errors).toEqual([at(20, 'explanation must start with "**A.**" (the answer)')]);
  });

  it('rejects duplicate and empty options', () => {
    expect(check(quizYaml({ C: 'It anchors the policy' })).errors).toEqual([at(15, 'option C has the same text as option A')]);
    expect(check(quizYaml({ D: '' })).errors).toEqual([at(17, 'option D is empty')]);
  });

  it('rejects raw HTML such as a script tag in a stem', () => {
    expect(check(quizYaml({ stem: 'Hi <script>alert(1)</script> there?' })).errors).toEqual([
      at(9, 'stem contains raw HTML "<script>"; put tokens like <pad> in backticks'),
      at(9, 'stem contains raw HTML "</script>"; put tokens like <pad> in backticks'),
    ]);
  });

  it('accepts tokens in backticks and comparisons inside math', () => {
    expect(check(quizYaml({ stem: 'Why is `<pad>` masked when predicting $y_{<t}$?' })).errors).toEqual([]);
  });

  it('rejects non-http links and images', () => {
    expect(check(quizYaml({ stem: 'See [this](javascript:alert(1)).' })).errors).toEqual([
      at(9, 'stem links to "javascript:alert(1)"; only http(s) URLs are allowed'),
    ]);
    expect(check(quizYaml({ stem: 'Look ![x](https://e.com/a.png)' })).errors).toEqual([at(9, 'stem contains an image; images are not allowed')]);
    expect(check(quizYaml({ stem: 'See [the paper](https://arxiv.org/abs/1706.03762).' })).errors).toEqual([]);
  });

  it('rejects em dashes and double dashes in prose but not in code or math', () => {
    expect(check(quizYaml({ A: 'It anchors \u2014 the policy' })).errors).toEqual([
      at(12, 'option A contains an em dash (U+2014); use a comma, colon or parentheses'),
    ]);
    expect(check(quizYaml({ A: 'It anchors -- the policy' })).errors).toEqual([at(12, 'option A contains "--" in prose; use a comma, colon or parentheses')]);
    expect(check(quizYaml({ A: 'Run `pip install --upgrade` and $x--y$' })).errors).toEqual([]);
  });

  it('rejects math that KaTeX cannot parse', () => {
    const { errors } = check(quizYaml({ stem: 'What is $\\frac{a}{b$?' }));
    expect(errors).toHaveLength(1);
    expect(errors[0]).toMatch(new RegExp(`^course/quiz/${FILE}:8 \\[04-dpo-reference-model\\] stem has math KaTeX cannot parse: .*\\(write a literal dollar sign as \\\\\\$\\)$`));
  });

  it('rejects double-quoted text fields, where YAML eats LaTeX backslashes', () => {
    const optionA = (yaml: string) => quizYaml().replace('      A: |-\n        It anchors the policy', () => `      A: ${yaml}`);
    const msg = 'option A is a double-quoted YAML string, where a backslash starts an escape ("\\theta" becomes a tab and "heta"); write it as a |- block (see "The |- rule" in CONTRIBUTING.md)';
    for (const latex of ['$\\theta$', '$\\nabla$', '$\\tau$']) {
      const { errors, res } = check(optionA(`"${latex}"`));
      expect(errors, latex).toEqual([at(11, msg)]);
      expect(res?.quiz.questions[0].options.A).not.toContain('\\');
    }
    expect(check(optionA("'$\\theta$'")).errors).toEqual([]);
  });

  it('rejects control characters in any text field', () => {
    const { errors } = check(quizYaml().replace('      A: |-\n        It anchors the policy', '      A: "$\\frac{a}{b}$"'));
    expect(errors).toContain(at(11, 'option A contains the control character U+000C; write the text as a |- block and remove it'));
    expect(errors.some((e) => e.includes('option A is a double-quoted YAML string'))).toBe(true);
    expect(check(quizYaml({ stem: 'Bell \u0007 here?' })).errors).toEqual([at(9, 'stem contains the control character U+0007; write the text as a |- block and remove it')]);
    expect(check(quizYaml().replace('title: Post-training and alignment', 'title: "Post\\btraining"')).errors).toEqual([
      `course/quiz/${FILE}:2 title contains the control character U+0008; write the text as a |- block and remove it`,
    ]);
  });

  it('rejects KaTeX commands the site does not trust, such as \\href and \\htmlId', () => {
    expect(check(quizYaml({ stem: 'Click $\\href{javascript:alert(1)}{x}$ and $\\htmlId{a}{y}$?' })).errors).toEqual([
      at(8, 'stem uses \\href in math, which the site does not render; use a Markdown link or plain text instead'),
      at(8, 'stem uses \\htmlId in math, which the site does not render; use a Markdown link or plain text instead'),
    ]);
  });

  it('requires a source on proposed questions', () => {
    expect(check(quizYaml({ status: 'proposed' })).errors).toEqual([at(7, 'a proposed question needs a source (the summary section it comes from)')]);
    expect(check(quizYaml({ status: 'proposed', extra: '    source: |-\n      Summary 04, section 5' })).errors).toEqual([]);
  });

  it('warns about a long correct option and a long stem', () => {
    const { errors, warnings } = check(quizYaml({ A: 'It anchors the policy so that the KL penalty has a fixed point', stem: `${'x'.repeat(401)}?` }));
    expect(errors).toEqual([]);
    expect(warnings).toEqual([
      at(11, 'correct option is 2.0x the longest distractor; it may give the answer away'),
      at(8, 'stem is 402 characters long (over 400)'),
    ]);
  });

  it('reports duplicate ids across files and warns on unbalanced letters', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'quiz-'));
    const many = (set: string, n: number) =>
      [`set: "${set}"`, 'title: T', 'questions:']
        .concat(
          Array.from({ length: n }, (_, i) =>
            quizYaml({ id: `${set}-q${i}`, A: `a${i}` }, '')
              .split('\n')
              .slice(3)
              .join('\n')
              .trimEnd(),
          ),
        )
        .join('\n');
    fs.writeFileSync(path.join(dir, '01-a.yaml'), many('01', 8));
    fs.writeFileSync(path.join(dir, '02-b.yaml'), many('02', 1).replace('02-q0', '01-q0'));
    const res = loadQuiz(dir);
    expect(res.errors.some((e) => /02-b\.yaml:4 \[01-q0\] id must start with "02-"/.test(e))).toBe(true);
    expect(res.errors.some((e) => /02-b\.yaml:4 \[01-q0\] duplicate id, already used at .*01-a\.yaml:4$/.test(e))).toBe(true);
    expect(res.warnings.some((e) => /01-a\.yaml:4 answer A is 100% of the published answers in this set \(over 40%\)/.test(e))).toBe(true);
    fs.rmSync(dir, { recursive: true });
  });
});

describe('real course content', () => {
  const res = loadQuiz();

  it('has 419 valid published questions in 9 sets', () => {
    expect(res.errors).toEqual([]);
    expect(res.questions).toHaveLength(419);
    expect(res.questions.every((q) => q.status === 'published')).toBe(true);
    expect(res.sets.map((s) => s.id)).toEqual(['01', '02', '03', '04', '05', '06', '07', '08', '09']);
    expect(res.sets.find((s) => s.id === '08')).toMatchObject({ kind: 'hw2', count: 44 });
    expect(res.sets.find((s) => s.id === '08')?.descriptionHtml).toMatch(/^<p>These questions/);
    expect(res.sets.find((s) => s.id === '03')).toMatchObject({ kind: 'session', session: 3 });
    expect(res.sets.find((s) => s.id === '09')?.kind).toBe('cross');
  });

  it('renders no KaTeX error and no script tag', () => {
    const json = JSON.stringify(res.questions);
    expect(json).not.toContain('katex-error');
    expect(json).not.toMatch(/<script/i);
    expect(json).not.toContain('\u2014');
  });

  it('matches the committed schema.json and a valid sessions.yaml', () => {
    expect(checkSchemaFile()).toEqual([]);
    expect(fs.readFileSync(QUIZ_SCHEMA_FILE, 'utf8')).toBe(schemaText());
    expect(checkSessions(SESSIONS_FILE, new Set(res.sets.map((s) => s.id)))).toEqual([]);
  });
});

describe('payload', () => {
  const base = loadQuiz();
  const proposed = { ...base.questions[0], id: '01-new', status: 'proposed' as const };

  it('hides proposed questions unless asked', () => {
    const prod = buildPayload({ sets: base.sets, questions: [...base.questions, proposed] }, false, 'T');
    expect(prod.questions).toHaveLength(419);
    expect(prod.sets.find((s) => s.id === '01')?.count).toBe(42);
    const preview = buildPayload({ sets: base.sets, questions: [...base.questions, proposed] }, true, 'T');
    expect(preview.questions).toHaveLength(420);
    expect(preview.sets.find((s) => s.id === '01')?.count).toBe(43);
    expect(preview).toMatchObject({ version: 1, builtAt: 'T' });
  });

  it('hashes source Markdown of stem, options and answer only', () => {
    const q = { stem: 's', options: { A: 'a', B: 'b', C: 'c', D: 'd' }, answer: 'A' as const };
    expect(questionHash(q)).toMatch(/^[0-9a-f]{10}$/);
    expect(questionHash({ ...q, answer: 'B' })).not.toBe(questionHash(q));
    expect(questionHash({ ...q })).toBe(questionHash(q));
  });

  it('keeps the committed fixture in the payload shape', () => {
    const fixture = JSON.parse(fs.readFileSync(path.join(__dirname, '../fixtures/questions.json'), 'utf8'));
    expect(fixture.version).toBe(1);
    expect(fixture.questions).toHaveLength(10);
    const keys = ['id', 'set', 'topicHtml', 'topicText', 'stemHtml', 'stemText', 'options', 'answer', 'explanationHtml', 'status', 'hash'];
    for (const q of fixture.questions) for (const k of keys) expect(q).toHaveProperty(k);
    expect(fixture.sets.reduce((n: number, s: { count: number }) => n + s.count, 0)).toBe(10);
  });
});
