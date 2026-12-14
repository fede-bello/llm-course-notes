import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { checkMaterials, checkSchemaFile, checkSessions, quizFileSets, schemaText } from '../../scripts/validate-questions';
import { buildPayload, loadQuiz, loadQuizFile, OFFICIAL_FILE, questionHash } from '../../src/lib/content/loadQuestions';
import { compareSets, type SetId } from '../../src/lib/content/types';
import { QUIZ_DIR, QUIZ_SCHEMA_FILE, SESSIONS_FILE } from '../../src/lib/content/paths';

const FILE = '04-post-training-and-alignment.yaml';

/** A valid file with one question; the stem sits on line 9, option A on line 12, source on 22, the first ref on 25. */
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
    '    source: |-',
    `      ${field('source', 'Summary 04, section 4 (Direct preference optimization)')}`,
    '    refs:',
    `      ${field('refs', '- { material: 04-slides, anchor: "the-dpo-loss", label: "The DPO loss" }')}`,
    ...(q.extra ? [q.extra] : []),
    '',
  ].join('\n');
}

/** A file of set `set` with one question per entry of `qs`, each overriding fields of the default question. */
function quizYamlMany(set: string, qs: Partial<Record<string, string>>[]): string {
  return [`set: "${set}"`, 'title: T', 'questions:']
    .concat(qs.map((q) => quizYaml(q, '').split('\n').slice(3).join('\n').trimEnd()))
    .join('\n');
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

  it('reports YAML syntax errors with their line and the nearest question id', () => {
    const { errors, res } = check(quizYaml().replace('    answer: A', '    answer: [A'));
    expect(res).toBeUndefined();
    expect(errors[0]).toMatch(new RegExp(`^course/quiz/${FILE}:(19|20) \\[04-dpo-reference-model\\] YAML does not parse: `));

    const two = quizYamlMany('04', [{ id: '04-first' }, { id: '04-second', answer: '[A' }]);
    expect(check(two).errors[0]).toMatch(new RegExp(`^course/quiz/${FILE}:\\d+ \\[04-second\\] YAML does not parse: `));
    expect(check('set: "04"\ntitle: [T\n').errors[0]).toMatch(new RegExp(`^course/quiz/${FILE}:\\d+ YAML does not parse: `));
  });

  it('validates every question even when one fails the schema', () => {
    const text = quizYamlMany('04', [{ id: '04-bad-answer', answer: 'E' }, { id: '04-good' }, { id: '04-unknown-field', extra: '    difficulty: hard' }]);
    const { errors, res } = check(text);
    expect(errors).toEqual([
      'course/quiz/04-post-training-and-alignment.yaml:19 [04-bad-answer] answer "E" is not one of A, B, C, D (at questions.0.answer)',
      'course/quiz/04-post-training-and-alignment.yaml:48 [04-unknown-field] unknown field "difficulty" (at questions.2)',
    ]);
    expect(res?.questions.map((q) => q.id)).toEqual(['04-good']);
    expect(res?.set).toMatchObject({ id: '04', count: 1 });
  });

  it('still checks questions when the file header is invalid', () => {
    const { errors, res } = check(quizYaml({ answer: 'E' }, 'set: 04'));
    expect(res).toBeUndefined();
    expect(errors).toEqual([
      `course/quiz/${FILE}:1 set must be a quoted string like "04", not the number 4 (at set)`,
      at(19, 'answer "E" is not one of A, B, C, D (at questions.0.answer)'),
    ]);
  });

  it('does not report "has no file" for a quiz file that exists but fails to load', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'quiz-'));
    fs.writeFileSync(path.join(dir, '02-b.yaml'), 'set: "02"\ntitle: [T\n');
    const res = loadQuiz(dir);
    expect(res.sets).toEqual([]);
    expect(res.errors).toHaveLength(1);
    expect([...quizFileSets(dir)]).toEqual(['02']);
    expect(checkSessions(SESSIONS_FILE, quizFileSets(dir)).some((e) => e.includes('quiz set "02"'))).toBe(false);
    expect(checkSessions(SESSIONS_FILE, quizFileSets(dir)).some((e) => e.includes('quiz set "01" has no file'))).toBe(true);
    fs.rmSync(dir, { recursive: true });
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

  it('renders a code block that keeps its spaces and takes keyboard focus', () => {
    const { errors, res } = check(quizYaml({ stem: 'Look:\n\n      ```python\n      x = f(a)      # (B, T)\n          y = "--"\n      ```' }));
    expect(errors).toEqual([]);
    const html = res!.questions[0].stemHtml;
    expect(html).toContain('<pre tabindex="0" role="group" aria-label="Code"><code class="language-python">x = f(a)      # (B, T)\n    y = "--"\n</code></pre>');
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
      expect(res?.sources[0].options.A).not.toContain('\\');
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

  it('requires source and refs, also on published questions', () => {
    const noSource = quizYaml().replace(/ {4}source: \|-\n[^\n]*\n/, '');
    expect(check(noSource).errors).toEqual([at(4, 'missing field "source" (at questions.0.source)')]);
    const noRefs = quizYaml().replace(/ {4}refs:\n[^\n]*\n/, '');
    expect(check(noRefs).errors).toEqual([at(4, 'missing field "refs" (at questions.0.refs)')]);
    expect(check(quizYaml({ source: '' })).errors).toEqual([at(22, 'source is empty')]);
  });

  it('rejects a source that names a summary or section that does not exist', () => {
    expect(check(quizYaml({ source: 'Summary 04, section 42 (Nothing)' })).errors).toEqual([at(22, 'source: summary 04 has no section 42')]);
    expect(check(quizYaml({ source: 'Summary 12, section 1' })).errors).toEqual([at(22, 'source: there is no summary 12')]);
    const { errors } = check(quizYaml({ source: 'Section 4' }));
    expect(errors).toHaveLength(1);
    expect(errors[0]).toContain('source: "Section 4" must name a summary section, like "Summary 04, section 4 (Title)"');
    expect(check(quizYaml({ source: 'HW2 statement, Part 2' })).errors).toEqual([]);
  });

  describe('refs', () => {
    const ref = (refs: string) => check(quizYaml({ refs }));

    it.each([
      ['a page', '- { material: 01-slides, pages: "22" }'],
      ['a range', '- { material: 03-slides-1, pages: "40-42" }'],
      ['the slides of session 8', '- { material: 08-slides, anchor: "the-logit-lens", label: "The logit lens" }'],
      ['notes', '- { material: 04-notes, anchor: "kto", label: "KTO" }'],
      ['a notebook', '- { material: 02-notebook, label: "A single attention head" }'],
      ['the statement', '- { material: 08-statement, label: "Part 2, The model" }'],
    ])('accepts %s', (_name, refs) => {
      expect(ref(refs).errors).toEqual([]);
    });

    it.each([
      ['an unknown material', '- { material: 01-slide, pages: "22" }', /^unknown material "01-slide"; use one of 01-slides, 02-perspectives, .*08-statement$/],
      ['the optional post', '- { material: 01-post, label: "Intro" }', /^material "01-post" \(Optional reading: .*\) cannot be used in refs/],
      ['the recording', '- { material: 04-recording, label: "Intro" }', /^material "04-recording" .* cannot be used in refs/],
      ['a PDF without pages', '- { material: 01-slides }', /^a ref to 01-slides needs pages; "pages" is missing$/],
      ['a label on a PDF', '- { material: 01-slides, pages: "22", label: "x" }', /^a ref to 01-slides takes only pages, not "label"$/],
      ['pages on HTML slides', '- { material: 04-slides, pages: "3", anchor: "a", label: "b" }', /^a ref to 04-slides takes only anchor and label, not "pages"$/],
      ['an anchor without label', '- { material: 04-notes, anchor: "kto" }', /^a ref to 04-notes needs anchor and label; "label" is missing$/],
      ['an anchor on a notebook', '- { material: 04-notebook, anchor: "a", label: "b" }', /^a ref to 04-notebook takes only label, not "anchor"$/],
      ['a descending range', '- { material: 01-slides, pages: "42-40" }', /^pages "42-40" must be one PDF page/],
      ['page 0', '- { material: 01-slides, pages: "0" }', /^pages "0" must be one PDF page/],
      ['a page with p.', '- { material: 01-slides, pages: "p. 3" }', /^pages "p. 3" must be one PDF page/],
      ['an unquoted page', '- { material: 01-slides, pages: 22 }', /^pages must be a quoted string like "22" or "40-42", not 22 \(at questions\.0\.refs\.0\.pages\)$/],
      ['an anchor with #', '- { material: 04-slides, anchor: "#/kto", label: "KTO" }', /^anchor "#\/kto" must be the bare id/],
      ['LaTeX in a label', "- { material: 04-slides, anchor: \"kto\", label: '$\\beta$' }", /must be plain text, without LaTeX/],
      ['an unknown key', '- { material: 01-slides, page: "22" }', /^unknown field "page"/],
      ['a bare id', '- 01-slides', /^each ref must look like - \{ material: 01-slides, pages: "22" \}/],
      ['a ref without the dash', '{ material: 01-slides, pages: "22" }', /^refs must be a list, with each line like - \{/],
      ['a fifth item', Array.from({ length: 5 }, (_, i) => `- { material: 01-slides, pages: "${i + 1}" }`).join('\n      '), /^refs must have 1 to 4 items/],
    ])('rejects %s', (_name, refs, message) => {
      const { errors } = ref(refs);
      expect(errors).toHaveLength(1);
      const m = new RegExp(`^course/quiz/${FILE}:(\\d+) \\[04-dpo-reference-model\\] (.*)$`).exec(errors[0])!;
      expect(Number(m[1])).toBe(25);
      expect(m[2]).toMatch(message);
    });

    it('rejects an empty list', () => {
      expect(check(quizYaml().replace(/refs:\n[^\n]*\n/, 'refs: []\n')).errors).toEqual([at(24, 'refs must have 1 to 4 items (at questions.0.refs)')]);
    });
  });

  it.each([
    '**A.** It anchors the policy (section 4).',
    '**A.** It anchors the policy. (Section 5, Safety.)',
    '**A.** It anchors the policy (Session 2, §5, lab "a single (attention) head").',
    '**A.** It anchors the policy (slide 12).',
    '**A.** It anchors the policy (statement, Part 2).',
    '**A.** It anchors the policy, see section 4 for the proof.',
  ])('rejects an explanation that points to a section: %s', (explanation) => {
    const { errors } = check(quizYaml({ explanation }));
    expect(errors).toHaveLength(1);
    expect(errors[0]).toMatch(/:21 \[04-dpo-reference-model\] explanation (ends with|contains) the pointer ".*"; move it to source/);
  });

  it.each([
    'The slide says it anchors the policy.',
    'The lecture explicitly shows this.',
    'The slides cross out option B.',
    'As the course notes, it anchors.',
    'Session 2 also notes that it anchors.',
    'According to the lecture notes, it anchors.',
  ])('rejects an explanation that argues from the material: %s', (text) => {
    const { errors } = check(quizYaml({ explanation: `**A.** ${text}` }));
    expect(errors).toHaveLength(1);
    expect(errors[0]).toMatch(/explanation argues from the material \(".*"\); give the reason itself/);
  });

  it.each([
    'The KL term keeps the policy close (and B is the reward model).',
    'It grows with the session (part of the context is reused).',
    'Each slide of the window shows the model $W$ tokens.',
    'The model of course shows no change (a sliding window).',
    'The harness notes the file name and the summary lists what was done.',
    'In the GPU example of the lecture, memory traffic takes 10 times longer.',
    'Nothing in the statement says codons are equally frequent.',
  ])('accepts ordinary prose: %s', (text) => {
    expect(check(quizYaml({ explanation: `**A.** ${text}` })).errors).toEqual([]);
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
    const many = (set: string, n: number) => quizYamlMany(set, Array.from({ length: n }, (_, i) => ({ id: `${set}-q${i}`, A: `a${i}` })));
    fs.writeFileSync(path.join(dir, '01-a.yaml'), many('01', 8));
    fs.writeFileSync(path.join(dir, '02-b.yaml'), many('02', 1).replace('02-q0', '01-q0'));
    const res = loadQuiz(dir);
    expect(res.errors.some((e) => /02-b\.yaml:4 \[01-q0\] id must start with "02-"/.test(e))).toBe(true);
    expect(res.errors.some((e) => /02-b\.yaml:4 \[01-q0\] duplicate id, already used at .*01-a\.yaml:4$/.test(e))).toBe(true);
    expect(res.warnings.some((e) => /01-a\.yaml:4 answer A is 100% of the published answers in this set \(over 40%\)/.test(e))).toBe(true);
    fs.rmSync(dir, { recursive: true });
  });
});

/** official.yaml with one question per entry of `qs`; the question in quizYaml() plus its own set. */
function officialYaml(qs: Partial<Record<string, string>>[], head = 'title: Official practice questions\nofficial: true'): string {
  return [head, 'questions:', ...qs.map(({ set = '"04"', ...q }) => quizYaml({ ...q, extra: `    set: ${set}` }, '').split('\n').slice(3).join('\n').trimEnd())].join('\n');
}

describe('official questions', () => {
  const official = (...args: Parameters<typeof officialYaml>) => check(officialYaml(...args), OFFICIAL_FILE);
  const messages = (errors: string[]) => errors.map((e) => e.replace(/^course\/quiz\/official\.yaml:\d+ /, ''));

  it('loads a file whose questions name their own set', () => {
    const { errors, warnings, res } = official([{ id: 'official-01' }, { id: 'official-21', set: '"10"' }]);
    expect(errors).toEqual([]);
    expect(warnings).toEqual([]);
    expect(res?.set).toBeUndefined();
    expect(res?.questions.map((q) => [q.id, q.set, q.official])).toEqual([
      ['official-01', '04', true],
      ['official-21', '10', true],
    ]);
  });

  it.each([
    ['another id', { id: '04-dpo' }, '[04-dpo] id must be "official-" and a number from 01 to 36, as in the teachers\' document; new questions go in the other files'],
    ['a number the document does not have', { id: 'official-37' }, '[official-37] id must be "official-" and a number from 01 to 36, as in the teachers\' document; new questions go in the other files'],
    ['a proposal', { id: 'official-01', status: 'proposed' }, '[official-01] status must be "published": official.yaml only holds the teachers\' questions, propose yours in the file of its session (at questions.0.status)'],
    ['another set', { id: 'official-01', set: '"03"' }, '[official-01] set must be one of 02, 04, 06, 10 (quoted), not "03" (at questions.0.set)'],
    ['an unquoted set', { id: 'official-01', set: '10' }, '[official-01] set must be one of 02, 04, 06, 10 (quoted), not 10 (at questions.0.set)'],
    ['a wrong letter', { id: 'official-01', answer: 'B' }, '[official-01] explanation must start with "**B.**" (the answer)'],
    ['two equal options', { id: 'official-01', B: 'It anchors the policy' }, '[official-01] option B has the same text as option A'],
    ['an unknown ref', { id: 'official-01', refs: '- { material: 04-slides }' }, '[official-01] a ref to 04-slides needs anchor and label; "anchor" is missing'],
  ])('rejects %s', (_name, q, message) => {
    expect(messages(official([q]).errors)).toContain(message);
  });

  it('rejects a contributor in official.yaml', () => {
    expect(messages(official([{ id: 'official-01', set: '"04"\n    author: someone' }]).errors)).toEqual(['[official-01] unknown field "author" (at questions.0)']);
  });

  it('keeps the wording of the teachers: no check on style or length', () => {
    const { errors, warnings } = official([
      { id: 'official-01', explanation: '**A.** The lecture shows it (section 4).', A: 'It anchors the policy so that the KL penalty has a fixed point', stem: `${'x'.repeat(401)}?` },
    ]);
    expect(errors).toEqual([]);
    expect(warnings).toEqual([]);
  });

  it('only accepts `official` and per-question sets in official.yaml', () => {
    expect(check(quizYaml({}, 'set: "04"\nofficial: true')).errors).toEqual([`course/quiz/${FILE}:1 unknown field "official"`]);
    expect(check(quizYaml({ extra: '    set: "04"' })).errors).toEqual([at(4, 'unknown field "set" (at questions.0)')]);
    expect(check(quizYaml({ id: 'official-01' })).errors).toEqual([at(4, 'id must start with "04-"', 'official-01')]);
    expect(official([{ id: 'official-01' }], 'title: T').errors).toHaveLength(1);
    expect(official([{ id: 'official-01' }], 'title: T\nofficial: false').errors).toHaveLength(1);
  });

  it('merges them first into their sets, with set 10 between 07 and 08', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'quiz-'));
    for (const set of ['02', '07', '08', '10']) fs.writeFileSync(path.join(dir, `${set}-x.yaml`), quizYamlMany(set, [{ id: `${set}-a` }, { id: `${set}-b` }]));
    fs.writeFileSync(path.join(dir, OFFICIAL_FILE), officialYaml([{ id: 'official-01', set: '"02"' }, { id: 'official-02', set: '"02"' }, { id: 'official-33', set: '"10"' }]));
    const res = loadQuiz(dir);
    expect(res.errors).toEqual([]);
    expect(res.questions.map((q) => q.id)).toEqual([
      'official-01', 'official-02', '02-a', '02-b', '07-a', '07-b', 'official-33', '10-a', '10-b', '08-a', '08-b',
    ]);
    expect(res.sets.map((s) => [s.id, s.count])).toEqual([['02', 4], ['07', 2], ['10', 3], ['08', 2]]);
    expect(res.sets.find((s) => s.id === '10')).toMatchObject({ kind: 'session', session: 8 });
    expect([...quizFileSets(dir)]).toEqual(['02', '07', '08', '10']);
    const payload = buildPayload(res, false, 'T');
    expect(payload.questions.filter((q) => q.official).map((q) => q.id)).toEqual(['official-01', 'official-02', 'official-33']);
    expect(payload.questions.find((q) => q.id === '02-a')).not.toHaveProperty('official');

    fs.rmSync(path.join(dir, '10-x.yaml'));
    expect(loadQuiz(dir).errors).toEqual([expect.stringContaining('has questions of set "10", which has no valid file')]);
    fs.rmSync(dir, { recursive: true });
  });
});

describe('real course content', () => {
  const res = loadQuiz();
  const fileSets = ([...quizFileSets()] as SetId[]).sort(compareSets);

  it('loads every quiz file without errors, with at least one question per set', () => {
    expect(res.errors).toEqual([]);
    expect(res.sets.map((s) => s.id)).toEqual(fileSets);
    for (const s of res.sets) expect(s.count, `set ${s.id}`).toBeGreaterThan(0);
    expect(res.sets.reduce((n, s) => n + s.count, 0)).toBe(res.questions.length);
    expect(res.questions.some((q) => q.status === 'published')).toBe(true);
    expect(res.sets.find((s) => s.id === '08')).toMatchObject({ kind: 'hw2' });
    expect(res.sets.find((s) => s.id === '08')?.descriptionHtml).toMatch(/^<p>These questions/);
    expect(res.sets.find((s) => s.id === '03')).toMatchObject({ kind: 'session', session: 3 });
    expect(res.sets.find((s) => s.id === '09')?.kind).toBe('cross');
    expect(res.sets.find((s) => s.id === '10')).toMatchObject({ kind: 'session', session: 8 });
  });

  it('has official questions, only from official.yaml, first in their sets', () => {
    const official = res.questions.filter((q) => q.official);
    expect(official.length).toBeGreaterThan(0);
    expect(res.questions.filter((q) => q.id.startsWith('official-'))).toEqual(official);
    for (const s of res.sets) {
      const flags = res.questions.filter((q) => q.set === s.id).map((q) => Boolean(q.official));
      expect(flags, s.id).toEqual([...flags].sort((a, b) => Number(b) - Number(a)));
    }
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
    expect(checkSessions(SESSIONS_FILE, quizFileSets())).toEqual([]);
    expect(checkMaterials()).toEqual([]);
  });
});

describe('payload', () => {
  const base = loadQuiz();
  const proposed = { ...base.questions[0], id: '01-new', status: 'proposed' as const };
  const all = [...base.questions, proposed];
  const count = (qs: typeof all, pred: (q: (typeof all)[number]) => boolean) => qs.filter(pred).length;

  it('hides proposed questions unless asked', () => {
    const prod = buildPayload({ sets: base.sets, questions: all }, false, 'T');
    expect(prod.questions).toHaveLength(count(all, (q) => q.status === 'published'));
    expect(prod.questions.every((q) => q.status === 'published')).toBe(true);
    expect(prod.sets.find((s) => s.id === '01')?.count).toBe(count(all, (q) => q.set === '01' && q.status === 'published'));
    const preview = buildPayload({ sets: base.sets, questions: all }, true, 'T');
    expect(preview.questions).toHaveLength(all.length);
    expect(preview.sets.find((s) => s.id === '01')?.count).toBe(count(all, (q) => q.set === '01'));
    expect(preview).toMatchObject({ version: 1, builtAt: 'T' });
  });
  it('hashes source Markdown of stem, options and answer only', () => {
    const q = { stem: 's', options: { A: 'a', B: 'b', C: 'c', D: 'd' }, answer: 'A' as const };
    expect(questionHash(q)).toMatch(/^[0-9a-f]{10}$/);
    expect(questionHash({ ...q, answer: 'B' })).not.toBe(questionHash(q));
    expect(questionHash({ ...q })).toBe(questionHash(q));
  });

  it('keeps explanation, source and refs out of the hash, so editing them keeps progress', () => {
    const a = check(quizYaml()).res!.questions[0];
    const b = check(quizYaml({ explanation: '**A.** Reworded.', source: 'Summary 04, section 5', refs: '- { material: 01-slides, pages: "2" }' })).res!.questions[0];
    expect(b.explanationHtml).not.toBe(a.explanationHtml);
    expect(b.hash).toBe(a.hash);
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
