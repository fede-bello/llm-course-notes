import { z } from 'zod';
import { SET_IDS } from './types';

export const ID_MAX_LENGTH = 60;
export const ID_PATTERN = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

const text = z.string();

export const setIdSchema = z.enum(SET_IDS as unknown as ['01', ...string[]], {
  error: (issue) =>
    typeof issue.input === 'number'
      ? `set must be a quoted string like "0${issue.input}", not the number ${issue.input}`
      : `set must be one of ${SET_IDS.join(', ')} (quoted)`,
});

export const letterSchema = z.enum(['A', 'B', 'C', 'D'], {
  error: (issue) => `answer ${JSON.stringify(issue.input)} is not one of A, B, C, D`,
});

export const REFS_MAX = 4;

const quoted = (key: string, example: string) =>
  z.string({
    error: (issue) =>
      issue.input === undefined ? undefined : `${key} must be a quoted string like ${example}, not ${JSON.stringify(issue.input)}`,
  });

const refExample = '- { material: 01-slides, pages: "22" }';

/** Which of pages, anchor and label a ref needs depends on its material: see checkRef in refs.ts. */
export const refSchema = z.strictObject({
  material: z.string({ error: (issue) => (issue.input === undefined ? undefined : 'material must be an id like 01-slides') }),
  pages: quoted('pages', '"22" or "40-42"').optional(),
  anchor: quoted('anchor', '"the-dpo-loss"').optional(),
  label: quoted('label', '"The DPO loss"').optional(),
}, { error: (issue) => (issue.code === 'invalid_type' ? `each ref must look like ${refExample}` : undefined) });

const refsMessage = `refs must have 1 to ${REFS_MAX} items`;

export const questionSchema = z
  .object({
    id: z.string(),
    topic: text,
    status: z.enum(['proposed', 'published']),
    author: z.string().optional(),
    stem: text,
    options: z.strictObject(
      { A: text, B: text, C: text, D: text },
      { error: (issue) => (issue.code === 'unrecognized_keys' ? `options must have exactly the keys A, B, C, D (found ${issue.keys.join(', ')})` : undefined) },
    ),
    answer: letterSchema,
    explanation: text,
    source: text,
    refs: z
      .array(refSchema, { error: (issue) => (issue.input === undefined ? undefined : `refs must be a list, with each line like ${refExample}`) })
      .min(1, refsMessage).max(REFS_MAX, refsMessage),
  })
  .strict();

export const quizFileSchema = z
  .object({
    set: setIdSchema,
    title: z.string().min(1),
    description: text.optional(),
    questions: z.array(questionSchema),
  })
  .strict();

/** Sets the official practice questions belong to: sessions 2, 4, 6 and 8. */
export const OFFICIAL_SETS = ['02', '04', '06', '10'] as const;

/** Questions in the teachers' document; their ids go from official-01 to this number. */
export const OFFICIAL_COUNT = 36;

/** A question of official.yaml names its own set. No proposals and no contributors: new questions go in the other files. */
export const officialQuestionSchema = questionSchema.omit({ author: true }).extend({
  status: z.literal('published', { error: 'status must be "published": official.yaml only holds the teachers\' questions, propose yours in the file of its session' }),
  set: z.enum(OFFICIAL_SETS, {
    error: (issue) => (issue.input === undefined ? undefined : `set must be one of ${OFFICIAL_SETS.join(', ')} (quoted), not ${JSON.stringify(issue.input)}`),
  }),
});

export const officialFileSchema = z
  .object({
    title: z.string().min(1),
    official: z.literal(true),
    questions: z.array(officialQuestionSchema),
  })
  .strict();

/** The files without per-question checks, so each question can be validated on its own. */
export const quizHeaderSchema = quizFileSchema.extend({ questions: z.array(z.unknown()) });
export const officialHeaderSchema = officialFileSchema.extend({ questions: z.array(z.unknown()) });

export type QuestionSource = z.infer<typeof questionSchema>;
export type QuizFile = z.infer<typeof quizFileSchema>;
export type RefSource = z.infer<typeof refSchema>;

export const materialSchema = z
  .object({
    id: z.string().regex(ID_PATTERN),
    kind: z.enum(['slides', 'notes', 'notebook', 'statement', 'recording', 'post', 'page']),
    label: z.string().min(1),
    url: z.url({ protocol: /^https?$/ }).nullable(),
    file: z.string().min(1).optional(),
    cite: z.enum(['pages', 'slide', 'section', 'label']).optional(),
    name: z.string().min(1).optional(),
  })
  .strict()
  .refine((m) => (m.cite === undefined) === (m.name === undefined), { message: 'cite and name go together: set both, or neither' });

export const homeworkFileSchema = z.array(materialSchema);
export type Material = z.infer<typeof materialSchema>;

export const sessionSchema = z
  .object({
    slug: z.string().regex(ID_PATTERN),
    number: z.number().int().positive(),
    date: z.coerce.date(),
    lecturer: z.string().min(1),
    title: z.string().min(1),
    status: z.enum(['published', 'coming-soon']),
    summary: z.string().nullable(),
    cheatsheet: z.string().nullable(),
    quizSet: setIdSchema.nullable(),
    materials: z.array(materialSchema),
  })
  .strict();

export const sessionsFileSchema = z.array(sessionSchema);
export type SessionSource = z.infer<typeof sessionSchema>;

/** JSON Schema written to course/quiz/schema.json for editor completion, with the ids a ref may use. */
export function quizJsonSchema(citableIds: string[]): object {
  const refs = z.array(refSchema.extend({ material: z.enum(citableIds) })).min(1).max(REFS_MAX);
  const json = (schema: z.ZodType) => {
    const { $schema: _dialect, ...rest } = z.toJSONSchema(schema, { target: 'draft-2020-12', io: 'input' });
    return rest;
  };
  return {
    $schema: 'https://json-schema.org/draft/2020-12/schema',
    if: { required: ['official'] },
    then: json(officialFileSchema.extend({ questions: z.array(officialQuestionSchema.extend({ refs })) })),
    else: json(quizFileSchema.extend({ questions: z.array(questionSchema.extend({ refs })) })),
  };
}
