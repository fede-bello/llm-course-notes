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
    source: text.optional(),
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

/** The file without per-question checks, so each question can be validated on its own. */
export const quizHeaderSchema = quizFileSchema.extend({ questions: z.array(z.unknown()) });

export type QuestionSource = z.infer<typeof questionSchema>;
export type QuizFile = z.infer<typeof quizFileSchema>;

export const materialSchema = z
  .object({
    kind: z.enum(['slides', 'notes', 'notebook', 'recording', 'post', 'page']),
    label: z.string().min(1),
    url: z.url({ protocol: /^https?$/ }),
  })
  .strict();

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
    materialsNote: z.string().nullable(),
  })
  .strict();

export const sessionsFileSchema = z.array(sessionSchema);
export type SessionSource = z.infer<typeof sessionSchema>;

/** JSON Schema written to course/quiz/schema.json for editor completion. */
export function quizJsonSchema(): object {
  return z.toJSONSchema(quizFileSchema, { target: 'draft-2020-12', io: 'input' });
}
