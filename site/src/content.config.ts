import { defineCollection } from 'astro:content';
import { file, glob } from 'astro/loaders';
import { z } from 'astro/zod';
import { buildPayload, loadQuiz } from './lib/content/loadQuestions';
import { COURSE_DIR_REL, SHOW_PROPOSED } from './lib/content/paths';
import { sessionSchema } from './lib/content/schema';
import type { QuestionData, QuizSet } from './lib/content/types';

const markdownPages = (folder: 'summaries' | 'cheatsheets') =>
  defineCollection({
    loader: glob({ base: `${COURSE_DIR_REL}/${folder}`, pattern: '[0-9][0-9]-*.md' }),
  });

function loadQuizOrThrow() {
  const res = loadQuiz();
  if (res.errors.length > 0) {
    throw new Error(`Invalid questions (run npm run validate):\n${res.errors.join('\n')}`);
  }
  return buildPayload(res, SHOW_PROPOSED);
}

const questions = defineCollection({
  loader: {
    name: 'quiz-questions',
    load: async ({ store, parseData, generateDigest }) => {
      store.clear();
      for (const [order, q] of loadQuizOrThrow().questions.entries()) {
        const data = await parseData({ id: q.id, data: { ...q, order } });
        store.set({ id: q.id, data, digest: generateDigest(data) });
      }
    },
  },
  schema: z.custom<QuestionData & { order: number }>(),
});

const quizSets = defineCollection({
  loader: {
    name: 'quiz-sets',
    load: async ({ store, parseData }) => {
      store.clear();
      for (const s of loadQuizOrThrow().sets) {
        store.set({ id: s.id, data: await parseData({ id: s.id, data: s as unknown as Record<string, unknown> }) });
      }
    },
  },
  schema: z.custom<QuizSet>(),
});

export const collections = {
  summaries: markdownPages('summaries'),
  cheatsheets: markdownPages('cheatsheets'),
  sessions: defineCollection({ loader: file(`${COURSE_DIR_REL}/sessions.yaml`), schema: sessionSchema }),
  questions,
  quizSets,
};
