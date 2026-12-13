import path from 'node:path';

/** Course content directory relative to the Astro project root (`site/`), as glob() loaders expect. */
export const COURSE_DIR_REL = '../course';

/** Absolute course directory. Override with the COURSE_DIR env variable (tests point it at fixtures). */
export const COURSE_DIR = path.resolve(process.cwd(), process.env.COURSE_DIR ?? COURSE_DIR_REL);

export const QUIZ_DIR = path.join(COURSE_DIR, 'quiz');
export const SESSIONS_FILE = path.join(COURSE_DIR, 'sessions.yaml');
export const HOMEWORK_FILE = path.join(COURSE_DIR, 'homework.yaml');
export const SUMMARIES_DIR = path.join(COURSE_DIR, 'summaries');
export const QUIZ_SCHEMA_FILE = path.join(QUIZ_DIR, 'schema.json');

/** Proposed questions are shown on Vercel previews and in `astro dev`, never in production builds or CI. */
export const SHOW_PROPOSED: boolean =
  process.env.VERCEL_ENV === 'preview' || Boolean(import.meta.env?.DEV);
