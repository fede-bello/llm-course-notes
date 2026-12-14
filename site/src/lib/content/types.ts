export type SetId = '01' | '02' | '03' | '04' | '05' | '06' | '07' | '08' | '09' | '10';
export type Letter = 'A' | 'B' | 'C' | 'D';

/** In display order: set 10 is session 8, shown after session 7 and before HW2 (set 08) and the cross-session set. */
export const SET_IDS: readonly SetId[] = ['01', '02', '03', '04', '05', '06', '07', '10', '08', '09'];
export const compareSets = (a: SetId, b: SetId): number => SET_IDS.indexOf(a) - SET_IDS.indexOf(b);
export const LETTERS: readonly Letter[] = ['A', 'B', 'C', 'D'];

export interface QuizSet {
  id: SetId;
  title: string;
  descriptionHtml?: string;
  kind: 'session' | 'hw2' | 'cross';
  /** Session number, only for kind 'session'. */
  session?: number;
  /** Number of questions of this set present in the payload. */
  count: number;
}

/** One place in the official materials, ready to show. */
export interface RefLink {
  /** "Lecture 1 slides, p. 22" */
  text: string;
  /** Absent while the material has no public URL. */
  href?: string;
}

export interface QuestionData {
  id: string;
  set: SetId;
  topicHtml: string;
  /** Source Markdown of the topic (math left as LaTeX), for the text filter. */
  topicText: string;
  stemHtml: string;
  stemText: string;
  options: { key: Letter; html: string }[];
  answer: Letter;
  explanationHtml: string;
  /** Places in the official materials that back the answer. */
  refs?: RefLink[];
  /** The summary sections, linked to our own pages. */
  sourceHtml?: string;
  author?: string;
  /** Written by the course's teachers (course/quiz/official.yaml). */
  official?: true;
  status: 'proposed' | 'published';
  /** First 10 hex chars of SHA-256 over the source Markdown of stem, options and answer. */
  hash: string;
}

export interface QuestionsPayload {
  version: 1;
  builtAt: string;
  sets: QuizSet[];
  questions: QuestionData[];
}
