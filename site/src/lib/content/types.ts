export type SetId = '01' | '02' | '03' | '04' | '05' | '06' | '07' | '08' | '09' | '10';
export type Letter = 'A' | 'B' | 'C' | 'D';

export const SET_IDS: readonly SetId[] = ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10'];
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
  sourceHtml?: string;
  author?: string;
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
