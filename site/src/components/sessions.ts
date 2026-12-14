import { type CollectionEntry, getCollection } from 'astro:content';
import { readingMinutes } from './site';

export type Session = CollectionEntry<'sessions'>['data'];

export interface SessionInfo {
  session: Session;
  summary?: CollectionEntry<'summaries'>;
  cheatsheet?: CollectionEntry<'cheatsheets'>;
  /** Questions of the session's quiz set present in the build. */
  questionCount: number;
  readMinutes?: number;
  cheatsheetMinutes?: number;
}

const entryId = (path: string | null) => path?.replace(/^.*\//, '').replace(/\.md$/, '');

export async function loadSessions(): Promise<SessionInfo[]> {
  const [sessions, summaries, cheatsheets, sets] = await Promise.all([
    getCollection('sessions'),
    getCollection('summaries'),
    getCollection('cheatsheets'),
    getCollection('quizSets'),
  ]);
  return sessions
    .map((e) => e.data)
    .sort((a, b) => a.number - b.number)
    .map((session) => {
      const summary = summaries.find((s) => s.id === entryId(session.summary));
      const cheatsheet = cheatsheets.find((s) => s.id === entryId(session.cheatsheet));
      return {
        session,
        summary,
        cheatsheet,
        questionCount: sets.find((s) => s.id === session.quizSet)?.data.count ?? 0,
        readMinutes: summary?.body ? readingMinutes(summary.body) : undefined,
        cheatsheetMinutes: cheatsheet?.body ? readingMinutes(cheatsheet.body) : undefined,
      };
    });
}

/** Published questions written by the teachers. */
export async function countOfficial(): Promise<number> {
  return (await getCollection('questions')).filter((q) => q.data.official && q.data.status === 'published').length;
}

export async function totalQuestions(): Promise<number> {
  return (await getCollection('quizSets')).reduce((n, s) => n + s.data.count, 0);
}
