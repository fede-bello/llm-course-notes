import type { QuestionData } from '../lib/content/types';
import { setLabel } from '../lib/quiz/sets';

export function reportUrl(repoUrl: string, q: Pick<QuestionData, 'id' | 'set' | 'topicText'>): string {
  const title = `Problem with question ${q.id}`;
  const body = [
    `Question id: \`${q.id}\` (set ${setLabel(q.set)}, topic: ${q.topicText})`,
    '',
    'What is wrong (wrong answer, ambiguous stem, two correct options, typo, LaTeX that does not render):',
    '',
    '',
    'Where the course says otherwise (summary section or slide), if it applies:',
    '',
    '',
  ].join('\n');
  return `${repoUrl}/issues/new?title=${encodeURIComponent(title)}&body=${encodeURIComponent(body)}`;
}

export const suggestUrl = (repoUrl: string): string => `${repoUrl}/issues/new?template=new-question.yml`;

export function practiceUrl(params: Record<string, string>): string {
  const qs = new URLSearchParams(params).toString().replace(/%2C/g, ',');
  return qs ? `/practice/?${qs}` : '/practice/';
}

const dayFmt = new Intl.DateTimeFormat('en-GB', { weekday: 'short', day: 'numeric', month: 'short' });

/** "Fri 11 Dec" in the visitor's time zone. */
export const shortDay = (d: Date): string => dayFmt.format(d).replace(',', '');

export const plural = (n: number, one: string, many = `${one}s`): string => `${n} ${n === 1 ? one : many}`;
