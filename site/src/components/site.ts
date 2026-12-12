export const SITE_NAME = 'LLM Course Notes';
export const COURSE_SITE_URL = 'https://nathanael-fijalkow.github.io/LLM-Course/';
export const REPO_URL: string = import.meta.env.PUBLIC_REPO_URL || 'https://github.com/fede-bello/llm-course-notes';
/** Local calendar date of the final exam; the home countdown recomputes from it in the browser. */
export const EXAM_DATE = '2026-12-17';
export const WORDS_PER_MINUTE = 230;

export function readingMinutes(markdown: string): number {
  const words = markdown.split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(words / WORDS_PER_MINUTE));
}

const dayFmt = new Intl.DateTimeFormat('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
const dayYearFmt = new Intl.DateTimeFormat('en-GB', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });

/** "Thu 12 Nov" (Intl adds a comma after the weekday in en-GB, removed here). */
export function shortDate(d: Date): string {
  return dayFmt.format(d).replace(',', '');
}

export function longDate(d: Date): string {
  return dayYearFmt.format(d).replace(',', '');
}

export function isoDate(d: Date): string {
  return d.toISOString().slice(0, 10);
}

export function pad2(n: number): string {
  return String(n).padStart(2, '0');
}

export type NavKey = 'sessions' | 'practice' | 'exam' | 'about';

export interface TocItem {
  slug: string;
  text: string;
  children: { slug: string; text: string }[];
}
