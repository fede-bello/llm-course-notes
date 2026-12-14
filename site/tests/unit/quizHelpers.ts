import type { Letter, QuestionData, SetId } from '../../src/lib/content/types';

/** Set sizes of a plausible bank, not the real one. A list, because an object would put the key '10' first. */
export const BANK_COUNTS: [SetId, number][] = [
  ['01', 42], ['02', 40], ['03', 43], ['04', 61], ['05', 44], ['06', 58], ['07', 40], ['10', 40], ['08', 44], ['09', 47],
];

export function makeQuestion(set: SetId, i: number, extra: Partial<QuestionData> = {}): QuestionData {
  const answer: Letter = (['A', 'B', 'C', 'D'] as const)[i % 4];
  return {
    id: `${set}-q${i}`,
    set,
    topicHtml: `Topic ${set} ${i}`,
    topicText: `Topic ${set} ${i}`,
    stemHtml: `<p>Stem ${i}</p>`,
    stemText: `Stem ${i}`,
    options: (['A', 'B', 'C', 'D'] as const).map((key) => ({ key, html: key })),
    answer,
    explanationHtml: `<p><strong>${answer}.</strong></p>`,
    status: 'published',
    hash: `h${set}${i}`,
    ...extra,
  };
}

export function makeBank(counts: Partial<Record<SetId, number>> | [SetId, number][] = BANK_COUNTS): QuestionData[] {
  const out: QuestionData[] = [];
  for (const [set, n] of Array.isArray(counts) ? counts : Object.entries(counts)) for (let i = 1; i <= n; i++) out.push(makeQuestion(set as SetId, i));
  return out;
}

export function memoryBackend() {
  const map = new Map<string, string>();
  return {
    map,
    getItem: (k: string) => (map.has(k) ? map.get(k)! : null),
    setItem: (k: string, v: string) => void map.set(k, v),
    removeItem: (k: string) => void map.delete(k),
  };
}
