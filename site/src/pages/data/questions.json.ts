import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { compareSets, type QuestionsPayload } from '../../lib/content/types';

export const GET: APIRoute = async () => {
  const sets = (await getCollection('quizSets')).map((e) => e.data).sort((a, b) => compareSets(a.id, b.id));
  const questions = (await getCollection('questions'))
    .map((e) => e.data)
    .sort((a, b) => a.order - b.order)
    .map(({ order: _order, ...q }) => q);
  const payload: QuestionsPayload = { version: 1, builtAt: new Date().toISOString(), sets, questions };
  return new Response(JSON.stringify(payload), { headers: { 'Content-Type': 'application/json' } });
};
