import { useEffect, useState } from 'preact/hooks';
import type { QuestionsPayload } from '../lib/content/types';

export type LoadState =
  | { status: 'loading' }
  | { status: 'error' }
  | { status: 'ready'; payload: QuestionsPayload };

let cache: Promise<QuestionsPayload> | null = null;

function fetchPayload(): Promise<QuestionsPayload> {
  cache ??= fetch('/data/questions.json').then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json() as Promise<QuestionsPayload>;
  });
  cache.catch(() => {
    cache = null;
  });
  return cache;
}

export function useQuestions(): LoadState {
  const [state, setState] = useState<LoadState>({ status: 'loading' });
  useEffect(() => {
    let alive = true;
    fetchPayload().then(
      (payload) => alive && setState({ status: 'ready', payload }),
      () => alive && setState({ status: 'error' }),
    );
    return () => {
      alive = false;
    };
  }, []);
  return state;
}
