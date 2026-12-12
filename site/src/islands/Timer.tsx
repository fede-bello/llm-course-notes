import { useEffect, useId, useRef, useState } from 'preact/hooks';
import { formatClock } from '../lib/quiz/exam';
import { IconClock } from './icons';

const WARN_MS = 5 * 60_000;
const ANNOUNCE = [
  { ms: 5 * 60_000, text: '5 minutes left.' },
  { ms: 60_000, text: '1 minute left.' },
];

interface Props {
  deadline: number;
  onExpire: () => void;
  onAnnounce: (text: string) => void;
}

/** Remaining time is always recomputed from the deadline, so reloads and background tabs stay exact. */
export function Timer({ deadline, onExpire, onAnnounce }: Props) {
  const uid = useId();
  const [now, setNow] = useState(() => Date.now());
  const fired = useRef(false);
  const announced = useRef<Set<number> | null>(null);
  const cb = useRef({ onExpire, onAnnounce });
  cb.current = { onExpire, onAnnounce };

  useEffect(() => {
    fired.current = false;
    const start = deadline - Date.now();
    announced.current = new Set(ANNOUNCE.filter((a) => start <= a.ms).map((a) => a.ms));
    const tick = () => {
      const t = Date.now();
      setNow(t);
      const left = deadline - t;
      for (const a of ANNOUNCE) {
        if (left <= a.ms && !announced.current!.has(a.ms)) {
          announced.current!.add(a.ms);
          cb.current.onAnnounce(a.text);
        }
      }
      if (left <= 0 && !fired.current) {
        fired.current = true;
        cb.current.onExpire();
      }
    };
    tick();
    const id = setInterval(tick, 250);
    const onVis = () => document.visibilityState === 'visible' && tick();
    document.addEventListener('visibilitychange', onVis);
    return () => {
      clearInterval(id);
      document.removeEventListener('visibilitychange', onVis);
    };
  }, [deadline]);

  const left = Math.max(0, deadline - now);
  return (
    // role="timer" is not live, so the name (read on focus or by query) carries the time without announcing every tick.
    <div class={`timer${left <= WARN_MS ? ' timer--warn' : ''}`} role="timer" aria-labelledby={`${uid}-l ${uid}-v`}>
      <IconClock />
      <span class="sr-only" id={`${uid}-l`}>
        Time left
      </span>
      <span id={`${uid}-v`}>{formatClock(left)}</span>
    </div>
  );
}
