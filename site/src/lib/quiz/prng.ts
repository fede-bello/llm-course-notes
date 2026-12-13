export type Rng = () => number;

/** mulberry32: small, fast, deterministic PRNG returning floats in [0, 1). */
export function mulberry32(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Fisher-Yates on a copy. */
export function shuffle<T>(items: readonly T[], rng: Rng): T[] {
  const out = items.slice();
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/** Practice seeds are short enough to read out or type. */
export const MAX_PRACTICE_SEED = 9999;

export function parsePracticeSeed(raw: string): number | null {
  if (!/^\d{1,4}$/.test(raw.trim())) return null;
  const n = Number(raw);
  return n >= 1 ? n : null;
}

/** A random practice seed that always differs from `previous`, so every roll changes the order. */
export function rollPracticeSeed(previous?: number): number {
  const n = Math.floor(Math.random() * MAX_PRACTICE_SEED) + 1;
  return n === previous ? (n % MAX_PRACTICE_SEED) + 1 : n;
}

export function randomSeed(): number {
  return Math.floor(Math.random() * 2 ** 31) + 1;
}
