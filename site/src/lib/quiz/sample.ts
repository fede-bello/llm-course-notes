import { compareSets, type QuestionData, type SetId } from '../content/types';
import { type Rng, mulberry32, shuffle } from './prng';
import { isHw2 } from './sets';
import type { Progress, Split } from './storage';

export const HW2_SHARE = 0.25;

export interface SplitPlan extends Split {
  /** Questions actually used, at most the published pool size. */
  n: number;
  requested: number;
  /** Requested more questions than the pool holds. */
  reduced: boolean;
  /** HW2 questions the format asks for; `hw2` is lower when the HW2 pool is short. */
  hw2Target: number;
}

/** Course and HW2 counts for `requested` questions, given the published pool sizes. */
export function planSplit(requested: number, poolSizes: { course: number; hw2: number }): SplitPlan {
  const total = poolSizes.course + poolSizes.hw2;
  const n = Math.max(0, Math.min(Math.floor(requested), total));
  const hw2Target = Math.round(n * HW2_SHARE);
  let hw2 = Math.min(hw2Target, poolSizes.hw2);
  let course = n - hw2;
  if (course > poolSizes.course) {
    hw2 += course - poolSizes.course;
    course = poolSizes.course;
  }
  return { n, requested, reduced: n < requested, course, hw2, hw2Target };
}

/** The questions an exam may use: published, and without the official ones when the student keeps them aside. */
export const examPool = (questions: readonly QuestionData[], includeOfficial = true): QuestionData[] =>
  questions.filter((q) => q.status === 'published' && (includeOfficial || !q.official));

export function poolSizes(questions: readonly QuestionData[]): { course: number; hw2: number } {
  let course = 0;
  let hw2 = 0;
  for (const q of questions) {
    if (q.status !== 'published') continue;
    if (isHw2(q)) hw2++;
    else course++;
  }
  return { course, hw2 };
}

/**
 * Spreads `count` over pools as evenly as possible: floor(count / pools) each, the remainder
 * to pools picked by the PRNG, each pool capped by its size, the leftover round-robin to pools
 * with room. Returns counts aligned with `sizes`.
 */
export function spreadEvenly(count: number, sizes: readonly number[], rng: Rng): number[] {
  const k = sizes.length;
  const counts = new Array<number>(k).fill(0);
  if (k === 0 || count <= 0) return counts;
  const base = Math.floor(count / k);
  const order = shuffle(
    sizes.map((_, i) => i),
    rng,
  );
  for (let i = 0; i < k; i++) counts[i] = base;
  for (let r = 0; r < count - base * k; r++) counts[order[r]]++;
  let leftover = 0;
  for (let i = 0; i < k; i++) {
    if (counts[i] > sizes[i]) {
      leftover += counts[i] - sizes[i];
      counts[i] = sizes[i];
    }
  }
  while (leftover > 0) {
    let placed = false;
    for (const i of order) {
      if (leftover === 0) break;
      if (counts[i] < sizes[i]) {
        counts[i]++;
        leftover--;
        placed = true;
      }
    }
    if (!placed) break;
  }
  return counts;
}

export interface SampleOptions {
  n: number;
  seed: number;
  preferUnseen?: boolean;
  /** Default true. */
  includeOfficial?: boolean;
  progress?: Progress;
}

export interface SampleResult {
  ids: string[];
  split: Split;
  plan: SplitPlan;
  /** Questions taken from each set. */
  perSet: Partial<Record<SetId, number>>;
}

/** Deterministic given the inputs. Only published questions are sampled; options are never shuffled. */
export function sampleExam(questions: readonly QuestionData[], opts: SampleOptions): SampleResult {
  const rng = mulberry32(opts.seed);
  const progress = opts.progress ?? {};
  const pool = examPool(questions, opts.includeOfficial);
  const plan = planSplit(opts.n, poolSizes(pool));

  const coursePools = new Map<SetId, QuestionData[]>();
  const hw2Pool: QuestionData[] = [];
  for (const q of pool) {
    if (isHw2(q)) hw2Pool.push(q);
    else {
      const ofSet = coursePools.get(q.set) ?? [];
      ofSet.push(q);
      coursePools.set(q.set, ofSet);
    }
  }
  const courseSets = [...coursePools.keys()].sort(compareSets);
  const counts = spreadEvenly(
    plan.course,
    courseSets.map((s) => coursePools.get(s)!.length),
    rng,
  );

  const take = (pool: QuestionData[], k: number): QuestionData[] => {
    if (k <= 0) return [];
    if (!opts.preferUnseen) return shuffle(pool, rng).slice(0, k);
    const unseen: QuestionData[] = [];
    const wrong: QuestionData[] = [];
    const rest: QuestionData[] = [];
    for (const q of pool) {
      const e = progress[q.id];
      if (!e || e.hash !== q.hash) unseen.push(q);
      else if (!e.correct) wrong.push(q);
      else rest.push(q);
    }
    return [...shuffle(unseen, rng), ...shuffle(wrong, rng), ...shuffle(rest, rng)].slice(0, k);
  };

  const picked: QuestionData[] = [];
  const perSet: Partial<Record<SetId, number>> = {};
  courseSets.forEach((set, i) => {
    const got = take(coursePools.get(set)!, counts[i]);
    if (got.length > 0) perSet[set] = got.length;
    picked.push(...got);
  });
  const hw2 = take(hw2Pool, plan.hw2);
  if (hw2.length > 0) perSet[hw2[0].set] = hw2.length;
  picked.push(...hw2);

  return {
    ids: shuffle(picked, rng).map((q) => q.id),
    split: { course: plan.course, hw2: plan.hw2 },
    plan,
    perSet,
  };
}
