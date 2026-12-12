import { ID_MAX_LENGTH } from './schema';

const GREEK: Record<string, string> = {
  α: 'alpha', β: 'beta', γ: 'gamma', δ: 'delta', ε: 'epsilon', ϵ: 'epsilon', ζ: 'zeta', η: 'eta',
  θ: 'theta', ι: 'iota', κ: 'kappa', λ: 'lambda', μ: 'mu', µ: 'mu', ν: 'nu', ξ: 'xi', ο: 'o',
  π: 'pi', ρ: 'rho', σ: 'sigma', ς: 'sigma', τ: 'tau', υ: 'upsilon', φ: 'phi', ϕ: 'phi', χ: 'chi',
  ψ: 'psi', ω: 'omega',
};

export function slugify(text: string, maxLength = ID_MAX_LENGTH): string {
  const ascii = text
    .replace(/[$`<>]/g, ' ')
    .toLowerCase()
    .replace(/[Ͱ-Ͽµ]/g, (ch) => GREEK[ch] ?? ' ')
    .normalize('NFKD')
    .replace(/[̀-ͯ]/g, '');
  const slug = ascii.replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  if (slug.length <= maxLength) return slug;
  const cut = slug.slice(0, maxLength + 1);
  const lastDash = cut.lastIndexOf('-');
  return (lastDash > 0 ? cut.slice(0, lastDash) : slug.slice(0, maxLength)).replace(/-+$/, '');
}

/** `<set>-<slug(topic)>`, at most 60 characters, with `-2`, `-3`... on collisions inside `taken`. */
export function questionId(set: string, topic: string, taken: Set<string>): string {
  const prefix = `${set}-`;
  const base = prefix + slugify(topic, ID_MAX_LENGTH - prefix.length);
  if (!taken.has(base)) return base;
  for (let n = 2; ; n++) {
    const suffix = `-${n}`;
    const id = prefix + slugify(topic, ID_MAX_LENGTH - prefix.length - suffix.length) + suffix;
    if (!taken.has(id)) return id;
  }
}
