import fs from 'node:fs';
import { parse } from 'yaml';
import { HOMEWORK_FILE, SESSIONS_FILE } from './paths';
import { homeworkFileSchema, sessionsFileSchema, type Material, type RefSource } from './schema';
import type { RefLink } from './types';

export type Materials = Map<string, Material>;

/** Every material of sessions.yaml and homework.yaml by id. A file that does not validate throws; `npm run validate` explains why. */
export function loadMaterials(sessionsFile = SESSIONS_FILE, homeworkFile = HOMEWORK_FILE): Materials {
  const sessions = sessionsFileSchema.parse(parse(fs.readFileSync(sessionsFile, 'utf8')));
  const homework = homeworkFileSchema.parse(parse(fs.readFileSync(homeworkFile, 'utf8')));
  return new Map([...sessions.flatMap((s) => s.materials), ...homework].map((m) => [m.id, m]));
}

export const citableIds = (materials: Materials): string[] => [...materials.values()].filter((m) => m.cite).map((m) => m.id);

/** First and last page of "22" or "40-42"; undefined when it is neither. */
export function parsePages(pages: string): [number, number] | undefined {
  const m = /^([1-9]\d*)(?:-([1-9]\d*))?$/.exec(pages);
  if (!m) return undefined;
  const first = Number(m[1]);
  if (m[2] === undefined) return [first, first];
  const last = Number(m[2]);
  return last > first ? [first, last] : undefined;
}

type Field = 'pages' | 'anchor' | 'label';
const FIELDS: Record<NonNullable<Material['cite']>, readonly Field[]> = {
  pages: ['pages'],
  slide: ['anchor', 'label'],
  section: ['anchor', 'label'],
  label: ['label'],
};

export interface RefProblem {
  field: 'material' | Field;
  message: string;
}

export function checkRef(ref: RefSource, materials: Materials): RefProblem[] {
  const material = materials.get(ref.material);
  if (!material) {
    return [{ field: 'material', message: `unknown material "${ref.material}"; use one of ${citableIds(materials).join(', ')}` }];
  }
  if (!material.cite) {
    return [{ field: 'material', message: `material "${ref.material}" (${material.label}) cannot be used in refs; cite the slides, the notes or the notebook` }];
  }
  const problems: RefProblem[] = [];
  const wanted = FIELDS[material.cite];
  for (const field of ['pages', 'anchor', 'label'] as const) {
    const value = ref[field];
    if (value === undefined) {
      if (wanted.includes(field)) problems.push({ field, message: `a ref to ${ref.material} needs ${wanted.join(' and ')}; "${field}" is missing` });
    } else if (!wanted.includes(field)) {
      problems.push({ field, message: `a ref to ${ref.material} takes only ${wanted.join(' and ')}, not "${field}"` });
    } else if (field === 'pages' && !parsePages(value)) {
      problems.push({ field, message: `pages "${value}" must be one PDF page like "22" or an ascending range like "40-42"` });
    } else if (field === 'anchor' && !/^[^\s#/\p{Cs}]+$/u.test(value)) {
      problems.push({ field, message: `anchor "${value}" must be the bare id, like "the-dpo-loss", without "#", "/" or spaces` });
    } else if (field === 'label' && value.trim() === '') {
      problems.push({ field, message: 'label is empty' });
    } else if (field === 'label' && /\\|\$[^$]+\$|\u2014/.test(value)) {
      problems.push({ field, message: `label "${value}" must be plain text, without LaTeX or em dashes` });
    }
  }
  return problems;
}

/** Text and link of a ref that passed checkRef. */
export function refLink(ref: RefSource, material: Material): RefLink {
  const name = material.name ?? material.label;
  if (material.cite === 'pages') {
    const [first, last] = parsePages(ref.pages!)!;
    return {
      text: `${name}, ${first === last ? `p.\u00a0${first}` : `pp.\u00a0${first}-${last}`}`,
      ...(material.url ? { href: `${material.url}#page=${first}` } : {}),
    };
  }
  const fragment = material.cite === 'label' ? '' : `${material.cite === 'slide' ? '#/' : '#'}${encodeURIComponent(ref.anchor!)}`;
  return { text: `${name}: ${ref.label}`, ...(material.url ? { href: material.url + fragment } : {}) };
}

const SUBJECT = String.raw`(?:the|this|our|these|those)\s+(?:(?:lecture|course|session)\s+)?(?:slides?|lectures?|course|notes|notebook|deck)|(?:lecture|session|summary)\s+\d+`;
const VERB = String.raw`(?:says?|states?|shows?|lists?|notes?|mentions?|claims?|explains?|recommends?|points?\s+out|(?:cross(?:es)?|strikes?)\s+(?:it\s+|them\s+)?out)`;
const ARGUES = [
  new RegExp(String.raw`\b(?:${SUBJECT})\s+(?:(?:also|itself|themselves|explicitly|only|even)\s+)?${VERB}\b`, 'i'),
  /\b(?:according to|as (?:stated|shown|listed|noted|said|mentioned|written|explained|seen) (?:in|on|by)|as per) (?:the|this|our) (?:(?:lecture|course) )?(?:slides?|lecture|course|notes|notebook|deck)\b/i,
];
const POINTER_START = /^(?:see\s+)?(?:sections?\b|§|(?:sessions?|summary|lecture|slides?|parts?)\s+\d|(?:the\s+)?(?:hw2\s+)?statement,|docstring of\b)/i;
const SEE = /\bsee (?:also )?(?:the )?(?:section|session|summary|lecture|slide)s? \d/i;

/** The text of a parenthesis that closes the explanation, if there is one. */
function lastParenthesis(text: string): string | undefined {
  const t = text.trimEnd().replace(/\.$/, '');
  if (!t.endsWith(')')) return undefined;
  let depth = 0;
  for (let i = t.length - 1; i >= 0; i--) {
    if (t[i] === ')') depth++;
    else if (t[i] === '(' && --depth === 0) return t.slice(i + 1, -1).trim();
  }
  return undefined;
}

/** An explanation must convince a reader who never saw the course: no pointers, no "the slide says". */
export function checkStandalone(explanation: string): { message: string; index: number }[] {
  const out: { message: string; index: number }[] = [];
  const closing = lastParenthesis(explanation);
  if (closing !== undefined && POINTER_START.test(closing)) {
    out.push({ message: `explanation ends with the pointer "(${closing})"; move it to source (our summary) or refs (the slides)`, index: explanation.lastIndexOf(closing) });
  } else {
    const see = SEE.exec(explanation);
    if (see) out.push({ message: `explanation contains the pointer "${see[0]}"; move it to source (our summary) or refs (the slides)`, index: see.index });
  }
  const m = ARGUES.map((re) => re.exec(explanation)).find((r) => r !== null);
  if (m) {
    out.push({ message: `explanation argues from the material ("${m[0].replace(/\s+/g, ' ')}"); give the reason itself and cite the material in refs`, index: m.index });
  }
  return out;
}
