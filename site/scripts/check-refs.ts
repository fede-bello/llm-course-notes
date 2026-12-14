/**
 * Checks every `refs` entry against the official materials: PDF pages are within the page count
 * and anchors exist in the HTML. Section names in notebooks are compared too, as warnings.
 * Usage: npm run check-refs                         downloads the public materials to a temporary folder
 *        npm run check-refs -- ../course/materials  uses a local copy (see course/fetch_materials.sh);
 *                                                   MATERIALS_DIR=... does the same; fails if a material is there twice
 * PDFs need `pdfinfo` (poppler).
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { isMap, isSeq, LineCounter, parseDocument } from 'yaml';
import { quizFiles, relToRepo } from '../src/lib/content/loadQuestions';
import { checkRef, loadMaterials, parsePages } from '../src/lib/content/refs';
import { refSchema, type Material, type RefSource } from '../src/lib/content/schema';

/** Name of a material in a local copy: `file` if it has one, else the name in the URL, to which fetch_materials.sh adds _slides or _notes for HTML. */
export function localName(m: Material): string | undefined {
  if (m.file || !m.url) return m.file;
  const name = path.posix.basename(new URL(m.url).pathname);
  return m.kind === 'slides' || m.kind === 'notes' ? name.replace(/\.html$/, `_${m.kind}.html`) : name;
}

const decode = (s: string) => s.replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');

/** Ids a link can point to: any element in notes, only <section> in reveal.js slides. */
export function htmlIds(html: string, cite: 'slide' | 'section'): Set<string> {
  const tag = cite === 'slide' ? 'section' : '[a-z][a-z0-9-]*';
  return new Set([...html.matchAll(new RegExp(`<${tag}\\b[^>]*?\\sid="([^"]+)"`, 'gi'))].map((m) => decode(m[1])));
}

/** What a material contains, read once: page count, ids, or searchable text. */
export interface Contents {
  pages?: number;
  ids?: Set<string>;
  text?: string;
}

const squash = (s: string) => s.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');

export function readContents(m: Material, file: string): Contents {
  if (m.cite === 'pages') {
    const info = execFileSync('pdfinfo', [file], { encoding: 'utf8' });
    const pages = Number(/^Pages:\s+(\d+)/m.exec(info)?.[1]);
    if (!pages) throw new Error(`pdfinfo gave no page count for ${file}`);
    return { pages };
  }
  const text = fs.readFileSync(file, 'utf8');
  if (m.cite === 'slide' || m.cite === 'section') return { ids: htmlIds(text, m.cite) };
  if (!file.endsWith('.ipynb')) return {};
  const cells = (JSON.parse(text) as { cells: { source: string | string[] }[] }).cells;
  return { text: squash(cells.map((c) => [c.source].flat().join('')).join('\n')) };
}

export function checkAgainst(ref: RefSource, c: Contents): { error?: string; warning?: string } {
  if (c.pages !== undefined && ref.pages !== undefined) {
    const last = parsePages(ref.pages)![1];
    if (last > c.pages) return { error: `${ref.material} has ${c.pages} pages, the ref says ${ref.pages}` };
  }
  if (c.ids && !c.ids.has(ref.anchor!)) return { error: `${ref.material} has no id "${ref.anchor}"` };
  if (c.text !== undefined && !c.text.includes(squash(ref.label!))) return { warning: `"${ref.label}" does not appear in ${ref.material}` };
  return {};
}

/** Files of a local copy by name. Two copies of one material are an error: an old one would be checked silently. */
export function indexLocal(dir: string, materials: Iterable<Material>): Map<string, string> {
  const wanted = new Set([...materials].map(localName));
  const found = new Map<string, string[]>();
  for (const f of fs.readdirSync(dir, { recursive: true }) as string[]) {
    const name = path.basename(f);
    if (wanted.has(name)) found.set(name, [...(found.get(name) ?? []), path.join(dir, f)]);
  }
  const twice = [...found.values()].filter((files) => files.length > 1);
  if (twice.length > 0) {
    throw new Error(`more than one copy of the same material, keep only the current one:\n${twice.map((files) => `  ${files.sort().join('\n  ')}`).join('\n')}`);
  }
  return new Map([...found].map(([name, [file]]) => [name, file]));
}

async function download(url: string, dir: string, name: string): Promise<string> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const file = path.join(dir, name);
  fs.writeFileSync(file, Buffer.from(await res.arrayBuffer()));
  return file;
}

async function main(): Promise<void> {
  const given = process.argv[2] ?? process.env.MATERIALS_DIR;
  if (given && !fs.existsSync(given)) throw new Error(`${given} does not exist`);
  const materials = loadMaterials();
  const local = given ? indexLocal(given, materials.values()) : undefined;
  const tmp = local ? undefined : fs.mkdtempSync(path.join(os.tmpdir(), 'course-materials-'));
  const contents = new Map<string, Contents | undefined>();
  const errors: string[] = [];
  const warnings: string[] = [];
  const unchecked = new Map<string, number>();
  let checked = 0;

  const contentsOf = async (m: Material) => {
    if (!contents.has(m.id)) {
      const name = localName(m);
      let file = name ? local?.get(name) : undefined;
      if (tmp && name && m.url) file = await download(m.url, tmp, name);
      contents.set(m.id, file ? readContents(m, file) : undefined);
    }
    return contents.get(m.id);
  };

  try {
    for (const quiz of quizFiles()) {
      const lines = new LineCounter();
      const doc = parseDocument(fs.readFileSync(quiz, 'utf8'), { lineCounter: lines });
      const questions = doc.get('questions');
      for (const q of isSeq(questions) ? questions.items : []) {
        const refs = isMap(q) ? q.get('refs') : undefined;
        if (!isMap(q) || !isSeq(refs)) continue;
        for (const node of refs.items) {
          if (!isMap(node)) continue;
          const at = `${relToRepo(quiz)}:${lines.linePos(node.range![0]).line} [${String(q.get('id'))}]`;
          const ref = refSchema.safeParse(node.toJSON());
          if (!ref.success || checkRef(ref.data, materials).length > 0) {
            errors.push(`${at} the ref is not valid; run npm run validate`);
            continue;
          }
          const found = await contentsOf(materials.get(ref.data.material)!);
          if (!found || Object.keys(found).length === 0) {
            unchecked.set(ref.data.material, (unchecked.get(ref.data.material) ?? 0) + 1);
            continue;
          }
          checked++;
          const { error, warning } = checkAgainst(ref.data, found);
          if (error) errors.push(`${at} ${error}`);
          if (warning) warnings.push(`${at} ${warning}`);
        }
      }
    }
  } finally {
    if (tmp) fs.rmSync(tmp, { recursive: true });
  }
  for (const w of warnings) console.warn(`warning: ${w}`);
  for (const e of errors) console.error(`error: ${e}`);
  for (const [id, n] of unchecked) console.log(`not checked: ${n} ref(s) to ${id} (no copy to check against)`);
  console.log(`check-refs: ${checked} refs checked, ${errors.length} error(s), ${warnings.length} warning(s)`);
  if (errors.length > 0) process.exitCode = 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((e: Error) => {
    console.error(`check-refs: ${e.message}`);
    process.exitCode = 1;
  });
}
