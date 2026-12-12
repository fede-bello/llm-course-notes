import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createMarkdownProcessor } from '@astrojs/markdown-remark';
import { COURSE_DIR } from '../../src/lib/content/paths';
import { rehypePlugins, remarkPlugins, smartypants } from '../../src/lib/markdown/index';

/** Renders a course Markdown file with the same processor settings as astro.config.mjs. */
export async function renderCourseFile(rel: string, text?: string): Promise<{ html: string; headings: { depth: number; slug: string; text: string }[] }> {
  const processor = await createMarkdownProcessor({
    gfm: true,
    smartypants,
    remarkPlugins,
    rehypePlugins,
  });
  const file = path.join(COURSE_DIR, rel);
  const res = await processor.render(text ?? fs.readFileSync(file, 'utf8'), { fileURL: pathToFileURL(file) });
  return { html: res.code, headings: res.metadata.headings };
}

export function courseFiles(folder: 'summaries' | 'cheatsheets'): string[] {
  return fs.readdirSync(path.join(COURSE_DIR, folder)).filter((f) => /^\d\d-.*\.md$/.test(f)).sort().map((f) => `${folder}/${f}`);
}
