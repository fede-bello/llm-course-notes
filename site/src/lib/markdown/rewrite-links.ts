import type { Root } from 'hast';
import { visit } from 'unist-util-visit';
import type { VFile } from 'vfile';

const FORBIDDEN = /(^|\/)(materials|assignments)\//;

/** Site route for a link to a course Markdown file, or undefined when it is not one. */
export function routeForCourseLink(href: string, fromPath: string): string | undefined {
  const m = /^([^#?]*\.md)(#.*)?$/.exec(href);
  if (!m || /^[a-z]+:/i.test(href)) return undefined;
  const fromDir = fromPath.includes('/cheatsheets/') ? 'cheatsheets' : 'summaries';
  const parts = m[1].split('/').filter((s) => s !== '' && s !== '.');
  const name = parts.at(-1)!.replace(/\.md$/, '');
  const dir = parts.length > 1 ? parts.at(-2)! : fromDir;
  const hash = m[2] ?? '';
  if (dir === 'summaries') return `/sessions/${name}/${hash}`;
  if (dir === 'cheatsheets') return `/sessions/${name}/cheatsheet/${hash}`;
  return undefined;
}

/** Rewrites links between summaries and cheat sheets to site routes; fails on links into private folders. */
export default function rehypeRewriteLinks() {
  return (tree: Root, file: VFile) => {
    const from = (file.path ?? file.history.at(-1) ?? '').split('\\').join('/');
    visit(tree, 'element', (node) => {
      if (node.tagName !== 'a' || typeof node.properties.href !== 'string') return;
      const href = node.properties.href;
      if (FORBIDDEN.test(href)) {
        throw new Error(`${from}: link to a private folder is not allowed: ${href}`);
      }
      const route = routeForCourseLink(href, from);
      if (route) node.properties.href = route;
      else if (/\.md(#|$)/.test(href) && !/^https?:/i.test(href)) {
        throw new Error(`${from}: link to a Markdown file that has no page: ${href}`);
      }
    });
  };
}
