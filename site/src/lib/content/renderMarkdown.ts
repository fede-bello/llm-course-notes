import type { Root as HastRoot, Element } from 'hast';
import type { Root as MdastRoot } from 'mdast';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import remarkParse from 'remark-parse';
import remarkRehype from 'remark-rehype';
import { unified } from 'unified';
import { visit } from 'unist-util-visit';
import { VFile } from 'vfile';
import remarkDisplayMath from '../markdown/display-math';

/**
 * The single Markdown pipeline for question fields, shared by the build and the validator.
 * Raw HTML is dropped (no allowDangerousHtml, no rehype-raw) and there is no smartypants.
 */
const parser = unified().use(remarkParse).use(remarkGfm).use(remarkMath).use(remarkDisplayMath);

/** Commands KaTeX refused while rendering the current field (renderMarkdown is synchronous). */
let untrusted: string[] = [];

const SAFE_URL = /^(?:https?:\/\/|#)/i;
const URL_PROPS = ['href', 'src', 'xLinkHref', 'action', 'formAction', 'poster', 'srcSet'];

/** Defense in depth after the validator: drops any URL property that is not http(s) or an in-page fragment. */
function rehypeSafeUrls() {
  return (tree: HastRoot) => {
    visit(tree, 'element', (node: Element) => {
      for (const prop of URL_PROPS) {
        const v = node.properties[prop];
        if (v === undefined) continue;
        const url = Array.isArray(v) ? v.join(' ') : String(v);
        if (!SAFE_URL.test(url.trim())) delete node.properties[prop];
      }
    });
  };
}

/** Code blocks scroll sideways inside their box, so the keyboard must be able to reach them. */
function rehypeCodeBlocks() {
  return (tree: HastRoot) => {
    visit(tree, 'element', (node: Element) => {
      if (node.tagName === 'pre') Object.assign(node.properties, { tabIndex: 0, role: 'group', ariaLabel: 'Code' });
    });
  };
}

const toHtml = unified()
  .use(remarkRehype)
  .use(rehypeKatex, {
    throwOnError: true,
    trust: (ctx: { command: string }) => {
      untrusted.push(ctx.command);
      return false;
    },
  })
  .use(rehypeSafeUrls)
  .use(rehypeCodeBlocks)
  .use(rehypeStringify);

export interface RenderResult {
  html: string;
  /** Messages for math spans KaTeX could not parse. */
  mathErrors: string[];
  /** Commands such as \href that KaTeX refused (it renders them as red text). */
  untrustedCommands: string[];
}

export function parseMarkdown(md: string): MdastRoot {
  const file = new VFile({ value: md });
  return parser.runSync(parser.parse(file), file) as MdastRoot;
}

function unwrapSingleParagraph(tree: HastRoot): void {
  const elements = tree.children.filter((c) => !(c.type === 'text' && c.value.trim() === ''));
  if (elements.length === 1 && elements[0].type === 'element' && elements[0].tagName === 'p') {
    tree.children = (elements[0] as Element).children;
  }
}

export function renderMarkdown(md: string, opts: { inline?: boolean } = {}): RenderResult {
  const file = new VFile({ value: md });
  const mdast = parseMarkdown(md);
  untrusted = [];
  const hast = toHtml.runSync(mdast, file) as HastRoot;
  const untrustedCommands = untrusted;
  if (opts.inline) unwrapSingleParagraph(hast);
  const html = toHtml.stringify(hast, file).trim();
  const mathErrors = file.messages
    .filter((m) => m.source === 'rehype-katex')
    .map((m) => (m.cause instanceof Error ? m.cause.message : m.reason));
  return { html, mathErrors, untrustedCommands };
}
