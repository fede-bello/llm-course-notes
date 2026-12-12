import type { Root } from 'mdast';
import { visit } from 'unist-util-visit';
import type { VFile } from 'vfile';

/** Fails the build on raw HTML in summaries and cheat sheets; tokens like <eos> belong in backticks. */
export default function remarkNoRawHtml() {
  return (tree: Root, file: VFile) => {
    const from = (file.path ?? file.history.at(-1) ?? '<markdown>').split('\\').join('/');
    const found: string[] = [];
    visit(tree, 'html', (node) => {
      found.push(`${from}:${node.position?.start.line ?? '?'} raw HTML ${JSON.stringify(node.value.slice(0, 60))}`);
    });
    if (found.length > 0) throw new Error(`${found.join('\n')}\nRaw HTML is not allowed in course Markdown; put tokens like <eos> in backticks.`);
  };
}
