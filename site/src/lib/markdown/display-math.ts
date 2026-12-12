import type { Root } from 'mdast';
import type { InlineMath, Math as FlowMath } from 'mdast-util-math';
import { visit } from 'unist-util-visit';
import type { VFile } from 'vfile';

function isDouble(node: InlineMath, source: string): boolean {
  const start = node.position?.start.offset;
  return start !== undefined && source.slice(start, start + 2) === '$$';
}

/**
 * remark-math treats `$$...$$` written inside a line as inline math. As on GitHub, render it
 * in display mode: a paragraph holding only that span becomes a math block, and a span in
 * running text gets the display class.
 */
export default function remarkDisplayMath() {
  return (tree: Root, file: VFile) => {
    const source = String(file.value ?? '');
    visit(tree, 'paragraph', (node, index, parent) => {
      const meaningful = node.children.filter((c) => !(c.type === 'text' && c.value.trim() === ''));
      const only = meaningful[0];
      if (meaningful.length === 1 && only.type === 'inlineMath' && isDouble(only, source) && parent && index !== undefined) {
        const block: FlowMath = {
          type: 'math',
          value: only.value,
          position: only.position,
          data: {
            hName: 'pre',
            hChildren: [
              {
                type: 'element',
                tagName: 'code',
                properties: { className: ['language-math', 'math-display'] },
                children: [{ type: 'text', value: only.value }],
              },
            ],
          },
        };
        parent.children[index] = block;
        return;
      }
      for (const c of node.children) {
        if (c.type === 'inlineMath' && isDouble(c, source)) {
          c.data = { ...c.data, hProperties: { ...c.data?.hProperties, className: ['language-math', 'math-display'] } };
        }
      }
    });
  };
}
