import type { Element, Root } from 'hast';
import { SKIP, visit } from 'unist-util-visit';

function hasClass(el: Element, cls: string): boolean {
  const c = el.properties.className;
  return Array.isArray(c) && c.includes(cls);
}

/**
 * Wraps tables in `div.table-scroll` and display math in `span.math-scroll` (a span, because
 * display math can sit inside a paragraph); the stylesheet makes both horizontal scroll boxes.
 */
export default function rehypeWrapOverflow() {
  return (tree: Root) => {
    visit(tree, 'element', (node, index, parent) => {
      if (!parent || index === undefined) return;
      let wrapper: Element | undefined;
      if (node.tagName === 'table') {
        wrapper = { type: 'element', tagName: 'div', properties: { className: ['table-scroll'], tabIndex: 0, role: 'region', ariaLabel: 'Table' }, children: [node] };
      } else if (node.tagName === 'span' && hasClass(node, 'katex-display')) {
        wrapper = { type: 'element', tagName: 'span', properties: { className: ['math-scroll'], tabIndex: 0, role: 'region', ariaLabel: 'Equation' }, children: [node] };
      }
      if (!wrapper) return;
      parent.children[index] = wrapper;
      return SKIP;
    });
  };
}
