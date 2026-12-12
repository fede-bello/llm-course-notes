import type { Element, Root } from 'hast';
import { visit } from 'unist-util-visit';

const LABEL = 'Beyond the course.';

function firstElement(el: Element): Element | undefined {
  return el.children.find((c): c is Element => c.type === 'element');
}

function textOf(el: Element): string {
  return el.children.map((c) => (c.type === 'text' ? c.value : c.type === 'element' ? textOf(c) : '')).join('');
}

/** A blockquote opening with `**Beyond the course.**` becomes a classed callout. */
export default function rehypeBeyondCallout() {
  return (tree: Root) => {
    visit(tree, 'element', (node) => {
      if (node.tagName !== 'blockquote') return;
      const p = firstElement(node);
      if (!p || p.tagName !== 'p') return;
      const lead = p.children.find((c) => !(c.type === 'text' && c.value.trim() === ''));
      if (!lead || lead.type !== 'element' || lead.tagName !== 'strong' || textOf(lead).trim() !== LABEL) return;
      node.properties = { ...node.properties, className: ['callout', 'callout-beyond'], ariaLabel: 'Beyond the course' };
    });
  };
}
