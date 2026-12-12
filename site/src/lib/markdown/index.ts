import type { RehypePlugins, RemarkPlugins } from '@astrojs/markdown-remark';
import rehypeAutolinkHeadings from 'rehype-autolink-headings';
import rehypeKatex from 'rehype-katex';
import rehypeSlug from 'rehype-slug';
import remarkMath from 'remark-math';
import rehypeBeyondCallout from './beyond-callout';
import remarkDisplayMath from './display-math';
import remarkNoRawHtml from './no-raw-html';
import rehypeRewriteLinks from './rewrite-links';
import remarkStripPreamble from './strip-preamble';
import rehypeWrapOverflow from './wrap-overflow';

/** Plugins for summaries and cheat sheets, registered in astro.config.mjs and reused by the unit tests. */
export const remarkPlugins: RemarkPlugins = [remarkMath, remarkDisplayMath, remarkStripPreamble, remarkNoRawHtml];

export const rehypePlugins: RehypePlugins = [
  // Slug before KaTeX, so a heading with math slugs from its source text, not the rendered MathML.
  rehypeSlug,
  [rehypeKatex, { throwOnError: true, trust: false }],
  [
    rehypeAutolinkHeadings,
    {
      behavior: 'append',
      // No text content, so heading text (and Astro's collected headings) stay clean; CSS draws the mark.
      properties: { className: ['heading-anchor'], ariaHidden: 'true', tabIndex: -1 },
      content: [],
    },
  ],
  rehypeBeyondCallout,
  rehypeRewriteLinks,
  rehypeWrapOverflow,
];

/** Smart quotes only: dashes stay as typed, so the output never gains an em dash. */
export const smartypants = { dashes: false, backticks: false } as const;
