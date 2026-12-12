// @ts-check
import { unified } from '@astrojs/markdown-remark';
import preact from '@astrojs/preact';
import { defineConfig } from 'astro/config';
import { rehypePlugins, remarkPlugins, smartypants } from './src/lib/markdown/index.ts';

export default defineConfig({
  output: 'static',
  trailingSlash: 'always',
  integrations: [preact()],
  markdown: {
    processor: unified({
      gfm: true,
      smartypants,
      remarkPlugins,
      rehypePlugins,
    }),
  },
});
