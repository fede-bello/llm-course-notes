import type { Root } from 'mdast';
import type { VFile } from 'vfile';

function sourcePath(file: VFile): string {
  return (file.path ?? file.history.at(-1) ?? '').split('\\').join('/');
}

/**
 * Summaries: drops the H1 and everything before the first H2 (the materials list).
 * Cheat sheets and any other file: drops only the H1, the paragraph after it is content.
 */
export default function remarkStripPreamble() {
  return (tree: Root, file: VFile) => {
    const isSummary = /\/summaries\/[^/]+\.md$/.test(sourcePath(file));
    if (isSummary) {
      const firstH2 = tree.children.findIndex((n) => n.type === 'heading' && n.depth === 2);
      if (firstH2 > 0) tree.children.splice(0, firstH2);
      return;
    }
    const h1 = tree.children.findIndex((n) => n.type === 'heading' && n.depth === 1);
    if (h1 >= 0) tree.children.splice(h1, 1);
  };
}
