# Writing guide for the course notes

Every summary in `summaries/` follows these rules. Reviewers check against them.

## Voice

- English, written like a student who understood the lecture and is explaining it to a classmate. Plain, precise, a bit casual. No marketing tone, no "delve", "crucial", "landscape", "in the realm of", "it's worth noting", "pivotal", "seamless", "robust" used as filler.
- Sentences of medium length that flow into each other. Avoid strings of very short punchy sentences and avoid sentences that run for four lines.
- Prefer paragraphs that explain over bullet lists. Use bullets for things that really are lists (a set of methods, a list of hyperparameters), not to chop up an argument.
- Light punctuation. No em dashes (U+2014) at all. Semicolons rarely. Colons only to introduce a list, a formula or a definition. Parentheses in moderation. No exclamation marks.
- Do not open sections with rhetorical questions or "In this section we will". Start with the content.
- Bold only for a term at the point where it is defined.

## Content

- Faithful to what the lecture actually showed. Every formula, number, model name and claim in the main text must come from the slides, notes or notebook of that lecture. When the slides only name something, say that.
- Math in LaTeX (`$...$`, `$$...$$`). Define every symbol the first time it appears.
- Give the intuition and the reason behind each idea, not just the idea. If a slide shows a plot or a figure, describe what it shows and what the takeaway is.
- Cite slide or notebook locations when useful, like "(slides p. 34)" or "(notebook, section 3)".

## Material from outside the course

Anything that did not come from the lecture materials goes in a clearly marked block, never mixed silently into the main text:

> **Beyond the course.** ...text... (source: author, title, year, link)

Use it to fill gaps the slides leave (a figure with no explanation, a method only named, a missing derivation). Keep it short and give a real source for every such block. Do not invent references.

## Format of each summary

1. Title, date, lecturer, list of materials used (relative paths).
2. A short overview paragraph of what the lecture was about and how it connects to the previous ones.
3. Sections that follow the order of the lecture.
4. "Key takeaways": 5 to 10 bullets.
5. "Self-check questions": 5 to 8 questions with short answers, useful for the exam.
6. "Further reading": papers the slides cite, plus any outside sources used, each with a link.
