# Foundations of Large Language Models: course notes

MVA, ENS Paris-Saclay, first semester 2026/27. Lecturers are David Louapre (Hugging Face) and Nathanaël Fijalkow, alternating on Thursday afternoons. Course site: https://nathanael-fijalkow.github.io/LLM-Course/ (material is added after each session). MVA page: https://www.master-mva.com/cours/foundations-of-large-language-models/

David's lectures come as PDF slides. Nathanaël's come as HTML slides, longer lecture notes and a runnable notebook that serves as the lab of the session.

## Layout

- `sessions.yaml`: the session list (date, lecturer, status) with links to the official materials on the course site. The website reads it.
- `homework.yaml`: homework documents that practice questions can cite.
- `fetch_materials.sh`: downloads the official files from the course site into a local, gitignored folder, for reading offline. Nothing from it is committed or published.
- `summaries/`: one complete summary per session, written from the materials. Anything that did not come from the course is marked with a "Beyond the course" block and a source.
- `cheatsheets/`: one dense revision sheet per session, for the night before the exam.
- `quiz/`: practice multiple choice questions with answers, one YAML file per session, plus HW2 and cross-session sets, and `official.yaml` with the practice questions written by the course's teachers (theirs, reproduced for classmates, not under our CC BY license). See [`quiz/README.md`](quiz/README.md) for the format and how to contribute.
- `STYLE.md`: the writing rules the summaries follow.

Each summary was written by one agent from the materials and then checked by a second, independent one against the same materials, which also verified every outside source and link.

## Sessions

| # | Date | Lecturer | Topic | Materials | Summary |
|---|---|---|---|---|---|
| 1 | 2026-10-01 | David Louapre | Language models, intro and tokenizers | [slides](https://nathanael-fijalkow.github.io/LLM-Course/david/lecture01.pdf), optional reading: [NLP before LLMs](https://huggingface.co/spaces/dlouapre/nlp-before-llms) | [01](summaries/01-language-models-and-tokenizers.md) |
| 2 | 2026-10-29 | Nathanaël Fijalkow | Transformers (and perspectives on generative AI) | [perspectives](https://nathanael-fijalkow.github.io/LLM-Course/slides/00_perspectives.html), [slides](https://nathanael-fijalkow.github.io/LLM-Course/slides/01_transformers_101.html), [notes](https://nathanael-fijalkow.github.io/LLM-Course/notes/01_transformers_101.html), [notebook](https://nathanael-fijalkow.github.io/LLM-Course/notebooks/01_transformers_101.ipynb) | [02](summaries/02-transformers.md) |
| 3 | 2026-11-05 | David Louapre | Pre-training, scaling laws, data selection and preparation | [part 1](https://nathanael-fijalkow.github.io/LLM-Course/david/lecture03_part1.pdf), [part 2](https://nathanael-fijalkow.github.io/LLM-Course/david/lecture03_part2.pdf) | [03](summaries/03-pretraining-and-scaling-laws.md) |
| 4 | 2026-11-12 | Nathanaël Fijalkow | Post-training and alignment | [slides](https://nathanael-fijalkow.github.io/LLM-Course/slides/05_post_training.html), [notes](https://nathanael-fijalkow.github.io/LLM-Course/notes/05_post_training.html), [notebook](https://nathanael-fijalkow.github.io/LLM-Course/notebooks/05_post_training.ipynb), recording on the [course site](https://nathanael-fijalkow.github.io/LLM-Course/) | [04](summaries/04-post-training-and-alignment.md) |
| 5 | 2026-11-19 | David Louapre | Decoding and inference optimization | [slides](https://nathanael-fijalkow.github.io/LLM-Course/david/lecture05_inference.pdf) | [05](summaries/05-inference.md) |
| 6 | 2026-11-26 | Nathanaël Fijalkow | Advanced architectures | [slides](https://nathanael-fijalkow.github.io/LLM-Course/slides/02_advanced_architectures.html), [notes](https://nathanael-fijalkow.github.io/LLM-Course/notes/02_advanced_architectures.html), [notebook](https://nathanael-fijalkow.github.io/LLM-Course/notebooks/02_advanced_architectures.ipynb) | [06](summaries/06-advanced-architectures.md) |
| 7 | 2026-12-03 | David Louapre | Agents | [slides](https://nathanael-fijalkow.github.io/LLM-Course/david/lecture07_Agents.pdf) | [07](summaries/07-agents.md) |
| 8 | 2026-12-10 | Nathanaël Fijalkow | Mechanistic interpretability | [slides](https://nathanael-fijalkow.github.io/LLM-Course/slides/09_mech_interp.html) | [08](summaries/08-mechanistic-interpretability.md) |

## Homeworks

- Session 1 essay: pick one of the seminal pre-LLM papers listed on slide 78 of lecture 1 and write a short essay (Markdown and LaTeX, at most 8,000 characters, no AI). Details in summary 01, section 6.
- Chess post-training homework.
- HW2, the alien genome, announced in lecture 5 (slide 62), due 2026-12-16 23:59 Paris time. The `quiz/` set 08 (HW2, not session 8, whose set is 10) asks about its setup and methods only, never about its results.

## Grading

20 points in total: HW1, the essay (3 points), HW2, the alien genome (7 points), and the final exam (10 points) on Thursday 2026-12-17 in the afternoon. The exam is on paper and only has multiple choice questions. 75% of it tests knowledge of the course and can cover any session, and the other 25% tests understanding of HW2. A wrong answer scores 0, not a negative mark, so every question should get an answer.

## How the course fits together

The course follows the life of a model. Session 1 sets up what a language model is and how text becomes tokens. Session 2 builds the transformer from the ground up. Session 3 covers pre-training at scale: compute budgets, scaling laws and how the training data is collected and filtered. Session 4 turns a pre-trained model into an assistant through supervised fine-tuning and preference or reward based methods. Session 5 is about using the model: decoding strategies and making inference fast and cheap, with attention variants that shrink the KV cache. Session 6 goes back to the model itself with what changed since 2017: optimizers (AdamW, Muon), mixture of experts, normalization and residuals, SwiGLU, rotary positions, state space models and looped transformers. Session 7 puts the model in a loop with tools, which is what agents are. Session 8 opens the model up: mechanistic interpretability looks for what its internal activations represent and which parts of it cause an answer.
