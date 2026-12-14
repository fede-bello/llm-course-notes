#!/usr/bin/env bash
# Downloads the course materials into materials/ (gitignored).
set -euo pipefail
cd "$(dirname "$0")"
B=https://nathanael-fijalkow.github.io/LLM-Course
get() { mkdir -p "materials/$1"; curl -sfL -o "materials/$1/$2" "$B/$3"; }
get 01-language-models lecture01.pdf david/lecture01.pdf
get 02-transformers 00_perspectives_slides.html slides/00_perspectives.html
get 02-transformers 01_transformers_101_slides.html slides/01_transformers_101.html
get 02-transformers 01_transformers_101_notes.html notes/01_transformers_101.html
get 02-transformers 01_transformers_101.ipynb notebooks/01_transformers_101.ipynb
get 03-pretraining lecture03_part1.pdf david/lecture03_part1.pdf
get 03-pretraining lecture03_part2.pdf david/lecture03_part2.pdf
get 04-post-training 05_post_training_slides.html slides/05_post_training.html
get 04-post-training 05_post_training_notes.html notes/05_post_training.html
get 04-post-training 05_post_training.ipynb notebooks/05_post_training.ipynb
get 05-inference lecture05_inference.pdf david/lecture05_inference.pdf
get 06-advanced-architectures 02_advanced_architectures_slides.html slides/02_advanced_architectures.html
get 06-advanced-architectures 02_advanced_architectures_notes.html notes/02_advanced_architectures.html
get 06-advanced-architectures 02_advanced_architectures.ipynb notebooks/02_advanced_architectures.ipynb
get 07-agents lecture07_agents.pdf david/lecture07_Agents.pdf
get 08-advanced-topics 09_mech_interp_slides.html slides/09_mech_interp.html
echo "Done."
