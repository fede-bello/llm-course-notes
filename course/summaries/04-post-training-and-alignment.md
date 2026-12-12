# Session 4: Post-training and alignment

- **Date:** 2026-11-12
- **Lecturer:** Nathanaël Fijalkow (CNRS, LaBRI, University of Bordeaux, and NukkAI)
- **Materials used:**
  - [Post-training lecture notes](https://nathanael-fijalkow.github.io/LLM-Course/notes/05_post_training.html), the main source
  - [Post-training slides](https://nathanael-fijalkow.github.io/LLM-Course/slides/05_post_training.html)
  - [Post-training notebook](https://nathanael-fijalkow.github.io/LLM-Course/notebooks/05_post_training.ipynb), the lab notebook
- A recording of the session is linked on the [course site](https://nathanael-fijalkow.github.io/LLM-Course/). I could not access it, so this summary is built from the written materials only.

The lecture is "Part 5: Post-training" in the course numbering, which is why the files start with `05_`.

## Overview

The earlier sessions built a base model (architecture, tokenizer, pre-training recipe), which predicts text but does not follow instructions. This session covers **post-training**, the phase that turns it into an assistant, organised by the kind of data available. It starts with methods that learn from labels (SFT, distillation, rejection sampling), then sets up the reinforcement learning framework and goes through the sources of reward: preferences (RLHF, DPO, KTO), verifiers (RLVR, GRPO), rubrics and calibrated confidence, labels the model produces itself, and dense rewards from a teacher (on-policy distillation). It closes with LoRA and with evaluation. The KL divergence comes back in almost every section, and its direction explains a lot of what happens. The eleven "interview questions" of the notes and the lab on SmolLM2-135M are summarised where they appear.

## Prerequisite: KL divergence

For two distributions $P$ and $Q$ on the same space,

$$\mathrm{KL}(P \,\|\, Q) = \mathbb{E}_{x \sim P}\left[\log \frac{P(x)}{Q(x)}\right] = \sum_x P(x) \log \frac{P(x)}{Q(x)}.$$

The log-ratio compares how likely $x$ is under each distribution, and the KL averages it over samples of $P$. It is large when $Q$ gives low probability to things $P$ often produces. It is non-negative, zero only when $P = Q$ (by Jensen's inequality on the concave log), and asymmetric. It is not a distance, since it is not symmetric and has no triangle inequality. In information-theoretic terms it is the number of extra nats needed to encode samples of $P$ with a code designed for $Q$, so $\mathrm{KL}(P\|Q) = H(P,Q) - H(P)$, the cross-entropy minus the entropy.

The figure on the slides takes the next token after "My favourite city is", with a reference $P$ that puts 0.5 on Paris and 0.5 on Lyon, and three models $Q$:

| $Q$(Paris), $Q$(Lyon) | $\mathrm{KL}(P\|Q)$ |
|---|---|
| 0.6, 0.4 | $\approx 0.02$ |
| 0.9, 0.1 | $\approx 0.51$ |
| 1, 0 | $+\infty$ |

Most of the divergence comes from Lyon, the answer the model underestimates. In this direction the KL forces the model to cover every answer of the reference, and it becomes infinite as soon as the model gives zero probability to something $P$ produces.

Both directions appear in the lecture, and the difference matters:

- **Mode-covering, $\mathrm{KL}(p_{\text{data}} \| p_\theta)$.** This is what SFT minimises, since $H(p_{\text{data}}, p_\theta) = H(p_{\text{data}}) + \mathrm{KL}(p_{\text{data}} \| p_\theta)$ and the data entropy does not depend on $\theta$. It heavily penalises a model that gives low probability to an answer present in the data.
- **Mode-seeking, $\mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$.** This is what RL uses. The expectation is over the policy's own answers, so the policy may drop most of the reference's answers and keep a few. It is only penalised for producing answers the reference finds very unlikely.

This asymmetry is the reason RL lowers the entropy of a model (Section 5), and it returns when choosing a distillation direction (Section 7).

## 0. Lifecycle of a language model

A language model goes through three phases. **Pre-training** is next-token prediction on hundreds of billions to trillions of tokens and costs thousands of GPU-days. It produces a **base model** (or foundation model) that can generate text but not solve tasks. **Post-training** turns it into an assistant. **Inference** is autoregressive generation, the same procedure in every case. What changes after post-training is the distribution the model samples from.

Almost all the knowledge comes from pre-training. Post-training changes behaviour much more than knowledge: among all the continuations the base model finds plausible, it selects the ones an assistant should produce.

The slides give a table of model sizes:

| Model | Year | Parameters | Training tokens |
|---|---|---|---|
| GPT-2 | 2019 | 1.5B | ~10B |
| GPT-3 | 2020 | 175B | 300B |
| Llama 3 (largest) | 2024 | 405B | 15T |
| DeepSeek-V3 | 2024 | 671B (MoE) | 14T |
| Llama 4 Maverick | 2025 | 400B (MoE) | 22T |

Token counts have grown faster than parameter counts. Chinchilla (Hoffmann et al., 2022) suggested about 20 tokens per parameter for a compute-optimal model. Llama 3 405B used nearly 40, and small models go far beyond that because a smaller model is cheaper to serve. In a mixture of experts (MoE) only a fraction of the parameters is active per token.

Post-training costs far less compute than pre-training. The DeepSeek-V3 report counts about 2.7 million H800 GPU hours for pre-training and about 5,000 for post-training. That ratio is shifting with reasoning models, whose RL phase can take a large share of the budget. What post-training does need is expensive data: expert demonstrations, annotator comparisons, problems with checked answers, or outputs of stronger models. The rest of the lecture is organised by that data. **Labels** are answers or comparisons written by humans or other models. **Rewards** are scores computed on the model's own answers.

## 1. What is alignment?

A base model completes text. Asked "What is the capital of France?", it might continue with "...is a question often posed on French geography quizzes. The answer, of course, depends on the era...". On the web a question is often followed by more questions (a quiz, a forum thread) or by an article about it, and the model reproduces these patterns.

**Alignment** trains the model to be helpful, harmless and honest, the "3 H" of Askell et al. (2021). None of the three is easy to define mathematically, and they conflict. The most helpful answer to a dangerous request is a harmful one, and a model that refuses everything is harmless but useless. Most methods in the lecture learn the balance from human judgements rather than from explicit rules.

### Chat templates

An assistant is fine-tuned on conversations in a fixed format, and each model family has its own. SmolLM and Qwen use **ChatML**:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
The capital of France is Paris.<|im_end|>
```

Llama 2 used `[INST]...[/INST]` instead. `<|im_start|>` and `<|im_end|>` are special tokens, each a single vocabulary entry that ordinary text cannot produce. The system message sets the behaviour, user and assistant turns alternate, and generation stops when the model emits `<|im_end|>`. The template is stored with the tokenizer as a small Jinja program, so inference uses exactly the format seen in fine-tuning. If you do not follow the model's format the answers degrade badly. In code, `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)` renders the conversation and appends the opening `<|im_start|>assistant` so the model continues from there.

### Interview: the assistant never stops

You fine-tune a base model on ChatML conversations. At inference it answers correctly, then writes a new user turn, answers that too, and only stops at `max_new_tokens`. Two things must hold for generation to stop: the model must have learned to produce the end-of-turn token with high probability, and the decoding loop must stop on it. One of these fails. Because the model writes a plausible user turn, it has learned the template but not where its own turn ends.

The training-side causes are:

- **The end token is masked.** Loss masking must include the closing `<|im_end|>` among the trained tokens.
- **Padding equals EOS.** The common `tokenizer.pad_token = tokenizer.eos_token`, combined with a collator that sets padding labels to $-100$, also masks the real end tokens. The fix is a dedicated pad token, or a mask built from sequence lengths rather than token ids.
- **The end token is new.** Its embedding starts random. With LoRA the embedding and output layers are frozen by default, so it can never be learned unless those layers go in `modules_to_save`.
- **Truncation and packing.** Cutting at `max_length` drops end tokens, and packing conversations without separators teaches the model that conversations go on.

On the inference side, the stop tokens come from `generation_config.eos_token_id`, which often points to the pre-training end-of-text token rather than the end-of-turn token. Llama 3, for example, ends turns with `<|eot_id|>` and documents with `<|end_of_text|>`. `skip_special_tokens=True` hides the problem in printed output, and any mismatch between the inference template and the training one (system message, newlines, the generation prompt) puts the model out of distribution. To find which side is at fault, decode a training batch with its labels to see whether `<|im_end|>` is trained, then feed a prompt plus a complete answer and read the probability of `<|im_end|>`. If that probability is high, the stop criterion is wrong. If it is low, the problem is in the data or the masking.

### Lab part 1: the instruct model

The lab uses `HuggingFaceTB/SmolLM2-135M-Instruct` (134.5M parameters). Its `generate` helper stops explicitly on `<|im_end|>` and `<|im_start|>`, because `eos_token_id` alone is `</s>` for this tokenizer. With greedy decoding it answers "The capital of France is Paris." correctly. On "What is 7 × 8?" it produces a confused derivation that ends in 396, and on gradient descent it gives a reasonable two-sentence explanation. The point is that this is a tiny model that has already been aligned, and the rest of the lab reconstructs how.

## 2. Learning from labels

The method depends on the kind of label:

| Label | Example | Method |
|---|---|---|
| answer written by a human | InstructGPT | supervised fine-tuning (SFT) |
| answer of a stronger model | Alpaca, distilled from R1 | SFT (sequence-level distillation) |
| the model's own answer, kept by a checker | STaR, Llama 3 | rejection sampling fine-tuning |
| full distribution of a teacher | Gemma 2 | logit distillation |
| the better of two answers | UltraFeedback | DPO (Section 4) |
| thumbs up or down on one answer | chat interfaces | KTO (Section 4) |

All of these are **offline**: the data is fixed before training, or at least does not depend on the current model. The first four rows use the same loss, cross-entropy on labelled answers, and differ only in where the answers come from. The last two use preferences, and their losses come from the RL objective, so they are presented in Section 4.

### Supervised fine-tuning (SFT)

**SFT** trains on (prompt, answer) pairs with the pre-training loss, next-token prediction, on conversations formatted with the chat template. The slide makes three points:

- **Quality beats quantity.** 1,000 good examples beat 50,000 mediocre ones.
- **Loss masking.** The cross-entropy is computed on answer tokens only.
- **Limit.** The model imitates and never sees its own mistakes.

A few thousand examples are enough to teach format and tone, because the base model already has the knowledge. SFT mostly teaches it which of its abilities to use.

The slide lists the main sources of SFT data:

- **Human demonstrations.** InstructGPT (Ouyang et al., 2022) used about 13,000 prompts with labeler-written answers.
- **Synthetic data.** Self-Instruct (Wang et al., 2023) and Alpaca (Taori et al., 2023) generated 52,000 instructions and answers with a stronger model for a few hundred dollars.
- **From principles.** Constitutional AI (Bai et al., 2022): the model answers, critiques its answer against a written principle and revises it, and the revisions become SFT data.
- **Small but curated.** LIMA (Zhou et al., 2023) fine-tuned a 65B model on 1,000 chosen examples, competitive with much larger datasets. LIMA formulated the **superficial alignment hypothesis**: knowledge comes from pre-training, and alignment only teaches the format.
- **Open recipes.** Tülu 3 (Lambert et al., 2024) publishes data, code and evaluations for the whole pipeline.

Today most SFT data is generated or filtered by other models, so post-training is largely distillation. SFT on a stronger model's answers is **sequence-level distillation** (Kim and Rush, 2016). Several commercial terms of use forbid training competing models on their outputs.

In the supervised phase of Constitutional AI, a helpful model answers prompts designed to elicit harm, critiques its answer against a randomly drawn principle, rewrites it (possibly over several rounds), and is fine-tuned on the revisions. The second phase, RLAIF, comes in Section 4. SELF-ALIGN (Sun et al., 2023) aligned base LLaMA-65B with fewer than 300 lines of human annotation, including 16 principles. Deliberative alignment (Guan et al., 2024) puts the safety specification in the system prompt, lets a reasoning model cite it in its chain of thought, filters with a judge that knows the spec, and then removes the spec from the training examples, so the model learns to recall the rules without seeing them. Training on what a model produces with an instruction in context, but without the instruction, is called **context distillation**.

### Loss masking

Prompt tokens get the label $-100$, PyTorch's default `ignore_index` for cross-entropy, so they contribute neither loss nor gradient. With GPT-2's tokenizer on "What is the capital of France?" followed by " The capital of France is Paris.", the labels are seven $-100$s followed by the ids of the seven answer tokens. The prompt is still part of the input, so the model reads it but is not trained to produce it. Hugging Face models take labels aligned with the inputs and shift them by one position internally.

### Why cross-entropy?

For one token,

$$\mathcal{L}_{CE} = -\log p_\theta(y_t \mid y_{<t}, x) = -\log \frac{e^{\text{logit}_{y_t}}}{\sum_v e^{\text{logit}_v}},$$

where $x$ is the prompt, $y_{<t}$ the answer tokens before position $t$, and $v$ ranges over the vocabulary. The gradient with respect to the logits is $p_v - \mathbb{1}[v = y_t]$: the correct token goes up, and every other token goes down in proportion to its probability. Minimising cross-entropy over a dataset is maximum likelihood, and it is equivalent to minimising $\mathrm{KL}(p_{\text{data}} \| p_\theta)$, the mode-covering direction. In practice the SFT loss is the cross-entropy summed over the response tokens only.

### SFT with TRL

The `trl` library wraps everything on top of `transformers`. The slide shows `SFTTrainer(model="HuggingFaceTB/SmolLM2-135M", train_dataset=load_dataset("trl-lib/Capybara", split="train"), args=SFTConfig(output_dir="smol-sft", assistant_only_loss=True))`. The chat template, masking and batching are handled internally, and `assistant_only_loss=True` masks every token that is not part of an assistant turn.

### Interview: averaging the SFT loss

Answers range from 20 to 2,000 tokens and there is gradient accumulation over 8 micro-batches. There are two legitimate averages:

- **Token average.** Each trained token has the same weight. This is the per-token NLL that maximum likelihood minimises, and a 2,000-token answer weighs 100 times as much as a 20-token one. It is the usual default.
- **Per-example average.** Each conversation has the same weight, which favours what short answers teach (format, tone, brevity).

The trap is gradient accumulation. If each micro-batch averages over its own tokens and the accumulated gradient averages those means, a micro-batch with 10 tokens and one with 1,000 give each token weights $1/20$ and $1/2000$, instead of $1/1010$ for every token. The tokens of the small batch then count 100 times more. The fix is to sum the token losses and divide by the total number of trained tokens in the accumulated batch, counted before the backward passes and summed across data-parallel workers.

Packing avoids padding waste. With 500-token examples padded to 4,096, about 88% of compute goes to padding. Naive packing has three problems:

- **Cross-contamination.** Tokens of one conversation attend to the previous one. The fix is a block-diagonal causal mask with position ids that restart at zero, which FlashAttention's variable-length kernels implement at no extra cost.
- **Boundaries.** Predicting the first token of the next example from the last token of the previous one is meaningless and should be masked.
- **Truncation.** Cutting the stream every 4,096 tokens splits examples. Packing whole examples is a bin-packing problem, and greedy heuristics are good enough.

Once examples are packed, the token average is the natural choice. Changing the normalisation also changes the effective learning rate, so loss values and learning rates are only comparable between runs that average the same way. The same question has bigger consequences in RL, where the per-answer length normalisation of GRPO causes a length bias (Section 5).

### Labels from the model itself

When a checker exists (a known answer, unit tests, a reward model), the model can write its own labels. You sample $K$ answers per prompt, keep those that pass, fine-tune on them, and repeat. This is **rejection sampling fine-tuning**, also called **expert iteration**. It is used in STaR (Zelikman et al., 2022), RFT (Yuan et al., 2023), ReST (Gulcehre et al., 2023), the post-training of Llama 2 and 3, and the third stage of DeepSeek-R1. The answers are in the model's own style, so the model only has to learn which of its answers to prefer. STaR adds **rationalisation** for problems where no sample is correct: the model is given the correct answer as a hint, asked to justify it, and the justification is used as a label without the hint. Section 3 shows that rejection sampling is a special case of RL with reward in $\{0,1\}$ and no negative signal.

### Knowledge distillation

A teacher gives a full distribution over the vocabulary at each position, not just one token:

$$\mathcal{L}_{\text{KD}} = \sum_t \mathrm{KL}\big(p_T(\cdot \mid y_{<t}, x) \,\|\, p_\theta(\cdot \mid y_{<t}, x)\big),$$

where $p_T$ is the teacher. This carries much more information than a sampled answer: Hinton et al. (2015) showed the probabilities of wrong classes tell the student which mistakes are reasonable. Logit distillation needs the teacher's logits and a shared tokenizer, which is why it is done within a family (DistilBERT 2019, Gemma 2 2024, Llama 3.2 1B and 3B 2024). Distillation from a commercial model through an API can only be sequence-level. The KL goes from teacher to student, the mode-covering direction.

### What SFT cannot do

SFT cannot do better than its labels, it has no negative signal, and it trains on prefixes written by others. The third limit is **exposure bias**. In training the model always continues a correct prefix, while at inference it continues its own. After a mistake it is in a state it never saw, and nothing in SFT teaches it to recover. SFT data is **off-policy**, meaning it does not come from the model being trained. Rejection sampling partly fixes this but still discards wrong answers. Going further requires feedback on the model's own answers, which is a reward.

### Lab part 2: SFT

The lab prints the masking table for "What is the capital of France?" (prompt tokens masked, answer tokens trained). It then builds 44 hand-written Q&A pairs covering geography, maths, science, history, programming, ML and general topics, formats them with the ChatML template, and fine-tunes the **base** `SmolLM2-135M` (using the instruct tokenizer for its template). The settings are 10 epochs, batch 4, gradient accumulation 2, learning rate 2e-4 and `max_length` 256. The dataset is given as plain text, so the loss here covers prompt tokens too. With such short prompts that makes little difference, and the notes explain how to mask properly (prompt-completion pairs, or `assistant_only_loss=True`).

Training takes 42 seconds on an Apple Silicon GPU. The logged loss goes from 4.63 to 0.30 and mean token accuracy from 0.45 to 0.93, with a reported average training loss of 1.30. The loss curve drops steeply over the first 20 steps and then flattens. The fine-tuned base model then answers "The capital of France is Paris.", "7 × 8 = 56." and the neural network definition exactly as in its training data. A base model learns the chat format and the answers from 44 examples. (These are training questions, so this shows memorisation of format and content, not generalisation.)

## 3. Reinforcement learning for LLMs

With labels we tell the model what to write, and with a reward we tell it how good its answer was.

| | Labels (Section 2) | Rewards (Sections 3 to 7) |
|---|---|---|
| who writes the training answers | a human or teacher | the model being trained |
| signal | target tokens | a score on the answer |
| negative feedback | no | yes |

A reward is weaker information than a label, one number for a whole answer instead of a target at every position. It has two advantages. It applies to what the model actually produces, mistakes included. And it can score answers nobody could write, because checking a maths answer or running unit tests is easier than producing a solution.

### The LM as a policy

In RL terms, the **policy** $\pi_\theta$ is the language model. The **state** is the prompt plus the tokens generated so far, the **action** is the next token, and the **reward** $r(x, y)$ is a score for prompt $x$ and answer $y$, complete or partial. This is an unusual RL problem. Transitions are deterministic (append the token), episodes are short, and the action space is the whole vocabulary of tens of thousands of tokens. The hard part is **credit assignment**: when the reward comes at the end, one number has to be spread over all the tokens that produced it.

### Outcome and process rewards

An answer $y = (y_1, \ldots, y_T)$ is split into steps, such as lines of reasoning. An **outcome reward model (ORM)** scores the whole answer, $r(x, y)$, using labels like "is the final answer correct?". A **process reward model (PRM)** scores each step ending at token $t$, $r(x, y_{\le t})$, using labels like "is this step correct?" from humans or rollouts. A wrong step inside a correct answer is rewarded by an ORM and penalised by a PRM. The terms come from Uesato et al. (2022).

Lightman et al. (2023) collected 800,000 human step labels on MATH (PRM800K: 75,000 solutions to 12,000 problems, labelled positive, negative or neutral up to the first mistake). Picking the best of 1,860 answers solves 78.2% of 500 MATH test problems with a PRM, 72.4% with an ORM and 69.6% with majority voting. Their PRM is a language model that outputs a label token after each step, and it scores a solution by the product of the step probabilities. Math-Shepherd (Wang et al., 2024) replaces the human labels with rollouts. From each step it completes the solution $N$ times and labels the step by the fraction (or existence) of completions that reach the right answer. This is a Monte Carlo value estimate, the same idea as PPO's value model. A PRM can be used for best-of-N reranking, for step-by-step search, or as a dense RL reward. Math-Shepherd trained Mistral-7B with PPO and per-step rewards, going from 28.6% to 33.0% on MATH.

DeepSeek R1 gave up on PRMs for three reasons: steps are hard to delimit in free-form reasoning, labelling them is hard to automate and too expensive by hand, and a learned PRM gets hacked while retraining it is costly. Most reasoning models since then use outcome rewards from verifiers. Dense rewards come back later in other forms.

### The objective

All the methods that follow maximise reward while staying close to a frozen **reference model** $\pi_{\text{ref}}$, usually the SFT model:

$$J(\theta) = \mathbb{E}_{x,\ y \sim \pi_\theta(\cdot \mid x)}\big[r(x, y)\big] - \beta\, \mathrm{KL}\big[\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big].$$

Without the KL term, the policy finds high-scoring nonsense, which is **reward hacking**. $\beta$ sets the trade-off: a large $\beta$ stays close to the reference and a small $\beta$ chases reward. Rewards are imperfect. A learned reward model is reliable only near its training answers, and even programs have blind spots. The KL keeps the policy where the reward can be trusted, and it preserves fluency and diversity, which the reward does not measure. The methods differ in the reward $r$ and in how they estimate the gradient.

### The KL penalty in practice

The full KL sums over all answers, so it is estimated on the sampled answer:

$$\log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \sum_{t=1}^{T} \log \frac{\pi_\theta(y_t \mid y_{<t}, x)}{\pi_{\text{ref}}(y_t \mid y_{<t}, x)}.$$

This needs one forward pass of each model. Since $y \sim \pi_\theta$, the expectation of this quantity is exactly the KL, so the estimator is unbiased. It can be negative on a single sample, which makes it noisy. GRPO and the lab use another unbiased estimator that is always non-negative (Schulman, 2020): with $u = \pi_{\text{ref}}(y_t \mid \cdot)/\pi_\theta(y_t \mid \cdot)$, the per-token term is $u - \log u - 1$. InstructGPT added the per-token KL penalty to the reward, while GRPO keeps it as a separate loss term.

### The policy gradient

Sampling is not differentiable, but the gradient of an expected reward is itself an expectation. This is REINFORCE (Williams, 1992). Using the **log-derivative trick** $\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log \pi_\theta$:

$$\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(x,y)] = \sum_y r(x,y)\,\nabla_\theta \pi_\theta(y\mid x) = \mathbb{E}_{y\sim\pi_\theta}\big[r(x,y)\,\nabla_\theta \log \pi_\theta(y\mid x)\big].$$

Since $\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})$ is the negative SFT loss on $y$, the policy gradient is **a weighted SFT on the model's own samples, with weight $r(x,y)$**. The reward is never differentiated, so it can be any function: a reward model, a unit test or a human rating.

### Baselines and advantages

The expectation is estimated with a few samples, so the estimate has high variance. If all rewards are positive, every sampled answer is made more likely and only the amounts differ. Subtracting a baseline $b(x)$ that does not depend on $y$ fixes this:

$$\nabla_\theta \mathbb{E}[r] = \mathbb{E}_{y\sim\pi_\theta}\big[(r(x,y) - b(x))\,\nabla_\theta \log \pi_\theta(y\mid x)\big].$$

There is no bias, because $\mathbb{E}[b(x)\nabla_\theta \log \pi_\theta] = b(x)\nabla_\theta \sum_y \pi_\theta(y \mid x) = b(x) \nabla_\theta 1 = 0$. The weight $A = r - b$ is the **advantage**. Answers better than the baseline become more likely and worse ones less likely. A good baseline is close to the expected reward of the prompt.

The methods differ in where the baseline comes from:

| Method | Baseline | Extra cost |
|---|---|---|
| REINFORCE | none, or a running average | none |
| PPO | learned value model $V(x, y_{<t})$ | a second network, as big as the policy |
| GRPO | mean reward of a group of answers to the same prompt | several samples per prompt |
| RLOO | mean reward of the *other* answers of the group | several samples per prompt |

A token can have its own baseline as long as the baseline does not depend on that token or on later ones. PPO's value model sees the prompt and the prefix $y_{<t}$ but not $y_t$, so the gradient stays unbiased. The value model predicts the final reward from each prefix, so a token's advantage is how much the outcome beat that prediction. PPO (Schulman et al., 2017) refines this with generalized advantage estimation (Schulman et al., 2016). GRPO (Shao et al., 2024) and RLOO (Ahmadian et al., 2024) replace the value network with a Monte Carlo estimate from several answers to the same prompt.

> **Beyond the course.** The notes only name generalized advantage estimation (GAE). It interpolates between a one-step value-based advantage and the full Monte Carlo return. With per-step rewards $r_t$, discount $\gamma$ and value function $V$, define the TD residual $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$. The GAE advantage is $\hat A_t = \sum_{l \ge 0} (\gamma\lambda)^l \delta_{t+l}$. With $\lambda = 0$ it is $\delta_t$ (low variance, biased if $V$ is wrong), and with $\lambda = 1$ it is the return minus $V(s_t)$ (unbiased, high variance). For LLMs the reward usually arrives only at the last token, so $\delta_t$ is mostly $\gamma V(s_{t+1}) - V(s_t)$ until the end. (source: Schulman, Moritz, Levine, Jordan, Abbeel, "High-Dimensional Continuous Control Using Generalized Advantage Estimation", 2016, https://arxiv.org/abs/1506.02438)

### Importance sampling and PPO clipping

Generation is the expensive part, so PPO reuses each batch for several gradient steps. After the first step, the samples come from $\pi_{\text{old}}$, the policy that generated the batch (not the frozen $\pi_{\text{ref}}$). Importance sampling corrects for this:

$$\mathbb{E}_{y\sim\pi_\theta}[f(y)] = \mathbb{E}_{y\sim\pi_{\text{old}}}\Big[\tfrac{\pi_\theta(y)}{\pi_{\text{old}}(y)} f(y)\Big].$$

Per token, with state $s_t = (x, y_{<t})$ and ratio $\rho_t = \pi_\theta(y_t \mid s_t)/\pi_{\text{old}}(y_t \mid s_t)$, the surrogate objective is $\mathcal{L}(\theta) = \mathbb{E}_t[\rho_t A_t]$. At $\theta = \theta_{\text{old}}$, $\rho_t = 1$ and $\nabla \rho_t = \nabla \log \pi_\theta$, so we recover the policy gradient. The exact correction for a whole answer would be the product of all token ratios, whose variance explodes with length. PPO uses each token's ratio on its own, an approximation that is good only while $\pi_\theta$ stays near $\pi_{\text{old}}$.

After several steps on the same batch $\rho_t$ can drift far from 1 and the reweighted estimate becomes unreliable, so PPO maximises a clipped objective:

$$\mathcal{L}^{\text{PPO}} = \mathbb{E}_t\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,A_t\big)\Big], \quad \epsilon \approx 0.2.$$

When $A_t > 0$, the token's probability rises but there is no further gain beyond $\rho_t = 1+\epsilon$. When $A_t < 0$, it falls with no gain below $1-\epsilon$. Once the ratio is outside the interval in the direction the advantage favours, the clipped term is constant and its gradient is zero. The min keeps the unclipped term when it is smaller, so moves in the wrong direction are always penalised. If each batch is used for only one step, $\rho_t = 1$, clipping never acts, and PPO reduces to the policy gradient with a baseline.

> **Beyond the course.** Clipping is PPO's cheap replacement for the trust region of TRPO, which maximised the same surrogate $\mathbb{E}_t[\rho_t A_t]$ under an explicit constraint on the KL between $\pi_{\text{old}}$ and $\pi_\theta$. Schulman et al. describe the min of the clipped and unclipped terms as a pessimistic lower bound on the unclipped surrogate: a change of ratio is ignored when it would improve the objective and kept when it makes it worse. Among the variants they compared on continuous-control tasks (no clipping, clipping with several $\epsilon$, a fixed or adaptive KL penalty), clipping with $\epsilon = 0.2$ scored best, which is where the usual default comes from. (source: Schulman, Wolski, Dhariwal, Radford, Klimov, "Proximal Policy Optimization Algorithms", 2017, https://arxiv.org/abs/1707.06347)

### Online/offline and on-policy/off-policy

There are two separate questions about the data. Is new data generated during training (**online**) or is the dataset fixed (**offline**)? Do the answers come from the current model (**on-policy**) or from another one (**off-policy**)?

| Method | Data |
|---|---|
| SFT, distillation from teacher answers | offline, off-policy |
| DPO on a fixed preference dataset | offline, off-policy |
| rejection sampling FT, online DPO | online, on-policy, in rounds |
| PPO, GRPO, on-policy distillation | online, on-policy |

On-policy data shows the model its own mistakes, and the gradient acts on sequences the model actually gives probability to. The price is slow generation during training. Off-policy data is cheap and reusable, but the model may learn from answers it would never write. Strictly, PPO is slightly off-policy because it reuses batches, and $\rho_t$ corrects for that.

### The kinds of reward

| Reward computed by | Methods | Section |
|---|---|---|
| a model trained on human comparisons | RLHF with PPO; DPO, KTO | 4 |
| an AI judge following principles | RLAIF, Constitutional AI | 4 |
| a program (answer check, unit tests) | RLVR with GRPO | 5 |
| a judge with a list of criteria | Rubrics as Rewards | 6 |
| a check plus a proper score of confidence | RLCR, RLCD | 6 |
| the model itself (majority vote, certainty) | TTRL, INTUITOR | 6 |
| a teacher, at every token | on-policy (self-)distillation | 7 |

Going down the table, rewards go from cheap to query but expensive to build to needing no human at all, and from sparse (one per answer) to dense (one per token). The algorithms change less than the rewards. Most progress since 2024 has come from new sources of reward.

## 4. Rewards learned from preferences

**RLHF**, the recipe of InstructGPT (Ouyang et al., 2022) and ChatGPT, has three steps: SFT on human demonstrations, a reward model trained on human comparisons, and PPO against that reward model. Labelers preferred the 1.3B InstructGPT to the 175B GPT-3, so alignment made a model a hundred times smaller more useful. The idea of learning a reward from comparisons is older: Christiano et al. (2017) used it on Atari and simulated robotics, and Stiennon et al. (2020) applied it to summarisation.

The reason for not just doing more SFT is that preferences are hard to write down. "Explain quantum mechanics to a 5-year-old" has no obvious ideal length, and "Write a poem about sadness" has no unique right answer. **It is easier to compare two answers than to write the ideal one.** Annotators also agree more on comparisons than on ideal answers, and they can compare answers in domains where they could not write one.

### Collecting preferences and the reward model

The procedure is to generate two answers to a prompt, ask which is better, and record a triple $(x, y_w, y_l)$ of prompt, winner and loser. Typical datasets hold tens to hundreds of thousands of comparisons. InstructGPT labelers ranked 4 to 9 answers per prompt, and a ranking of $K$ answers gives $\binom{K}{2}$ comparisons.

A **reward model** $r_\phi(x,y)$ is trained so that $r_\phi(x,y_w) > r_\phi(x,y_l)$. It uses the **Bradley-Terry model** (1952), originally designed for ranking players and a relative of chess Elo:

$$P(y_1 \succ y_2 \mid x) = \sigma\big(r(x,y_1) - r(x,y_2)\big), \qquad \mathcal{L}_{\text{RM}} = -\log \sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big),$$

where $\sigma$ is the logistic sigmoid. Only reward differences matter, so the reward of a prompt is defined up to a constant and only comparisons between answers to the same prompt mean anything. In practice the reward model is the SFT model with its output layer replaced by a linear head that maps the last hidden state to a scalar. The slide's toy code trains a small MLP with this loss on random 32-dimensional vectors shifted by $\pm 0.5$ and reaches 100% ranking accuracy (on training pairs).

### RLHF with PPO: four models

PPO with a learned reward keeps four models in memory: the policy (trained), the value model (trained, as big as the policy), the reference (frozen SFT copy) and the reward model (frozen). For a 70B model the weights alone take $4 \times 140$ GB $= 560$ GB in 16-bit precision, before the gradients and optimizer states of the two trained models. PPO is also hyperparameter-sensitive and generation is slow. DPO removes the reward model and the sampling, and GRPO removes the value model.

### Reward hacking

The policy maximises the reward model's score, not actual quality. Known failures:

| Failure | What happens |
|---|---|
| Length | very long answers, since RMs often prefer verbose text |
| Sycophancy | agreeing with the user rather than being correct |
| Formatting | bullets and headers that do not help |
| Adversarial text | rare tokens that fool the RM |

This is **Goodhart's law**: when a measure becomes a target, it ceases to be a good measure. Gao et al. (2023) used a large "gold" reward model as a stand-in for humans. As the policy optimised a smaller proxy RM, the gold reward rose and then fell while the proxy kept climbing. Larger RMs and more data push the turning point further out.

### Interview: reward goes up, users say it got worse

The proxy reward climbs, human raters say quality peaked after a few hundred steps, and answers are now twice as long. The diagnosis is **overoptimisation**. The RM was trained on SFT-model answers, and the further the policy drifts, the more it finds answers where proxy and truth disagree. This is Gao et al.'s curve, with gold reward plotted against $\sqrt{\mathrm{KL}}$ to the initial policy, and the run is past its peak. Length is the easiest feature to exploit because it correlates with quality in preference data. Singhal et al. (2023) found much of RLHF's reward gain came from length, and Sharma et al. (2023) traced sycophancy back to human raters' own preferences.

The checks are:

- Plot reward against length on policy samples.
- Compute the accuracy of the rule "the longer answer wins" on the preference data. Well above 50% means the RM probably learned it.
- Plot KL along the run, and evaluate checkpoints with humans or a strong judge as a function of KL.
- Read samples.

The remedies are:

- Early stopping on a held-out evaluation. A larger $\beta$ slows the drift but does not remove the peak.
- Fix the reward with length-matched pairs, an explicit length penalty, or an RM trained to separate quality from length. Ensembles of RMs are harder to exploit (Coste et al., 2024).
- Refresh the RM on current-policy samples, as Llama 2 did over several rounds (Touvron et al., 2023).
- Use verifiable rewards where possible, keeping in mind that verifiers can be hacked too (for example code that special-cases the tests).

Best-of-N is a useful baseline. Picking the best of $N$ samples by RM score gives a policy whose KL to the original is at most $\log N - \frac{N-1}{N}$ nats, about 1.8 for $N=16$. This bound was long treated as exact, and Beirami et al. (2024) showed it is only an upper bound. Gao et al. saw the same rise and fall with best-of-N. Comparing RL against best-of-N at equal KL tells you whether RL buys anything, and hacking at small $N$ means the RM itself is weak.

### RLAIF

In Constitutional AI (Bai et al., 2022) the comparisons come from a model. After the supervised critique-and-revise phase of Section 2, a model compares pairs of answers according to the constitution (for example "Do not assist with harmful activities"), a reward model is trained on these AI preferences, and RL runs as usual. AI labels are cheap, consistent and scale to millions. Human effort moves from labelling examples to writing and testing principles. RLCD (Yang et al., 2024) skips even the comparison step. It samples one answer with a prompt that encourages the principle and one with a prompt that discourages it, and labels the first as preferred.

### Lab part 3: a reward model on hidden states

The lab writes 20 preference pairs covering factual accuracy (Paris vs Lyon, 56 vs 54), conciseness, helpfulness, safety and honesty (bleach and ammonia, drunk driving, the population of Mars), format and instruction following. It formats them for TRL's DPO trainer, which concatenates prompt and response. The chosen and rejected fields therefore hold only the response, ending in `<|im_end|>`.

The reward model is a linear head on the last hidden state (dimension 576) of the frozen SFT model from part 2, trained with the Bradley-Terry loss. The features are standardised, and training uses Adam with lr 1e-2, weight decay 1e-2 and 300 steps. Evaluated by leave-one-out (train on 19 pairs, test on 1, 20 times), it ranks **65%** of held-out pairs correctly against 50% chance, and it gets the first three examples right. The SFT model's hidden states already encode part of what separates good from bad answers. Real RMs use hundreds of thousands of pairs and usually fine-tune the whole network.

### Direct preference optimization (DPO)

RLHF fits a reward and then runs RL on the KL-regularised objective. **DPO** (Rafailov et al., 2023, "Your Language Model is Secretly a Reward Model") does both at once, because the optimal policy of that objective has a closed form. The derivation has three steps.

**Step 1, closed form.** Define

$$\pi^*(y\mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}, \qquad Z(x) = \sum_y \pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}.$$

Writing $r/\beta = \log(\pi^*/\pi_{\text{ref}}) + \log Z$ and substituting gives

$$\mathbb{E}_{y\sim\pi}\big[r(x,y)\big] - \beta\,\mathrm{KL}(\pi\|\pi_{\text{ref}}) = -\beta\,\mathrm{KL}(\pi\,\|\,\pi^*) + \beta\log Z(x).$$

The last term does not depend on $\pi$ and the KL is non-negative, so the maximum is at $\pi = \pi^*$, with no calculus needed. ($\pi^*$ is zero wherever $\pi_{\text{ref}}$ is, so the KL keeps the policy inside the reference's support.)

**Step 2, inversion.** Taking logs, $r(x,y) = \beta \log \frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)$. A reward can be written in terms of its own optimal policy.

**Step 3, Bradley-Terry.** Only reward differences on the same prompt appear, so the intractable $Z(x)$ cancels:

$$P(y_w \succ y_l\mid x) = \sigma\Big(\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big).$$

Replacing $\pi^*$ with $\pi_\theta$ and maximising the likelihood of the preference data gives the **DPO loss**:

$$\mathcal{L}_{\text{DPO}} = -\log\sigma\Big(\beta\Big[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big]\Big).$$

Any policy defines an **implicit reward** $\hat r_\theta(x,y) = \beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$. Intuitively, the loss raises the chosen answer relative to the reference and lowers the rejected one relative to the reference. A high $\beta$ stays close to SFT. Only two models are needed, the policy and the frozen reference (whose log-probs can even be precomputed). There is no reward model, no value model and no sampling: it is a classification loss on a fixed dataset, an offline method of the Section 2 family with a loss derived from the RL objective. The log-probability of a response is the sum over its response tokens.

The slide's code example sets the reference log-probs to $-42$ for $y_w$ and $-40$ for $y_l$ (so the reference prefers the rejected answer), and shifts the policy in favour of $y_w$. The loss is 0.693 at shift 0, 0.313 at 5 nats, 0.018 at 20 and 0.000 at 50. At shift 0 the loss is $\log 2$ even though the reference prefers $y_l$. DPO only asks the policy to prefer $y_w$ *more than the reference does*. Because only the margin counts, it can be reduced by pushing $y_l$ down as well as $y_w$ up, and in practice the chosen answer's log-probability often decreases during DPO as long as the rejected one decreases faster.

### Interview: deriving DPO and its gradient

The derivation above can also be done with a Lagrangian. Fix $x$, add the constraint $\sum_y \pi = 1$, and set the derivative to zero: $r - \beta(\log\frac{\pi}{\pi_{\text{ref}}} + 1) - \lambda = 0$, which gives $\pi^*$. With $h = \hat r_\theta(x,y_w) - \hat r_\theta(x,y_l)$ and $\frac{d}{dh}(-\log\sigma(h)) = -\sigma(-h)$,

$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta\,\sigma\big(\hat r_\theta(x,y_l) - \hat r_\theta(x,y_w)\big)\Big[\nabla_\theta\log\pi_\theta(y_w\mid x) - \nabla_\theta\log\pi_\theta(y_l\mid x)\Big].$$

A step raises $y_w$ and lowers $y_l$, weighted by how wrongly the implicit reward ranks the pair: close to 1 when wrong and close to 0 when already right by a large margin. Without this weight, a naive "push apart" loss makes the model degenerate, as the DPO paper reports. Tokens shared by $y_w$ and $y_l$ cancel, so updates concentrate where the answers differ. Since lowering $y_l$ is easier, both log-likelihoods often fall and mass goes to responses in neither. DPO-Positive (Pal et al., 2024) penalises the chosen likelihood dropping below its reference value. Averaging token log-probs instead of summing gives a length-normalised variant close to SimPO. Rafailov et al. also show that rewards differing by a function of $x$ alone give the same preferences and optimal policy, so the parametrisation loses no generality. The equivalence with RLHF assumes that the policy class can represent $\pi^*$, that preferences follow Bradley-Terry, and that you optimise over all responses. With finite data it breaks.

### The preference optimization zoo

| Method | Data | Reference model | Idea |
|---|---|---|---|
| DPO (2023) | pairs | yes | closed-form RLHF |
| IPO (2023) | pairs | yes | bounded objective, less overfitting |
| KTO (2024) | good/bad labels | yes | prospect theory |
| ORPO (2024) | pairs | no | SFT loss + odds-ratio penalty |
| SimPO (2024) | pairs | no | length-normalised log-prob as reward |

The papers are Azar et al. (2023) for IPO, Ethayarajh et al. (2024) for KTO, Hong et al. (2024) for ORPO and Meng et al. (2024) for SimPO. IPO fixes this weakness of DPO: when a preference in the data is deterministic, the DPO loss keeps decreasing as the margin grows, so nothing stops the policy from drifting arbitrarily far. Reference-free methods save memory and replace the KL anchor with other regularisation. DPO is offline, and online variants regenerate pairs from the current policy.

> **Beyond the course.** The slides only name the losses of IPO, ORPO and SimPO. Here they are, from the papers. Write $h_\theta = \log\frac{\pi_\theta(y_w\mid x)\,\pi_{\text{ref}}(y_l\mid x)}{\pi_\theta(y_l\mid x)\,\pi_{\text{ref}}(y_w\mid x)}$ for the DPO margin (without $\beta$).
> - **IPO** regresses the margin to a fixed target instead of pushing it to infinity: $\mathcal{L}_{\text{IPO}} = \mathbb{E}\big[(h_\theta - \tfrac{1}{2\tau})^2\big]$, where $\tau$ plays the role of $\beta$. In their two-action example with a deterministic preference, DPO converges to the deterministic policy whatever $\tau$, while IPO's optimum is $\sigma(0.5/\tau)$ and returns to the reference as $\tau$ grows.
> - **ORPO** adds to the SFT loss on $y_w$ a term $-\lambda \log\sigma\big(\log\frac{\text{odds}_\theta(y_w\mid x)}{\text{odds}_\theta(y_l\mid x)}\big)$, with $\text{odds}_\theta(y\mid x) = \frac{P_\theta(y\mid x)}{1-P_\theta(y\mid x)}$ and $P_\theta$ the length-averaged likelihood. SFT and preference alignment happen in one stage, without a reference.
> - **SimPO** uses the average log-probability as the reward and adds a target margin $\gamma > 0$: $\mathcal{L}_{\text{SimPO}} = -\log\sigma\big(\tfrac{\beta}{|y_w|}\log\pi_\theta(y_w\mid x) - \tfrac{\beta}{|y_l|}\log\pi_\theta(y_l\mid x) - \gamma\big)$. The motivation is that the training reward then matches the likelihood used for generation. The authors note that removing the length normalisation biases the model towards longer, worse answers.
>
> (sources: Azar et al., "A General Theoretical Paradigm to Understand Learning from Human Preferences", 2023, https://arxiv.org/abs/2310.12036; Hong, Lee, Thorne, "ORPO: Monolithic Preference Optimization without Reference Model", 2024, https://arxiv.org/abs/2403.07691; Meng, Xia, Chen, "SimPO: Simple Preference Optimization with a Reference-Free Reward", 2024, https://arxiv.org/abs/2405.14734)

The quiz asks which models DPO needs in memory. The answer is the policy and the frozen reference.

### Lab part 4: DPO

Before training, the SFT model gives log P(chosen) $= -6.99$ and log P(rejected) $= -16.44$ for Paris vs Lyon. Against a reference that rated both equally, the margin with $\beta = 0.1$ would be 0.94 and the loss 0.33, so the model already prefers the right answer. The lab then trains with `DPOTrainer`, starting from the SFT checkpoint, with an explicit frozen copy of the SFT model as `ref_model`. Without it, TRL would reload the reference by model name, which gives the base weights. The settings are 2 epochs, batch 2, gradient accumulation 2, lr 5e-5 and **$\beta = 0.5$**. It runs in 8 seconds, and the average training loss is 0.455.

The plot of implicit rewards ($\beta\log\pi_\theta/\pi_{\text{ref}}$, measured on batches of 4 pairs, hence noisy) shows both starting near zero. Over the 10 logged steps the rejected reward drifts down to about $-1.2$ to $-1.7$, while the chosen reward stays between about $-0.4$ and $0.7$, apart from a spike near 1.8 at step 8 (where the margin peaks at 3.5). The margin goes from $+0.05$ at the first step to $+1.77$ averaged over the last five steps, with one negative dip at step 4. The takeaway is that **the margin grows mostly because the rejected answers lose probability, not because the chosen ones gain it**. Training longer or with a higher learning rate widens the margin but soon degrades the text on only 20 pairs.

### Interview: DPO or PPO?

The setting is a fixed dataset of 100,000 pairs collected on an older model, with enough compute for either method. The colleague's argument that "same objective, so same model" is wrong because the equivalence is about the optimum over all responses, not about what training on finite data produces. DPO is offline: its implicit reward is constrained only on the dataset responses, so mass can move to responses nothing measures, and here those responses are also off-policy, written by an older model. PPO samples from the current policy, queries the RM on new responses and measures the KL there, so mistakes are seen and corrected. Xu et al. (2024) found a well-tuned PPO beat DPO, with DPO sensitive to distribution shift. Tajwar et al. (2024) found that on-policy sampling and pushing down bad responses both matter. In DPO, $\beta$ only enters through the parametrisation: with a deterministic winner, $\pi(y_l)$ can go to zero whatever $\beta$ is, which is the problem IPO addresses.

The recommendation in the notes has four steps:

1. Fine-tune the reference on the chosen answers to bring the data closer to the model.
2. Run DPO.
3. If budget allows, go iterative or online. Train an RM or use an LLM judge on the 100k pairs, then repeatedly sample pairs from the current policy, label them and run DPO again (Guo et al., 2024). Llama 3 was post-trained in rounds combining rejection sampling, SFT and DPO (Dubey et al., 2024).
4. Use PPO or GRPO when the reward generalises far beyond the data, typically a verifiable one.

Online versus offline and the presence of a reward model are separate axes: online DPO is on-policy but has neither a value model nor clipping. And a reward model is never wasted in a DPO pipeline, because it is the cheapest tool to filter data, select checkpoints and detect hacking.

### KTO

Pairs are expensive, while thumbs up and down on single answers are everywhere. **KTO** (Ethayarajh et al., 2024) learns from single answers labelled good or bad. It is inspired by prospect theory (Kahneman and Tversky, 1979). **Loss aversion** means a loss hurts more than an equal gain pleases. **Diminishing sensitivity** means going from \$10 to \$20 feels bigger than going from \$110 to \$120. The value curve is concave for gains and convex and steeper for losses. With

$$s(x,y) = \log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)} - z_{\text{ref}},$$

$$\mathcal{L}_{\text{KTO}} = \lambda_D\,\mathbb{E}_{\text{good}}\big[1 - \sigma(\beta s)\big] + \lambda_U\,\mathbb{E}_{\text{bad}}\big[1 - \sigma(-\beta s)\big].$$

The baseline $z_{\text{ref}}$ is the reference point. In the paper it is a batch estimate of the KL between policy and reference, not differentiated. A good answer must gain more probability (relative to the reference) than an average answer does, and a bad one must lose more. $\lambda_D$ and $\lambda_U$ weight desirable and undesirable examples, which matters when the classes are imbalanced. Since examples are used one at a time, KTO also suits noisy or unpairable data.

## 5. Verifiable rewards

For maths with a known answer, code with unit tests or logic puzzles, a deterministic program can check the answer. The reward is not learned, and there is no reward model and no human in the loop. Chain-of-thought prompting (Wei et al., 2022) showed that models that write out reasoning solve many more such problems. Reasoning models are trained by RL to produce long chains of thought, with the reward checking only the final answer. A verifier cannot be fooled the way a learned RM can, although weak tests can still be exploited.

**RLVR** (reinforcement learning with verifiable rewards, named in the Tülu 3 report, Lambert et al., 2024) combines two rules. The **correctness** reward comes from a verifier: is the final answer equal to the known one? The **format** reward comes from a rule: is the answer between the expected tags? The format reward makes extraction reliable. Only the final answer is checked, so the model may reason in any way that works, readable or not.

### DeepSeek R1

DeepSeek trained with RLVR on maths and code and observed self-reflection ("Wait, that's wrong..."), longer chains of thought on harder problems, and an "aha moment" where the model changes strategy mid-reasoning. **R1-Zero**, trained with GRPO directly from DeepSeek-V3-Base without SFT, reasons in ways humans cannot follow: it switches languages and uses cryptic shorthand, yet still reaches correct answers. The readability problem led to the R1 recipe:

1. A "cold start" SFT on a few thousand long chains of thought.
2. RLVR plus a reward for answering in a single language.
3. Rejection sampling fine-tuning on about 600,000 self-generated reasoning traces.
4. A final RL phase that also covers helpfulness and harmlessness.

Later analyses found that self-reflection already appears, less often, in base models, so RL makes it more frequent rather than creating it.

### GRPO

**GRPO** (DeepSeekMath, Shao et al., 2024) is PPO without the value model. For each prompt $x$, it samples a group of $G$ answers, scores them $r_1, \ldots, r_G$, and computes group-relative advantages

$$A_i = \frac{r_i - \bar r}{\sigma_r},$$

where $\bar r$ and $\sigma_r$ are the group mean and standard deviation. An answer is reinforced if it beats the other answers to the same prompt. The group mean is a Monte Carlo estimate of the prompt's expected reward, which needs no extra network. The cost is several samples per prompt, which reasoning models need anyway to explore. The objective, with $\rho_{i,t}$ the per-token PPO ratio and every token of answer $i$ sharing $A_i$, is

$$\mathcal{L}^{\text{GRPO}} = \frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}\sum_t \min\big(\rho_{i,t}A_i,\ \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)A_i\big) - \beta\,\mathrm{KL}[\pi_\theta\|\pi_{\text{ref}}].$$

Unlike InstructGPT's PPO, the KL is a separate term, estimated per token with the non-negative $u - \log u - 1$ estimator. With one gradient step per batch the ratio is 1 and the objective is a policy gradient with group-normalised advantages, which is what the lab implements. Many reasoning recipes set $\beta = 0$, since a verifiable reward has less need for the anchor.

### Fixing GRPO (2025)

- **Dr. GRPO** (Liu et al.) observes that dividing by $|y_i|$ favours long wrong answers and short right ones. For a negative advantage, each token of a long answer is penalised less, so wrong answers grow, which can be mistaken for "thinking more". Dividing by $\sigma_r$ over-weights prompts that are nearly always or nearly never solved. Dr. GRPO removes both normalisations.
- **DAPO** (Yu et al., ByteDance) uses a higher upper clip bound (more exploration), dynamic sampling (drop groups with zero advantage), token-level averaging over the batch, and an overlong-answer penalty.
- **GSPO** (Zheng et al., Qwen) uses one importance ratio per answer, the geometric mean of the token ratios, instead of one per token. Per-token ratios are noisy, and in an MoE a small weight change can reroute a token to other experts and change its probability a lot.
- **CISPO** (MiniMax, 2025) is only mentioned in the notes. It keeps per-token ratios but clips their value instead of dropping the gradient of clipped tokens (see the block below).

Most of these are options of TRL's `GRPOConfig`: `loss_type`, `scale_rewards`, `epsilon_high` and `importance_sampling_level`.

> **Beyond the course.** CISPO comes from the MiniMax-M1 report. The authors found that rare reflective tokens ("However", "Wait") get large ratios $\rho_{i,t}$ after the first update and are then clipped out of the PPO/GRPO objective, so they never contribute again. CISPO starts from REINFORCE with an importance weight and clips the weight instead of the update: it maximises $\frac{1}{\sum_i |y_i|}\sum_{i,t} \mathrm{sg}(\hat\rho_{i,t})\,A_i \log\pi_\theta(y_{i,t}\mid x, y_{i,<t})$, with $\hat\rho_{i,t} = \mathrm{clip}(\rho_{i,t}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$ and $\mathrm{sg}$ the stop-gradient. Every token keeps a gradient, weighted by a bounded ratio, at the price of a slight bias. They report that on Qwen2.5-32B-Base it matched DAPO on AIME 2024 in half the training steps. (source: MiniMax, "MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention", 2025, https://arxiv.org/abs/2506.13585)

### Interview: which prompts teach a reasoning model?

Take binary rewards, $G = 8$, a prompt solved with probability $p$, and an observed fraction $\hat p$ correct in the group. The rewards have mean $\hat p$ and standard deviation $\sqrt{\hat p(1-\hat p)}$, so

$$A_+ = \sqrt{\frac{1-\hat p}{\hat p}}, \qquad A_- = -\sqrt{\frac{\hat p}{1-\hat p}}.$$

With 1 correct out of 8, the correct answer gets $\sqrt 7 \approx 2.65$ and each wrong one $-0.38$. The rare outcome gets the large advantage. Without the std division, the expected gradient of a prompt is proportional to $\nabla_\theta p$. In the lab's toy model ($p = \sigma(\theta)$) that is $p(1-p)$, largest at $p = 1/2$ and vanishing at the extremes. Dividing by the std multiplies this by about $1/\sqrt{p(1-p)}$. Since $\frac{d}{dp}2\arcsin\sqrt p = 1/\sqrt{p(1-p)}$, GRPO roughly ascends $\sum_x 2\arcsin\sqrt{p_x}$ instead of average accuracy, a reweighting towards the extremes that Dr. GRPO criticises.

A group gives no signal when all answers agree, which happens with probability $p^G + (1-p)^G$. For $G = 8$ that is 0.8% at $p=0.5$, **43% at $p = 0.9$**, 66% at $p = 0.95$ or $0.05$, and 92% at $p = 0.01$. As training succeeds, prompts get easy and more groups go empty. In practice:

- Select prompts by current pass rate, keeping those solved sometimes but not always, and refresh the selection.
- Use DAPO's dynamic sampling to fill batches with useful groups.
- Use larger groups for hard prompts. At $p = 0.01$ the chance of at least one success is 8% with $G=8$ and 47% with $G = 64$.

This is why RL for reasoning starts from a strong model or a cold-start SFT, and why partial rewards (fraction of tests passed, format bonus) help, at the cost of more ways to hack them.

### SFT covers, RL sharpens

The slide's figure (with illustrative numbers) shows a policy over ten answers $y_1, \ldots, y_{10}$. After SFT the distribution is nearly flat, from 0.15 down to 0.08, with entropy $H = 2.28$ nats. After RL it is concentrated, with 0.45 on $y_1$, 0.25 on $y_2$, 0.10 on $y_3$ and small values for the rest, and $H = 1.63$ nats. This is the KL asymmetry from the start of the lecture: SFT must cover every answer of the data, while RL under a mode-seeking KL can drop most reference answers to concentrate on high-reward ones. Lower entropy means less exploration, which is why DAPO raises the upper clip. It also hurts calibration (Section 6).

### pass@k and variants

**pass@k** is the probability that at least one of $k$ samples is correct, $1 - (1-p)^k$ for a problem solved with probability $p$. It measures coverage and needs an oracle such as unit tests (Chen et al., 2021). On a benchmark it is the average over problems. The variants are:

- **avg@k.** Each correct answer counts $1/k$. It estimates pass@1 with less noise and is preferred on small benchmarks like AIME (30 problems).
- **maj@k** (or cons@k). The most frequent answer is correct, which needs no oracle but requires comparable answers. This is the self-consistency of Wang et al. (2023), and R1 reports cons@64. It usually lies between pass@1 and pass@k, and can fall below pass@1 if the mode is wrong.
- **best-of-k.** A verifier or RM picks the answer. With a perfect verifier this equals pass@k.
- **pass^k.** All $k$ answers are correct, $p^k$ for one problem, which measures reliability (Yao et al., 2024, for agents). An agent that succeeds 60% of the time succeeds 8 times in a row with probability $0.6^8 \approx 1.7\%$.

For a single problem, pass^k $\le$ pass@1 $\le$ pass@k.

### Does RL create new abilities?

This is an open debate:

- **Yue et al. (2025)** compare pass@k. RL models win at small $k$, but base models catch up at large $k$, so RL sharpens rather than adds. With many samples the base model finds correct answers on problems where the RL model has become confidently wrong.
- **Shen et al. (2026)** pretrain chess models from 5M to 1B parameters on human games, fine-tune them on reasoning traces and run GRPO on puzzles. On easy puzzles RL amplifies moves the SFT model already preferred. On hard puzzles it brings up correct moves the SFT model played less than 5% of the time and puts them in its top 3, but on other hard puzzles it amplifies wrong moves, which is why pass@1 improves more than pass@k. Pretraining loss predicts post-RL performance, and the compute-optimal share of RL grows with the budget.
- **Clay et al. (2026)** take an AIME problem solved 3.9% of the time. RL reaches 10.2% with a binary reward and **92.2% with a process reward**. They manipulate a behaviour's probability by fine-tuning it in or out before RL. With a binary reward, RL succeeds only if the behaviour is sampled at non-negligible rate, and at zero nothing is learned. A dense PRM reward, crediting correct intermediate steps, teaches behaviours almost never produced at first, like reward shaping in classical RL.

The summary on the slide is that with a sparse reward RL mostly reweights what the model already samples, and denser rewards reach further but never answers of probability zero. Distillation shows the other side: small Qwen and Llama models fine-tuned on 800,000 R1 traces beat much larger models in maths, learning behaviours they would never sample on their own. **RL's razor** (Shenfeld et al., 2025) adds that at equal gain on a new task, RL forgets less than SFT, because on-policy updates move to a nearby distribution in KL while SFT pulls toward the labels wherever they are.

### Maximum likelihood RL (MaxRL, 2026)

With a binary reward, prompt $x$ is solved with probability $p = p_\theta(x)$. RL maximises $p$, while maximum likelihood (as in SFT) would maximise $\log p$. From $\log p = -\sum_{k\ge1}(1-p)^k/k$ and $(1-p)^k = 1 - \text{pass@}k$:

$$\nabla_\theta\log p = \frac{1}{p}\nabla_\theta p = \sum_{k\ge 1}\frac{1}{k}\nabla_\theta\,\text{pass@}k.$$

So maximum likelihood is a mixture of all pass@k objectives, and standard RL keeps only the first term, pass@1, which gives hard prompts little weight. **MaxRL** (Tajwar et al., 2026) keeps the first $N$ terms with $N$ answers per prompt. More samples bring it closer to maximum likelihood, while in GRPO they only reduce variance.

The algorithm is as follows. Sample $N$ answers, of which $K$ are correct, and set $\hat p = K/N$. If $K = 0$ skip the prompt. Otherwise average the gradients of the correct answers only, dividing by $K$:

$$g = \frac{1}{K}\sum_{i: r_i = 1}\nabla_\theta\log\pi_\theta(y_i\mid x), \qquad \mathbb{E}[g] = \sum_{k=1}^N \frac{1}{k}\nabla_\theta\,\text{pass@}k.$$

This rests on $\nabla_\theta\log p = \mathbb{E}[\nabla_\theta\log\pi_\theta(y\mid x)\mid r = 1]$. The estimate exists only with probability $1-(1-p)^N$, so $\mathbb{E}[g] = (1-(1-p)^N)\nabla\log p$. Summing $\nabla\text{pass@}k = k(1-p)^{k-1}\nabla p$ for $k \le N$ gives the same thing. With a baseline, the advantage is $A_i = (r_i - \hat p)/\hat p$: $(1-\hat p)/\hat p$ for a correct answer and $-1$ for a wrong one. REINFORCE divides by $N$ instead of $K$, and GRPO divides $r_i - \hat p$ by $\sqrt{\hat p(1-\hat p)}$ instead of $\hat p$. One correct answer out of 16 gets advantage 15 in MaxRL against $\sqrt{15}\approx 3.9$ in GRPO. In a GRPO codebase, MaxRL changes only the advantage formula.

The per-prompt weights $w(p)$ in $w(p)\nabla_\theta p$ are:

| Method | $w(p)$ |
|---|---|
| REINFORCE | 1 |
| GRPO | about $1/\sqrt{p(1-p)}$ |
| MaxRL | $(1-(1-p)^N)/p$ |
| maximum likelihood | $1/p$ |

MaxRL nearly matches maximum likelihood on hard prompts, and unlike GRPO it does not boost the very easy ones. The experiments train Qwen3-1.7B-Base and 4B-Base on about 50,000 maths problems with 16 answers per prompt. On AIME 2025, BeyondAIME, MATH-500 and Minerva, MaxRL matches or beats GRPO in pass@1 and improves pass@k over both base and GRPO in 7 of 8 settings, while GRPO loses coverage at large $k$. It needs 2.3 to 19.2 times fewer samples (the slide rounds this to "up to 20×") for the same pass@k with a verifier. Tail-Likelihood RL (Ramasubramanian et al., 2026) extends the idea to continuous rewards.

### Interview: estimating pass@k

With $n = 200$ samples per problem, of which $c$ are correct, the unbiased estimator (Chen et al., 2021) averages over all $k$-subsets:

$$\widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}},$$

computed as a product to avoid overflow: `1 - prod(1 - k / arange(n-c+1, n+1))`, returning 1 if $n - c < k$. Plugging in $\hat p = c/n$ is biased downward, because $1-(1-p)^k$ is concave (Jensen), and the bias is worst at few correct samples and large $k$, exactly where base and RL models get compared. With $n=200$, $c=1$, $k=100$ the unbiased estimate is $0.5$, since half the subsets contain the correct sample, while the plug-in gives $1 - 0.995^{100}\approx 0.39$.

The notes add two precautions. Report the temperature and ideally tune it per $k$, since Chen et al. found about 0.2 best for pass@1 and 0.8 for pass@100. And bootstrap confidence intervals over problems, not samples. Coverage keeps growing with samples on many tasks (Brown et al., 2024), which makes repeated sampling with a good verifier a form of test-time compute.

### Test-time compute

Reasoning models (OpenAI o1, September 2024; DeepSeek R1, January 2025) add a scaling axis, compute at inference. There are two ways to spend it:

- **Sequential: think longer.** Accuracy grows with chain-of-thought length on maths and code, and thinking budgets ("low", "medium", "high") are now a product setting.
- **Parallel: search.** Sample $N$ answers and keep one, by majority vote, by a verifier (best-of-N), or by a PRM-guided beam search over steps.

Snell et al. (2024) compare PRM search with sequential revisions on MATH. The best strategy depends on question difficulty, so they estimate difficulty and allocate compute per question, which is more than 4× as efficient as best-of-N. At matched FLOPs, a small model can beat a 14× larger one on problems it solves sometimes, but not on the hardest ones, where pre-training compute is still better. The trade-off is that test-time compute is paid per query rather than once. Session 5 covers decoding in more detail.

The quiz asks what a GRPO prompt with all 8 answers correct contributes. The answer is no learning signal, since all advantages are zero apart from the small KL term. That is why DAPO filters such groups.

### Lab part 5: GRPO

**Group advantages.** Take eight answers with correctness [1,0,1,0,0,1,0,1] and a format bonus of 0.1. The correct ones get $+0.934$. The wrong ones get $-0.977$, except one wrong answer with the format bonus, which gets $-0.804$. The advantages have mean 0 and std 1 by construction.

**Toy GRPO.** A single parameter with $P(\text{correct}) = \sigma(\theta)$ starts at 0.5. After 30 epochs of 60 prompts with groups of 8 and SGD at lr 0.3, it reaches $P(\text{correct}) = 99.91\%$, with the accuracy curve rising above the 50% chance line.

**GRPO from scratch on SmolLM2-135M-Instruct.** The task is two-digit addition, "What is 47 + 38? Answer with only the number." The reward is 1 if the last number in the output is correct, plus 0.2 if the output is a bare number. Each step samples 4 problems × 8 answers at temperature 1 (max 16 new tokens). It computes group-normalised advantages and minimises $-A_i\log\pi_\theta + \beta\,\text{KL}_{k3}$ per token, averaged over each answer's tokens up to the first end token, then averaged over answers. The settings are $\beta = 0.02$, AdamW lr 2e-6, gradient clipping 1.0 and 40 steps. One gradient step per batch means the ratio is 1 and no clipping is needed. The run takes 127 seconds.

The results are as follows:

- **Greedy accuracy on 200 held-out additions goes from 52% to 79%.** For example "21 + 62" changes from "= 103" to "= 83", and "44 + 23" from "= 77" to "= 67".
- The mean reward (5-step average) climbs from about 0.16 to a peak near 0.58 around step 31, ending near 0.47.
- The KL to the reference grows slowly from 0 to about 0.1 by step 30, then gets noisier, with a spike to 0.2 at step 32.
- The model already "knew" how to add (right more than half the time), and GRPO sharpened the distribution towards scoring answers.
- **The format bonus was not learned.** The model still writes "16 + 44 = 60". At temperature 1 it almost never samples a bare number, so the bonus is rarely observed and gets no weight in the advantages. **RL only reinforces behaviours the model already produces sometimes**, which is exactly why R1 needed a cold start.

The lab enables gradient checkpointing, which stores only layer inputs and recomputes the rest in the backward pass. That cuts about 3 GB of activations (half the peak memory for 32 fp32 answers) to a few hundred MB. Checkpointing is active only in training mode, where Hugging Face also disables the KV cache, and generating in that mode gives garbage. The model must therefore be switched to eval mode before every generation.

**Memory comparison for a 70B model at 140 GB per copy:**

| Method | Models | Memory |
|---|---|---|
| SFT | policy | 140 GB |
| DPO | policy, reference | 280 GB |
| GRPO | policy, reference | 280 GB |
| RLHF (PPO) | policy, value, reference, reward | 560 GB |

## 6. Beyond verifiable rewards

Verifiers are reliable but limited in three ways. Most tasks have none (medical advice, writing, research). A binary reward ignores how sure the model is. And labelled problems run out. Since 2025 there have been three directions in response: rubrics, calibrated confidence and label-free rewards.

### Rubrics as rewards

For each prompt a **rubric** lists weighted criteria. A medical example: "mentions that the symptoms require urgent care" (essential), "asks about current medication" (important), "recommends a specific drug dose" (pitfall). A judge model checks each criterion, and the reward is the weighted fraction met. **Rubrics as Rewards** (Gunjal et al., 2025) is up to 31% better (relative) than a judge giving a single score, on HealthBench. A 1-to-10 judge is a reward model in disguise, with the same love of long, confident answers. A rubric splits the judgement into near-verifiable checks that a smaller judge can make reliably. Rubrics are written per prompt by experts or by a strong model given a reference answer. HealthBench (OpenAI, 2025) grades medical conversations with physician-written rubrics. Auto-generated checklists play the same role for instruction following (Viswanathan et al., 2025). As with constitutions, human effort moves to writing criteria.

### Binary rewards imply guessing

With reward $\mathbb{1}[\text{correct}]$, answering is worth $p$ and saying "I don't know" is worth 0, so it is always better to answer. **RLVR trains the model to guess confidently.** Kalai et al. (2025) argue this explains much of hallucination, since most rewards and benchmarks score abstention as zero. Pre-trained models are fairly well calibrated (of answers given probability 0.8, about 80% are right). The GPT-4 technical report (OpenAI, 2023) showed post-training degraded this, and RL sharpening makes it worse.

### Rewarding calibrated confidence: RLCR

In **RLCR** (Damani et al., 2025) the model outputs an answer $y$ and a confidence $q\in[0,1]$. With $c = \mathbb{1}[y\text{ correct}]$:

$$R(y,q) = c - (q-c)^2.$$

The penalty is the **Brier score**. If $y$ is correct with probability $p$,

$$\mathbb{E}[(q-c)^2] = p(1-q)^2 + (1-p)q^2 = (q-p)^2 + p(1-p),$$

minimised at $q = p$. The Brier score is a **proper scoring rule**: the expected penalty is minimised by reporting your true belief. The log score $-\log q$ is also proper. Damani et al. prove that correctness plus a *bounded* proper rule do not conflict, so the optimum is the most likely answer stated with its true probability. An unbounded rule like the log score lacks this property, because a confident wrong answer costs infinitely. In their experiments the model writes its reasoning, the answer, an uncertainty analysis and the confidence. Accuracy matches RLVR and calibration error drops sharply, including out of domain. Stated confidences also help at test time, since a confidence-weighted vote beats plain majority vote.

### Decisions instead of text: Jev

TypeSafe AI's "System One" models (September 2026) are for fast decisions inside software. The input is a state (text, JSON, images) plus typed questions: a choice among options, a score, or a box in an image. The output is, for each question, an answer and its probability distribution, with no text generated. All questions are answered in parallel in one request. Training uses **RLCD**, reinforcement learning for calibrated decisions, in which confidence must match accuracy. The company reports 70 to 500 ms latency against seconds for an LLM, but the architecture and training are not published. The name refers to Kahneman's (2011) System 1 (fast, intuitive) against System 2 (slow, deliberate), and reasoning models are System 2. Targets are routing a ticket, extracting a field or choosing an agent's next action.

The next slide is explicitly the lecturer's own analysis of how such a model *could* be post-trained, not a description of Jev. An encoder reads the state once, and each question gets $\pi_\theta(a\mid s)$ over a finite set of options. The expected reward is then an exact sum $\sum_a \pi_\theta(a\mid s)\,r(s,a)$, with no sampling and no variance. An accuracy reward $\mathbb{1}[a = a^*]$ is linear in $\pi$, so the optimum is a point mass on the most likely option, which is overconfident. A proper score of the distribution ($\log\pi_\theta(a^*\mid s)$ or Brier) has optimum $\pi = p$, which is calibrated. If the right answers are known, this is just SFT with cross-entropy (the log score), the classifier setting of Part 6. If only the outcome of a decision is known, it is a contextual bandit, and the policy gradient applies with one-step episodes. Cross-entropy training gets overconfident when it overfits, and temperature scaling on held-out data fixes much of this (Guo et al., 2017). Answering in parallel means the questions are conditionally independent given the state: there is no chain of thought, which is the price of speed.

### Interview: calibrating a reasoning model

After binary-reward RLVR, the model is more accurate but equally confident when wrong and never abstains. As computed above, answering always beats abstaining, nothing in the reward depends on expressing doubt, and RL's entropy drop makes the model's probabilities and the agreement between its samples less informative.

A first fix is +1 for right, $-\lambda$ for wrong and 0 for abstaining. Then answering pays when $p > \lambda/(1+\lambda)$, for example 50% when $\lambda = 1$. That sets one fixed threshold and gives no graded confidence. RLCR's Brier reward gives graded confidence, and downstream systems can pick their own thresholds.

To check that it worked:

- Draw a reliability diagram and compute the ECE (the bin-size-weighted gap between confidence and accuracy).
- Check discrimination, not just calibration. A model that always says the base rate 0.6 is perfectly calibrated and useless, so look at the AUROC of confidence as a predictor of correctness. The Brier score decomposes into calibration and refinement terms.
- Check calibration out of domain.
- Check that accuracy did not drop, which would mean the model learned to give safe, easy answers.

### Rewards without labels

The question is whether a model can reward itself on unlabelled questions. Three results:

- **TTRL** (Zuo et al., 2025) takes the majority answer of a group as the label and rewards agreement with it.
- **INTUITOR** (Zhao et al., 2025) uses self-certainty as the reward, the distance of the next-token distributions from uniform.
- **Spurious rewards** (Shao et al., 2025): on Qwen2.5-Math-7B even *random* rewards raised MATH-500 by 21 points, against 29 with the true reward. This did not happen on Llama or OLMo.

These rewards sharpen towards the model's own mode without any information about correctness. They help when the mode is usually right and reinforce mistakes otherwise, and over long runs they can collapse to confidently wrong answers. The random-reward result shows that part of RLVR's gain on some models comes from the optimisation itself. Here GRPO's clipping amplifies pre-existing behaviours such as reasoning in code. The practical lesson is to test new RL methods on several model families and against weak baselines before crediting the reward.

## 7. Dense rewards from a teacher

| | sparse (one per answer) | dense (one per token) |
|---|---|---|
| off-policy (others' answers) | | SFT, distillation |
| on-policy (the model's answers) | RL | **on-policy distillation** |

RL gives a few bits per episode but on the right distribution. SFT gives a target per token but on someone else's answers. The missing cell is a teacher grading every token of the student's own answer. The framing is from a Thinking Machines blog post (Lu et al., 2025), though the method is older.

### On-policy distillation

The student samples $y\sim\pi_\theta(\cdot\mid x)$, and the teacher scores each token:

$$r_t = \log\pi_T(y_t\mid x, y_{<t}) - \log\pi_\theta(y_t\mid x, y_{<t}).$$

Minimising $-\sum_t r_t$ on student samples is minimising the **reverse KL** $\mathrm{KL}(\pi_\theta\|\pi_T)$. The reward is positive when the teacher likes the token more than the student does. This is RL with a per-token reward and no discount, a few lines in an existing RL pipeline. The reverse direction is mode-seeking: the student is not asked to cover everything the teacher could say, only to avoid what it would not say, which suits a small student. It needs a shared tokenizer, and one teacher forward pass per sample is cheap next to generation. Examples are GKD (Agarwal et al., 2024) and MiniLLM (Gu et al., 2024), and Qwen3 (2025) trains its small models this way. **Qwen3-8B reaches 74.4 on AIME 2024 with on-policy distillation against 67.6 with RL**, using about 1,800 GPU hours against about 17,900, a tenth of the cost.

### Self-distillation

Without a stronger model, the teacher is the model itself with information the student does not see:

| Method | The teacher also sees | Replaces |
|---|---|---|
| OPSD (Zhao et al., 2026) | a reference solution | RLVR |
| SDFT (Shenfeld et al., 2026) | a demonstration | SFT |
| SDPO (Hübotter et al., 2026) | feedback: an error message, a judge's critique | RLVR |

A model often reads a solution better than it finds one, and in-context learning turns the extra information into a per-token signal. The idea goes back to context distillation (Askell et al., 2021; Snell et al., 2022) and STaR's rationalisation. The 2026 methods make it on-policy. A 2026 survey of on-policy distillation counts self-distillation as its largest and fastest-growing family.

**OPSD.** For a problem $x$ with reference solution $y^\star$, the student samples $\hat y\sim\pi_\theta(\cdot\mid x)$. The teacher, the frozen initial model, reads $(x, y^\star, \hat y)$ in one forward pass, and training minimises a divergence between next-token distributions at every token of $\hat y$:

$$\frac{1}{|\hat y|}\sum_n D\Big(\pi_{\text{ref}}(\cdot\mid x, y^\star, \hat y_{<n})\,\big\|\,\pi_\theta(\cdot\mid x, \hat y_{<n})\Big).$$

On AIME and HMMT, Qwen3-1.7B goes from 37.1 to **43.4 with OPSD**, against 37.7 with GRPO, using 1 answer of 1,000 tokens per problem instead of 8 of 16,000. In their ablation forward KL worked best, ahead of reverse KL and Jensen-Shannon. The teacher is frozen so it cannot drift, and per-token terms are clipped, because otherwise style tokens, where teacher and student disagree for reasons unrelated to the solution, dominate and training can collapse. The gains shrink with scale (64.8 against 64.0 at 8B), and the method needs a model that understands the reference solution.

**SDFT** learns from demonstrations on-policy, with the model plus a demonstration in context as the teacher. It learns new skills and facts like SFT with much less forgetting, a step towards continual learning, and works better with larger models. It builds on RL's razor: SFT forces the exact demonstration tokens, while SDFT asks for what the model itself would write having seen the demonstration, a smaller move. **SDPO** is RL with rich feedback. The teacher is the model having read the error message of its own failed attempt, and when there is no feedback, a successful attempt from the group serves as context for the failed ones. It is more accurate than GRPO with much shorter answers. It addresses credit assignment, since a compiler error says *where* and *why*, so the teacher lowers probability on the tokens that caused the failure.

### Interview: which direction for distillation?

The question compares SFT on 1M samples from a 70B teacher with on-policy reverse-KL distillation into a 1B student of the same family. SFT on teacher samples minimises the forward KL $\mathrm{KL}(\pi_T\|\pi_\theta)$ with one sampled token per position, on-policy distillation minimises the reverse KL on the student's own answers, and logit distillation on teacher answers sits between them (forward KL, full distribution). The forward KL forces the 1B student to spread over all the teacher's behaviours, which gives a blurred student that puts mass between modes, for example mixing two solution strategies. The reverse KL lets it commit to what it can imitate, at the risk of collapsing to a few modes. SFT also suffers exposure bias, worse for long answers, while on-policy distillation grades the states the student actually reaches, so it helps most on long reasoning traces.

On cost, SFT data is generated once and reused, while on-policy distillation needs the teacher served during training, though it is much cheaper per step than RL. A common pipeline uses SFT first, then on-policy distillation. SFT fails when the student cannot imitate the teacher's reasoning style. On-policy distillation fails when student samples are too bad, when tokenizers differ, or when the teacher is wrong (the student copies confidently). A student matching a teacher cannot exceed it, which is why distillation is usually followed by RL.

### Lab part 6: on-policy self-distillation on additions

The lab uses the same task and the same initial model as GRPO. The teacher is the frozen initial model given the answer. Two teacher contexts are compared:

- **The OPSD paper's template** ("Here is a reference solution: ... After understanding the reference solution, answer the question."). The teacher's greedy accuracy is only **48%**, and it starts writing long explanations ('To find the answer to the question, "What is 21 + ...'). Distilling from it would teach a new style, not addition, and in the authors' trials it lowered student accuracy.
- **An earlier turn.** The same question already answered correctly in a previous turn of the conversation, "a + b = answer", in the model's own words, as in SDFT. The teacher reaches **98%** while writing like the student.

The training uses the earlier-turn teacher. Each step samples 32 problems with one answer each (the same 32 samples per step as GRPO's 4×8), computes the full-vocabulary $\mathrm{KL}(\text{teacher}\,\|\,\text{student})$ at every answer token, and averages it. The settings are AdamW lr 1e-5 and 40 steps. The run takes 150 seconds and generates 15,376 tokens.

The results:

- The KL to the teacher (5-step average) drops from about 0.20 to about 0.05.
- The sampled accuracy at temperature 1 rises from about 0.15 to about 0.35 within 10 steps and then plateaus.
- **Greedy held-out accuracy: 52% before, 79% after GRPO, 86% after OPSD.** The answers keep the "16 + 44 = ..." style, and in this run "16 + 44" became "= 58", wrong where it was right before.

Every token gets a target distribution from a teacher that is 98% right. On a wrong answer, the teacher puts its mass on the correct digit at the exact position of the error, while GRPO only learns that the whole answer scored below its group. The notes caution that the comparison favours self-distillation here, since the model reads the answer almost perfectly in the right format. Where the model cannot use the reference, the teacher knows no more than the student, and the student learns whatever the teacher does differently, including style.

## 8. Parameter-efficient fine-tuning (LoRA)

Full fine-tuning of a 70B model needs about 140 GB for weights (BF16), 140 GB for gradients and 280 GB for Adam's two moment estimates, so about 560 GB. That is a lower bound: mixed precision usually adds an fp32 weight copy and fp32 optimizer states, plus activations.

### LoRA

For a matrix $W\in\mathbb{R}^{d\times d}$, keep $W$ frozen and learn $W' = W + \Delta W$ with a low-rank factorisation:

$$\Delta W = BA, \qquad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times d},\ r\ll d.$$

That is $2dr$ trainable parameters instead of $d^2$. With $d = 4096$ and $r = 8$, an adapter has 65,536 parameters against about 16.8M, a ratio of 256. **LoRA** (Hu et al., 2021) bets that the update needed to adapt a pre-trained model has low intrinsic rank, even if the weights do not. $B$ is initialised to zero so $\Delta W = 0$ at the start, and the update is scaled by $\alpha/r$. After training, the adapter can be merged ($W \leftarrow W + \frac{\alpha}{r}BA$) at zero inference cost, or kept separate for swapping. The from-scratch `LoRALinear` computes `original(x) + (x @ A.T @ B.T) * scaling` and has a `merge()` method. For $d = 4096$ it gives 0.20% trainable parameters at rank 4, 0.39% at rank 8, and up to 3.12% at rank 64.

### Which matrices

The original paper adapted only $W_Q$ and $W_V$. The PEFT example (`r=16, lora_alpha=32, target_modules=["q_proj","v_proj"], lora_dropout=0.05`) on SmolLM2-135M-Instruct gives 921,600 trainable parameters out of 135,436,608 (0.68%). Since QLoRA, practice applies LoRA to all linear layers including the MLP, which works better at the same parameter budget. Module names depend on the architecture (here Llama-style).

### Interview: why does LoRA work?

Fine-tuning moves a pre-trained model a short distance along few directions. Aghajanyan et al. (2021) found that optimising in a random subspace of a few hundred to a few thousand dimensions recovers 90% of full fine-tuning on their classification tasks, and that the intrinsic dimension falls as models grow. This matches the superficial alignment hypothesis. The counterpoint is that targets needing much new knowledge produce high-rank updates.

The roles of the hyperparameters:

- **Rank.** $r(d_{\text{in}} + d_{\text{out}})$ parameters per matrix. For Llama 2 7B with all linear layers at $r=16$ that is about 40M parameters (0.6%). Hu et al. found ranks down to 1 gave most of the gain on GPT-3.
- **Initialisation.** $B=0$, $A$ random. If both were zero, both gradients would vanish ($\nabla B \propto Ax$ and $\nabla A \propto B^\top$), so one random factor breaks the symmetry.
- **Scaling.** With Adam, $\alpha/r$ acts as a learning-rate multiplier for the adapter. The usual convention is $\alpha = 2r$. rsLoRA (Kalajdzievski, 2023) argues $1/r$ shrinks high-rank updates too much and uses $\alpha/\sqrt r$.

If doubling the rank changes nothing, the rank was not the bottleneck, and with fixed $\alpha$ doubling $r$ also halves the step. What matters more is the learning rate (about 10× higher than for full fine-tuning), the target modules (all linear layers, Dettmers et al., 2023), and refinements such as LoRA+ (different learning rates for $A$ and $B$, Hayou et al., 2024) or DoRA (a separate magnitude per column, Liu et al., 2024). S-LoRA (Sheng et al., 2023) serves many adapters on one base model, batching requests across adapters.

### QLoRA

**QLoRA** (Dettmers et al., 2023) loads the frozen model in 4-bit **NF4** (NormalFloat, 16 levels at the quantiles of a normal distribution, which matches trained weights). Weights are dequantised to 16 bits on the fly for each matmul, and gradients flow through them to 16-bit adapters. This makes it possible to fine-tune a 65B model on one 48 GB GPU. Orders of magnitude for 70B:

| Method | Trainable | Memory | Quality |
|---|---|---|---|
| Full FT | 100% | ~560 GB | best |
| LoRA (r=16) | ~0.1% | ~160 GB | near-full |
| QLoRA (4-bit + r=16) | ~0.1% | ~40 GB | close to LoRA |

With LoRA most memory goes to the frozen weights: about 140 GB in 16 bits and 35 GB in 4 bits.

### LoRA in SFT and in RL

In SFT, LoRA learns less and forgets less. On hard targets (code, maths with lots of data) full fine-tuning learns more (Biderman et al., 2024), whose full-FT updates had rank 10 to 100× higher than typical LoRA ranks. But the low-rank update is a strong regulariser, so LoRA forgets less of the base model. Adapters are a few MB, so one base model can serve many.

In RL, an answer carries a few bits (one reward), while an SFT answer carries a few bits per token, so RL needs far less capacity. Schulman et al. (2025, "LoRA Without Regret", Thinking Machines) found that rank-1 LoRA matches full fine-tuning in RL on maths (Llama-3.1-8B, Qwen3-8B). Their argument is that 10,000 MATH problems × 32 answers give at most about 320,000 bits, while a rank-1 adapter on Llama-3.1-8B has 3M parameters. Their practical rules: apply LoRA to all layers including the MLP, use about 10× the full-FT learning rate, and avoid very large batches. **TinyLoRA** (Morris et al., 2026) trains just 13 parameters with RL and brings Qwen2.5 to 91% on GSM8K, while SFT needs updates 100 to 1000× larger. The reference model comes free, since $\pi_{\text{ref}}$ is the base with the adapter switched off, which is what TRL does for GRPO and DPO. Thinking Machines' Tinker API trains only LoRA adapters so many runs share one base.

Yin et al. (2025) compare LoRA variants in RL, training DeepSeek-R1-Distill-Qwen-1.5B with DAPO and rank 32, averaged over six maths benchmarks, from a starting score of 40.5:

| Variant | Score |
|---|---|
| DoRA | 46.6 |
| full fine-tuning | 44.9 |
| LoRA | 42.5 |
| rank-1 LoRA | 40.5 (no gain, contrary to Schulman et al.) |
| MiLoRA | 18.0 |
| PiSSA | 0.2 |

DoRA, which learns a separate magnitude for each column, beats full fine-tuning, and plain LoRA keeps about half of its gain. PiSSA and MiLoRA initialise the adapter from the SVD of the weights, along the top or bottom singular directions. That helps SFT but hurts RL, because RLVR updates avoid the principal directions and preserve the spectrum while SFT modifies them (Zhu et al., 2025). LoRA is at least as natural for RL as for SFT, but SFT-designed variants do not carry over.

> **Beyond the course.** The notes describe DoRA only as "a separate magnitude per column". It writes the adapted weight as $W' = m\,\frac{W_0 + BA}{\|W_0 + BA\|_c}$, where $\|\cdot\|_c$ is the norm of each column and $m$ is a trainable vector initialised to $\|W_0\|_c$. LoRA's $BA$ then only changes the direction of each column, and $m$ its length. The authors' motivation is that full fine-tuning tends to make either a large change of direction with a small change of magnitude or the reverse (the two are negatively correlated), while LoRA changes both together, and DoRA's updates follow the full fine-tuning pattern. Like LoRA, it merges into $W_0$ after training. (source: Liu et al., "DoRA: Weight-Decomposed Low-Rank Adaptation", 2024, https://arxiv.org/abs/2402.09353)

### Lab part 7: LoRA

The from-scratch layer (which also freezes the bias), on a $768\times768$ matrix (BERT-base size), gives 6,144 trainable parameters at rank 4 (1.03% of the total, a 97× compression) up to 98,304 at rank 64 (14.29%, 7×). PEFT with `r=16, alpha=32` on q/v of base SmolLM2-135M gives 921,600 trainable parameters (0.68%). SFT on the same 44 examples uses 20 epochs (twice as many as full SFT) at lr 5e-4. The loss goes from 4.71 to 0.92 (mean token accuracy 0.80), against full SFT's final 0.30. The comparison plot shows the full-SFT curve dropping fast to about 0.3 by step 60, while the LoRA curve falls more slowly and plateaus near 0.9 at step 120. **LoRA learns less**, but the short factual answers are still learned. After `merge_and_unload()` the model is a plain `LlamaForCausalLM` and answers "The capital of France is Paris."

## 9. Evaluating post-trained models

There are three families of evaluation, and each measures something different:

- **Benchmarks with automatic scoring.** MMLU (knowledge), GPQA (graduate science), AIME (maths competitions), SWE-bench (software engineering). They are cheap and reproducible but narrow, and say little about helpfulness.
- **LLM-as-a-judge.** MT-Bench, AlpacaEval. A judge can grade open-ended answers but has biases. Zheng et al. (2023) found judges favour longer answers, the first-shown answer, and answers in their own style.
- **Human preference.** LMArena (formerly Chatbot Arena) runs pairwise votes between anonymous models. This is closest to what users want, but slow, noisy and sensitive to style.

### Arena scores are Bradley-Terry

LMArena fits the same model as the reward model, one score $s_m$ per model:

$$P(m_1\succ m_2) = \sigma(s_{m_1} - s_{m_2}).$$

Scores are shown on the Elo scale, where 400 points means 10:1 odds, so one unit of $s$ is $400/\ln 10\approx 174$ points, plus an arbitrary offset. The pitfalls are **contamination** (test questions leak into training data), **Goodhart's law** (benchmarks become targets, and style wins votes), and **saturation** (benchmarks get solved within a few years and must be replaced).

### Interview: is the new model better?

The new checkpoint wins 265 of 500 comparisons against production, as judged by a strong LLM. That is a 53% win rate with standard error $\sqrt{0.25/500}\approx 2.2$ points, so it is 1.34 SE above 50%, with a two-sided p-value of about 0.18. The 95% CI is about [48.6%, 57.4%], which is compatible with a slightly worse model. Significance at 53% needs about 1,070 comparisons, and 80% power needs about 2,200. 53% is about 21 Elo points ($400\log_{10}(0.53/0.47)$). Ties need a rule fixed in advance.

The judge's biases (Zheng et al., 2023) can each produce a 53% alone:

- **Position bias.** Run both orders and count only agreeing verdicts, or average.
- **Verbosity bias.** Compare lengths. AlpacaEval's length-controlled win rate (Dubois et al., 2024) regresses verdicts on length difference.
- **Self-enhancement.** A judge prefers its own style, which is serious if the new checkpoint was trained on the judge's outputs.

Measure judge-human agreement on your own prompts. Zheng et al. found over 80%, about the human-human level. Report results per category, and run capability benchmarks too, to catch the "alignment tax" (Ouyang et al., 2022). Bootstrap over prompts. The final word is an online A/B test on metrics fixed in advance. If the judge was used as a training reward, it is no longer an independent evaluator.

### Lab part 8: simulated arena

The lab simulates 4,000 battles between 6 models with true strengths [1.2, 0.9, 0.6, 0.5, 0.0, −0.4]. It fits Bradley-Terry by L-BFGS on binary cross-entropy with a tiny L2 penalty, centres the scores, converts them to Elo ($1000 + 400/\ln 10 \cdot s$), and computes 100 bootstrap resamples:

| Model | True (centred) | Fitted | Elo | 95% CI |
|---|---|---|---|---|
| A | 0.73 | 0.70 | 1122 | [1108, 1140] |
| B | 0.43 | 0.47 | 1081 | [1066, 1096] |
| C | 0.13 | 0.16 | 1027 | [1011, 1047] |
| D | 0.03 | −0.01 | 998 | [979, 1012] |
| E | −0.47 | −0.48 | 917 | [897, 936] |
| F | −0.87 | −0.83 | 855 | [837, 871] |

The fit recovers the strengths. C and D, whose true strengths differ by 0.1, have nearly touching intervals, so 4,000 votes can barely rank them.

**Goodhart in the arena.** If voters like long answers and model F writes twice as much, F gets a +0.5 logit bonus unrelated to quality. Refitting gives F 926 Elo instead of 855, which puts it above E (900), while the others shift slightly down. The weakest model climbs without getting better. LMArena now offers style control, adding length and formatting as covariates in the Bradley-Terry fit so the scores measure what remains.

## Summary table and lab comparison

| Data | Method | Section |
|---|---|---|
| demonstrations, teacher answers | SFT, distillation, rejection sampling | 2 |
| comparisons, thumbs up/down | RM + PPO; DPO, KTO | 4 |
| a verifier | RLVR with GRPO and its fixes | 5 |
| rubrics, check + confidence, nothing | rubric rewards, RLCR, TTRL | 6 |
| a teacher, or the model with privileged context | on-policy (self-)distillation | 7 |
| any of the above, on a small budget | LoRA, QLoRA | 8 |

Modern pipelines combine rows. A typical reasoning model gets SFT on traces distilled from a stronger model, then RLVR on maths and code with rubrics or an RM elsewhere, then a round of preference optimisation for style and safety. Small models in the family are then obtained by on-policy distillation from the large one.

The final lab cell asks the same three questions to SFT, DPO, LoRA (merged) and the official instruct reference. On "capital of France" all four say Paris. On "7 × 8" the three lab models say "7 × 8 = 56." while the reference repeats its wrong step-by-step derivation. On "Define gradient descent", SFT and DPO give the training-set sentence, LoRA a slight paraphrase, and the reference a longer generic paragraph. The lab's summary of observations:

| Method | What we observed |
|---|---|
| SFT | a base model learns the chat format and the answers |
| DPO | the margin grows, mostly by pushing rejected answers down |
| LoRA | the loss decreases more slowly than full FT, but the answers are learned |
| GRPO | held-out accuracy up (52% to 79%), but RL only reinforces what the model already does sometimes |
| On-policy self-distillation | held-out accuracy up more (86%) in this run, and the teacher's context decides what is learned |
| Reward model | a linear head on hidden states ranks 65% of held-out pairs |
| Arena | bootstrap CIs show which gaps are real, and style biases the ranking |

The next lecture (Part 6) is retrieval and semantic search.

## Key takeaways

- Post-training changes behaviour more than knowledge. It costs far less compute than pre-training (about 5,000 against 2.7M GPU hours for DeepSeek-V3) but needs expensive data, and the lecture is organised by what data you have.
- The direction of the KL matters. SFT and logit distillation minimise the mode-covering $\mathrm{KL}(\text{data}\|\text{model})$. RL and on-policy distillation use the mode-seeking $\mathrm{KL}(\text{model}\|\text{ref})$, which is why RL lowers entropy and sharpens the distribution.
- The policy gradient is SFT on the model's own samples, weighted by the advantage $r - b$. PPO, GRPO and RLOO differ mainly in the baseline (a value network against group statistics), and PPO's clipping keeps reused batches safe.
- RLHF fits a Bradley-Terry reward model and runs PPO with four models in memory. Overoptimising the proxy reward gives reward hacking (length, sycophancy, formatting), a case of Goodhart's law.
- DPO turns the KL-regularised objective into a classification loss on preference pairs using the implicit reward $\beta\log(\pi_\theta/\pi_{\text{ref}})$. It is cheap and stable but offline, and in practice the margin grows mostly by pushing rejected answers down.
- GRPO uses group-normalised advantages with verifiable rewards. Prompts with all-right or all-wrong groups give no signal, so prompt difficulty matters, and RL only reinforces behaviours the model already samples (the lab's format bonus was never learned).
- Binary rewards teach confident guessing. Adding a bounded proper scoring rule (the Brier score in RLCR) makes stated confidence calibrated without hurting accuracy.
- On-policy distillation, including self-distillation where the model with privileged context is its own teacher, gives a dense per-token signal on the model's own samples. In the lab it beat GRPO on additions (86% against 79%), but only once the teacher's context kept the student's style.
- LoRA trains a low-rank update $\frac{\alpha}{r}BA$ with $B=0$ at init. It learns less and forgets less in SFT, matches full FT in RL even at tiny ranks in some studies, and gives the reference model for free.
- Evaluation needs statistics (53% over 500 comparisons is not significant), awareness of judge biases (position, verbosity, self-preference), and style control. Arena Elo is a Bradley-Terry fit.

## Self-check questions

1. **Why does the KL in SFT push the model to cover every answer of the data, while the KL penalty in RL lets the policy drop answers?**
   SFT minimises $\mathrm{KL}(p_{\text{data}}\|p_\theta)$, which averages over data samples and blows up if the model gives near-zero probability to any of them. RL uses $\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$, which averages over the policy's own samples, so answers the policy never produces cost nothing.

2. **Show that subtracting a baseline $b(x)$ does not bias the policy gradient.**
   $\mathbb{E}_{y\sim\pi_\theta}[b(x)\nabla\log\pi_\theta(y\mid x)] = b(x)\sum_y\nabla\pi_\theta(y\mid x) = b(x)\nabla 1 = 0$.

3. **In the DPO loss, why does $Z(x)$ disappear, and what is the loss when $\pi_\theta = \pi_{\text{ref}}$?**
   Bradley-Terry only uses reward differences between two answers to the same prompt, and $\beta\log Z(x)$ depends only on the prompt, so it cancels. At $\pi_\theta = \pi_{\text{ref}}$ both log-ratios are zero and the loss is $-\log\sigma(0) = \log 2\approx 0.693$, whatever the reference prefers.

4. **List the models in memory for PPO-based RLHF, DPO and GRPO.**
   PPO needs four: policy, value, reference and reward model. DPO and GRPO need two, policy and reference. With LoRA the reference is the base model with the adapter off.

5. **In GRPO with $G=8$ and binary rewards, what fraction of groups is useless when the model solves the prompt 90% of the time? How do practitioners deal with this?**
   $0.9^8 + 0.1^8\approx 43\%$. They use dynamic sampling (DAPO drops uniform groups), select prompts of intermediate difficulty, and use larger groups for hard prompts.

6. **Why did the GRPO lab fail to learn the bare-number format bonus?**
   At temperature 1 the model almost never sampled a bare number, so the bonus almost never appeared in a group and got no weight in the advantages. RL can only reinforce behaviours the model already produces sometimes.

7. **Why is the plug-in estimate $1-(1-c/n)^k$ of pass@k biased, and in which direction?**
   $p\mapsto 1-(1-p)^k$ is concave, so by Jensen the plug-in underestimates. The unbiased estimator is $1-\binom{n-c}{k}/\binom{n}{k}$. For example, with $n=200$, $c=1$, $k=100$ the true answer is 0.5 and the plug-in gives 0.39.

8. **Why does RLCR use the Brier score and not the log score?**
   Both are proper scoring rules, so the optimal stated confidence is the true probability $p$ (for Brier, $\mathbb{E}[(q-c)^2] = (q-p)^2 + p(1-p)$). The Brier score is bounded, though, so it combines with the correctness term without conflict. The log score gives an infinite penalty to a confident wrong answer, which dominates the reward and destabilises training.

## Further reading

Papers cited in the lecture (links are to arXiv or the official page where I could identify them unambiguously):

- Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT), 2022. https://arxiv.org/abs/2203.02155
- Askell et al., *A General Language Assistant as a Laboratory for Alignment*, 2021. https://arxiv.org/abs/2112.00861
- Bai et al., *Constitutional AI: Harmlessness from AI Feedback*, 2022. https://arxiv.org/abs/2212.08073
- Zhou et al., *LIMA: Less Is More for Alignment*, 2023. https://arxiv.org/abs/2305.11206
- Lambert et al., *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*, 2024. https://arxiv.org/abs/2411.15124
- Zelikman et al., *STaR: Bootstrapping Reasoning With Reasoning*, 2022. https://arxiv.org/abs/2203.14465
- Hinton, Vinyals, Dean, *Distilling the Knowledge in a Neural Network*, 2015. https://arxiv.org/abs/1503.02531
- Lightman et al., *Let's Verify Step by Step*, 2023. https://arxiv.org/abs/2305.20050
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. https://arxiv.org/abs/1707.06347
- Ahmadian et al., *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs* (RLOO), 2024. https://arxiv.org/abs/2402.14740
- Gao, Schulman, Hilton, *Scaling Laws for Reward Model Overoptimization*, 2023. https://arxiv.org/abs/2210.10760
- Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, 2023. https://arxiv.org/abs/2305.18290
- Ethayarajh et al., *KTO: Model Alignment as Prospect Theoretic Optimization*, 2024. https://arxiv.org/abs/2402.01306
- Shao et al., *DeepSeekMath* (GRPO), 2024. https://arxiv.org/abs/2402.03300
- DeepSeek-AI, *DeepSeek-R1*, 2025. https://arxiv.org/abs/2501.12948
- Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO), 2025. https://arxiv.org/abs/2503.20783
- Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, 2025. https://arxiv.org/abs/2503.14476
- Chen et al., *Evaluating Large Language Models Trained on Code* (pass@k estimator), 2021. https://arxiv.org/abs/2107.03374
- Yue et al., *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*, 2025. https://arxiv.org/abs/2504.13837
- Snell et al., *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*, 2024. https://arxiv.org/abs/2408.03314
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. https://arxiv.org/abs/2106.09685
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023. https://arxiv.org/abs/2305.14314
- Biderman et al., *LoRA Learns Less and Forgets Less*, 2024. https://arxiv.org/abs/2405.09673
- Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, 2023. https://arxiv.org/abs/2306.05685
- Schulman, *Approximating KL Divergence* (blog, the $k_3$ estimator), 2020. http://joschu.net/blog/kl-approx.html
- Damani et al., *Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty* (RLCR), 2025. https://arxiv.org/abs/2507.16806
- Shenfeld, Pari, Agrawal, *RL's Razor: Why Online Reinforcement Learning Forgets Less*, 2025. https://arxiv.org/abs/2509.04259
- Schulman and Thinking Machines Lab, *LoRA Without Regret* (blog), 2025. https://thinkingmachines.ai/blog/lora/
- Lu and Thinking Machines Lab, *On-Policy Distillation* (blog), 2025. https://thinkingmachines.ai/blog/on-policy-distillation/
- Yin et al., *Evaluating Parameter Efficient Methods for RLVR*, 2025. https://arxiv.org/abs/2512.23165
- Tajwar et al., *Maximum Likelihood Reinforcement Learning* (MaxRL), 2026. https://arxiv.org/abs/2602.02710
- Zhao et al., *Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models* (OPSD), 2026. https://arxiv.org/abs/2601.18734
- Shenfeld, Damani, Hübotter, Agrawal, *Self-Distillation Enables Continual Learning* (SDFT), 2026. https://arxiv.org/abs/2601.19897
- Hübotter et al., *Reinforcement Learning via Self-Distillation* (SDPO), 2026. https://arxiv.org/abs/2601.20802
- Shen et al., *Understanding Reasoning from Pretraining to Post-Training* (chess), 2026. https://arxiv.org/abs/2607.16097
- Clay et al., *Demystifying Reinforcement Learning Post-Training of Language Models*, 2026. https://arxiv.org/abs/2608.24949
- Morris et al., *Learning to Reason in 13 Parameters* (TinyLoRA), 2026. https://arxiv.org/abs/2602.04118

Outside sources used in the "Beyond the course" blocks (plus the PPO paper above):

- Schulman, Moritz, Levine, Jordan, Abbeel, *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2016. https://arxiv.org/abs/1506.02438
- Azar et al., *A General Theoretical Paradigm to Understand Learning from Human Preferences* (IPO), 2023. https://arxiv.org/abs/2310.12036
- Hong, Lee, Thorne, *ORPO: Monolithic Preference Optimization without Reference Model*, 2024. https://arxiv.org/abs/2403.07691
- Meng, Xia, Chen, *SimPO: Simple Preference Optimization with a Reference-Free Reward*, 2024. https://arxiv.org/abs/2405.14734
- MiniMax, *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (CISPO), 2025. https://arxiv.org/abs/2506.13585
- Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, 2024. https://arxiv.org/abs/2402.09353
