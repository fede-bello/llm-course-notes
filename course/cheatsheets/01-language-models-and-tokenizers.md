# Cheat sheet, session 1: Language models, intro and tokenizers

Source: the [session 1 summary](../summaries/01-language-models-and-tokenizers.md) (David Louapre, slides p. 1 to 79). What comes only from the optional post "NLP before LLMs" is kept apart at the end of section 2.

## 1. NLP tasks are conditional distributions

- **Classification:** $p(C \mid x_1 \dots x_L)$. **Tagging:** $p(t_i \mid x_1 \dots x_L)$, one class per word.
- **Language modeling:** $p(x_1 \dots x_L)$. Used to rank sentences (ratio $p(x)/p(z)$, "Albert" beats "Alfred Einstein") and to generate with $p(x_{L+1} \mid x_{1..L}) = p(x_{1..L+1})/p(x_{1..L})$. Next-word prediction is classification over the vocabulary (tens of thousands of classes). Chain rule: $p(x_1x_2x_3) = p(x_1)p(x_2\mid x_1)p(x_3\mid x_1x_2)$.
- **Translation:** $p(y_{N+1} \mid y_1 \dots y_N;\ x_1 \dots x_L)$, next-word prediction conditioned on the source. Hard because lengths and word order differ.

**Encoder plus head.** A head needs a fixed-size input, texts have variable length. Every model in part 1 is a different answer to "what turns the text into a fixed-size representation?".

## 2. From counts to transformers

**Bag of words.** Sparse vector of counts over a vocabulary of size $V$ (slide suggests 10,000). **TF-IDF** weights count $C_v$ by $-\log f$, with $f$ the fraction of documents containing the word: a word in every document gets weight 0, rare words weigh more. First problem: synonyms get orthogonal vectors ("excellent movie" vs "superb film" have cosine 0).

**Dense embeddings.** Matrix $W \in \mathbb{R}^{D \times V}$, one column per word. Similarity by cosine $\frac{A\cdot B}{\|A\|\|B\|}$. Three ways to aggregate $L$ vectors: average (size $D$), weighted average (size $D$), concatenation of the last $N$ (size $N\times D$).

- **Bengio 2003, neural n-gram LM:** concatenate the last few embeddings and predict the next word. Key idea: **embeddings and head learned jointly**. Similar words get nearby vectors, so the model generalizes to word sequences it never saw. This is how it fights the curse of dimensionality of n-grams.
- **DAN (Iyyer 2015):** average the embeddings, feed-forward layers, linear classification.
- **Word2Vec (Mikolov 2013):** pre-train $W$ on a label-free task with a lot of data (predict a masked word from its context), then throw the network away and keep only the embeddings. Cosines: cat/dog 0.76, Paris/France 0.63, Paris/dog about 0. Analogy: Paris − France + Spain ≈ Madrid, relations are directions.
- **Transfer learning:** pre-training plus a downstream task. The pre-trained part can be frozen or fine-tuned.
- **Limit of averaging:** sarcasm ("I only checked my watch twenty times"), since the positive words dominate the average.
- **RNN:** reads the words in order, and the last state is the fixed-size representation of the text. Problem: gradient flow during training. Solutions: LSTM, GRU.
- **ULMFiT (Howard and Ruder 2018):** (a) LM pre-training on general text, (b) LM fine-tuning on target text, (c) classifier fine-tuning. Plain AWD-LSTM. 18 to 24% error reduction; 100 labels match training from scratch on 100x more data.
- **Bahdanau 2014 attention:** removes the fixed-length bottleneck of RNN encoder-decoders. The weight $\alpha_{ij}$ says how much encoder state $h_j$ matters for the next decoder step.
- **Transformer (Vaswani 2017):** attention only, no recurrence, more parallelizable. Made for translation. Big model 28.4 BLEU En-De.
- **BERT (2018):** encoder only, bidirectional, pre-trained by masked LM and next sentence prediction. Prepends **`<CLS>`**, head reads $h_\text{CLS}$.
- **GPT-1 (2018):** causal (masked) attention, next-token prediction. Appends **`<extract>`** because only the last token sees everything.
- **GPT-2 (2019):** 1.5B, no task head, zero-shot, performance log-linear in capacity. **GPT-3 (2020):** 175B, few-shot in the prompt, no gradient updates. **InstructGPT (2022):** demonstrations then RLHF; 1.3B InstructGPT preferred over 175B GPT-3.

### Optional, from the post "NLP before LLMs" (not covered in the lecture)

- **Count n-grams:** one unseen n-gram gives probability 0 and infinite perplexity. Contexts grow like $V^{n-1}$, the corpus does not. Interpolation and Kneser-Ney smoothing help.
- **TF-IDF barely beats counts** on IMDB (88.4% vs 87.6%), because a learned per-word weight absorbs any fixed rescaling.
- **DAN with a linear head** is a logistic regression on word frequencies: the average is $Wf$, with $f$ the frequencies.
- **Negative sampling** replaces word2vec's softmax over $V$ with a binary "real or fake" loss on $k$ negatives.
- **Frozen or fine-tuned:** frozen GloVe wins with 100 labels and loses with 20,000, partly because "bad" sits next to "good".
- **RNN gradients** are a product of Jacobians, so they vanish or explode. The LSTM cell is updated additively, which helps but is not a cure.

## 3. LLM API (only what matters conceptually)

Messages with roles (`system`, `user`, `assistant`, `tool`) are serialized with special tokens into one sequence ending with the assistant header. A reasoning model's "thinking" is just extra generated tokens returned separately. **Tool calls:** the model emits a structured `tool_calls` request (name plus JSON arguments) described by a JSON Schema, the client runs the function, appends a `tool` message with the result and the matching id, and calls the model again. The model never executes code.

## 4. ML reminders

Lifecycle: pre-training, post-training, inference.

**Loss.** True next-token distribution $p(x\mid c)$, model $q_\theta(x\mid c)$.
$$D_{KL}(p\|q_\theta) = \sum_x p\log\frac{p}{q_\theta} = -H(p) + \underbrace{\Big(-\sum_x p\log q_\theta\Big)}_{L_{CE}}$$
With the observed token $\tilde x$ (one-hot $p$): $L_{CE} = -\log q_\theta(\tilde x\mid c)$. $H(p)$ does not depend on $\theta$, so $\nabla_\theta L_{CE} = \nabla_\theta D_{KL}$. Minimizing CE is maximum likelihood and minimizes KL.

**Perplexity.** $\mathcal{P} = \big(\prod_i 1/q_\theta(x_i\mid x_{<i})\big)^{1/N} = \exp(L_{CE})$, inverse of the geometric mean of the probabilities of the true tokens. Perplexity $k$ = as uncertain as a uniform choice among $k$; uniform model over $V$ has perplexity $V$; perfect model has 1. Example: $\mathcal{P}=20 \Rightarrow L_{CE} = \ln 20 \approx 3.0$ nats. Compute in log space (underflow). Not comparable across units (words, characters, tokens). Shuffled sentences get higher perplexity.

**Backprop = chain rule on a DAG.** For node $z = F(x;w)$ with known $\partial\mathcal{L}/\partial z$: $\partial\mathcal{L}/\partial w_i = \partial\mathcal{L}/\partial z \cdot \partial F/\partial w_i$ (the gradients we want), $\partial\mathcal{L}/\partial x_j = \partial\mathcal{L}/\partial z \cdot \partial F/\partial x_j$ (passed back). Start from $1$ at the loss, reverse topological order. A node feeding several others sums the gradients of all paths. Each op only needs its local derivative.

**Optimizers** ($g_t$ gradient, $\eta$ learning rate):
- SGD: $\Delta w = -\eta g_t$. Zigzags across a narrow ravine.
- Momentum: $u_t = \beta u_{t-1} + (1-\beta)g_t$, $\Delta w = -\eta u_t$. Cross-valley oscillations cancel, the along-valley component accumulates.
- AdamW: $m_t$ (first moment, momentum), $v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$ (second moment), $\Delta w = -\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} - \eta\lambda w_t$. Per-coordinate rescaling gives steep and flat directions comparable steps. Exercise: Rosenbrock (long curved valley).
- **AdamW vs Adam + L2:** L2 adds $\lambda w$ to the gradient, which Adam then divides by $\sqrt{\hat v}$, so weights with large past gradients are regularized less. AdamW subtracts $\eta\lambda w$ outside the adaptive rescaling (decoupled). Equivalent for SGD, not for Adam.

**Stability:** vanishing/exploding gradients, overfitting. LLM pre-training is about **1 epoch**, so classical overfitting matters less; weight decay via AdamW; initialization matters.

## 5. Hugging Face walk-through

Libraries: Transformers, Tokenizers, Datasets, PEFT, TRL (post-training), Trackio. SmolLM2-135M: vocab 49,152, $D = 576$, 30 decoder layers. "Ġ" marks a leading space (space glued to the next word); rare names split ("B", "oul", "ter"); digits one per token. Logits shape `[1, 11, 49152]` = (batch, tokens, vocab): a distribution at every position; the last one gives " Paris" 0.75. Sentence score = product of next-token probabilities.

## 6. Tokenizers

- **Words:** out-of-vocabulary problem (new and rare words become unknown).
- **Characters (Unicode code points):** huge and growing (Unicode 18.0: 172,808 characters), many symbols almost never used.
- **Bytes (UTF-8):** vocabulary 256, encodes anything. Variable length: ASCII 1 byte, Greek/Cyrillic 2, most CJK 3, emoji 4. Continuation bytes start with `10`, leading bits give the length. **Not every byte sequence is valid UTF-8**, so a byte model can generate invalid text.
- **Trade-off (tokenization is compression):** bytes = small vocab, long sequences; words = huge vocab, short sequences. Long sequences cost compute (attention, one forward pass per generated token); large vocab costs embedding/output parameters and leaves rare tokens undertrained.
- **GPT-2's choice:** byte-level BPE. Unicode BPE would need a base vocab over 130,000 (usual totals are 32k to 64k), byte-level needs 256 and still covers every string. No merges across character categories (except spaces), avoiding "dog.", "dog!", "dog?".

**BPE training:** start from base tokens; repeat: count adjacent pairs, take the most frequent, add it as a new token, replace everywhere; stop at target vocab size. Worked example `ababcaabcababcacbcababaca` (25): ab (7) → 18, ca → 15, dd → 12, cf → 10. Vocab 7, compression ratio 2.5. Merges build on merges (f = abab, g = cabab). Ties exist (dd, dc, ca all 3) and the choice changes the vocabulary. New text is tokenized by applying merges in learned order.

**Technicalities:** normalization, regex pre-split into chunks, merges never cross chunk boundaries (otherwise tokens like "a c" in "a cat, a car, a cap"). GPT-2 gives `a`, ` cat`, `,`, ` a`, ` car`, ...

**Effects:** language imbalance ("Hello World" 2 tokens, Korean equivalent 5 with GPT-4o: higher cost, slower, less effective context), arithmetic and code depend on digit/indent splitting, spelling blindness (strawberry letters), tokenizer runs on CPU and adds to time to first token, vocab extendable in fine-tuning, alternatives unigram and WordPiece, tokenizer-free is open. A vocabulary is a fingerprint of its training corpus (Baichuan's long Chinese phrase tokens, "SolidGoldMagikarp" as one token).

**Special tokens:** `<bos>`, `<eos>` (stop generation), `<pad>` (batching), chat tokens `<|im_start|>`, `<|im_sep|>`, `<|im_end|>`, each a single id.

**Formal BPE (Zouhar et al.):** greedy BPE is a provable approximation of the optimal merge sequence (submodularity, bound around 0.37), and can be sped up from $O(NM)$ to $O(N\log M)$.

## Common confusions

- Cross-entropy is not KL, but they differ by $H(p)$, a constant in $\theta$, so same gradient.
- Perplexity is $\exp$ of the **average** CE, not of the total; lower is better, minimum 1.
- BERT's `<CLS>` goes first because attention is bidirectional; GPT-1's `<extract>` goes last because attention is causal.
- Bahdanau attention still used RNNs; the transformer is what dropped recurrence.
- Word2Vec keeps the embeddings and discards the predictor; ULMFiT keeps the whole encoder.
- AdamW's decay is outside the $\sqrt{\hat v}$ division; Adam + L2 is inside.
- Byte-level BPE has no unknown tokens; word-level vocabularies do.
- More merges: bigger vocab, shorter sequences, not the reverse.

## If you remember only five things

1. Every model before transformers answers "how to get a fixed-size representation": counts, concat (Bengio), average (DAN), RNN state, then a special token (`<CLS>` first, `<extract>` last).
2. Embeddings share strength between similar words, which fights the curse of dimensionality of n-grams; pre-training lets a few labels go much further (ULMFiT).
3. $\nabla L_{CE} = \nabla D_{KL}$ and $\mathcal{P} = \exp(L_{CE})$, uniform over $V$ gives $V$.
4. AdamW = momentum + per-coordinate rescaling + decoupled weight decay; LLMs pre-train for about 1 epoch.
5. Byte-level BPE: 256 base tokens, greedy most-frequent-pair merges inside regex chunks, trading vocab size against sequence length, with side effects (language imbalance, spelling, arithmetic).
