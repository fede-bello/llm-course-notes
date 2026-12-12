# Cheat sheet, session 1: Language models, intro and tokenizers

Source: the [session 1 summary](../summaries/01-language-models-and-tokenizers.md) (David Louapre, slides p. 1 to 79, plus the companion post "NLP before LLMs").

## 1. NLP tasks are conditional distributions

- **Classification:** $p(C \mid x_1 \dots x_L)$. **Tagging:** $p(t_i \mid x_1 \dots x_L)$, one class per word.
- **Language modeling:** $p(x_1 \dots x_L)$. Used to rank sentences (ratio $p(x)/p(z)$, "Albert" beats "Alfred Einstein") and to generate with $p(x_{L+1} \mid x_{1..L}) = p(x_{1..L+1})/p(x_{1..L})$. Next-word prediction is classification over the vocabulary (tens of thousands of classes). Chain rule: $p(x_1x_2x_3) = p(x_1)p(x_2\mid x_1)p(x_3\mid x_1x_2)$.
- **Translation:** $p(y_{N+1} \mid y_1 \dots y_N;\ x_1 \dots x_L)$, next-word prediction conditioned on the source. Hard because lengths and word order differ.

**Encoder plus head.** A head needs a fixed-size input, texts have variable length. Every model in part 1 is a different answer to "what turns the text into a fixed-size representation?".

## 2. From counts to transformers

**n-grams.** Unigram $p(x_i) = C(x_i)/N$, bigram $p(x_i \mid x_{i-1}) = C(x_{i-1},x_i)/C(x_{i-1})$. On WikiText-2 ($V = 33\,277$): unigram perplexity about 1,000, bigram perplexity infinite (21.7% of validation pairs unseen, so probability 0), 95.2% unseen at $n=5$. **Curse of dimensionality:** contexts grow like $V^{n-1}$, the corpus does not. Add-one smoothing is useless (31,024), interpolation 277.7, Kneser-Ney 219.3 (test).

**Bag of words.** Sparse vector of counts over a vocabulary of size $V$ (slide suggests 10,000). **TF-IDF** weights count $C_v$ by $\text{idf}(v) = \log(N/N_v)$: a word in every document gets weight 0, rare words ("boring") weigh more. On IMDB: counts 87.6%, TF-IDF 88.4%. TF-IDF helps under a point because a learned per-word weight absorbs any fixed per-word rescaling. Two problems: synonyms get orthogonal vectors ("excellent movie" vs "superb film" have cosine 0), and word order is lost.

**Dense embeddings.** Matrix $W \in \mathbb{R}^{D \times V}$, one column per word, $D \ll V$; lookup = $W$ times one-hot. Similarity by cosine $\frac{A\cdot B}{\|A\|\|B\|}$. Three ways to aggregate $L$ vectors: average (size $D$), weighted average (size $D$), concatenation of the last $N$ (size $N\times D$).

- **Bengio 2003, neural n-gram LM:** concatenate the last few embeddings, MLP, softmax over $V$. Key idea: **embeddings and head learned jointly**. Similar words share statistical strength, so an unseen context is no longer a dead end. 3 words of context: perplexity 208.5, beating Kneser-Ney 5-gram. Cost dominated by the softmax over $V$.
- **DAN (Iyyer 2015):** average embeddings, feed-forward layers, classify. Average $= Wf$ with $f$ the word frequencies, so it is a compressed bag of words. With a linear head it is just logistic regression on frequencies (score weight per word $h\cdot w_v$). Gains only from hidden layers after the average or from a good pre-trained $W$. From scratch on IMDB: 88.1%, no better than TF-IDF.
- **Word2Vec (Mikolov 2013):** pre-train $W$ on a label-free task (predict a masked word from its context), then throw the network away and keep only the embeddings. Cosines: cat/dog 0.76, Paris/France 0.63, Paris/dog about 0. Analogy: Paris − France + Spain ≈ Madrid, relations are directions. Real word2vec (CBOW averages context, skip-gram predicts context from the word) has no hidden layer and uses **negative sampling**: binary "real or fake" loss with $k$ negatives, $k=5$ gives 6 dot products instead of a softmax over 33,277. Rests on the distributional hypothesis.
- **Transfer learning:** pre-trained encoder plus task head, frozen or fine-tuned. With 20k labels: scratch 87.6, frozen GloVe 83.3, fine-tuned 88.1. With 100 labels: scratch 69.2, **frozen 75.2**, fine-tuned 73.4. Pre-training pays when labels are scarce. Frozen GloVe is bad with many labels because "bad" sits next to "good" (same contexts).
- **Limits of averaging:** sarcasm and word order ("I only checked my watch twenty times"), polysemy (one vector for "score").
- **RNN:** $h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$, last state is the text representation. Gradient $\partial h_L/\partial h_t$ is a product of $L-t$ Jacobians, vanishes or explodes. **LSTM/GRU:** additive cell $c_t = f_t\odot c_{t-1} + i_t \odot g_t$, gradient only multiplied by the forget gate. Better, not a cure. LSTM LM perplexity 155.8; LSTM classifier 87.2% but finally sensitive to order.
- **ULMFiT (Howard and Ruder 2018):** (a) LM pre-training on general text, (b) LM fine-tuning on target text, (c) classifier fine-tuning. Plain AWD-LSTM. 18 to 24% error reduction; 100 labels match scratch on 100x more data; IMDB 95.4%. **ELMo:** contextual embeddings from LSTM states.
- **Bahdanau 2014 attention:** removes the fixed-length bottleneck of RNN encoder-decoders. Context $c_N = \sum_j \alpha_{N,j} h_j$, $\alpha = \text{softmax}(e)$, simplest $e_{N,j} = s_N\cdot h_j$. Digit reversal of length 30: 0% without attention, 82.1% with; weights form an anti-diagonal.
- **Transformer (Vaswani 2017):** attention only, no recurrence. Made for translation. Gradients between distant words in one step, all positions in parallel. Big model 28.4 BLEU En-De.
- **BERT (2018):** encoder only, bidirectional, pre-trained by masked LM and next sentence prediction. Prepends **`<CLS>`**, head reads $h_\text{CLS}$.
- **GPT-1 (2018):** decoder only, causal, next-token prediction. Appends **`<extract>`** because only the last token sees everything.
- **GPT-2 (2019):** 1.5B, no task head, zero-shot, performance log-linear in capacity. **GPT-3 (2020):** 175B, few-shot in the prompt, no gradient updates. **InstructGPT (2022):** demonstrations then RLHF; 1.3B InstructGPT preferred over 175B GPT-3.
- What gets transferred: embeddings, then the encoder, then everything but the head, then even the head disappears (task in the prompt).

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
- Freezing beats fine-tuning only with very few labels.
- AdamW's decay is outside the $\sqrt{\hat v}$ division; Adam + L2 is inside.
- Byte-level BPE has no unknown tokens; word-level vocabularies do.
- More merges: bigger vocab, shorter sequences, not the reverse.

## If you remember only five things

1. Every model before transformers answers "how to get a fixed-size representation": counts, concat (Bengio), average (DAN), RNN state, then a special token (`<CLS>` first, `<extract>` last).
2. Embeddings share strength between similar words, beating the $V^{n-1}$ curse of n-grams; pre-training helps most when labels are scarce.
3. $\nabla L_{CE} = \nabla D_{KL}$ and $\mathcal{P} = \exp(L_{CE})$, uniform over $V$ gives $V$.
4. AdamW = momentum + per-coordinate rescaling + decoupled weight decay; LLMs pre-train for about 1 epoch.
5. Byte-level BPE: 256 base tokens, greedy most-frequent-pair merges inside regex chunks, trading vocab size against sequence length, with side effects (language imbalance, spelling, arithmetic).
