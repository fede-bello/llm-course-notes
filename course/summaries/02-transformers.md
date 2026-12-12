# Session 2: Transformers 101 (and Perspectives on generative AI)

**Date:** 2026-10-29
**Lecturer:** Nathanaël Fijalkow (CNRS, LaBRI, University of Bordeaux, and NukkAI)

**Materials used:**

- [Perspectives slides](https://nathanael-fijalkow.github.io/LLM-Course/slides/00_perspectives.html): "Part 0: Perspectives on Generative AI"
- [Transformers 101 lecture notes](https://nathanael-fijalkow.github.io/LLM-Course/notes/01_transformers_101.html): the lecture notes, main source
- [Transformers 101 slides](https://nathanael-fijalkow.github.io/LLM-Course/slides/01_transformers_101.html): "Part 1: Transformers 101". The slides are not a subset of the notes: they add slides on FLOPs, RMSNorm, the $6ND$ rule and three interview questions (pre-norm or post-norm, the compute budget of pretraining, the KV cache) that the notes do not have.
- [Transformers 101 notebook](https://nathanael-fijalkow.github.io/LLM-Course/notebooks/01_transformers_101.ipynb): the lab notebook, same code and outputs as the notes

## Overview

The session had two parts. It opened with a short talk on how generative AI changes the jobs of researcher and developer, whose message is that the mathematics matters more now that code is cheap. The main lecture then built a decoder-only Transformer from scratch, one piece at a time: what a language model is and how it is measured (perplexity), tokenization, embeddings, the MLP, the cross-entropy loss and the cost of training in FLOPs, self-attention, the Transformer block (LayerNorm and residual connections), the causal mask and the full decoder with its parameter and compute counts, autoregressive generation and sampling, and finally how to use pretrained models from Hugging Face. Each part comes with a lab in which a character-level language model is trained on Molière's plays in five stages (bigram, MLP, a single attention head, one Transformer block, a four-block MiniGPT), with ablation experiments run at every stage. The notes also contain "interview questions" with detailed answers, which go further than the slides and are summarized here because they carry a lot of the reasoning. Many topics are only introduced and announced for later parts of the course: tokenizer algorithms (Part 3), positional encodings, RMSNorm and SwiGLU (Part 2, "Advanced architectures"), scaling and optimizers (Part 4), post-training (Part 5), retrieval (Part 6) and interpretability (Part 9).

## Part 0: Perspectives on generative AI

The talk focuses on two jobs, developer and researcher. Before, a developer wrote the code, debugged it and read the documentation, and now the job is to specify, delegate, review and integrate. A researcher used to implement the experiment, write the proof and search the literature, and now the job is to choose the question, run many experiments in parallel and check the results. In many scenarios writing code is no longer required, because a language model does most of the production work at an acceptable level.

The consequence is that **the bottleneck has moved**. The cost of producing code falls towards zero, and the question becomes what to produce and whether it is right and useful. The slogan of the talk is that AI is faster than we are, but not always smarter. A model can write ten implementations of an idea in the time it takes to read one, so the speed is useful only to someone who can tell the good one from the bad one. The model is also fluent in a way that hides its errors: a wrong answer comes in the same confident tone as a right one.

The job becomes that of an "architect of ideas": choosing the problem and stating it precisely, splitting it into parts that can be delegated and checked, recognizing whether an answer is correct, and understanding why something works. The architect does not lay the bricks but is responsible for the building, so a bug in generated code is still a bug in our software and a false lemma suggested by a model is still a false lemma in our paper.

The typical failures of generated code, proofs and analyses are listed as follows:

- plausible but wrong (the code runs, the plot looks fine, the proof has a gap in one line);
- subtly wrong (train/test leakage, a missing normalization, an off-by-one);
- agreeable (the model builds on a wrong premise in the question, so "why does my method beat the baseline?" produces reasons whether or not it does);
- overconfident (nothing signals which part is uncertain).

The dangerous errors are the ones that do not crash, since a program that returns a slightly wrong number ends up in the paper. Models make this kind of error often enough to matter and rarely enough to lower our guard.

The practical rule is **delegate what you can verify**. Code with tests or a reference implementation, a proof accepted by a proof assistant, and an experiment with a baseline and an ablation can be delegated freely. Code whose correctness is only in your head, a proof sketch you do not understand, or a single run that confirms what you hoped should be delegated with care. Verification is the real cost of delegation, and the best tasks for a model are those whose answer is hard to produce but cheap to check. A good habit is to write the check (the test, the baseline, the expected order of magnitude) before making the request.

The slides show "the loop of the architect" as four boxes in a cycle: **Formulate** (state the problem precisely), **Delegate** (the model writes code, proofs, drafts), **Verify** (tests, baselines, sanity checks) and **Understand** (keep what you can explain), with a dashed arrow from Understand back to Formulate labelled "a better question". The legend says "orange: you, blue: the model", and only Delegate is blue. The loop runs many times: after verifying we often notice that the model solved an easier problem than the one we meant, or that the baseline was too weak, and we restate the problem more precisely, which is also the best input for the model. The orange steps are where education matters, since formulating needs abstraction (seeing which part of a problem is essential), verifying needs the theory that says what to expect, and understanding needs both.

The last part argues that the core skills are unchanged: mathematics and abstraction. The examples of mathematics that tell you at a glance what is going on are all treated later in this lecture or the course: why attention scores are divided by $\sqrt{d_k}$ (variance of a dot product, saturation of the softmax), why $\log V$ is the baseline loss of a language model (cross-entropy of the uniform distribution), why a detection test needs a threshold set by the false positive rate, and why a longer context costs quadratic time. The attention example is developed in the talk: if the entries of $q$ and $k$ are independent with mean 0 and variance 1, then $q \cdot k$ has mean 0 and variance $d_k$, so without the scaling the softmax becomes nearly one-hot and its gradients vanish. An implementation that forgets the factor runs and trains poorly, and someone who knows the argument finds the bug in a minute where someone else would try learning rates for a week. The code is cheap to obtain and just as easy to get subtly wrong, and the mathematics is what tells the difference.

On abstraction, the point is that if you can state a problem precisely you can delegate it, and if you cannot, you do not understand it yet. To see that two problems are the same we need a language in which they are the same, and much of the history of mathematics is a search for the level of abstraction at which a family of problems becomes one problem. That is the skill needed to write a good specification, split a task into verifiable parts and notice that a result transfers to another setting.

The closing table sums it up. For the developer, the code is now written for us, while specifying, reviewing and designing systems did not change. For the researcher, experiments are cheap, while choosing questions and judging evidence did not change. The tools will keep changing faster than a course can follow, so the course aims at what makes a person useful with any of them: for each component of a language model, what it is, why it works and how to check that an implementation does what it should.

## 1. Language models

A **language model** takes a text and predicts the next token. The idea goes back to Shannon (1948, 1951), who used next-letter prediction to measure the entropy of English. Language modeling is intrinsically stochastic, so the model outputs a probability distribution. Formally, for every prefix $x_1, \ldots, x_t$ it gives a distribution $P(x_{t+1} \mid x_1, \ldots, x_t)$ over the next token, and by the chain rule these conditionals define a distribution over whole texts:

$$P(x_1, \ldots, x_n) = \prod_{t=1}^{n} P(x_t \mid x_1, \ldots, x_{t-1}).$$

A model of the next token is therefore a model of language, and generating text means drawing one token at a time. Training uses the next-token prediction task with the cross-entropy loss, the average of $-\log P(x_{t+1} \mid x_{\le t})$ over the positions of the training texts. A model that is uniform over a vocabulary of $V$ tokens has loss $\log V$, which is the baseline every model must beat.

The first figure shows GPT-2 (OpenAI, 2019) on the prompt "The capital of France is". The top-10 next tokens are " the" (8.5%), " now" (4.8%), " a" (4.6%), " France" (3.2%), " Paris" (3.2%), " in", " also", " not", " home", " still", and the other 50,247 tokens share the remaining 64%. Paris only gets about 3% because GPT-2 is a small model. The figure also shows four sampled continuations, all nonsensical ("is a pretty repro...", "is Romania is Alpes-..."), which illustrates that generating means sampling from this distribution again and again. The distribution is computed by taking the logits at the last position and applying a softmax.

### Perplexity

The **log-likelihood** of a text of $N$ tokens is $\mathrm{LL} = \sum_{t=1}^{N} \log P(x_t \mid x_{<t})$, and the **perplexity** is

$$\mathrm{PPL} = \exp\Big(-\frac{\mathrm{LL}}{N}\Big).$$

It is the exponential of the average negative log-likelihood per token, that is, the exponential of the cross-entropy loss. Equivalently it is the inverse of the geometric mean of the probabilities given to the tokens, so a single very unlikely token weighs heavily. A uniform model over $V$ tokens has perplexity exactly $V$, which is why perplexity reads as an "effective number of choices".

The figure scores "The capital of France is Paris." with GPT-2. The first token is given and each bar is $-\log p$ of one following token. The model is very surprised by "capital" ($p = 0.00012$), surprised by "France" ($p = 0.0065$), much less by "of" ($0.16$), "is" ($0.12$), "Paris" ($0.032$) and the final period ($0.26$). The average loss is 3.80 nats and the perplexity $e^{3.80} \approx 45$: on this sentence GPT-2 is as uncertain as a uniform choice among 45 tokens.

**Interview: comparing perplexities.** Model A has validation perplexity 12 and model B has 20. Without knowing the tokenizers we cannot say which is better, because perplexity is per token. A larger vocabulary cuts the same text into fewer, longer tokens, each carrying more information, so the loss per token is higher even for an equally good model. The tokenizer-independent quantity is the log-likelihood of the whole text, normalized by bytes or characters, which gives **bits per byte**:

$$\mathrm{BPB} = \frac{-\sum_t \log_2 P(x_t \mid x_{<t})}{\text{number of bytes}} = \frac{\mathcal{L}_{\text{token}}}{\ln 2} \cdot \frac{N_{\text{tokens}}}{N_{\text{bytes}}},$$

where $\mathcal{L}_{\text{token}}$ is the per-token loss in nats. A loss of 3 nats per token (perplexity 20) with about 4 characters per token gives $3/(4 \ln 2) \approx 1.1$ bits per character, while a character-level model with perplexity 4 is at $\log_2 4 = 2$ bits per character, so the higher perplexity is by far the better model. Even with the same tokenizer, perplexities are comparable only on the same text, uncontaminated by either training set, and with the same context (cutting the validation set into independent 512-token chunks gives a worse perplexity than a long sliding window for the same model). Perplexity measures how well a model predicts a distribution of text, not how useful it is: post-training usually raises perplexity on web text while making the model much better at tasks. The lowest possible perplexity is the exponential of the entropy rate of the text itself. Shannon (1951) estimated English at 0.6 to 1.3 bits per character with human subjects, and this is the irreducible term in scaling laws.

## 2. Tokenization

The first step is to cut text into units. Characters give a vocabulary of about a hundred symbols but long sequences where each symbol carries little meaning. Words give short sequences but an open vocabulary (every name, typo and inflection is missing) and unrelated IDs for "long", "longer" and "longest". **Tokens** sit between the two: subword units learned from data, so frequent words are single tokens and rare words split into frequent pieces. The rule of thumb in English is 1 token ≈ 4 characters ≈ 3/4 of a word. The set of tokens is the **vocabulary**, and each token gets an integer ID. The algorithms (BPE, WordPiece, Unigram) are the topic of Part 3.

With GPT-2's BPE tokenizer (via `tiktoken`), "king", "dog" and "cat" are single tokens (3364, 9703, 9246) while "queen" is two (4188, 268). "Transformers are all you need!" becomes `['Transform', 'ers', ' are', ' all', ' you', ' need', '!']`, and the vocabulary has 50,257 tokens. In GPT-2's tokenizer the leading space belongs to the token, so "king" at the start of a text and " king" inside a sentence are different tokens. At this point the text has become a sequence of integers.

**Interview: choosing the vocabulary size.** The size $V$ trades sequence length against the cost and quality of the embeddings. Too small, and sequences get longer, the context window holds less text, generation needs more steps and the model spends layers reassembling words (byte-level models like ByT5 have 256 symbols and sequences about four times longer). Too large, and the embedding and output matrices have $V \times d_{\text{model}}$ parameters each (with $V = 256{,}000$ and $d_{\text{model}} = 2{,}048$, half a billion each). Worse, token frequencies follow Zipf's law, so many tokens are rare and under-trained. The "glitch tokens" of GPT-2/GPT-3 such as SolidGoldMagikarp were Reddit user names frequent in the tokenizer's training data but almost absent from the model's, and produced erratic outputs. A tokenizer trained mostly on English cuts other languages into many more tokens: Petrov et al. (2023) measured up to 15 times more tokens for the same text in some languages. In practice one measures compression (bytes per token) per target language and the fraction of parameters spent on embeddings, scales the vocabulary with the model (Tao et al., 2024, find that most models use a vocabulary that is too small), and rounds $V$ to a multiple of 64 or 128 for efficient GPU kernels (nanoGPT pads 50,257 to 50,304). Some failures come from how tokens are cut: a model sees "strawberry" as one or two tokens, never as letters, which is why counting its letters is hard, and GPT-2 cuts numbers into irregular pieces, which hurts arithmetic (Llama 1 and 2 split numbers into single digits for this reason).

### Lab setup: Molière, one character at a time

The lab uses the `grlll/tiny-moliere` dataset from the Hub, 2,326,764 characters of Molière's plays (cast lists, scene headings, speaker names on their own lines, then the lines). Tokenization is at the character level: every distinct character gets an ID, giving a vocabulary of 91 symbols (letters, accented letters, digits, punctuation, newline, a few odd symbols like °). The first 90% of the text is used for training (2,094,087 characters) and the last 10% for validation (232,677), split at one index without shuffling to preserve continuity. A bar chart of the top-30 characters shows the space far ahead (about 370k), then "e" (about 270k), then a plateau of s, u, n, i, r, o, a, t around 110k to 140k, then a long decreasing tail, a quick look at the Zipf-like shape of the data.

## 3. Embeddings

Machine learning distinguishes discrete (sparse) and continuous (dense) representations. The discrete representation of token $i$ is the one-hot vector $e_i \in \mathbb{R}^V$, sparse, and all tokens are at the same distance from each other ("cat" is as far from "kitten" as from "philosophy"). The key idea is to represent each token as a dense vector in a **latent space** of dimension $d_{\text{model}}$, much smaller than $V$ (768 for GPT-2 against 50,257 tokens), with learned coordinates. Since similar tokens play similar roles in next-token prediction, training places them close together. Learning a vector per word jointly with the language model comes from Bengio et al. (2003), "A Neural Probabilistic Language Model".

Concretely, an **embedding matrix** $E \in \mathbb{R}^{V \times d_{\text{model}}}$ is a lookup table: token $i$ returns row $i$, which equals $e_i^\top E$. The figure shows a few rows of GPT-2's matrix (ids 262 "the", 582 "man", 1,097 "car", 2,415 "woman", 5,822 "king", 7,545 "milk", 9,891 "cheese", 16,599 "queen"), with "king" highlighted as token 5,822 pointing to its row. The rows are parameters trained with all the others.

An interactive 3D figure places the GPT-2 embeddings of 30 words from five categories (days, countries, colours, animals, family) with multidimensional scaling (MDS), which finds 3D points whose distances best match the cosine distances between the 768-dimensional vectors. The five categories form separate clusters, although GPT-2 was never told about categories: the structure comes from next-token prediction alone, because words of the same category appear in similar contexts.

The **linear representation hypothesis** says that concepts and relationships are encoded as directions. The differences embedding(Man) − embedding(Woman), embedding(King) − embedding(Queen) and embedding(Actor) − embedding(Actress) are approximately equal, all pointing along a "gender direction". This was popularized by word2vec (Mikolov et al., 2013), where King − Man + Woman is closest to Queen. The idea that concepts are directions rather than single neurons underlies much of interpretability research (Part 9).

Similarity is measured with the **cosine similarity** $\mathrm{sim}(x, y) = \frac{x \cdot y}{\|x\|\,\|y\|}$, the cosine of the angle between the vectors: 1 for the same direction, 0 for orthogonal, −1 for opposite. An indicative table gives cat/kitten 0.90 (near synonyms), king/queen 0.80, coffee/tea 0.75, hot/cold 0.70 (antonyms), car/banana 0.10 and dog/philosophy 0.00, though the numbers depend on the model. Antonyms are close because they appear in the same contexts ("the water is hot / cold").

**Interview: how many concepts fit in 768 dimensions?** Only 768 directions can be exactly orthogonal, but almost-orthogonal is enough and there are exponentially many almost-orthogonal directions. For independent random unit vectors $u, v \in \mathbb{R}^{d}$, the cosine has mean 0, standard deviation $1/\sqrt{d}$ (0.036 for $d = 768$) and a Gaussian tail, $\Pr(|\cos(u,v)| > \varepsilon) \le 2 e^{-d\varepsilon^2/2}$. A union bound over the $N^2/2$ pairs shows that $N$ random vectors are pairwise $\varepsilon$-orthogonal with positive probability as long as $N^2 e^{-d\varepsilon^2/2} < 1$, that is $N$ up to about $e^{d\varepsilon^2/4}$; for $d = 768$ and $\varepsilon = 0.3$ this is over $10^7$. This is the phenomenon behind the Johnson-Lindenstrauss lemma. Neural networks exploit it through **superposition** (Elhage et al., 2022, "Toy Models of Superposition"): when features are sparse, a model stores many more features than dimensions and tolerates a small interference, which non-linearities partly filter out (a ReLU with negative bias ignores small activations). Consequences: neurons are often **polysemantic**, so reading a model neuron by neuron does not work, and interpretability uses sparse autoencoders to recover an overcomplete dictionary of directions (Templeton et al., 2024, found up to 34 million features in Claude 3 Sonnet). A practical point: trained embeddings are **anisotropic**, concentrated in a narrow cone (Ethayarajh, 2019), so even unrelated tokens have clearly positive cosines. Subtracting the mean vector removes most of this, which matters for retrieval (Part 6).

A table of embedding dimensions shows GPT-2 small 768, Qwen2.5-0.5B 896, Qwen3-0.6B 1,024, gpt-oss-120b 2,880, Qwen3-235B-A22B 4,096, Mistral Small 3.1 24B 5,120, DeepSeek-V3 and Kimi K2 7,168, GPT-3 12,288 and Llama 3 405B 16,384. The dimension grows much more slowly than the parameter count: from GPT-2 small (124M) to Llama 3 405B, about 20 times against about 3,000 times. Most of the growth goes into depth and the width of the MLPs.

The takeaway so far is the pipeline text → tokens → integer IDs → dense vectors (this is the answer to the quiz). The actual input of the model is a sequence of dense vectors.

### Lab: the training loop and a bigram model

All lab models share a context of 128 characters and batches of 64. `get_batch` samples random windows of the text, and the targets are the same windows shifted by one character, so each window gives 128 next-character predictions at once. The training loop uses AdamW (learning rate $3 \times 10^{-3}$ by default, weight decay 0.1) with gradient clipping at norm 1, and evaluates train and validation loss on 10 batches every tenth of the run. Generation feeds the last `ctx` characters, takes the logits at the last position, divides by a temperature, optionally keeps the top $k$, samples and appends.

The random baseline is $\log 91 = 4.511$ nats. The **bigram model** is a single $91 \times 91$ embedding table (8,281 parameters) in which row $i$ is directly the vector of logits of the character following $i$, so it learns $P(c_{t+1} \mid c_t)$. It starts at 5.12, above the uniform baseline because its random initial logits are not flat, and after 1,000 steps it reaches a validation loss of 2.725. The curve is still going down smoothly at the end, with train and validation on top of each other, so it has not converged. Its samples are mostly noise with some local regularities (a vowel after a consonant, a capital after a newline): it has no words and no memory.

## 4. The multi-layer perceptron

An **MLP** is a feedforward network made of layers of neurons. Each neuron computes a weighted sum of all outputs of the previous layer and applies a non-linear activation. In matrix form, a layer with input $x \in \mathbb{R}^n$ and $m$ neurons computes

$$h = \sigma(Wx + b),$$

with $W \in \mathbb{R}^{m \times n}$ (one row per neuron), $b \in \mathbb{R}^m$ the biases and $\sigma$ the activation applied coordinate-wise. The non-linearity is essential, since without it a stack of layers is a product of matrices, hence a single linear map. The classical activation is $\mathrm{ReLU}(x) = \max(0, x)$: a neuron is active if its output is positive and inactive if it is 0. The ReLU figure works out an example with input $x = (1, 2)$: one neuron gets $z = 1 \cdot 1 + 0.5 \cdot 2 + 0 = 2$ and outputs 2, another gets $z = -1 - 1 + 1 = -1$ and outputs 0 (inactive), a third gets $1.5$ and outputs $1.5$. GPT-2 and the lab use **GELU**, a smooth version of ReLU that lets small negative values through, and modern models use gated variants like SwiGLU (Part 2). The choice matters less than the presence of a non-linearity.

> **Beyond the course.** GELU is defined as $\mathrm{GELU}(x) = x\,\Phi(x)$, where $\Phi$ is the standard Gaussian CDF. ReLU gates the input by its sign ($x \mathbf{1}_{x > 0}$), while GELU weights it by how likely it is to be positive, which gives a smooth curve with a small negative dip for $x < 0$. (source: Hendrycks and Gimpel, "Gaussian Error Linear Units (GELUs)", 2016, https://arxiv.org/abs/1606.08415)

The output of the network is a vector of **logits**, unnormalized scores for each token. The **softmax** turns them into a probability distribution:

$$\mathrm{softmax}(z)_i = \frac{\exp(z_i)}{\sum_j \exp(z_j)}.$$

The exponential makes every score positive and the division makes them sum to one. Adding a constant to all logits changes nothing, so only differences matter. The worked example uses logits Paris 3, the 2, a 1.5, London 0.5, banana −2, which become 0.595, 0.219, 0.133, 0.049 and 0.004. The order is kept, large gaps are amplified (Paris gets 60%), and every token keeps a positive probability, even banana. A second figure shows a full forward pass through two ReLU hidden layers and an output layer, ending in three logits (1.5, 1.25, −0.5) and probabilities 52%, 41% and 7%, and edges leaving an inactive neuron carry 0.

**An MLP language model** in the style of Bengio et al. (2003) concatenates the embeddings of the last $k$ tokens and passes them through a hidden layer to produce $V$ logits. An "advanced question" compares `nn.Embedding` and `nn.Linear`: they compute the same thing, since `nn.Embedding(V, d)` at index $i$ returns the row that `nn.Linear(V, d, bias=False)` would return on the one-hot of $i$ (with the weight matrix transposed). The lookup is much cheaper because it never builds the one-hot vector, and only the rows of tokens present in the batch receive a gradient.

### The loss: cross-entropy

The **cross-entropy** between a target distribution $q$ and the prediction $p = \mathrm{softmax}(z)$ is

$$H(q, p) = -\sum_{i=1}^{V} q_i \log p_i,$$

and with a single target token $y$ ($q$ one-hot on $y$) it is $-\log p_y$. In information theory, $H(q,p)$ is the average number of nats needed to encode samples of $q$ with a code optimized for $p$. The loss is small when the true token gets high probability and unbounded as $p_y \to 0$. Summed over the data it is minus the log-likelihood, so minimizing cross-entropy is maximum likelihood estimation, and perplexity is the exponential of the average loss.

The link with the **KL divergence** $\mathrm{KL}(q \,\|\, p) = \sum_i q_i \log(q_i/p_i)$ explains what the model learns. After a given context the data contains several possible next tokens with empirical distribution $\hat q$, and the average loss decomposes as

$$\mathbb{E}_{y \sim \hat q}[-\log p_y] = H(\hat q, p) = H(\hat q) + \mathrm{KL}(\hat q \,\|\, p).$$

The entropy $H(\hat q)$ is fixed by the data, so minimizing the loss means minimizing the KL, which is non-negative and zero only when $p = \hat q$. The model learns the distribution of the data, not a single answer, which is why a trained model gives calibrated probabilities that can be sampled.

Training consists of a forward pass (compute output and loss, storing activations), a backward pass (backpropagation: the chain rule from the loss down to the inputs, each layer receiving the gradient with respect to its output and passing on the gradient with respect to its input), and an update $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$ on a mini-batch. In PyTorch this is `loss.backward()` then `optimizer.step()` and `optimizer.zero_grad()`. In practice the optimizer is Adam or AdamW (Part 4).

**Interview: the gradient of the cross-entropy.** Writing $\mathcal{L} = -z_y + \log \sum_j e^{z_j}$ gives

$$\frac{\partial \mathcal{L}}{\partial z_i} = p_i - \mathbb{1}[i = y], \qquad \nabla_z \mathcal{L} = p - e_y,$$

"prediction minus target". The coordinates are in $[-1, 1]$, sum to zero, and the gradient is largest when the model is confidently wrong. Cross-entropy is maximum likelihood, a KL divergence, and a strictly proper scoring rule (the expected loss under the true $q$ is minimized only by $p = q$), which is what makes sampling meaningful. The squared error $\|p - e_y\|^2$ is a bad choice: its gradient is $2J(p - e_y)$ with $J = \mathrm{diag}(p) - pp^\top$ the softmax Jacobian, and when the softmax saturates on a wrong token $k$, $p \approx e_k$ and $J \approx 0$, so a confidently wrong model gets almost no gradient. With cross-entropy, the log cancels the exponential and $J$ disappears. For numerical stability, $e^{z_j}$ overflows in float16 as soon as $z_j > 11$, and the **log-sum-exp trick** $\log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}$ with $m = \max_j z_j$ only exponentiates non-positive numbers. `F.cross_entropy` takes raw logits and does this internally, and applying a softmax before it is a classic bug (the model trains, but on the wrong loss). At LLM scale, the logits tensor for 8 sequences of 4,096 tokens and $V = 128{,}000$ has $4.2 \times 10^9$ entries (about 17 GB in float32), so fused kernels compute the loss chunk by chunk (Wijmans et al., 2024, "Cut Your Losses in Large-Vocabulary Language Models"). The gradient $p - e_y$ is dense, so every row of the output matrix is updated at every position, unlike the input embedding. PaLM adds a "z-loss" $10^{-4} (\log \sum_j e^{z_j})^2$ to keep the normalizer close to 1 in bfloat16, and label smoothing (replacing $e_y$ by $(1-\varepsilon) e_y + \frac{\varepsilon}{V}\mathbf{1}$) also bounds the logits at some cost in calibration.

**Parameter count.** For the MLP language model with $k = 3$, embeddings of size 64, hidden size 512 and $V = 50{,}257$, the embeddings have $50{,}257 \times 64 \approx 3.2$M parameters, fc1 has $192 \times 512 \approx 0.1$M and fc2 has $512 \times 50{,}257 \approx 25.7$M. Of about 29M in total, almost 90% are in the output layer. The hidden layer is tiny compared with the two matrices that touch the vocabulary, so a large vocabulary is expensive for a small model.

### FLOPs (slides only)

The slides then count the cost of computing with this model. A **FLOP** is one floating-point operation, an addition or a multiplication. The slides separate FLOPs, a count of operations (the cost of a computation), from FLOP/s, a rate (the speed of the hardware, about $10^{15}$ in bfloat16 for an H100). Both are often written "FLOPS", which is why they get confused. The peak rate depends on the number format, and a real training run reaches only a fraction of it, the **model FLOPs utilization** (MFU), typically 35 to 50%.

A matrix product of $A \in \mathbb{R}^{m \times n}$ and $B \in \mathbb{R}^{n \times p}$ consists of $mp$ dot products of length $n$, each with $n$ multiplications and $n$ additions, so

$$\mathrm{FLOPs}(AB) \approx 2\,m\,n\,p.$$

Strictly a dot product needs $n - 1$ additions, but $2mnp$ is the convention and is exact for a fused multiply-add, the instruction GPUs execute. PyTorch's `FlopCounterMode` counts this automatically, and the slide checks it against $2 \cdot 64 \cdot 128 \cdot 256$.

**Forward pass.** One example through an $n \times p$ linear layer costs $2np$ FLOPs, 2 per weight. The forward pass therefore costs about $2N$ FLOPs per example, where $N$ is the number of weights of the linear layers. Biases, activations and the softmax cost an amount proportional to the activations rather than the weights, which is negligible for wide layers, and an embedding lookup costs nothing since it is a memory access. For the MLP language model above, fc1 and fc2 have $N \approx 25.8$M weights, so a forward pass is $2N \approx 52$ MFLOPs per example, and the output layer dominates the cost as it dominated the parameters.

**Backward pass.** For a linear layer $Y = XW$, where $X$ holds the $m$ inputs of the batch as rows, $W$ is the $n \times p$ weight matrix and $\nabla_Y$ is the gradient of the loss with respect to the outputs (same shape as $Y$), backpropagation computes two products:

$$\nabla_X = \nabla_Y\, W^\top \ \text{(passed to the layer below)}, \qquad \nabla_W = X^\top\, \nabla_Y \ \text{(gradient of the weights)}.$$

They multiply $m \times p$ by $p \times n$ and $n \times m$ by $m \times p$, the same three dimensions as the forward product in another order, so each costs $2mnp$. The backward pass is about twice the forward, 4 FLOPs per weight, and a training step costs about $6N$ FLOPs per example. The first layer does not need $\nabla_X$, and operations without weights add a little, but these corrections are small.

**Interview: reviewing a training loop you did not write.** A coding assistant reports 97% test accuracy. To trust it, check for leakage (the split must come before any statistic such as normalization, vocabulary or feature selection, and before augmentation or deduplication. Look for near-duplicates across the split and features that encode the label). Compare with trivial baselines (majority class, linear model, bag of words), and use a better metric than accuracy if classes are imbalanced. Run sanity checks: the initial loss should be about $\log K$ for $K$ balanced classes, the model must overfit a single batch of ten examples, and a gradient check or a toy comparison with a reference catches shape and indexing errors. Finally, quantify uncertainty with several seeds. The standard error of an accuracy $p$ on $n$ examples is about $\sqrt{p(1-p)/n}$, about 0.8 points for $n = 500$ and $p = 0.97$. This is the "verify" step of Part 0 made concrete.

**Limitations of MLPs.** The window model sees only the last $k$ tokens, a small fixed number. Each slot of the window has its own weights, so the same word is processed differently depending on its position. And the first layer grows with $k$, having $k \times d_{\text{model}}$ inputs. An MLP cannot use a long, variable-length context, and that is what attention solves.

### Lab: an MLP language model

The lab version predicts the next character at every position of the batch at once: `F.pad` on the left plus `unfold` builds all the causal sliding windows (the window of position $t$ ends at $t$) without a Python loop. Each window of 8 characters is embedded in dimension 32, concatenated and passed through `Linear → GELU → Linear` with hidden size 128 (47,547 parameters). After 2,000 steps it reaches validation loss 1.638, a large jump from the bigram's 2.725. The loss curve drops fast in the first 200 steps and then flattens, with a growing gap between train (1.47) and validation. Samples now contain real French words and short phrases ("au Ciel que vous", "Et je suis ferme") and the play format with speaker names, but no coherent sentences.

**Experiment: context size.** With 4, 8 and 16 characters of context (1,500 steps each), validation losses are 1.677, 1.663 and 1.670. More context barely helps, because the MLP must learn separate weights for every (position, feature) pair, uses distant characters inefficiently, and its larger input layer needs more training.

**Experiment: deeper versus wider.** With a context of 8, a third hidden layer (64,059 parameters) reaches 1.596 and a hidden layer of 256 instead of 128 (92,091 parameters) reaches 1.581, both better than the 1.663 baseline. Extra capacity helps more than extra context (0.07 to 0.08 nats), but the MLP stays well behind the attention-based models.

(The wall-clock times printed for these runs, like 913 s or 2001 s, jump by hundreds of seconds between consecutive log lines, so the machine was evidently paused and they say nothing about cost. The notes give the realistic figure for MiniGPT, 4 to 5 minutes on Apple Silicon, and the notebook header announces about 20 minutes for the whole lab on a laptop GPU.)

### History and scale

A one-slide history: from 1960 to 2010 the best language models were built by computational linguists with grammars, rules and heuristics. From 2010 to 2017 deep learning models, recurrent networks (RNNs, LSTMs), improved things but struggled with long context, and since 2017 Transformers dominate. Recurrent networks read one token at a time and carry a state vector, so they are not limited to a fixed window, but everything about the past must fit in that state and old information fades. Their sequential nature also prevents parallel training over positions. The Transformer removes both limitations.

The lecture quotes Noam Brown (OpenAI, 2022): "All of the incredible progress made in AI in the past 5 years can be summarized in one word: scale". Scale here means model size (parameters) and data size (tokens), and the Transformer is the architecture that made this scaling possible. It was introduced by Vaswani et al. (2017), "Attention Is All You Need", for machine translation, and the rest of the lecture builds its decoder part, which is the architecture of GPT and today's LLMs.

## 5. Self-attention

A Transformer alternates **communication** and **computation** steps. The computation step is the MLP, and the communication step is attention, which lets tokens share information.

Inside a Transformer the MLP is used differently from the window model: it processes each token independently with the same weights at every position and never looks at neighbours. This removes two of the three limitations of the window model (weights no longer depend on position, and the MLP size no longer depends on context length), at the price that the MLP alone cannot combine information across tokens. The code is `Linear(d, 4d) → GELU → Linear(4d, d)`. The factor 4 is a convention from the original Transformer ($d_{\text{model}} = 512$, hidden 2048), kept by GPT-2 (768 and 3072). With it, the MLP of a block has about $8 d_{\text{model}}^2$ parameters against $4 d_{\text{model}}^2$ for attention, so MLPs hold about two thirds of the block parameters. Gated MLPs like SwiGLU have three matrices, so the hidden size is reduced to about $\frac{8}{3} d_{\text{model}}$ to keep the count (11,008 for $d_{\text{model}} = 4096$ in Llama 2 7B). `nn.Linear` acts on the last dimension only, which is why each token is processed independently.

### The mechanism

Attention takes dense vectors $x_1, \ldots, x_n$ and returns new vectors $z_1, \ldots, z_n$, each updated with information from the other tokens. The high-level figure shows $z_3 = \sum_j \alpha_{3,j} x_j$ with weights summing to one. Each token produces three vectors:

- a **query** $q_i$: what information am I looking for?
- a **key** $k_i$: what information do I contain?
- a **value** $v_i$: what information do I provide?

Attention is a soft **database lookup**. In a database a query matches exactly one key and returns its value, while in attention the query is compared with every key, each comparison gives a weight, and the result is the weighted average of all values. Since every step is differentiable, the model learns what to put in the queries, keys and values. The running example is "The cat sat on the mat because it was tired". To resolve "it", the model compares $q_{\text{it}} \cdot k_{\text{cat}}$ (key: "noun, an animal") with $q_{\text{it}} \cdot k_{\text{mat}}$ ("noun, an object"). If the first is much larger, the new representation of "it" mostly takes the content of $v_{\text{cat}}$.

The **attention score** of token $i$ for token $j$ is

$$\alpha_{i,j} = \frac{q_i \cdot k_j}{\sqrt{d_{\text{model}}}},$$

where $d_{\text{model}}$ is here the dimension of queries and keys for a single head (with $h$ heads it becomes $d_{\text{model}}/h$). The scores are normalized by a softmax over $j$ for each $i$, so the weights token $i$ gives to the others are positive and sum to one.

**Why scale.** The figure follows the argument of Vaswani et al. (2017): it plots, for 40 random draws, the partial sums $\sum_{i \le d} q_i k_i$ as $d$ goes from 1 to 256, with $q_i, k_i$ independent, mean 0 and variance 1. The paths look like random walks that spread out, staying mostly within the dashed envelope $\pm\sqrt{d_{\text{model}}}$ and, apart from a few excursions, within the dotted one at $\pm 2\sqrt{d_{\text{model}}}$. The reason is that $\mathbb{E}[q \cdot k] = 0$ and $\mathrm{Var}(q \cdot k) = \sum_{i=1}^{d_{\text{model}}} \mathrm{Var}(q_i k_i) = d_{\text{model}}$, so the typical size of a score is $\sqrt{d_{\text{model}}}$, which is 16 for $d_{\text{model}} = 256$. With scores that large the softmax saturates, putting almost all weight on one token, and its gradient with respect to the other scores is almost zero, so the model cannot learn to move its attention. Dividing by $\sqrt{d_{\text{model}}}$ gives scores of variance about 1 at initialization whatever the dimension.

**Interview: spotting a bug from the mathematics.** A generated multi-head attention trains well with head dimension 16 but is unstable and slow with 128. The first suspect is a missing $1/\sqrt{d_{\text{head}}}$: score sizes are about 4 for $d_{\text{head}} = 16$ and about 11 for 128, so the softmax is nearly one-hot in the second case and its Jacobian nearly zero, and the little gradient left is dominated by a few large entries, explaining both slowness and instability. To check, print the standard deviation of the scores before the softmax and the entropy of the attention rows: without scaling the std is about $\sqrt{d_{\text{head}}}$ and the entropy much lower at 128. After adding the factor, both configurations behave alike.

The **context vectors** are weighted averages of the values,

$$z_i = \sum_j \mathrm{softmax}(\alpha)_{i,j}\, v_j,$$

and stacking queries, keys and values as rows of $Q, K, V$, the whole computation is

$$Z = \mathrm{softmax}\Big(\frac{QK^\top}{\sqrt{d_{\text{model}}}}\Big) V,$$

with the softmax applied row by row. $QK^\top$ holds the scores of all pairs, the **attention matrix**. The vectors come from learned linear maps $q_i = W_q x_i$, $k_i = W_k x_i$, $v_i = W_v x_i$, the same at every position, so the number of parameters ($3 d_{\text{model}}^2$) does not depend on the length of the text. A single head is implemented with three bias-free `nn.Linear` layers, the scaled product `Q @ K.transpose(-2, -1) / sqrt(d_head)`, an optional mask filled with $-\infty$, a softmax over the last dimension, and `weights @ V`. Two remarks: attention only needs matrix multiplications and a softmax, which are highly optimized on modern hardware, and it is entirely data-driven, with no hand-crafted rules.

### Lab: a single attention head

The single-head model adds a learned positional embedding to the token embedding (both of size 256), computes causal attention with one head of dimension 256 over the 128-character window, and maps the output to logits with a linear layer (276,059 parameters). The causal mask (Section 7) is a lower-triangular matrix registered as a buffer, and scores above the diagonal are set to $-\infty$ so that $z_t = \sum_{s \le t} \alpha_{t,s} v_s$. The positional embedding is there because attention alone does not know the order of the tokens (see "Positional embeddings" below).

After 3,000 steps the validation loss is 2.214, worse than the MLP's 1.638. The curve plateaus around 2.2 after a few hundred steps. A single head without MLP can choose where to look, but each output is only a weighted average of values followed by a linear map, with no non-linear processing of what it reads. Samples are mostly pseudo-French letter salad with real short words.

The **attention heatmap** for the snippet "DORINE\nC'est la faute de votre maître qui n'a" (rows are query positions, columns key positions) is lower-triangular, as the mask forces (the notes only point out this triangular shape). Reading the figure, almost all the weight sits on the diagonal and the one or two positions just before it, so each character mostly looks at itself and its immediate predecessors, which is what a bigram-like local model would need. A few off-diagonal spots stand out: the apostrophe of "C'est" puts most of its weight on the newline after "DORINE", the letters of the name look back at its first characters, and many later rows give a faint weight to the newline and the start of the name.

**Experiment: removing the causal mask.** Without the mask, position $t$ can see position $t+1$, which is exactly what it must predict. Training and validation loss both fall to 0.021 within 1,500 steps (the plot shows the drop to near zero already at the first evaluation, step 150), because the model learns to copy the next character from its input. At generation time there is no next character to copy and the output is garbage ("OEONORDENOONOE..."). The causal mask is what makes parallel training on all positions equivalent to next-token prediction. This is a good example of a run that "looks too good" and that the verification habits of Part 0 should catch.

**Experiment: the head dimension.** With head dimensions 16, 64 and 256 (69,899, 111,131 and 276,059 parameters), validation losses are 2.227, 2.289 and 2.227: the same within noise. A single head is limited by its structure (one pattern, no MLP), not by the size of its vectors.

### Complexity

Computing all scores for $n$ tokens takes $n^2$ dot products, and the attention matrix is $n \times n$, so time and memory both scale as $O(n^2)$ (the answer to the quiz). For $n = 128{,}000$ the matrix has about 16 billion entries. More precisely, per block the scores and weighted sums cost on the order of $n^2 d_{\text{model}}$, while the projections and MLP cost on the order of $n\, d_{\text{model}}^2$; the second dominates for short texts and attention takes over once $n$ exceeds a few times $d_{\text{model}}$. The slides give the constants: about $2n^2 d_{\text{model}}$ for the scores and weighted sums against $12\, n\, d_{\text{model}}^2$ for the projections and MLP, so the crossover is at $n \approx 6 d_{\text{model}}$. Optimized kernels such as FlashAttention (Dao et al., 2022) never store the full matrix, which makes long contexts affordable in memory, though not in compute.

**Interview: from 4k to 128k tokens.** Take a 7B model with $L = 32$ layers, $d_{\text{model}} = 4{,}096$ and 32 heads. In memory, a naive implementation stores a $131{,}072^2$ score matrix of $1.7 \times 10^{10}$ entries, 34 GB in bfloat16, for one head of one layer. FlashAttention processes keys block by block with a running maximum and a running sum for the softmax (the "online softmax"), so the matrix never exists. The result is exact, memory is linear in $n$, and it is faster because it moves less data, although compute stays quadratic. In compute, the projections and MLP cost per token does not depend on $n$ but attention grows linearly in $n$ per token, so at 128k attention costs several times the rest and dominates the prefill. The **KV cache** stores $2 \times L \times d_{\text{model}}$ numbers per token, 0.5 MB in bfloat16 for this model, hence 64 GB for one 128k sequence, more than four times the weights. Remedies include grouped-query attention (Llama 3 8B has 8 key-value heads for 32 query heads, a cache four times smaller), quantized caches, sliding-window layers (Mistral 7B; Gemma 2 and 3 alternate local and global layers) and multi-head latent attention (DeepSeek).

In modelling, the model has never seen positions beyond 4,096: learned absolute position embeddings cannot extrapolate (GPT-2 has exactly 1,024), and with RoPE unseen angles make quality collapse. Fixes rescale positions so the new range maps to seen angles: position interpolation (Chen et al., 2023), NTK-aware scaling and YaRN (Peng et al., 2023), and raising RoPE's base frequency (Llama 3 uses 500,000 instead of 10,000), always followed by continued pretraining on genuinely long documents with progressively increasing length. Training long sequences needs gradient checkpointing and context parallelism (ring attention). For evaluation, needle-in-a-haystack is too easy, since models use the middle of a long context less well than the ends (Liu et al., 2023, "Lost in the Middle"), and benchmarks like RULER test multi-hop retrieval and aggregation. Retrieval (Part 6) is often a cheaper answer than 128k context.

> **Beyond the course.** The online softmax mentioned above processes scores $s_1, s_2, \ldots$ in one pass, keeping a running maximum $m_j = \max(m_{j-1}, s_j)$ and a running normalizer $d_j = d_{j-1}\, e^{m_{j-1} - m_j} + e^{s_j - m_j}$. Each time the maximum increases, the old sum is rescaled, so at the end $d_n = \sum_j e^{s_j - m_n}$ exactly, without a separate pass to find the maximum. FlashAttention applies the same rescaling to the running weighted sum of values, block by block. (source: Milakov and Gimelshein, "Online normalizer calculation for softmax", 2018, https://arxiv.org/abs/1805.02867)

### Multi-head attention

Instead of one head, $h$ heads run in parallel, each in dimension $d_{\text{model}}/h$, and their outputs are concatenated (back to $d_{\text{model}}$) and projected by $W_{out}$. The figure shows $d_{\text{model}} = 8$ split into 4 groups of 2, each head seeing only its 2 dimensions, then concat and $W_O$ back to 8. The number of parameters and the cost are the same as for one head of dimension $d_{\text{model}}$: multi-head attention does not make the model bigger, it splits it into independent attention patterns, so one head can follow the previous token while another looks for the subject. The slide implementation is a `ModuleList` of single heads, concatenated and passed through `W_out`.

**Interview: why several heads?** A head computes a single distribution over previous tokens per position, and the softmax tends to concentrate it, so one head struggles to gather two unrelated pieces of information at once. With $h$ heads, each token gets $h$ independent distributions whose outputs live in separate coordinates. Splitting $W_{out}$ into $h$ blocks of rows $W_{out}^k$ shows the layer is a sum of independent mechanisms:

$$\mathrm{MHA}(X) = \sum_{k=1}^{h} \mathrm{softmax}\Big(\frac{X W_q^k (X W_k^k)^\top}{\sqrt{d_{\text{model}}/h}}\Big)\, X W_v^k W_{out}^k.$$

The price is low-rank scores: $X W_q^k (W_k^k)^\top X^\top$ has rank at most $d_{\text{model}}/h$ (the "low-rank bottleneck" of Bhojanapalli et al., 2020). At the extreme $h = d_{\text{model}}$, queries and keys are scalars $a_i, b_j$, the score is $a_i b_j$, and the softmax over $j$ is monotone in $b_j$: the head can only attend to the tokens with the largest (or smallest) $b_j$, and can no longer express "find the token that matches me". In practice heads have dimension 64 or 128 (GPT-2: 12 heads of 64; Llama 3 8B: 32 heads of 128). Trained heads specialize, some on the previous token, some on syntactic relations, some on rare words (Voita et al., 2019), and many can be pruned after training (Michel et al., 2019, "Are Sixteen Heads Really Better than One?"), though having them helps training. **Induction heads** (Olsson et al., 2022) complete patterns [A][B] ... [A] → [B] by composing a previous-token head in one layer with a head in a later layer that finds where A appeared and copies what followed. The KV cache is the same size as for one head of full dimension, which is what multi-query and grouped-query attention reduce by sharing keys and values across heads.

### Positional embeddings

Attention is blind to order: $z_i = \sum_j \mathrm{softmax}(\alpha)_{i,j} v_j$ is a sum, and a sum does not depend on the order of its terms. After "the dog chased the cat" and "the cat chased the dog", a final token gets the same representation. Without position information, self-attention is **permutation-equivariant** (permuting inputs permutes outputs the same way). The fix is to add a position vector, $x_i = \mathrm{embed}_{\text{token}_i} + p_i$. The lab uses the simplest choice, as in GPT-2: a learned vector per position up to the context window. Sinusoidal and rotary (RoPE) embeddings are left for the next lecture. With a causal mask the symmetry is not complete, since token $i$ attends to exactly $i$ tokens, and a model without position embeddings can recover some positional information from this (Haviv et al., 2022), but standard models add it explicitly.

> **Beyond the course.** The original Transformer used fixed sinusoidal encodings rather than learned ones: $PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{\text{model}}})$ and $PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{\text{model}}})$, so each pair of dimensions is a sinusoid with a wavelength between $2\pi$ and $10000 \cdot 2\pi$. The authors chose it because a fixed offset $k$ corresponds to a linear map of $PE_{pos}$ into $PE_{pos+k}$, and reported nearly identical results to learned embeddings. (source: Vaswani et al., "Attention Is All You Need", 2017, Section 3.5, https://arxiv.org/abs/1706.03762)

## 6. Blocks

A **Transformer block** combines multi-head attention (communication) and the MLP (computation), with two more ingredients, layer normalization and residual connections:

```python
x = x + self.attn(self.ln1(x), mask=mask)   # communication
x = x + self.mlp(self.ln2(x))               # computation
```

The block figure shows exactly this: one vector per token enters, goes through LayerNorm and multi-head attention, is added back, then through LayerNorm and the MLP, added back again, and the block is repeated $N$ times along the residual stream.

**Why normalize.** Each token vector flows through dozens of blocks that each add something to it, so its scale drifts (entries blow up or collapse with depth). The next layers then see inputs at a scale they were not trained for, the attention softmax saturates, gradients vanish or explode, and training becomes unstable with a learning rate that is hard to set. The fix is to bring every token vector back to a standard scale before each sub-layer. **Layer normalization** does this per token:

$$\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta,$$

where $\mu$ and $\sigma^2$ are the mean and variance of the $d_{\text{model}}$ entries of $x$, $\gamma, \beta \in \mathbb{R}^{d_{\text{model}}}$ are learned (they let the model choose the scale and offset of each feature after normalization), and $\epsilon$, typically $10^{-5}$, avoids division by zero. Each token is normalized independently, so nothing mixes across positions or across the batch and it behaves the same at any sequence length. BatchNorm, which normalizes across the batch, couples examples and breaks on variable-length sequences. Placing LayerNorm before each sub-layer (**pre-norm**) is the modern default and lets very deep stacks train. The original Transformer used **post-norm** (after the residual addition). Pre-norm leaves the residual path untouched, which keeps gradients well behaved. A small demo draws two random 4-dimensional token vectors scaled by 5 and shifted by 3. In the notes' run they have mean +4.41 and std 5.81 (the slides' run gives +1.49 and 4.66), and after `nn.LayerNorm` they have mean 0.00 and std 1.07. The std is slightly above 1 because `.std()` uses the unbiased estimator on only 4 entries per token.

**RMSNorm** (slides only) keeps just the rescaling:

$$\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d_{\text{model}}}\sum_{i=1}^{d_{\text{model}}} x_i^2 + \epsilon}}.$$

It divides each token vector by the root mean square of its features and multiplies by a learned gain $\gamma$, so there is no mean $\mu$ to compute and subtract, and no bias $\beta$ ($d_{\text{model}}$ parameters per normalization instead of $2d_{\text{model}}$). Zhang and Sennrich (2019) observed that the re-centering of LayerNorm contributes little to stability and the re-scaling is what matters. The quality is the same, and it has been the default since Llama (2023). A normalization costs few FLOPs compared with the matrix products, but it reads and writes the whole activation tensor, so its running time is limited by memory bandwidth, and dropping the mean and the bias makes it faster: the authors report speed-ups of 7% to 64% depending on the model. Part 2 implements it.

**Interview: pre-norm or post-norm?** (slides only, without an answer). The original Transformer applies LayerNorm after the residual addition, while GPT-2 and almost all recent LLMs apply it at the input of each sub-layer. Why, and does pre-norm have drawbacks? The lecture's part of the answer is the one above: pre-norm leaves the residual path untouched, so gradients flow well and deep stacks train.

> **Beyond the course.** Xiong et al. (2020) explain the difference with a mean-field analysis at initialization: in a post-norm Transformer the expected gradients of the parameters near the output are large, which makes training unstable with a large learning rate and is why post-norm models need a learning-rate warm-up. In a pre-norm Transformer the gradients are well behaved, and they show it can be trained without warm-up. The drawback is analysed by Liu et al. (2020): a pre-norm layer depends only lightly on its residual branch, which makes training stable but "generally limits the algorithm's potential and often produces inferior models" compared with a post-norm model that does train. (sources: Xiong et al., "On Layer Normalization in the Transformer Architecture", 2020, https://arxiv.org/abs/2002.04745; Liu et al., "Understanding the Difficulty of Training Transformers", 2020, https://arxiv.org/abs/2004.08249)

**Residual connections** are the `x = x +` in front of each sub-layer: $x \leftarrow x + \mathrm{Attention}(x)$, $x \leftarrow x + \mathrm{MLP}(x)$. Each sub-layer computes a correction added back instead of replacing its input. They come from computer vision (He et al., 2016) and help in two ways: a block not yet useful can stay near the identity, so adding blocks never makes the model worse at initialization, and the gradient flows back through the additions unchanged instead of being multiplied by the Jacobian of every sub-layer.

The residual connections form the **residual stream**, drawn as a vertical line from the token embeddings to the logits, with each attention and MLP reading from it and writing back by addition across blocks 1 to $N$. Each token carries a vector down the stream, and information can travel many layers untouched or be refined step by step. Since every block adds its output, the final vector of a token is the sum of all contributions, which can be studied one by one. This view comes from interpretability (Elhage et al., 2021, "A Mathematical Framework for Transformer Circuits") and returns in Part 9.

### Lab: a Transformer block

The lab's multi-head attention computes the same thing as the slides but faster: one linear layer produces $Q$, $K$, $V$ for all heads (`d_model → 3 d_model`), the heads become an extra tensor dimension `(B, H, T, head_dim)`, and the outputs are merged and projected. The single-block model (`d_model = 128`, 4 heads, MLP hidden size 1024, a final LayerNorm and a linear head; 369,280 parameters) reaches validation loss 1.499 after 3,000 steps, better than the MLP (1.638) and far better than the single head (2.214). Samples have real words, punctuation and line structure ("J'ai sais que je leus vos parler de la discrète ;").

**Experiment: number of heads.** At fixed width 128 (same 369,280 parameters), validation losses after 1,500 steps are 1.599 for 1 head of 128, 1.555 for 2 of 64, 1.534 for 4 of 32 and 1.518 for 8 of 16. Several heads beat one at equal cost, and the loss improves steadily up to 8 heads: one head can look at the previous character while another looks at the start of the word or at the speaker's name. With many more heads each would become too narrow, so the best number depends on the width.

**Experiment: ablating the residual connections.** With one block residuals matter little, so the comparison uses 4-block models. With residuals the validation loss reaches 1.421 after 1,500 steps, and without them it stays at 3.180. The plot shows the no-residual model dropping from 4.4 to about 3.18 in the first 150 steps and then staying perfectly flat, at the loss of a model that only knows character frequencies, while the residual model keeps improving. Without residuals the signal and gradient must go through every sub-layer, and the token and position information is lost on the way.

## 7. The decoder Transformer and generation

A language model predicts the next token at every position at once: one forward pass over $T$ tokens gives $T$ predictions, each with its own loss. The sliding-window figure shows this on "The cat sat on the mat": row 1 has context "The" and target "cat", row 2 context "The cat" and target "sat", and so on, all computed in one pass. One forward pass over $T$ tokens thus gives $T$ training examples whose losses are averaged, and the lab's `get_batch` builds exactly this by shifting the targets by one position. This parallel training is what makes Transformers efficient, but for it to be equivalent to predicting each token from its past, the representation at position $t$ must not depend on tokens after $t$. Self-attention mixes all positions, so the prediction at $t$ could just copy token $t+1$, making training trivial and useless for generation.

The fix is **causal masking**: token $i$ can only attend to tokens $j \le i$. The mask `torch.tril(torch.ones(T, T))` is lower-triangular (row $i$ has ones in columns $j \le i$), and the scores of masked positions are set to $-\infty$ before the softmax, so their weights are exactly zero. The demo prints the weights of a random head on 5 tokens with the mask: the first row is always $[1, 0, 0, 0, 0]$, the second is $[0.524, 0.476, 0, 0, 0]$ in the notes' run ($[0.718, 0.282, 0, 0, 0]$ in the slides'), and each row sums to one over the allowed positions. (The slides place the mask in the self-attention section, the notes here.)

A **decoder-only Transformer** is just token embeddings plus positional embeddings, repeated blocks, a causal mask, and a final output head mapping each vector to $V$ logits. In GPT-2 the output matrix is the embedding matrix itself (**weight tying**).

**Counting parameters.** With $L$ blocks of width $d_{\text{model}}$, attention has $4 d_{\text{model}}^2$ parameters per block ($W_q, W_k, W_v, W_{out}$) and the MLP $8 d_{\text{model}}^2$ (two $d_{\text{model}} \times 4 d_{\text{model}}$ matrices), so the blocks have about

$$12\, L\, d_{\text{model}}^2$$

parameters, plus the embeddings (biases and LayerNorm parameters are neglected). For GPT-2 small, the total is 124.4M, of which 39.4M are embeddings ($50{,}257 \times 768 + 1{,}024 \times 768$) and 85.1M are in the 12 blocks, against $12 \cdot 12 \cdot 768^2 = 84.9$M from the formula. The embeddings are almost a third because the model is small and the vocabulary large. In large models the blocks dominate, since their count grows with the square of the width and the embeddings only linearly.

### Compute: FLOPs of a Transformer and the $6ND$ rule (slides only)

In the forward pass each weight is used once per token, for 2 FLOPs. Per token, the slides count:

- blocks: $2 \times 12\, L\, d_{\text{model}}^2$;
- output head (logits): $2\, d_{\text{model}}\, V$;
- attention between tokens ($QK^\top$ and the weighted sum of values): $4\, L\, n\, d_{\text{model}}$ for a context of $n$ tokens;
- embedding lookup: no FLOPs.

For GPT-2 small ($L = 12$, $d_{\text{model}} = 768$, $V = 50{,}257$, $n = 1{,}024$) this is $170 + 77 + 38 \approx 285$ MFLOPs per token. The products with the weights dominate and cost $2N$ per token, with $N$ the parameters of the weight matrices (output head included, embeddings excluded). The attention term does not involve weights: for one query, the scores against $n$ keys cost $2n d_{\text{model}}$ and the weighted sum another $2n d_{\text{model}}$, so $4 n d_{\text{model}}$ per token and per layer. Compared with the $24 d_{\text{model}}^2$ of a layer's weights this is a fraction $n / 6 d_{\text{model}}$, 22% for GPT-2 small, and less for large models, whose width grows faster than their usual context.

The backward pass of any product $C = AB$ needs $\nabla_A = \nabla_C B^\top$ and $\nabla_B = A^\top \nabla_C$, two products of the same size as the forward one. This holds for weights ($A = X$, $B = W$) and for products between activations such as $S = QK^\top$, where $\nabla_Q = \nabla_S K$ and $\nabla_K = \nabla_S^\top Q$. So the backward costs about twice the forward term by term, $570$ MFLOPs per token for GPT-2 small. This assumes all activations are kept in memory. With activation checkpointing, some are recomputed during the backward pass, which adds up to one more forward pass ($2N$ per token). The optimizer update (a few to a few dozen operations per parameter and per step) is negligible, since one step processes millions of tokens.

Adding up gives the standard estimate of training compute. With $N$ weights, forward ($2N$) plus backward ($4N$) is $6N$ FLOPs per token, and on $D$ training tokens

$$C \approx 6\,N\,D \ \text{FLOPs}.$$

The rule ignores the attention products (about $12 L n d_{\text{model}}$ extra FLOPs per token in a training step) and operations without weights, and it is the estimate used in the scaling laws of Part 4. For GPT-2 small, $N \approx 124$M (the 85M of the blocks plus the output head, which shares its weights with the 39M token embedding) and $D = 10$B tokens give $C \approx 7.4 \times 10^{18}$ FLOPs, about 5 hours on one H100 at 40% of peak ($4 \times 10^{14}$ FLOP/s). This matches practice: Karpathy's llm.c reproduction of GPT-2 small trained on 10 billion tokens in about 90 minutes on 8 A100s.

**Interview: the compute budget of pretraining** (slides only, without an answer). How many FLOPs does it take to train a 7B model on 2 trillion tokens, and how long on 1,024 H100s? The following worked answer is ours, applying the slides' own rule and assumptions: $C \approx 6 \times 7 \times 10^9 \times 2 \times 10^{12} = 8.4 \times 10^{22}$ FLOPs. At 40% of peak, 1,024 GPUs deliver $1{,}024 \times 4 \times 10^{14} \approx 4.1 \times 10^{17}$ FLOP/s, so the run takes about $2 \times 10^5$ s, a bit more than two days.

### Lab: MiniGPT

MiniGPT stacks 4 blocks of width 128 with 4 heads and MLP size 512, adds a final LayerNorm, and ties the output head to the token embedding (`self.tok_emb.weight = self.head.weight`), as in GPT and GPT-2, which often improves perplexity. Parameter counts across the lab are: bigram 8,281, MLP 47,547, single head 276,059, one block 369,280, MiniGPT 819,328. Trained for 5,000 steps with cosine learning-rate decay from $3 \times 10^{-3}$ to $10^{-4}$ (about 4.5 minutes on Apple Silicon), it reaches validation loss 1.431 (train 1.202). On the comparison plot it starts slower than the single block: about 2.49 at step 500 (where the block is already near 1.7), 2.10 at step 1,000 and 1.61 at step 2,000, and it only beats the block's final 1.499 after about 3,500 steps, then keeps improving slowly. With top-$k = 10$ and temperature 0.8, it produces passages that look like a play: speaker names (Aristione, Lélie) on their own lines, verse-like lines ending in " ; ", and plausible French ("Je ne vous parlez pas.", "Ce que vous pouvez mon amoureux par comprendre,").

> **Beyond the course.** Press and Wolf showed that the output matrix of a language model is itself a valid word embedding and recommended tying it to the input embedding. Tying reduced perplexity across several language models and roughly halved the size of translation models without hurting them. For the lab's 91-character vocabulary the saving is small, but for GPT-2 small tying saves the $50{,}257 \times 768 \approx 38.6$M parameters of a separate output matrix. (source: Press and Wolf, "Using the Output Embedding to Improve Language Models", 2017, https://arxiv.org/abs/1608.05859)

**Experiment: depth versus width.** With the same budget of about 0.4M parameters, 8 blocks of width 64 (411,968 parameters) reach validation loss 1.517 after 2,000 steps, and 2 blocks of width 128 (423,808) reach 1.653. The deep model wins clearly, at twice the training time (146 s against 65 s, since its layers run one after the other). On the plot both models fall to about 2.6 by step 200 and sit on a plateau near 2.4, which the deep model leaves after about 400 steps and the wide one only after about 800. Depth lets the model compose operations, an attention layer using what a previous layer computed, as induction heads do. Kaplan et al. (2020) found that, within a wide range of shapes, the loss depends mostly on the number of parameters, and 2 blocks is outside that range, too shallow to compose much.

**Experiment: context length.** The first plot shows MiniGPT's validation loss as a function of the position in its 128-character window (log scale on the x-axis). The loss is 2.39 at position 1 (no context), falls fast to 1.47 at position 8, then stays almost flat: 1.45 at 32 and 1.38 at 128, with noisy fluctuations. Most of the gain comes from the first ten characters, because the current word and line carry most of the information. Then two models are trained for 2,000 steps with windows of 32 and 256, evaluated on the last 16 positions of each window (where each uses its full context): 1.609 for 32 and 1.693 for 256 (the 128 model has 1.425 but was trained for 5,000 steps, so it should not be compared). The longer window does not help in a short run. It is even worse while each step costs about 10 times more (318 s against 26 s). Its attention spreads over more keys and it must learn 256 positional embeddings for little extra information. Long contexts pay off only when the data has long-range structure and training is long enough.

### Autoregressive generation

Generation repeats four steps: feed the current sequence, read the logits at the last position, turn them into a distribution and pick the next token, append and repeat. Training predicts all positions at once, but generation is sequential, so $n$ tokens take $n$ forward passes. In practice the model stores the keys and values of tokens already seen in a **KV cache**: because of the causal mask, appending tokens never changes the keys and values of the old ones, so each step only processes the new token. A basic `generate` function on GPT-2 with plain sampling turns "The meaning of life is" into "a fundamental seven-sixth level of "tree of life." ...".

**Interview: the KV cache** (slides only, without an answer). The `generate` function above recomputes the whole prefix at every step. How does a KV cache avoid this, how much memory does it take, and why is generation with a batch of one limited by memory bandwidth rather than compute? The first two parts are answered elsewhere in the lecture: the cache works as described above, and it takes $2 \times L \times d_{\text{model}}$ numbers per token (0.5 MB in bfloat16 for the 7B model of the 128k interview).

> **Beyond the course.** For the third part: with a batch of one, each decoding step must read every weight from memory (and the whole cache) to do only about 2 FLOPs per weight, while a GPU can do hundreds of FLOPs in the time it takes to load one byte (an H100 does about $10^{15}$ FLOP/s in bfloat16, as the slides say, against about 3.35 TB/s of memory bandwidth for the SXM version). The step time is set by how fast the weights stream from memory, and the compute units sit mostly idle. Batching many sequences reuses each weight load for many tokens, which is why large batches reach a high MFU and small ones do not. Pope et al. (2022) analyse this trade-off between latency and utilization for large models, reporting 76% MFU for large-batch processing of the prompt on PaLM 540B. (sources: Pope et al., "Efficiently Scaling Transformer Inference", 2022, https://arxiv.org/abs/2211.05102; NVIDIA H100 specifications, https://www.nvidia.com/en-us/data-center/h100/)

**Sampling knobs.** Three knobs reshape the distribution before sampling:

- **temperature** $T$: divide the logits by $T$; $T < 1$ sharpens, $T > 1$ flattens, and $T \to 0$ is greedy decoding;
- **top-$k$**: keep only the $k$ most likely tokens and renormalize;
- **top-$p$** (nucleus): keep the smallest set of tokens whose cumulative probability exceeds $p$.

A recent variant, min-$p$ (2024), keeps the tokens whose probability is at least a fraction of the top one. Greedy decoding is deterministic and tends to loop on the same phrases. Sampling from the full distribution has the opposite problem: the many unlikely tokens of the long tail together get a real share of probability, and one bad draw can derail the text. Top-$k$ and top-$p$ cut this tail, and top-$p$ was proposed by Holtzman et al. (2020), who showed it adapts to the shape of the distribution better than a fixed $k$.

The temperature demo on GPT-2 after "Once upon a time, there was a" gives entropy 1.08 nats at $T = 0.3$ ("man" 0.64, "great" 0.24, "time" 0.06), 7.40 nats at $T = 1$ ("man" 0.04, "great" 0.03) and 9.69 nats at $T = 2$ (top tokens all about 0.00). At low temperature the mass collapses onto a few tokens, and at high temperature it spreads over thousands. As the quiz says, $T \to 0$ is greedy decoding, because the largest logit dominates the softmax.

> **Beyond the course.** Min-$p$ sampling sets the threshold relative to the model's confidence: with $p_{\max}$ the probability of the most likely token and a base value $p_{\text{base}}$ (for example 0.1), it keeps the tokens with $p_i \ge p_{\text{base}} \cdot p_{\max}$. When the model is confident the cut is aggressive, and when the distribution is flat many tokens survive, which the authors show keeps text coherent at higher temperatures than top-$p$. (source: Nguyen et al., "Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs", 2024, https://arxiv.org/abs/2407.01082)

### Lab: sampling from our models

**Temperature on the bigram model.** At $T = 0.5$ the bigram loops on the most frequent transitions ("ou", "en", spaces: "Sgntir vou déau'uBontontonte"); at $T = 1$ it is the noisy text seen before; at $T = 2$ rare characters (digits, capitals, punctuation) appear everywhere. The temperature changes how we sample, not what the model knows.

**Top-$k$ on MiniGPT** (temperature 1). Pure sampling occasionally picks rare wrong characters and derails, while top-$k = 5$ keeps only plausible continuations and gives cleaner text ("Dieu, Monsieur, Monsieur, quel est vers sages..."). Top-$k = 50$ gives exactly the same text as pure sampling: with 91 characters, the 50 most likely carry essentially all the mass, and the seed is the same. Truncation removes the tail where the model's estimates are least reliable.

## 8. Using Hugging Face models

Hugging Face hosts thousands of pretrained models behind a uniform API, usable through **Inference Providers** (a serverless API, the successor of the old Inference API, served by Hugging Face or partners and paid per request), **Inference Endpoints** (dedicated hardware on AWS, Azure or GCP, billed by the hour) or **locally** with `transformers` (free but limited by the machine's memory). A tokenizer loaded with `AutoTokenizer` turns text into IDs, and a model loaded with `AutoModelForCausalLM` turns IDs into logits. Models are downloaded from the Hub on first use and cached.

The ecosystem consists of several libraries:

- `huggingface_hub`: download from and upload to the Hub, hosted inference;
- `transformers`: model architectures and pretrained weights;
- `tokenizers`: fast tokenizers in Rust, and training new ones;
- `datasets`: load, process and stream datasets;
- `accelerate`: the same code on CPU, GPUs and mixed precision;
- `peft`: parameter-efficient fine-tuning (LoRA);
- `trl`: post-training (SFT, reward models, DPO, GRPO);
- `sentence-transformers`: embedding models for semantic search.

To choose a model, read the model card for its size (hence memory), whether it is base or instruct (an instruct model expects its own chat template, stored with the tokenizer; Part 5), its licence (Mistral 7B and most Qwen models are Apache 2.0, Llama and Gemma have their own terms), its files (`config.json`, tokenizer, weights in `safetensors`, which load fast and unlike older pickle files cannot execute code), and its data and evaluation (claims worth checking against independent leaderboards).

**Memory.** Memory is the number of parameters times the bytes per parameter: 4 in FP32, 2 in FP16/BF16, 1 in INT8, 0.5 in INT4. A 3B model takes 12 GB in FP32 and 1.5 GB in INT4. These are only the weights: add about 1.2× for inference plus a KV cache that grows with context, or about 4× for full fine-tuning, where Adam also stores gradients and two optimizer states per parameter. Storing weights in fewer bits is quantization, which trades a little quality for a large saving (Part 2 for inference, Part 4 for training precision, Part 5 for QLoRA). Models usually run in BF16.

The demos: `pipeline("text-generation", model="gpt2")` continues "The meaning of life is" with "a fundamental mystery..."; loading GPT-2 directly and printing the top-5 next-token logits after "Attention is all you" gives " need" (−111.75), " have", " can", " get", " want" (raw logits are large negative numbers, and only their differences matter); `generate(..., do_sample=True, temperature=0.8, top_k=50)` wraps the same sampling loop. Finally `load_dataset("grlll/tiny-moliere")` loads the lab corpus (57,926 lines) and `map` tokenizes it for GPT-2 in batches. Datasets are cached as memory-mapped Apache Arrow files, so a dataset larger than RAM still works, `streaming=True` reads it on the fly, and `map` caches its results on disk. Pretraining corpora like FineWeb load the same way.

## 9. Lab summary: five models side by side

Final validation losses against the random baseline of 4.511:

| Model | Parameters | Val loss | What it adds | What it can model |
|---|---|---|---|---|
| Bigram | 8,281 | 2.725 | a table of next-character logits | character pairs |
| MLP | 47,547 | 1.638 | a fixed window of embeddings | short words, local spelling |
| One attention head | 276,059 | 2.214 | content-based weighting of the past | where to look, but little processing |
| Transformer block | 369,280 | 1.499 | heads, MLP, residuals, LayerNorm | words, punctuation, line structure |
| MiniGPT | 819,328 | 1.431 | stacked blocks, weight tying | the format of a play, plausible French |

On the shared seed "DORINE\nIl ne faut pas " (temperature 0.9, top-$k$ 20), the bigram produces noise, the MLP and the single head produce word-like fragments, the block produces mostly real words in plausible lines, and MiniGPT produces dialogue with speaker turns (Valère, Argante). The single head is the only step backwards in the table. It can choose where to look but has no non-linear processing of what it reads, so attention needs the MLP next to it.

The notes close with what each ingredient contributed: an MLP uses extra context poorly, the causal mask is what makes parallel training valid, several heads beat one at equal cost, residual connections make depth trainable at all, depth beats width at equal size, most of the useful context of a character model is short, and sampling choices change the text without changing the model.

## Key takeaways

- A language model is a next-token distribution; by the chain rule it defines a distribution over texts. It is trained with cross-entropy, whose uniform baseline is $\log V$, and evaluated with perplexity $= e^{\text{loss}}$, which is only comparable across models with the same tokenizer (otherwise use bits per byte).
- Minimizing cross-entropy minimizes $\mathrm{KL}(\hat q \,\|\, p)$, so the model learns the data distribution and gives calibrated probabilities. Its gradient with respect to the logits is $p - e_y$.
- Text becomes tokens, then integer IDs, then dense learned embeddings, in which concepts tend to be directions; almost-orthogonality lets a model store far more concepts than dimensions (superposition).
- A Transformer alternates communication (attention, mixing tokens) and computation (a per-token MLP holding about two thirds of block parameters). Attention is $\mathrm{softmax}(QK^\top/\sqrt{d})V$, a soft lookup; the $\sqrt{d}$ keeps scores at variance 1 so the softmax does not saturate.
- Attention costs $O(n^2)$ in time and (naively) memory; FlashAttention removes the memory cost but not the compute, and the KV cache becomes the memory bottleneck at long context.
- Multi-head attention splits the same parameters into several independent patterns; heads too small hit a low-rank bottleneck. Attention is order-blind, so positions must be added.
- Pre-norm LayerNorm and residual connections are what make deep stacks trainable: without residuals, a 4-block model stays stuck at the unigram loss.
- A decoder-only model has about $12 L d_{\text{model}}^2$ block parameters plus embeddings. A matrix product costs $2mnp$ FLOPs, so a forward pass costs $2N$ FLOPs per token, the backward $4N$, and training on $D$ tokens about $6ND$.
- The causal mask makes parallel training equal to next-token prediction (without it the model copies the answer, reaches a loss of 0.02 and generates garbage). Generation is then sequential, made cheaper by a KV cache, and shaped by temperature, top-$k$ and top-$p$.
- Code is cheap now; specifying, verifying and understanding are the scarce skills, and they rest on mathematics like the arguments above.

## Self-check questions

1. **Model A has perplexity 12 and model B 20 on the same validation text. Which is better?** We cannot say unless they share a tokenizer. Compare bits per byte: $\mathcal{L}_{\text{token}}/\ln 2 \times N_{\text{tokens}}/N_{\text{bytes}}$.
2. **What is the loss of a uniform model on the 91-character Molière vocabulary, and why?** $\log 91 \approx 4.51$ nats, the cross-entropy of the uniform distribution. The lab models start close to it (4.5 to 4.7), except the bigram table, which starts at 5.1.
3. **Estimate the compute to train GPT-2 small (124M weights) on 10B tokens.** $6ND \approx 6 \times 1.24 \times 10^8 \times 10^{10} \approx 7.4 \times 10^{18}$ FLOPs: $2N$ per token forward, $4N$ backward. At $4 \times 10^{14}$ FLOP/s that is about 5 hours on one H100.
4. **Derive why attention scores are divided by $\sqrt{d}$.** For independent $q_i, k_i$ with mean 0 and variance 1, $\mathrm{Var}(q \cdot k) = d$, so scores have size $\sqrt{d}$; large scores saturate the softmax and kill its gradient. Dividing by $\sqrt{d}$ restores variance 1.
5. **Why is squared error a bad loss for a softmax classifier?** Its gradient goes through the softmax Jacobian $\mathrm{diag}(p) - pp^\top$, which vanishes when the model is confidently wrong. Cross-entropy's gradient $p - e_y$ does not.
6. **How many parameters do the blocks of GPT-2 small have, by the rule of thumb?** $12 L d^2 = 12 \cdot 12 \cdot 768^2 \approx 85$M; the total of 124M includes about 39M of embeddings.
7. **Why does multi-head attention help if it has the same parameters as one big head?** Each head gives an independent attention distribution, so a token can gather several unrelated pieces of information at once. Too many heads make each head's score matrix too low-rank.
8. **What do temperature $\to 0$ and top-$k = 50$ on a 91-symbol vocabulary do?** The first is greedy decoding; the second is essentially the same as plain sampling, since the top 50 characters carry almost all the mass.

## Further reading

Cited in the lecture materials:

- Shannon, "A Mathematical Theory of Communication", 1948 (https://doi.org/10.1002/j.1538-7305.1948.tb01338.x), and "Prediction and Entropy of Printed English", 1951 (https://doi.org/10.1002/j.1538-7305.1951.tb01366.x).
- Bengio et al., "A Neural Probabilistic Language Model", JMLR 2003. https://www.jmlr.org/papers/v3/bengio03a.html
- Mikolov et al., "Efficient Estimation of Word Representations in Vector Space" (word2vec), 2013. https://arxiv.org/abs/1301.3781
- Vaswani et al., "Attention Is All You Need", 2017. https://arxiv.org/abs/1706.03762
- He et al., "Deep Residual Learning for Image Recognition", 2016. https://arxiv.org/abs/1512.03385
- Radford et al., GPT-2 ("Language Models are Unsupervised Multitask Learners"), OpenAI, 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Elhage et al., "A Mathematical Framework for Transformer Circuits", 2021. https://transformer-circuits.pub/2021/framework/index.html
- Elhage et al., "Toy Models of Superposition", 2022. https://arxiv.org/abs/2209.10652
- Templeton et al., "Scaling Monosemanticity", 2024. https://transformer-circuits.pub/2024/scaling-monosemanticity/
- Olsson et al., "In-context Learning and Induction Heads", 2022. https://arxiv.org/abs/2209.11895
- Ethayarajh, "How Contextual are Contextualized Word Representations?", 2019. https://arxiv.org/abs/1909.00512
- Petrov et al., "Language Model Tokenizers Introduce Unfairness Between Languages", 2023. https://arxiv.org/abs/2305.15425
- Tao et al., "Scaling Laws with Vocabulary", 2024. https://arxiv.org/abs/2407.13623
- Wijmans et al., "Cut Your Losses in Large-Vocabulary Language Models", 2024. https://arxiv.org/abs/2411.09009
- Dao et al., "FlashAttention", 2022. https://arxiv.org/abs/2205.14135
- Bhojanapalli et al., "Low-Rank Bottleneck in Multi-head Attention Models", 2020. https://arxiv.org/abs/2002.07028
- Voita et al., "Analyzing Multi-Head Self-Attention", 2019. https://arxiv.org/abs/1905.09418
- Michel et al., "Are Sixteen Heads Really Better than One?", 2019. https://arxiv.org/abs/1905.10650
- Haviv et al., "Transformer Language Models without Positional Encodings Still Learn Positional Information", 2022. https://arxiv.org/abs/2203.16634
- Chen et al., "Extending Context Window of Large Language Models via Positional Interpolation", 2023. https://arxiv.org/abs/2306.15595
- Peng et al., "YaRN: Efficient Context Window Extension of Large Language Models", 2023. https://arxiv.org/abs/2309.00071
- Liu et al., "Lost in the Middle", 2023. https://arxiv.org/abs/2307.03172
- Kaplan et al., "Scaling Laws for Neural Language Models", 2020. https://arxiv.org/abs/2001.08361
- Holtzman et al., "The Curious Case of Neural Text Degeneration" (top-p), 2020. https://arxiv.org/abs/1904.09751
- Zhang and Sennrich, "Root Mean Square Layer Normalization", 2019 (slides only). https://arxiv.org/abs/1910.07467
- Karpathy, llm.c (GPT-2 reproduction cited for the $6ND$ check, slides only). https://github.com/karpathy/llm.c

Used in the "Beyond the course" blocks:

- Hendrycks and Gimpel, "Gaussian Error Linear Units (GELUs)", 2016. https://arxiv.org/abs/1606.08415
- Milakov and Gimelshein, "Online normalizer calculation for softmax", 2018. https://arxiv.org/abs/1805.02867
- Xiong et al., "On Layer Normalization in the Transformer Architecture", 2020. https://arxiv.org/abs/2002.04745
- Liu et al., "Understanding the Difficulty of Training Transformers", 2020. https://arxiv.org/abs/2004.08249
- Pope et al., "Efficiently Scaling Transformer Inference", 2022. https://arxiv.org/abs/2211.05102
- NVIDIA, H100 Tensor Core GPU specifications. https://www.nvidia.com/en-us/data-center/h100/
- Press and Wolf, "Using the Output Embedding to Improve Language Models", 2017. https://arxiv.org/abs/1608.05859
- Nguyen et al., "Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs", 2024. https://arxiv.org/abs/2407.01082
- Vaswani et al., "Attention Is All You Need", 2017, Section 3.5 (sinusoidal encodings). https://arxiv.org/abs/1706.03762
