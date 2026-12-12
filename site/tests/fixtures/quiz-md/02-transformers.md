# Practice quiz: Session 2, Transformers 101 (and Perspectives on generative AI), 40 questions

### Q1. Delegation
Following the rule "delegate what you can verify", which task is the best one to hand to a model?

- A. Writing a proof sketch whose intermediate steps you do not fully follow
- B. Running a single experiment that confirms the result you were hoping for
- C. Writing a function you can check against a reference and tests
- D. Writing code whose correctness criterion exists only in your head

<details><summary>Answer</summary>

**C.** The talk says tasks with an independent check (tests, a reference, a proof assistant, a baseline) can be delegated freely, and the best tasks are hard to produce but cheap to check. A, B and D are exactly the examples it lists as needing care, because nothing outside your head verifies them. (Part 0)
</details>

### Q2. Failure modes of generated work
You ask a model "why does my method beat the baseline?" and it gives three convincing reasons, although your method does not actually beat the baseline. Which failure mode from the talk is this?

- A. Agreeable: the model builds on a false premise contained in the question
- B. Overconfident: nothing signals which part of the answer is uncertain
- C. Plausible but wrong: the code runs and the plot looks fine
- D. Subtly wrong: a leakage or off-by-one error hidden in the analysis

<details><summary>Answer</summary>

**A.** The talk uses this exact situation to define the agreeable failure: the model accepts the premise and produces reasons whether or not it holds. Overconfidence (B) describes how answers are delivered, not accepting a wrong premise, and D and C are about hidden bugs in code or proofs. (Part 0)
</details>

### Q3. Baseline loss
A character-level model over a vocabulary of 91 symbols starts with nearly flat logits. What validation loss (natural log) should you expect at step 0?

- A. About 0.011 nats, which is 1/91
- B. About 0.69 nats, which is log 2
- C. About 91 nats, one per symbol
- D. About 4.51 nats, which is log 91

<details><summary>Answer</summary>

**D.** A uniform distribution gives every token probability $1/V$, so the cross-entropy is $-\log(1/V) = \log V = \log 91 \approx 4.511$, the baseline every model must beat. 1/91 is the probability, not the loss, and log 2 would be a binary problem. (Section 1, Lab)
</details>

### Q4. From loss to perplexity
A model has an average cross-entropy of 3.8 nats per token on a text. What is its perplexity?

- A. About 45
- B. About 14
- C. About 0.022
- D. About 3.8

<details><summary>Answer</summary>

**A.** Perplexity is the exponential of the average loss, $e^{3.8} \approx 45$ (the GPT-2 "capital of France" example). 14 is $2^{3.8}$, which would be right only if the loss were in bits, and 0.022 is $e^{-3.8}$. (Section 1, Perplexity)
</details>

### Q5. Comparing perplexities across tokenizers
On the same English text, model A (BPE vocabulary, about 4 characters per token) has perplexity 20 and model B (character-level) has perplexity 4. Which statement is correct?

- A. A is better, because larger vocabularies always give lower loss per token
- B. The two cannot be compared by any tokenizer-independent measure
- C. B is better, since a lower perplexity always means a better model
- D. A is better: about 1.1 bits per character against 2 for B

<details><summary>Answer</summary>

**D.** Perplexity is per token, so convert to bits per character: $\ln 20 \approx 3$ nats per token, divided by $4 \ln 2$, gives about 1.1 bits per character, while D is at $\log_2 4 = 2$. B is wrong because bits per byte is exactly that measure, and A gets the direction wrong (larger tokens carry more information, so the per-token loss is higher). (Section 1, Interview: comparing perplexities)
</details>

### Q6. What perplexity measures
Which statement about perplexity is correct?

- A. It is the arithmetic mean of $1/p$ over the tokens of the text
- B. Post-training usually lowers perplexity on web text while improving tasks
- C. A uniform model over $V$ tokens has perplexity $\log V$
- D. It is the inverse geometric mean of the token probabilities

<details><summary>Answer</summary>

**D.** $\exp(-\frac{1}{N}\sum \log p_t) = (\prod p_t)^{-1/N}$, the inverse geometric mean. A uniform model has perplexity $V$ (its loss is $\log V$, which is C's mix-up), and the course says post-training usually raises perplexity on web text while making the model better at tasks. (Section 1, Perplexity)
</details>

### Q7. Evaluation context
The same model and tokenizer are evaluated on the same validation text, once by cutting it into independent 512-token chunks and once with a long sliding window. What should you expect?

- A. The chunked evaluation gives a lower perplexity, because it matches the training sequence length
- B. The chunked evaluation gives a higher perplexity, since early tokens lack context
- C. The chunked evaluation gives a lower perplexity, because short contexts are easier to model
- D. Both give the same perplexity, since it depends only on the model and the tokenizer

<details><summary>Answer</summary>

**B.** Tokens at the start of each chunk lose their preceding context, so they are predicted worse and the perplexity rises. This is why the course says perplexities are comparable only with the same context, which rules out D. (Section 1, Interview: comparing perplexities)
</details>

### Q8. The floor of perplexity
Shannon estimated the entropy of English at 0.6 to 1.3 bits per character. Why does this matter for language models?

- A. It is the KL divergence between a trained model and English text
- B. It is a lower bound on the loss, the irreducible term in scaling laws
- C. It is the loss reached by GPT-2 on English web text
- D. It is the cross-entropy of a uniform model over English characters

<details><summary>Answer</summary>

**B.** The lowest possible perplexity is the exponential of the entropy rate of the text itself, so no model can go below it, and it appears as the irreducible term of scaling laws. A uniform model over about 100 characters would be at about 6.6 bits, far above, and the KL is what training drives to zero, not the entropy. (Section 1, Interview: comparing perplexities)
</details>

### Q9. Vocabulary too small
You replace a 50k-token BPE vocabulary by a byte-level vocabulary of 256 symbols, keeping everything else equal. Which consequence does the course point to?

- A. Sequences get about four times longer, so a context window holds less text
- B. Many more tokens become rare and under-trained, which produces glitch tokens
- C. The per-token perplexity rises because each token now carries more information
- D. The embedding and output matrices grow, so most parameters end up in the vocabulary layers

<details><summary>Answer</summary>

**A.** A small vocabulary means longer sequences (ByT5 is about four times longer), less text per window, more generation steps and layers spent reassembling words. D and B are the problems of a vocabulary that is too large, and C has the direction reversed: shorter tokens carry less information and get a lower per-token loss. (Section 2, Interview: choosing the vocabulary size)
</details>

### Q10. Counting letters
Why do language models struggle to count the letters in "strawberry"?

- A. The softmax saturates when the same letter is repeated several times
- B. Learned positional embeddings are not defined inside a single word
- C. The model sees the word as one or two tokens, never as individual letters
- D. Attention cannot count beyond the dimension of a single head

<details><summary>Answer</summary>

**C.** The course gives this as a failure caused by how tokens are cut: the letters are not in the input, so the model would have to have memorized the spelling of the token. The other options invent mechanisms that the lecture never mentions. (Section 2, Interview: choosing the vocabulary size)
</details>

### Q11. Why the single head is worse than the MLP
In the lab, a single causal attention head (276,059 parameters) reaches validation loss 2.214, worse than the window MLP (47,547 parameters, 1.638). What is the course's explanation?

- A. Its outputs are averages of values plus a linear map, with nothing non-linear
- B. It has no positional information, so it cannot tell the order of characters
- C. The head has too few parameters to model the spelling of French words
- D. Its head dimension is too small, and raising it to 256 closes the gap

<details><summary>Answer</summary>

**A.** A single head can choose where to look but does nothing non-linear with what it reads, which is why attention needs an MLP next to it. It has more parameters than the MLP (C), the head-dimension experiment (16, 64, 256) shows no difference (D), and it does have a learned positional embedding (B). (Section 5, Lab: a single attention head)
</details>

### Q12. Embedding versus Linear
Which statement about `nn.Embedding(V, d)` and `nn.Linear(V, d, bias=False)` is correct?

- A. Same result, but the lookup skips the one-hot and updates only rows in the batch
- B. Embedding rows are fixed at initialization, while linear-layer weights are trained
- C. Same result, and both cost about $2Vd$ FLOPs per token since each is a matrix product
- D. The embedding computes a non-linear map, while the linear layer computes a linear one

<details><summary>Answer</summary>

**A.** Row $i$ of the embedding equals the linear layer applied to the one-hot of $i$ (with the matrix transposed), but the lookup is a memory access that never builds the one-hot, costs no FLOPs, and gives gradients only to the rows used. C is wrong on the cost, and the rows are trained parameters (B). (Section 4, MLP language model; Section 3)
</details>

### Q13. Superposition
Why can a 768-dimensional embedding space hold far more than 768 concepts?

- A. Exponentially many directions are almost orthogonal, and sparse features tolerate the overlap
- B. Each of the 768 neurons stores one concept per layer, and the layers multiply the capacity
- C. Random unit vectors in high dimension have a cosine of exactly zero, so all are orthogonal
- D. Each coordinate is a floating-point number, so it can encode many bits of information

<details><summary>Answer</summary>

**A.** Only 768 directions are exactly orthogonal, but about $e^{d\varepsilon^2/4}$ are $\varepsilon$-orthogonal, and sparse features let a model store many of them with small interference (superposition). C overstates the fact: the cosine has mean 0 but standard deviation $1/\sqrt d$, not zero. B describes monosemantic neurons, which superposition contradicts. (Section 3, Interview: how many concepts fit in 768 dimensions?)
</details>

### Q14. Random cosines
For two independent random unit vectors in $\mathbb{R}^{768}$, what is the typical size (standard deviation) of their cosine?

- A. About 0.15
- B. About 0.0013
- C. About 0.036
- D. About 0.5

<details><summary>Answer</summary>

**C.** The cosine has mean 0 and standard deviation $1/\sqrt d = 1/\sqrt{768} \approx 0.036$. B is $1/d$, the variance confused with the standard deviation. This concentration is what makes almost-orthogonal directions so abundant. (Section 3, Interview)
</details>

### Q15. Anisotropy
In trained embeddings, even unrelated tokens have clearly positive cosine similarities. What does the course say about this?

- A. Weight tying forces embeddings to be positive, so the output head must be untied
- B. It is caused by superposition, and sparse autoencoders are needed to remove it
- C. Embeddings are not normalized, so dividing each vector by its norm fixes it
- D. Embeddings occupy a narrow cone, and subtracting the mean vector mostly fixes it

<details><summary>Answer</summary>

**D.** Trained embeddings are anisotropic, concentrated in a narrow cone (Ethayarajh, 2019), and subtracting the mean vector removes most of it, which matters for retrieval. C cannot help because cosine similarity already divides by the norms. (Section 3, Interview)
</details>

### Q16. Softmax and shifts
What happens to the softmax output if you add 5 to every logit?

- A. Nothing changes, because only differences between logits matter
- B. The distribution becomes sharper, concentrating on the top token
- C. The distribution becomes flatter, closer to uniform
- D. Every probability is multiplied by $e^5$ before clipping to 1

<details><summary>Answer</summary>

**A.** The factor $e^5$ appears in the numerator and the denominator and cancels, so the softmax is invariant to adding a constant. Sharpening or flattening comes from multiplying the logits, which is what temperature does (B, C). (Section 4, softmax)
</details>

### Q17. What cross-entropy learns
After a given context, the training data continues with "a" 70% of the time and "b" 30% of the time. What does minimizing the cross-entropy push the model to predict?

- A. All the mass on "a", since it is the most frequent continuation
- B. $p(a) = p(b) = 0.5$, to hedge between the two outcomes
- C. $p(a) = 0.7$ and $p(b) = 0.3$, the empirical distribution
- D. A loss of zero once the model is trained long enough

<details><summary>Answer</summary>

**C.** The entropy term is fixed by the data and the KL is zero only when $p = \hat q$, so the model learns the distribution, not a single answer. Putting all mass on "a" (A) gives infinite loss on the 30% of "b" cases, and the minimum loss is $H(\hat q) > 0$, not zero (D). (Section 4, The loss: cross-entropy)
</details>

### Q18. Gradient of the cross-entropy
A model outputs probabilities $p = (0.7, 0.2, 0.1)$ over three tokens and the true token is the second one. What is the gradient of the cross-entropy with respect to the logits?

- A. $(0.7, -0.8, 0.1)$
- B. $(0, -0.8, 0)$
- C. $(0.7, 0.2, -0.9)$
- D. $(-0.7, 0.8, -0.1)$

<details><summary>Answer</summary>

**A.** The gradient is $p - e_y = (0.7, 0.2 - 1, 0.1)$, "prediction minus target", whose entries sum to zero. D has the opposite sign (it is the descent direction), C subtracts the one-hot at the wrong position, and B forgets the other tokens. (Section 4, Interview: the gradient of the cross-entropy)
</details>

### Q19. Squared error on a softmax
Why is the squared error $\|p - e_y\|^2$ a poor training loss for a softmax output?

- A. It overflows in float16 unless the log-sum-exp trick is applied to the logits
- B. Its gradients are much larger than those of cross-entropy, so training explodes
- C. It is not differentiable at the point where the prediction equals the target
- D. A softmax saturated on a wrong token has a near-zero Jacobian

<details><summary>Answer</summary>

**D.** The gradient is $2J(p - e_y)$ with $J = \mathrm{diag}(p) - pp^\top$, and $J \approx 0$ when $p \approx e_k$ for a wrong $k$, so a confidently wrong model barely learns. With cross-entropy the log cancels the exponential and $J$ disappears. B has the problem backwards. (Section 4, Interview)
</details>

### Q20. A classic bug
Someone applies `softmax` to the logits and then passes the result to `F.cross_entropy`. What happens?

- A. The loss is NaN at the first step due to overflow
- B. PyTorch raises an error, since the inputs do not sum to one
- C. Nothing, because cross-entropy is invariant to a softmax
- D. The model trains, but on the wrong loss

<details><summary>Answer</summary>

**D.** `F.cross_entropy` expects raw logits and applies log-softmax internally, so a second softmax silently changes the loss without crashing. This is exactly the kind of "does not crash" error Part 0 warns about. (Section 4, Interview)
</details>

### Q21. FLOPs of a matrix product
How many FLOPs does the product of a $64 \times 128$ matrix by a $128 \times 256$ matrix take, with the course's convention?

- A. About 8.4 million
- B. About 6.3 million
- C. About 4.2 million
- D. About 2.1 million

<details><summary>Answer</summary>

**C.** The convention is $2mnp$: $2 \cdot 64 \cdot 128 \cdot 256 \approx 4.19 \times 10^6$, one multiplication and one addition per term of each of the $mp$ dot products. D forgets the factor 2, and B applies the 6 of a full training step. (Section 4, FLOPs)
</details>

### Q22. Why backward costs twice forward
Why does the backward pass through a linear layer $Y = XW$ cost about twice the forward pass?

- A. Each weight needs both a gradient and an optimizer update, which doubles the work
- B. It needs two products, $\nabla_Y W^\top$ and $X^\top \nabla_Y$, each as large as the forward
- C. Backpropagation must recompute the forward pass once before differentiating
- D. The chain rule needs second derivatives of the activation functions at every layer

<details><summary>Answer</summary>

**B.** Each of the two products involves the same three dimensions as the forward product, so each costs $2mnp$, for $4N$ per token against $2N$ forward. Recomputing the forward (C) happens only with activation checkpointing and is extra, and the optimizer update (A) is negligible. (Section 4, FLOPs, Backward pass)
</details>

### Q23. Pretraining compute
Using the $6ND$ rule, how much compute does it take to train a 7B-parameter model on 2 trillion tokens?

- A. About $1.4 \times 10^{22}$ FLOPs
- B. About $8.4 \times 10^{22}$ FLOPs
- C. About $8.4 \times 10^{21}$ FLOPs
- D. About $2.8 \times 10^{22}$ FLOPs

<details><summary>Answer</summary>

**B.** $6 \times 7 \times 10^9 \times 2 \times 10^{12} = 8.4 \times 10^{22}$. D counts only the forward pass ($2ND$), A is $ND$, and C is off by a factor of 10. (Section 7, Compute: the $6ND$ rule)
</details>

### Q24. Depth versus width
In the lab, two models with about 0.4M parameters are trained for 2,000 steps: 8 blocks of width 64 and 2 blocks of width 128. What happens and why?

- A. Both reach the same loss, since loss depends only on the parameter count
- B. The deep model wins, since depth lets layers compose operations
- C. The wide model wins, since wider attention heads carry more information
- D. The deep model fails to train because it would need a learning-rate warm-up

<details><summary>Answer</summary>

**B.** The deep model reaches a clearly lower validation loss (about 1.52 against 1.65), because depth lets an attention layer use what a previous layer computed, as induction heads do, though it takes about twice as long. A misreads Kaplan et al.: the loss depends mostly on parameter count only within a wide range of shapes, and 2 blocks is outside it. (Section 7, Lab: MiniGPT, Experiment: depth versus width)
</details>

### Q25. Size of unscaled scores
Queries and keys have independent entries of mean 0 and variance 1, with $d_k = 64$. What is the typical size (standard deviation) of the unscaled score $q \cdot k$?

- A. 8
- B. 64
- C. 0.125
- D. 1

<details><summary>Answer</summary>

**A.** $\mathrm{Var}(q \cdot k) = \sum_i \mathrm{Var}(q_i k_i) = d_k = 64$, so the standard deviation is $\sqrt{64} = 8$. B confuses variance and standard deviation, and 1 is the size after dividing by $\sqrt{d_k}$. (Section 5, Why scale)
</details>

### Q26. Forgetting the scaling
A generated multi-head attention forgets the $1/\sqrt{d_{\text{head}}}$ factor. It trains well with head dimension 16 but slowly and unstably with 128. Why?

- A. The scores shrink towards zero, so attention becomes uniform over the past
- B. The number of parameters grows with the head dimension, so the model overfits
- C. Without the factor the attention matrix is no longer lower-triangular
- D. Large scores make the softmax nearly one-hot, so its gradients almost vanish

<details><summary>Answer</summary>

**D.** Scores have size about $\sqrt{d_{\text{head}}}$ (about 4 at 16, about 11 at 128), so at 128 the softmax saturates and its Jacobian is nearly zero. The fix is to check the std of the pre-softmax scores and the entropy of the attention rows. A has it backwards: unscaled scores grow. (Section 5, Interview: spotting a bug from the mathematics)
</details>

### Q27. What attention returns
In self-attention, what is the output $z_i$ for token $i$?

- A. A weighted average of the key vectors, with weights from $q_i \cdot k_j$
- B. A weighted average of the values, with weights from $q_i \cdot k_j$
- C. A weighted sum of the queries of all tokens, with weights from $k_i \cdot v_j$
- D. The value of the single key that best matches the query, as in a database

<details><summary>Answer</summary>

**B.** $z_i = \sum_j \mathrm{softmax}(\alpha)_{i,j} v_j$: keys decide the weights and values are what gets averaged. D describes an exact database lookup, which attention softens into a weighted average over all keys. (Section 5, The mechanism)
</details>

### Q28. Removing the causal mask
In the lab, the causal mask is removed from the single-head model. Training and validation losses fall to about 0.02, but the generated text is garbage. Why?

- A. The learning rate becomes too high once the mask no longer limits attention
- B. The model overfits and memorizes the training set character by character
- C. Each position can see the next character and learns to copy it
- D. Removing the mask also removes the positional embeddings from the model

<details><summary>Answer</summary>

**C.** Without the mask, position $t$ attends to $t+1$, which is the target, so copying gives near-zero loss. At generation the next character does not exist yet, so there is nothing to copy. Memorization (B) would not give a low validation loss on unseen text. (Section 5, Experiment: removing the causal mask; Section 7)
</details>

### Q29. When attention dominates
Per block, the course counts about $2n^2 d_{\text{model}}$ FLOPs for the attention scores and weighted sums, and $12\, n\, d_{\text{model}}^2$ for the projections and MLP. For $d_{\text{model}} = 4{,}096$, beyond which context length does attention dominate?

- A. About 700 tokens
- B. About 100,000 tokens
- C. About 25,000 tokens
- D. About 4,000 tokens

<details><summary>Answer</summary>

**C.** The two terms are equal when $2n^2 d = 12 n d^2$, that is $n = 6d \approx 24{,}600$. D takes the crossover at $n = d$, forgetting the constants. Below this length the weight products dominate. (Section 5, Complexity)
</details>

### Q30. FlashAttention
What does FlashAttention change compared with a naive attention implementation?

- A. It removes the need for a KV cache during autoregressive generation
- B. Memory becomes linear in $n$ and the output stays exact, but compute stays quadratic
- C. Memory becomes linear in $n$, at the price of an approximate attention output
- D. Compute becomes linear in $n$ because the softmax is approximated block by block

<details><summary>Answer</summary>

**B.** It processes keys block by block with a running maximum and sum, so the $n \times n$ matrix never exists. It is exact and faster because it moves less data, but compute stays $O(n^2)$, which rules out D and C. The KV cache is a separate issue (A). (Section 5, Interview: from 4k to 128k tokens)
</details>

### Q31. KV cache size
A 7B model has $L = 32$ layers, $d_{\text{model}} = 4{,}096$ and standard multi-head attention (no key-value sharing). How much memory does the KV cache of one 128k-token sequence take in bfloat16?

- A. About 0.5 GB
- B. About 64 GB
- C. About 4 GB
- D. About 16 GB

<details><summary>Answer</summary>

**B.** Per token the cache holds $2 \times L \times d_{\text{model}} = 262{,}144$ numbers, 0.5 MB at 2 bytes each, so about 64 GB for 131,072 tokens, more than four times the weights. 16 GB is what grouped-query attention with 8 KV heads for 32 query heads would give, and 0.5 is the per-token figure in MB. (Section 5, Interview: from 4k to 128k tokens)
</details>

### Q32. Multi-head attention
Compared with one attention head of dimension $d_{\text{model}}$, what does using $h$ heads of dimension $d_{\text{model}}/h$ change?

- A. Same parameters, but $h$ independent attention patterns per token
- B. It multiplies the number of attention parameters by $h$
- C. It gives each head a higher-rank score matrix than the single head
- D. It divides the size of the KV cache by $h$

<details><summary>Answer</summary>

**A.** Multi-head attention splits the same parameters into independent patterns, so a token can gather unrelated pieces of information at once. The KV cache stays the same size (D is what multi-query and grouped-query attention do), and each head's score matrix has rank at most $d_{\text{model}}/h$, lower, not higher. (Section 5, Multi-head attention)
</details>

### Q33. Too many heads
In the extreme case $h = d_{\text{model}}$, queries and keys of each head are scalars $a_i$ and $b_j$. What can such a head still do?

- A. It reduces to a previous-token head, attending only to position $i-1$
- B. It still expresses any attention pattern, since the softmax is non-linear
- C. It attends uniformly to the past, since all scores become equal
- D. It can only favor keys with large (or small) $b_j$, whatever the query

<details><summary>Answer</summary>

**D.** The score $a_i b_j$ is monotone in $b_j$ for a fixed $i$, so the softmax ranks keys the same way for every query (up to the sign of $a_i$) and the head cannot express "find the token that matches me". This is the low-rank bottleneck pushed to the extreme, which is why heads have dimension 64 or 128 in practice. (Section 5, Interview: why several heads?)
</details>

### Q34. Attention and order
Without positional embeddings and without a causal mask, what happens to the outputs of self-attention if you permute the input tokens?

- A. All outputs change in an unpredictable way
- B. The outputs are permuted in the same way
- C. Every output stays exactly the same at every position
- D. Only the queries are permuted, while keys and values stay fixed

<details><summary>Answer</summary>

**B.** Each output is a sum over the other tokens and a sum does not depend on order, so self-attention is permutation-equivariant: "the dog chased the cat" and "the cat chased the dog" give the same representation at a final token. C describes invariance, which is a different property. (Section 5, Positional embeddings)
</details>

### Q35. LayerNorm
Why do Transformers use LayerNorm rather than BatchNorm?

- A. It subtracts the mean over positions, which removes positional noise
- B. It has no learned parameters, so it cannot interfere with training
- C. It normalizes each token over its own features, so examples never interact
- D. It normalizes across the batch, which gives more stable statistics

<details><summary>Answer</summary>

**C.** LayerNorm uses the mean and variance of the $d_{\text{model}}$ entries of one token vector, so it behaves the same for any sequence length, while BatchNorm couples examples and breaks on variable-length sequences. It does have learned parameters $\gamma$ and $\beta$ (B). (Section 6, Why normalize)
</details>

### Q36. RMSNorm
How does RMSNorm differ from LayerNorm, and why is it faster?

- A. It keeps both steps but saves many FLOPs compared with the matrix products
- B. It drops the mean and $\beta$, and normalization is limited by memory bandwidth
- C. It drops the rescaling and keeps only the mean subtraction, which saves a division
- D. It normalizes over the batch instead of the features, which parallelizes better

<details><summary>Answer</summary>

**B.** RMSNorm divides by the root mean square and multiplies by $\gamma$, since the re-scaling is what matters for stability. A normalization costs few FLOPs but reads and writes the whole activation tensor, so its time is set by memory bandwidth, and dropping the mean and bias speeds it up. A gives the wrong reason. (Section 6, RMSNorm)
</details>

### Q37. Ablating residuals
In the lab, a 4-block model without residual connections gets stuck at a validation loss of 3.18 while the version with residuals reaches 1.42. What does 3.18 correspond to?

- A. The bigram loss, since the model can only use the previous character
- B. An overfitting model, whose training loss is much lower than 3.18
- C. The uniform baseline $\log 91$, since the model learns nothing at all
- D. A model that only knows character frequencies (a unigram model)

<details><summary>Answer</summary>

**D.** Without residuals the signal and gradient must pass through every sub-layer and the token and position information is lost, so the model only learns the unigram frequencies. The uniform baseline is 4.51 and the bigram 2.725, so C and A do not match the number. (Section 6, Experiment: ablating the residual connections)
</details>

### Q38. Parameter count
Using the course's rule of thumb, how many parameters do the blocks of a decoder with $L = 24$ layers and $d_{\text{model}} = 1{,}024$ have (embeddings excluded)?

- A. About 101M
- B. About 201M
- C. About 13M
- D. About 302M

<details><summary>Answer</summary>

**D.** $12 L d_{\text{model}}^2 = 12 \times 24 \times 1{,}048{,}576 \approx 302$M: $4d^2$ for attention plus $8d^2$ for the MLP per block. A counts only attention and B only the MLPs, and C forgets the factor $L$. (Section 7, Counting parameters)
</details>

### Q39. Top-p sampling
What is the advantage of top-$p$ (nucleus) sampling over top-$k$?

- A. It is deterministic, which avoids the repetition loops of plain sampling
- B. It keeps every token whose probability is at least a fraction of the top one
- C. The number of kept tokens adapts to how peaked the distribution is
- D. It sharpens the distribution like a low temperature without cutting any token

<details><summary>Answer</summary>

**C.** Top-$p$ keeps the smallest set whose cumulative probability exceeds $p$, so its size follows the shape of the distribution, which Holtzman et al. showed works better than a fixed $k$. B describes min-$p$, and greedy decoding is the deterministic one that loops (A). (Section 7, Sampling knobs)
</details>

### Q40. Memory for fine-tuning
The course's rule of thumb says full fine-tuning with Adam needs about 4 times the memory of the weights. Roughly how much is that for a 7B model whose weights are in BF16?

- A. About 28 GB
- B. About 3.5 GB
- C. About 56 GB
- D. About 14 GB

<details><summary>Answer</summary>

**C.** The weights take $7 \times 10^9 \times 2$ bytes $= 14$ GB, and full fine-tuning needs about 4 times the weights because Adam also stores gradients and two optimizer states, so about 56 GB. 14 GB is the weights alone, 28 GB counts only one extra copy (the gradients), and 3.5 GB is the weights in INT4. (Section 8, Memory)
</details>

Correct letters: A 10, B 10, C 10, D 10.
