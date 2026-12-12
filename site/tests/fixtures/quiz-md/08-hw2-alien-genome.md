# Practice quiz: HW2, The Alien Genome (setup, methods and interpretation), 44 questions

These questions test the design of the homework and the reasoning behind its experiments. They use generic or toy numbers on purpose and never state what the genome actually contains.

### Q1. Finding the codon length
`find_codon_length` may rely on the fact that the codons in use are at most a tenth of all the strings of their length that the alphabet allows. Why does this property make the true length $L$ detectable?

- A. With the true length, each letter appears equally often at every offset inside a chunk, while wrong lengths break this balance.
- B. With the true length, no aligned chunk repeats inside a line, while wrong lengths produce repeated chunks.
- C. With the true length, all aligned chunks occur with the same frequency, while wrong lengths give skewed counts.
- D. With the true length, aligned chunks take few distinct values, while wrong lengths straddle codon boundaries and give many more.

<details><summary>Answer</summary>

**D.** If you cut lines at multiples of the true $L$, every chunk is a real codon, and there are at most a tenth of the $5^L$ possible strings. With a wrong length the chunks straddle codon boundaries, combining pieces of different codons, so many more distinct strings show up. Nothing in the statement says codons are equally frequent (C) or never repeat (B, they repeat constantly). (Statement, Part 1)
</details>

### Q2. A tempting but wrong criterion
A student scores every candidate length $\ell$ from 1 to 10 by the ratio (number of distinct aligned chunks of length $\ell$) / $5^\ell$ and returns the $\ell$ with the smallest ratio. What goes wrong?

- A. It tends to return a long $\ell$, since $5^\ell$ grows much faster than the number of distinct chunks.
- B. Nothing: the ratio is minimal exactly at the true codon length.
- C. It returns $\ell = 1$, because all five letters are used and short chunks are always the most repetitive.
- D. It fails only when the corpus is too small to contain every codon of the genome at least once.

<details><summary>Answer</summary>

**A.** At a multiple $2L$ the chunks are pairs of codons, so their share of $5^{2L}$ is about the square of the share at $L$, and once $5^\ell$ exceeds the number of chunks in the corpus any $\ell$ looks sparse, so the argmin drifts to long candidates instead of $L$. A criterion has to account for this instead of just minimizing the ratio. At $\ell = 1$ the ratio is 1, the largest possible value, so C is backwards. (Statement, Part 1 and the docstring of `find_codon_length`)
</details>

### Q3. BPE on the genome
You train a BPE tokenizer on the raw letters of the genome, where codons are written without separators. Why can it fail to recover the codons?

- A. BPE needs a byte-level base vocabulary of 256 symbols and cannot start from a five-letter alphabet.
- B. BPE merges the most frequent adjacent pair anywhere, including pairs that straddle two codons.
- C. BPE always stops at tokens of two letters, while codons may be longer than that.
- D. BPE cannot give a single token to a string that appears in many different contexts.

<details><summary>Answer</summary>

**B.** BPE counts adjacent pairs and merges the most frequent one, with no notion of where words end. In text, real tokenizers pre-split on spaces and punctuation so that merges like "a c" never form, but the genome has no separator to split on. BPE can start from any base set (A) and merges build on merges to make long tokens (C is false). (Session 1, §5.3 and §5.4; statement, Part 1)
</details>

### Q4. BPE versus Unigram
How do the two tokenizer algorithms mentioned in Part 1 build their vocabulary?

- A. BPE adds merges of the most frequent pair, while Unigram prunes a large candidate set by likelihood.
- B. BPE starts from a large set of candidate substrings and prunes it, while Unigram starts from characters and merges them.
- C. Both merge frequent pairs, and Unigram only differs by its stopping criterion.
- D. BPE merges the pair with the highest score $\mathrm{freq}(ab)/(\mathrm{freq}(a)\,\mathrm{freq}(b))$, while Unigram merges the most frequent pair.

<details><summary>Answer</summary>

**A.** BPE grows the vocabulary bottom-up by merges, Unigram goes top-down by pruning a big candidate set under a probabilistic model of segmentations. B swaps the two. D describes WordPiece, not BPE. Because they build vocabularies so differently, they need not fail on the genome in the same way, which is the point of the question in Part 1. (the lecture only names Unigram, Session 1, §5.5; the description is in its "Beyond the course" block, included here because Part 1 of the statement asks about it directly)
</details>

### Q5. Why sorted vocabulary ids
`encode` must give each codon the id equal to its index in the alphabetically sorted vocabulary. Why does the statement insist on this?

- A. Alphabetical order guarantees that synonym codons get consecutive ids.
- B. The grader feeds its own ids to your weights, so row $i$ of $E$ and $U$ must mean the same codon.
- C. Sorting the ids makes the embedding matrix better conditioned at initialization and speeds up training.
- D. The cross-entropy needs the target ids to be sorted to compute the loss correctly.

<details><summary>Answer</summary>

**B.** The embedding and unembedding are tables indexed by token id. If your id for a codon differed from the grader's, every row would be read as the wrong codon and the checkpoint would be meaningless. Nothing says synonyms are alphabetically adjacent (A), and the loss does not care about the order of ids (D). (Statement, Part 1 and "Checkpoints")
</details>

### Q6. RMSNorm versus LayerNorm
Compared with LayerNorm, the RMSNorm of the homework:

- A. subtracts the mean of the features but does not divide by any scale.
- B. keeps a gain and a bias but drops the $\epsilon$ in the denominator.
- C. does not subtract the mean and has no bias, only a learned gain of size $d$.
- D. normalizes each feature across the batch rather than each token across its features.

<details><summary>Answer</summary>

**C.** RMSNorm computes $y = x/\sqrt{\mathrm{mean}(x^2) + \epsilon} \odot g$ over the last dimension: rescaling only, no centering and no bias, so $d$ parameters per norm instead of $2d$. D describes BatchNorm, and the homework keeps $\epsilon = 10^{-5}$ (B). (Session 2, §6; statement, Part 2)
</details>

### Q7. RMSNorm by hand
Take $x = (3, -4, 0, 0)$, a gain of all ones, and ignore $\epsilon$. What is $\mathrm{RMSNorm}(x)$?

- A. $(0.6, -0.8, 0, 0)$
- B. $(1.2, -1.6, 0, 0)$
- C. $(0.75, -1, 0, 0)$
- D. $(1.5, -2, 0, 0)$

<details><summary>Answer</summary>

**B.** $\mathrm{mean}(x^2) = (9 + 16 + 0 + 0)/4 = 6.25$, whose square root is 2.5, and $x/2.5 = (1.2, -1.6, 0, 0)$. A divides by the L2 norm 5 (that forgets the $1/d$ inside the mean), C divides by the largest entry and D by $\sqrt{d} = 2$. (Session 2, §6; statement, Part 2)
</details>

### Q8. Heads and RoPE pairs
In the focused configuration, $d = 16$ and $n_{\text{heads}} = 4$. How many RoPE rotation pairs does each head have, and which channels of $Q$ does head 2 (counting from 0) use?

- A. 4 pairs, channels 8 to 11
- B. 8 pairs, channels 8 to 15
- C. 2 pairs, channels 8 to 11
- D. 2 pairs, channels 2, 6, 10 and 14

<details><summary>Answer</summary>

**C.** $d_h = d/n_{\text{heads}} = 4$, head $j$ uses channels $j d_h$ to $(j+1)d_h - 1$, so head 2 uses 8 to 11, and RoPE pairs the channels of a head as $(x_{2m}, x_{2m+1})$ for $m = 0, \ldots, d_h/2 - 1$, which gives 2 pairs. D interleaves heads, which is not the convention of the statement, and B and A count pairs over the full width. (Statement, Part 2)
</details>

### Q9. Why RoPE is relative
Why does RoPE make the attention score between positions $i$ and $j$ depend only on their offset?

- A. RoPE rotates the values, so each output only sees the difference of their angles.
- B. Dividing the scores by $\sqrt{d_h}$ removes their dependence on absolute positions.
- C. Rotations compose, $\langle R_i q, R_j k\rangle = \langle q, R_{j-i} k\rangle$, so absolute angles cancel.
- D. RoPE adds to each embedding a position vector that grows linearly with the position.

<details><summary>Answer</summary>

**C.** Each pair is rotated by an angle proportional to the position, and $R_i^\top R_j = R_{j-i}$, so the score is a function of $j - i$. RoPE is not additive (D) and does not touch the values (A). The $\sqrt{d_h}$ scaling has nothing to do with positions (B). (Session 6, RoPE)
</details>

### Q10. The fastest pair
With $\theta_m = b^{-2m/d_h}$ and $b = 10000$, which RoPE pair rotates fastest with position, and by how much per position?

- A. The first pair ($m = 0$), by 1 radian per position
- B. The last pair, by 1 radian per position
- C. The first pair ($m = 0$), by $2\pi/b$ radians per position
- D. The last pair, by $b$ radians per position

<details><summary>Answer</summary>

**A.** $\theta_0 = b^0 = 1$, so pair 0 turns by $t$ radians at position $t$, a period of about 6 positions. The angles then decrease geometrically with $m$, so the last pair is the slowest, at nearly $1/b$ radians per position. (Statement, Part 2; Session 6, RoPE)
</details>

### Q11. Why not rotate the values
RoPE rotates queries and keys but not values. What would go wrong if the values were rotated as well?

- A. The causal mask would stop working, because rotated values carry information about future positions.
- B. Outputs would depend on absolute positions and would average vectors expressed in differently rotated frames.
- C. Nothing would change, because rotations preserve norms and the output stays the same.
- D. The attention weights of a row would no longer sum to one, so outputs would change scale.

<details><summary>Answer</summary>

**B.** Positions should only decide who attends to whom, which is the role of the scores. Rotating values would make the weighted sum mix vectors rotated by different absolute angles, so the output would depend on absolute position. The weights are computed before the values are used, so D and A are unaffected, and C ignores that a sum of differently rotated vectors is not a rotated sum. (Session 6, RoPE, interview "implementing RoPE")
</details>

### Q12. Reading the window rule
With attention window $w = 3$, which key positions does query position $i = 5$ attend to (positions counted from 0)?

- A. 5, 6 and 7
- B. 3, 4 and 5
- C. 2, 3, 4 and 5
- D. 3 and 4

<details><summary>Answer</summary>

**B.** The rule is $i - w < j \le i$, so $2 < j \le 5$: the position itself and the $w - 1 = 2$ previous ones. C includes one position too many (it uses $\le$ on both sides), A looks at the future, which the causal mask forbids, and D forgets the position itself. (Statement, Part 2)
</details>

### Q13. How far back can a model see
A model has $n_{\text{layers}} = 4$ and the same attention window $w = 3$ in every layer. At most how many previous positions can the output at position $i$ depend on?

- A. 3
- B. 2
- C. 8
- D. 12

<details><summary>Answer</summary>

**C.** Each layer lets a position read $w - 1 = 2$ positions back, and the next layer can read positions that have themselves already read further back, so the reach adds up to $n_{\text{layers}}(w - 1) = 8$. B is the reach of a single layer, and D multiplies by $w$ instead of $w - 1$. This is why cutting the attention of a deep model to $w$ does not limit it to exactly $w$ codons. (Statement, Part 2, questions to think about)
</details>

### Q14. Masking before the softmax
In `causal_attention`, forbidden scores are set to $-\infty$ before the softmax rather than zeroing the weights after it. Why?

- A. Scores of $-\infty$ make the score matrix sparse, so the matrix product is faster.
- B. Zeroing after the softmax would make the attention matrix upper triangular instead of lower triangular.
- C. The $-\infty$ values are needed for the division by $\sqrt{d_h}$ to stay well defined.
- D. Their exponentials become 0 and the softmax renormalizes over allowed positions only.

<details><summary>Answer</summary>

**D.** After a $-\infty$ score the softmax gives weight exactly 0 to that key and the remaining weights are renormalized. Zeroing after the softmax leaves rows that do not sum to one, and the normalizer still contains the scores of forbidden positions, so information from them would leak in. No speed-up comes from it (A). (Session 2, §5, lab "a single attention head")
</details>

### Q15. A run that looks too good
A student forgets the causal mask. Training and validation loss both drop close to zero within a few hundred steps. What is going on?

- A. Each position sees the codon it must predict and copies it, which fails at generation time.
- B. The model has grokked, because the extra information speeds up generalization.
- C. The model has found the law of the genome unusually early thanks to full attention.
- D. Some validation sequences leaked into the training set through the random draws of `get_batch`.

<details><summary>Answer</summary>

**A.** Without the mask, the output at position $t$ can attend to position $t+1$, which is exactly its target, so the loss collapses on any data, validation included. In greedy generation there is no future codon to copy and the output is garbage. The course shows the same failure on Molière, with both losses near 0.02 and nonsense samples. (Session 2, §5, experiment "removing the causal mask")
</details>

### Q16. Counting parameters
Using the architecture of the homework (untied $E$ and $U$, no biases, two RMSNorms per block and a final one), how many parameters has a model with $V = 100$, $d = 64$, $n_{\text{layers}} = 2$, $d_{\text{mlp}} = 256$?

- A. 111,104
- B. 78,656
- C. 105,024
- D. 111,424

<details><summary>Answer</summary>

**D.** Embeddings $2Vd = 12{,}800$. Per block, attention $4d^2 = 16{,}384$, MLP $2 d\, d_{\text{mlp}} = 32{,}768$ and two gains $2d = 128$, so 49,280, times 2 layers gives 98,560. Add the final gain 64: 111,424. C ties the embeddings, B counts only one MLP matrix and A forgets all the norm gains. (Session 3, §0; statement, Part 2)
</details>

### Q17. Where the focused model keeps its parameters
For the focused configuration ($d = 16$, one layer, $d_{\text{mlp}} = 512$), compare the parameters of the MLP and of the attention inside the block.

- A. MLP 8,192 and attention 1,024, so the MLP is 8 times larger
- B. MLP 16,384 and attention 768, so the MLP is about 21 times larger
- C. MLP 16,384 and attention 1,024, so the MLP is 16 times larger
- D. MLP 16,384 and attention 4,096, so the MLP is 4 times larger

<details><summary>Answer</summary>

**C.** The MLP has $W_{\text{up}}$ and $W_{\text{down}}$, $2 \times 16 \times 512 = 16{,}384$. Attention has $W_q, W_k, W_v, W_{\text{out}}$, each $16 \times 16$, so $4 \times 256 = 1{,}024$, whatever the number of heads. D multiplies by the 4 heads, which is the classic mistake (heads split $d$, they do not add parameters), and B forgets $W_{\text{out}}$. (Session 2, §5 "multi-head attention"; Session 3, §0)
</details>

### Q18. Inputs and targets
`data` has shape $(N, T)$. Which description of `get_batch` is right?

- A. `x = rows[:, :-1]` of shape $(B, T-1)$ and `y = rows[:, -1]` of shape $(B,)$
- B. `x = rows[:, :-1]` and `y = rows[:, 1:]`, both $(B, T-1)$, so `y[:, t]` follows `x[:, t]`
- C. `x = rows[:, 1:]` and `y = rows[:, :-1]`, both of shape $(B, T-1)$
- D. `x = rows` and `y` the rows shifted by one with a padding codon, both $(B, T)$

<details><summary>Answer</summary>

**B.** The inputs drop the last codon and the targets drop the first, so every position of the batch gives one next-codon prediction in parallel, made valid by the causal mask. C predicts the previous codon, D needs a padding token the vocabulary does not have, and A keeps only one target per sequence. (Statement, Part 3; Session 2, lab "training loop")
</details>

### Q19. Which predictions are evaluated
Every evaluation in the homework uses `logits[:, 1:]` compared with `y[:, 1:]`, with `logits = model(x)`. Which predictions are these?

- A. The predictions of codons 2 to $T-1$, dropping the prediction of the last codon
- B. The predictions of every codon from the second one to the last
- C. The predictions of codons 3 to $T+1$, including one past the end of each sequence
- D. The predictions of codons 3 to $T$, each made after seeing at least two codons

<details><summary>Answer</summary>

**D.** `logits[:, 0]` is computed from the first codon only and predicts `y[:, 0]`, the second codon. Dropping it leaves the predictions of codons 3 to $T$, each made after seeing at least the first two. B is what `logits` covers without the slice, and C forgets that `y` already stops at the last codon. (Statement, Part 3, "Which predictions are evaluated")
</details>

### Q20. Cross-entropy with huge logits
Logits $(1000, 0, 0)$, target class 0. A naive implementation computes `exp(z) / exp(z).sum()` in float32 and returns NaN. What does a log-sum-exp implementation return?

- A. $\log 3$, since subtracting the max leaves three logits that behave as equal
- B. NaN as well, since logits this large overflow float32 whatever trick is used
- C. About 0, as $-1000 + 1000 + \log(1 + 2e^{-1000})$, with no positive exponent
- D. 1000, since log-sum-exp returns the largest logit and the loss equals it

<details><summary>Answer</summary>

**C.** The loss is $-z_y + \log\sum_j e^{z_j}$, and with $m = \max_j z_j$ one writes $\log\sum_j e^{z_j} = m + \log\sum_j e^{z_j - m}$, where every exponent is at most 0. Here that gives $1000 + \log(1 + 2e^{-1000}) \approx 1000$, so the loss is essentially 0, which is right for a model that is confident and correct. The softmax is invariant to a shift, not to arbitrary changes (A). (Session 2, §4 "the loss: cross-entropy"; statement, Part 3)
</details>

### Q21. Why the max trick is exact
Why may you subtract $m = \max_j z_j$ from all logits without changing the cross-entropy?

- A. $e^{z_i - m}/\sum_j e^{z_j - m} = e^{z_i}/\sum_j e^{z_j}$, because the factor $e^{-m}$ cancels.
- B. It is an approximation that becomes exact only when one logit dominates the others.
- C. The cross-entropy only depends on the ranking of the logits, which a shift preserves.
- D. The largest logit never contributes to the gradient of the loss, so removing it is harmless.

<details><summary>Answer</summary>

**A.** Softmax is invariant to adding the same constant to every logit, so the shift is exact, not an approximation (B). The loss depends on the gaps between logits, not just their ranking (C), and the largest logit does get a gradient, $p_i - \mathbb{1}[i = y]$ (D). (Session 2, §4)
</details>

### Q22. Codon accuracy versus amino acid accuracy
Codons $c_1$ and $c_2$ code amino acid X, $c_3$ codes Y and $c_4$ codes Z. The model predicts the probabilities $(0.30, 0.25, 0.35, 0.10)$ and the target is $c_2$. Is the prediction right at the codon level, and at the amino acid level?

- A. Wrong on codons, right on amino acids
- B. Wrong at both levels
- C. Right at both levels
- D. Right on codons, wrong on amino acids

<details><summary>Answer</summary>

**A.** The most probable codon is $c_3$, so the codon prediction is wrong. `amino_acid_accuracy` sums the probabilities of synonyms: X gets 0.55, Y 0.35 and Z 0.10, so the predicted amino acid is X, the amino acid of the target. Taking the amino acid of the most probable codon would give Y and the wrong answer, which is why the docstring asks for the sum. (Statement, Part 4.1; docstring of `amino_acid_accuracy`)
</details>

### Q23. A fixed evaluation set
The statement asks you to evaluate at regular intervals on a fixed set of a few thousand training sequences, not on the current batch. Why?

- A. A fixed set gives low-noise curves that are comparable from one evaluation to the next.
- B. Batches are drawn with replacement, so the accuracy on a batch is biased upward.
- C. The training batch is already used for the gradient and cannot be reused in the same step.
- D. Evaluating on the training batch would require turning off the causal mask.

<details><summary>Answer</summary>

**A.** Batch metrics change with the batch drawn, and they are measured on data the step is about to fit, so curves are noisy and hard to compare over time. A fixed sample of a few thousand sequences is cheap and measures the same thing at every evaluation, which you need to locate the moment the training accuracy reaches 99%. Drawing with replacement does not bias anything (B). (Statement, Part 3 and appendix A)
</details>

### Q24. Why valid.txt comes from other regions
The sequences of `valid.txt` come from other regions of the genome, and the short patterns of the training sequences do not reappear in them. Why does this matter?

- A. It makes the validation set follow a different law, to test transfer to new rules.
- B. A model that only stores training patterns cannot do well on it, so it tests the law itself.
- C. It keeps codons that appear only in `valid.txt` out of the vocabulary built in Part 1.
- D. It makes the validation set easier, so it works as a sanity check of the training code.

<details><summary>Answer</summary>

**B.** The statement says the validation and test sets follow the same laws, but a lookup of patterns seen in training does not help on them. So the gap between training and validation accuracy separates memorization from generalization, which is what Part 5 relies on. A contradicts "they follow the same laws". (Statement, overview)
</details>

### Q25. AdamW versus Adam with L2
What is the difference between AdamW and Adam with an L2 penalty $\frac{\lambda}{2}\|\theta\|^2$ added to the loss?

- A. None in practice: both shrink every weight by the same factor at each step, and AdamW is just faster.
- B. AdamW decays the moving averages of the gradients, while the L2 version decays the weights.
- C. AdamW applies the decay only to the embedding matrices, while the L2 version applies it to every parameter.
- D. AdamW shrinks weights by $(1 - \eta\lambda)$ outside the adaptive step, while Adam rescales the penalty by $\sqrt{\hat v}$.

<details><summary>Answer</summary>

**D.** With Adam, the gradient $\lambda\theta$ of the penalty is rescaled per coordinate like any gradient, so weights with large gradients are barely decayed and those with small gradients are over-decayed. AdamW decouples the decay: $\theta \leftarrow (1 - \eta\lambda)\theta$ plus the usual adaptive step. With plain gradient descent the two would coincide, which is why A is a common misconception. (Session 3, §2 "From Adam to AdamW"; Session 6, "AdamW: decoupled weight decay")
</details>

### Q26. The forgetting time of weight decay
In the course's view of weight decay as a moving average of updates, what is the forgetting time with learning rate $\eta = 2 \times 10^{-3}$ and weight decay $\lambda = 0.1$?

- A. 50 steps
- B. 500 steps
- C. 5,000 steps
- D. 20,000 steps

<details><summary>Answer</summary>

**C.** The weights behave like an exponential moving average of recent update directions with time constant $\tau = 1/(\eta\lambda) = 1/(2 \times 10^{-4}) = 5{,}000$ steps. A is $\lambda/\eta$ and B is off by a factor of 10. Changing $\eta$ or $\lambda$ changes how long the model "remembers" past updates. (Session 3, §2 "Why weight decay")
</details>

### Q27. The lowest loss one can hope for
Toy setting, not the homework genome: imagine a sequence where the next amino acid is fully determined by the context, and each amino acid is written with one of $m$ synonym codons chosen uniformly at random and independently. What codon accuracy and loss does a perfect model reach?

- A. Codon accuracy $1/m$ and loss 0
- B. Codon accuracy 1 and loss 0
- C. Codon accuracy $1/m$ and loss $\ln m$ nats
- D. Codon accuracy $(m-1)/m$ and loss $\ln m$ nats

<details><summary>Answer</summary>

**C.** The best model puts probability $1/m$ on each synonym of the right amino acid. Its argmax is one of the synonyms, right a fraction $1/m$ of the time, and its loss is $-\ln(1/m) = \ln m$. This is the entropy of the data, which no model can beat, since the loss is $H(\hat q) + \mathrm{KL}(\hat q\,\|\,p)$. A mixes a probabilistic accuracy with a deterministic loss. (Session 2, §4; statement, Part 4, questions to think about)
</details>

### Q28. Interpreting a plateau
The training and validation codon accuracies of a model both settle at the same value well below 100%, while its amino acid accuracy is close to 100%. What is the best reading?

- A. The model is too small and more parameters would lift the codon accuracy.
- B. The remaining errors are choices among synonyms, which the context cannot predict.
- C. The learning rate is too high, and the model oscillates around a better solution.
- D. The model overfits, since the codon accuracy stops improving.

<details><summary>Answer</summary>

**B.** If the amino acid is almost always right, the codon errors are all inside synonym groups, and since the plateau is the same on train and validation, the context does not determine which synonym comes. Train and validation agree, so this is not overfitting (D), and no model size or learning rate can predict what the context does not determine (A, C). The plateau is a limit of the data, not of the model. (Statement, Part 4.1)
</details>

### Q29. Why synonyms have close unembedding rows
Suppose two codons are interchangeable: in every context, the data makes them equally likely to come next. Why would training push their rows of the unembedding matrix $U$ to be nearly identical?

- A. Weight decay pulls every row toward zero, and these are the rows that reach it first.
- B. The loss is lowest when they get equal logits in every context, so $u_c \cdot h$ must match for all $h$.
- C. RoPE rotates the rows of codons with the same role to the same angle.
- D. Such codons are adjacent in the sorted vocabulary, so their rows were initialized close to each other.

<details><summary>Answer</summary>

**B.** Since nothing in the context tells which of the two comes next, the loss is lowest when they always receive equal logits, which pushes their rows of $U$ together along every direction the hidden states take. This is the reasoning behind applying `find_synonyms` to $U$; whether the homework genome has such codons is for you to find. Initialization is random (D) and RoPE acts on queries and keys, not on $U$ (C). (Statement, Part 4.1; Session 1, §1.4 on embeddings)
</details>

### Q30. Subtracting the mean row
`find_synonyms` subtracts the mean row before computing cosine similarities. Why?

- A. Rows share a common component that makes all pairs look alike, and removing it keeps the differences.
- B. It makes the rows orthogonal to each other, so that every row has a unique nearest neighbour.
- C. It turns cosine similarity into the Euclidean distance between the rows, which is more stable.
- D. Cosine similarity is undefined, or meaningless, for vectors whose mean is not zero.

<details><summary>Answer</summary>

**A.** If all rows contain the same large vector, all cosines are close to 1 and the nearest neighbour is decided by noise. Subtracting the mean row centres the cloud so that cosine compares directions that differ between codons. Cosine is defined for any non-zero vectors (D), and centering does not orthogonalize anything (B). (Docstring of `find_synonyms`)
</details>

### Q31. Mutual nearest neighbours
`find_synonyms` keeps a pair $(i, j)$ only if each row is the other's nearest neighbour. What does this mutual condition protect against?

- A. Reporting the same pair twice, once as $(i, j)$ and once as $(j, i)$
- B. Pairs of rows whose cosine similarity is negative after centering
- C. Pairing a codon without a real synonym with its closest row
- D. Comparing a row with itself, which always has cosine similarity 1

<details><summary>Answer</summary>

**C.** Every row has a nearest neighbour, so a codon without a synonym, if there is one, would still get a candidate partner, but that neighbour usually prefers its own closer partner, so the relation is not mutual and the false pair is dropped. Duplicates are handled by the ordering $i < j$ (A), and self-comparison is excluded separately (D). This matters for grading, since pairs beyond the true number count against you. (Docstring of `find_synonyms`; statement, Part 4)
</details>

### Q32. Cutting attention versus reading attention maps
Which gives better evidence of which previous codons a model needs: the accuracy with the attention cut to the last $w$ codons, or the attention maps?

- A. The cut, because it is an intervention: if accuracy collapses without a position, the model needed it.
- B. The maps, because the cut also removes the positional information carried by RoPE.
- C. Neither is better, since the cut only zeroes the same weights that the maps display.
- D. The maps, because they show exactly which positions the model reads, while the cut changes the model.

<details><summary>Answer</summary>

**A.** A map shows where the weight goes, but a large weight does not prove the information read there is used (the value may be small, or the head may park its weight on a convenient position). Cutting the window and measuring the accuracy tests causally whether the removed positions mattered. The cut does more than hide weights, since the softmax renormalizes over what is left (C), and RoPE is relative and still works inside the window (B). (Statement, Part 4.2, questions to think about)
</details>

### Q33. What a window sweep should look like
Imagine a law where the next amino acid depends on the previous $k$ amino acids only, and a one-layer model trained with full attention. You measure its amino acid accuracy with the attention cut to $w = 1, 2, 3, \ldots$ (the window counting the position itself). What do you expect?

- A. High accuracy already at $w = 1$, since the current codon carries most of the information
- B. A jump at $w = k + 1$, because the window spends one slot on the position itself
- C. Accuracy growing roughly linearly with $w$, since each extra codon adds a fixed amount of information
- D. Low accuracy for $w < k$, then close to the full-attention value from $w = k$ on

<details><summary>Answer</summary>

**D.** At position $i$ the model predicts codon $i + 1$, and its $k$ predecessors are codons $i - k + 1$ to $i$, which a window of exactly $w = k$ covers (the position itself is one of them, so B double counts). Below $k$ a needed input is missing and the accuracy drops, beyond $k$ the extra codons add nothing. With several layers the reach of a window grows, which is why this clean picture assumes one layer. (Statement, Parts 2 and 4.2)
</details>

### Q34. What grokking is
In Part 5, what does grokking refer to?

- A. A loss spike from which the model recovers on its own after the learning rate is lowered
- B. Training and validation accuracy rising together, but very slowly and with long plateaus
- C. Training accuracy dropping once the model starts to generalize on validation data
- D. Validation accuracy rising to near perfect long after training accuracy has already reached near 100%

<details><summary>Answer</summary>

**D.** The focused model first fits its training sequences while staying near chance on `valid.txt`, and only later reaches 99% on validation. The delay between memorization and generalization is the phenomenon, which is why two checkpoints are kept, one in each phase. B has no delay between the two curves, and A is a stability incident, not grokking. (Statement, overview and Part 5)
</details>

### Q35. Validation loss during memorization
At a checkpoint where training accuracy is 99% and validation accuracy is at chance, a student claims: "the validation cross-entropy must then be about the loss of a uniform guess". What is the best response?

- A. The claim is wrong, since confident wrong predictions give the target a tiny $p$ and a large $-\log p$.
- B. The claim is wrong, since the same weights give a low training loss, so the validation loss is lower too.
- C. The claim is right, since chance accuracy means the predicted probabilities are close to uniform.
- D. The claim is right only once the model starts to generalize and its probabilities spread out again.

<details><summary>Answer</summary>

**A.** Chance accuracy says the argmax is usually wrong, not that the probabilities are uniform. A model that memorized gives high probability to its stored answer, so on unseen contexts the true codon often gets a tiny probability and the loss can exceed the uniform value. Low training loss says nothing about unseen contexts (B), and generalizing makes the probabilities sharper on the right answer, not uniform (D). Accuracy and loss can tell different stories in Part 5. (Session 2, §4 on cross-entropy; statement, Part 5, questions to think about)
</details>

### Q36. The operation table
To build the operation table you give the focused model a two-codon sequence for each pair of amino acids $(u, v)$ and read its prediction for the third codon. Why can the generalized model fill in pairs that never occur in the training data?

- A. For unseen pairs the model outputs the most frequent amino acid, which is usually the right answer.
- B. RoPE lets the model extrapolate to positions it never saw, and this covers unseen pairs.
- C. The model has seen every pair during training, because batches are drawn with replacement.
- D. Counting only covers pairs that occur, while a model that learned the law can compute any pair.

<details><summary>Answer</summary>

**D.** A table built by counting only knows the pairs it has seen. A model that generalized has learned a rule that it can apply to any input, which is exactly what reaching 99% on validation means. Drawing with replacement does not create pairs absent from the corpus (C), and RoPE concerns positions, not unseen contents (B). (Statement, Part 6, "The operation table" and questions to think about)
</details>

### Q37. Changing the numbering
Suppose labels $\ell$ satisfy $x_t = (a x_{t-1} + b x_{t-2} + c) \bmod p$. You switch to labels $m = (\lambda \ell + s) \bmod p$. Which rule do the new labels satisfy?

- A. $(\lambda a,\ \lambda b,\ \lambda c + s)$
- B. $(a,\ b,\ \lambda c + s(1 - a - b))$
- C. $(a,\ b,\ c + s)$
- D. $(\lambda^{-1} a,\ \lambda^{-1} b,\ c)$

<details><summary>Answer</summary>

**B.** Write $m_t = \lambda x_t + s = \lambda(a x_{t-1} + b x_{t-2} + c) + s$ and substitute $\lambda x_{t-1} = m_{t-1} - s$ and $\lambda x_{t-2} = m_{t-2} - s$: you get $m_t = a m_{t-1} + b m_{t-2} + \lambda c + s(1 - a - b)$. The coefficients $a$ and $b$ survive and only $c$ changes, which is why the statement accepts every numbering of this form. C forgets that $s$ also enters through the previous labels. (Statement, Part 6, "The law of the genome")
</details>

### Q38. Why $k$ and $p - k$ are counted together
`fourier_energy` reports, for $k = 1, \ldots, (p-1)/2$, the energy $|F[k]|^2 + |F[p-k]|^2$. Why combine $k$ and $p - k$?

- A. Frequencies above $p/2$ are aliasing noise, and folding them back avoids counting that noise twice.
- B. Frequency $k$ carries the cosine part and $p - k$ the sine part, and a circle needs both.
- C. The rows are real, so $F[p-k]$ is the complex conjugate of $F[k]$: both describe the same circle.
- D. Frequencies $k$ and $p - k$ coincide only when $p$ is prime, which the docstring assumes.

<details><summary>Answer</summary>

**C.** For real data $e^{-2i\pi (p-k)x/p} = e^{2i\pi kx/p}$, so $F[p-k] = \overline{F[k]}$ and the two have the same modulus. They are the two halves of the same real oscillation $\cos(2\pi kx/p)$, $\sin(2\pi kx/p)$. The cosine and sine parts are the real and imaginary parts of $F[k]$ itself, not separate frequencies (B). (Docstring of `fourier_energy`)
</details>

### Q39. Does centering change the spectrum?
`fourier_energy` subtracts the mean row first. For $1 \le k \le p - 1$, how does that change $F[k]$?

- A. It removes the energy of the strongest frequency, which is always the mean of the rows.
- B. It multiplies each $F[k]$ by a phase, so the energies stay the same but the circles rotate in the plane.
- C. It halves every $F[k]$, since the mean is shared equally by all the frequencies.
- D. Not at all, because $\sum_x e^{-2i\pi kx/p} = 0$ for such $k$, so only $F[0]$ is set to zero.

<details><summary>Answer</summary>

**D.** A constant vector $\mu$ contributes $\mu \sum_x e^{-2i\pi kx/p}$ to $F[k]$, and this geometric sum over a full set of $p$-th roots of unity is zero for every $k$ that is not a multiple of $p$. So centering only kills the $k = 0$ term, which is not among the reported frequencies anyway. The mean is frequency 0, not one of the others (A). (Docstring of `fourier_energy`)
</details>

### Q40. A perfect circle
Suppose the rows are exactly $\mathrm{rows}[x] = u \cos(2\pi k_0 x/p) + v \sin(2\pi k_0 x/p)$ for some vectors $u, v$ and one frequency $1 \le k_0 \le (p-1)/2$. What does `fourier_energy` return?

- A. Half of the energy at $k_0$ and half at $2k_0 \bmod p$
- B. All of the energy at frequency 1, the fundamental mode of any circle
- C. The same energy $2/(p-1)$ at every frequency, since a circle has no preferred frequency
- D. All of the energy at $k_0$ and zero at every other frequency

<details><summary>Answer</summary>

**D.** Cosine and sine at frequency $k_0$ only have Fourier coefficients at $k_0$ and $p - k_0$, which are counted together, and the rows already have mean zero. So the share at $k_0$ is 1. Real embeddings mix a few such circles, and the key frequencies are the ones holding most of the energy. (Statement, Part 6, "Circles")
</details>

### Q41. Frequencies depend on the numbering
You change your numbering from $\ell$ to $m = (\lambda \ell + s) \bmod p$ with $\lambda \ne 0$. How do the energies by frequency change?

- A. The shift only changes phases, while $\lambda$ permutes frequencies: new energy at $k$ is old energy at $\lambda k$.
- B. The shift $s$ permutes the frequencies, while the factor $\lambda$ only changes the phases of the coefficients.
- C. They do not change at all, since the energy only depends on the geometry of the cloud of embeddings.
- D. Both multiply every energy by $\lambda^2$, which cancels when energies are normalized.

<details><summary>Answer</summary>

**A.** Reordering the rows gives $F'[k] = e^{-2i\pi ks/p} F[\lambda k \bmod p]$, so the shift is a pure phase and the scaling sends the old frequency $\lambda k$ to the new $k$ (folded into $1, \ldots, (p-1)/2$). The point cloud is the same (C is tempting), but the Fourier analysis depends on the order in which you list the points, which is why the grader recomputes the key frequencies in your own labels. (Statement, Part 6; docstring of `fourier_energy`)
</details>

### Q42. The order around a ring
Toy example: $p = 7$, and the embedding of $x$ sits on a circle at angle $2\pi \cdot 2x/7$ (frequency $k = 2$). Going around the circle by increasing angle from $x = 0$, in which order do you meet the labels?

- A. 0, 6, 5, 4, 3, 2, 1
- B. 0, 4, 1, 5, 2, 6, 3
- C. 0, 2, 4, 6, 1, 3, 5
- D. 0, 1, 2, 3, 4, 5, 6

<details><summary>Answer</summary>

**B.** The angle of $x$ is proportional to $2x \bmod 7$: $x = 0, 4, 1, 5, 2, 6, 3$ give $0, 1, 2, 3, 4, 5, 6$. Neighbours on the ring differ by $k^{-1} = 4$ (since $2 \times 4 = 8 \equiv 1$), not by 1. C lists the angles of $x = 0, 1, 2, \ldots$ instead of the labels in angular order. This is why a ring found by PCA can be a perfect circle whose order is not your numbering. (Statement, Part 6, questions to think about)
</details>

### Q43. From embeddings to a sum
An embedding gives $\cos(\omega x)$, $\sin(\omega x)$, $\cos(\omega y)$, $\sin(\omega y)$ with $\omega = 2\pi k/p$. Which identity lets the network obtain $\cos(\omega(x + y))$?

- A. $\cos(\omega(x+y)) = \cos(\omega x)\cos(\omega y) + \sin(\omega x)\sin(\omega y)$
- B. $\cos(\omega(x+y)) = \cos(\omega x)\sin(\omega y) + \sin(\omega x)\cos(\omega y)$
- C. $\cos(\omega(x+y)) = \cos(\omega x)\cos(\omega y) - \sin(\omega x)\sin(\omega y)$
- D. $\cos(\omega(x+y)) = \cos(\omega x) + \cos(\omega y)$

<details><summary>Answer</summary>

**C.** This is the cosine addition formula. B is $\sin(\omega(x+y))$, which the network also needs for the sine part, and A is $\cos(\omega(x-y))$. The products of features require a non-linear step, and the result depends on $x + y$ only modulo $p$, since $\omega p = 2\pi k$, which is what makes circles natural for modular arithmetic. (Statement, Part 6, questions to think about)
</details>

### Q44. Reading out the answer
Suppose the network gives each candidate $z$ a logit proportional to $\cos\big(2\pi k (s - z)/p\big)$, where $s = (a x + b y + c)$ and $k$ is coprime with $p$. Why is the argmax the right answer $z \equiv s \pmod p$?

- A. A single frequency always ties two candidates, so the argmax is only right after averaging frequencies.
- B. The MLP applies a modulo operation to $s$ before the unembedding reads it.
- C. The cosine is decreasing in $z$, so the smallest candidate always gets the largest logit.
- D. The cosine equals 1 only when $k(s - z)$ is a multiple of $p$, so only at $z \equiv s$.

<details><summary>Answer</summary>

**D.** $\cos\theta = 1$ exactly when $\theta$ is a multiple of $2\pi$, that is $p \mid k(s - z)$, and with $k$ coprime with $p$ this forces $p \mid s - z$. Every other candidate gets a strictly smaller logit, so one frequency already gives a unique maximum, which makes A wrong (ties happen between $z$ and its mirror image, never at the top). Using several frequencies makes the peak sharper and more robust, it is not what makes it correct. (Statement, Part 6, questions to think about)
</details>

Correct letters: A 11, B 11, C 11, D 11.
