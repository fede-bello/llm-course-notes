# Practice quiz, cross-session synthesis: questions linking sessions 1 to 7 (47 questions)

### Q1. Two formulas for the KV cache
Session 2 gives the KV cache as $2 \times L \times d_{\text{model}}$ numbers per token. Session 5 gives $2 \times \text{bytes} \times n_{KV} \times d_{\text{head}} \times n_{\text{layers}}$ bytes per token. For Llama 2 7B (32 layers, 32 KV heads of dimension 128, bf16), how do they relate?

- A. They agree: with MHA, $n_{KV} \times d_{\text{head}} = d_{\text{model}}$, and both give about 512 KB per token in bf16
- B. Session 5's formula is half of session 2's, because it only counts the keys and recomputes the values from them
- C. They differ by a factor of 32, because session 2 counts one head while session 5 counts every head separately
- D. They agree only when the cache is stored in FP32, since session 2 counts numbers and session 5 counts bytes

<details><summary>Answer</summary>

**A.** With MHA, $32 \times 128 = 4096 = d_{\text{model}}$, so $2 \times 2 \times 32 \times 128 \times 32 = 512$ KB per token, which is session 2's 0.5 MB per token for a 7B model in bf16. Session 5's form just makes the number of KV heads explicit so that GQA, MQA and MLA can be compared. Both formulas count keys and values, and the bytes factor converts numbers to memory for any precision (session 2, "KV cache" interview; session 5, "Cost of generation").
</details>

### Q2. What grouped-query attention changes
Llama 3.1 8B uses 32 query heads and 8 KV heads of dimension 128. Compared with the same model using 32 KV heads, what changes?

- A. The KV cache shrinks by 4x and batch-one decode becomes compute bound, because far fewer bytes are read per token
- B. The KV cache per token shrinks by 4x, while the parameter count barely changes and there are still 32 attention patterns per token
- C. Each query head gets a head dimension 4x larger, so that the total size of the attention computation is preserved
- D. The attention parameters shrink by 4x, while the KV cache per token stays the same because every query head still needs its own keys

<details><summary>Answer</summary>

**B.** Groups of query heads share one KV head, so only the keys and values stored per token are divided by 4 (512 KiB to 128 KiB per token in session 5's table); the query heads, hence 32 attention distributions, remain. Session 6 stresses that fewer KV heads shrink the cache, barely the parameters. Decode stays memory bound because the weights are still read for about 2 FLOPs each (sessions 2, 5 and 6).
</details>

### Q3. Why MLA makes DeepSeek-V3 serving possible
Session 5's DeepSeek-V3 deployment uses expert parallelism over 144 GPUs with about 70 sequences of 4,000 tokens per GPU. Why is MLA (session 6) presented as what makes this possible?

- A. MLA lets all routed experts share one KV cache across the 144 GPUs, which removes the all-to-all routing traffic of expert parallelism
- B. Each expert sees about $B/32$ tokens, so about 10,000 sequences are needed, and only a cache near 70 KB per token fits them
- C. MLA makes attention compute bound, which lets attention be expert parallel like the MoE layers
- D. MLA lowers the active parameters per token from 671B to 37B, so each expert has much less compute to do per token

<details><summary>Answer</summary>

**B.** With 8 of 256 routed experts, each expert gets $B \times 8/256$ tokens, so reaching the ridge of about 300 needs $B \approx 10{,}000$ sequences, spread as about 70 per GPU. At 70 KB per token (MLA's 576-number latent per layer) that is about 20 GB of cache per GPU, while vanilla MHA would need 4.8 MiB per token. The 37B active count comes from MoE routing, not from MLA (session 5, "Multi-GPU and MoE"; session 6, MLA).
</details>

### Q4. Online softmax as a merge
The online softmax shows up in FlashAttention (sessions 2 and 5) and in Flash-Decoding (session 6), which splits the KV cache into blocks processed in parallel. Which property makes the split possible?

- A. It approximates the softmax with a bounded error, so each block can be normalized on its own and averaged
- B. Partial sums from two blocks can be merged exactly by rescaling both to a common running maximum
- C. It reduces attention FLOPs from quadratic to linear in sequence length, so blocks are cheap to recompute
- D. It drops the subtraction of the maximum, so exponentials computed in different blocks can simply be added

<details><summary>Answer</summary>

**B.** The output is a ratio of two sums, and keeping the running max $m$ lets each partial sum be rescaled to a common max, so the merge is exact and associative. The robust version keeps the max subtraction to avoid overflow, it does not drop it. Nothing becomes approximate or linear: FLOPs stay quadratic (session 5, "FlashAttention"; session 6, "Attention variants and FlashAttention").
</details>

### Q5. Correcting a claim about FlashAttention
A student says: "FlashAttention made long context cheap by making attention linear." Which correction is consistent with sessions 2, 5 and 6?

- A. It is exact with quadratic FLOPs; it wins by never writing the $T \times T$ matrix to HBM, since naive attention is memory bound
- B. FlashAttention is exact and linear in compute, but it still has to keep the full $T \times T$ score matrix in HBM so that the backward pass can reuse it
- C. FlashAttention is an approximation that trades a little softmax accuracy for linear compute, like sliding windows do
- D. FlashAttention is exact and reduces FLOPs because the backward pass reuses the scores stored during the forward pass

<details><summary>Answer</summary>

**A.** Naive attention moves $8T^2$ entries for about $4T^2 d$ FLOPs, an arithmetic intensity near $d/2$, far below the ridge. Tiling in SRAM with the online softmax removes that traffic and makes memory linear, while compute stays $O(T^2)$. The backward pass recomputes scores rather than storing them (session 2 interview, session 5 "FlashAttention", session 6 "Attention variants").
</details>

### Q6. Cost of one generated token
A dense 7B model was trained with $C \approx 6ND$. Generating one token at batch size 1 costs about how many FLOPs, and why is it still slow on an H100?

- A. About $6N \approx 4.2\times10^{10}$ FLOPs; most of the time is spent reading the KV cache, while the weights stay in on-chip SRAM
- B. About $2N \approx 1.4\times10^{10}$; each weight read (2 bytes) serves about 2 FLOPs, far below the ridge of about 300
- C. About $2N \approx 1.4\times10^{10}$ FLOPs; this is large enough to saturate the tensor cores, so decode is compute bound
- D. About $6N \approx 4.2\times10^{10}$ FLOPs; the backward pass has to be run again for each token, which makes decode compute bound

<details><summary>Answer</summary>

**B.** The forward pass is $2N$ (one multiply and one add per weight per token), and $6N$ includes the backward pass, which inference does not run. At batch 1 the arithmetic intensity is about 1, so decode reaches roughly 1/300 of peak. 14 GB of weights cannot sit in about 50 MB of SRAM (session 2 "FLOPs", session 3 "Resources", session 5 "Cost of generation").
</details>

### Q7. When inference compute matches training compute
A 7B model was trained on 2T tokens. Using $C \approx 6ND$ for training and $2N$ per generated token, and ignoring attention, after how many generated tokens does total inference compute equal training compute?

- A. About 0.7T tokens, one third of the training set
- B. About 2T tokens, the size of the training set
- C. About 12T tokens, six times the training set
- D. About 6T tokens, three times the training set

<details><summary>Answer</summary>

**D.** $6ND / 2N = 3D = 6\times10^{12}$ tokens, that is $8.4\times10^{22}$ divided by $1.4\times10^{10}$. Off-by-a-factor answers come from forgetting the backward pass (2T) or dividing the wrong way. This is why session 3 says inference can cost more than pre-training over a model's life, and why session 5's serving costs matter (sessions 2 and 3, $6ND$; session 5).
</details>

### Q8. Why models are over-trained
Chinchilla gives about 20 tokens per parameter, yet SmolLM3 was trained at about 3,700 tokens per parameter. Which reasoning, combining sessions 3 and 5, explains this?

- A. Chinchilla minimizes training compute only; a smaller model trained longer is cheaper to serve, and serving dominates over its life
- B. Large models no longer fit next to their KV cache on one GPU, so the scaling law has to be refitted with a hard cap on the parameter count $N$
- C. Over-training lowers the irreducible loss $E$ of the scaling law, which a compute-optimal model can never reach
- D. Chinchilla's constant was measured on chess data, and session 3 showed that the right constant for natural language is close to 3,700

<details><summary>Answer</summary>

**A.** Chinchilla-optimal is optimal for training compute, while inference often dominates and its memory-bound cost scales with the bytes of weights read per token (session 5). So one pays extra training to get a smaller model. $E$ is the entropy of the data and cannot be lowered, and the chess constant was 65, not 3,700 (session 3, "Scaling laws").
</details>

### Q9. AdamW across three sessions
Which statement about AdamW is consistent with sessions 1, 3 and 6?

- A. AdamW adds $\frac{\lambda}{2}\|w\|^2$ to the loss, so its decay gradient $\lambda w$ is divided by $\sqrt{\hat v}$ like every other gradient, which is what decoupled means
- B. It subtracts $\eta\lambda w$ outside the adaptive step, equals L2 only under SGD, and in 1-epoch LLM runs helps optimization more than it regularizes
- C. AdamW applies decay $\lambda = 0.1$ to every parameter, including norm gains, biases and embeddings, since in principle any of them can overfit the data
- D. AdamW and Adam with L2 give the same update except when $\beta_2 = 0.999$, which is why pre-training moved to $\beta_2 = 0.95$

<details><summary>Answer</summary>

**B.** All three sessions define AdamW as decoupled decay, $w \leftarrow (1-\eta\lambda)w - \eta\hat m/(\sqrt{\hat v}+\epsilon)$, equivalent to L2 only for SGD. Session 1 notes that pre-training is about one epoch so overfitting matters less, session 3 says weight decay improves optimization and stability there, and session 6 explains it sets the effective learning rate. Decay goes on matrices, not norm gains or biases (sessions 1, 3 and 6).
</details>

### Q10. Why μP scales weight decay with width
Under μP (session 3), the matrix learning rate is scaled as $1/\text{width}$ and the weight decay as $\lambda \propto d$. Which idea from session 6 explains why the decay must be rescaled too?

- A. L2 adds $\lambda$ to every Hessian eigenvalue, and wider networks are worse conditioned, so they need a proportionally larger $\lambda$ to stay stable
- B. Muon rescales its update by $0.2\sqrt{\max(m,n)}$, and μP mimics this by scaling the decay with the matrix size
- C. Rotational equilibrium: for weights followed by a norm, $\eta\lambda$ sets the effective learning rate, so it must stay constant
- D. Lasso drives weights to exact zeros, and the number of zeros grows with width unless the penalty is increased in proportion

<details><summary>Answer</summary>

**C.** Session 3 frames decay as an EMA with forgetting time $1/(\eta\lambda)$ steps, and session 6 shows that the equilibrium angle per step depends on $\eta\lambda$. If $\eta$ shrinks like $1/d$ and $\lambda$ is fixed, the timescale changes with width; scaling $\lambda \propto d$ keeps it fixed. The Hessian and Lasso stories describe L2 under plain GD, and Muon's factor is about reusing AdamW hyperparameters (sessions 3 and 6).
</details>

### Q11. Why $\beta_2 = 0.95$ in pre-training
Sessions 3 and 6 both note that LLM pre-training uses $\beta_2 = 0.95$ rather than the default 0.999. Why?

- A. It averages $v$ over about 20 steps, so $v$ tracks changes in gradient scale; a lagging $v$ is linked to loss spikes
- B. With $\beta_2 = 0.95$ the second moment averages over about 1,000 steps, which smooths the per-coordinate step sizes
- C. With $\beta_2 = 0.95$ the bias correction $1/(1-\beta_2^t)$ is no longer needed, which simplifies the first steps of training
- D. With $\beta_2 = 0.95$ Adam turns into sign descent with momentum, which is more stable at large learning rates

<details><summary>Answer</summary>

**A.** An EMA with coefficient $\beta$ averages about $1/(1-\beta)$ steps: 20 for 0.95, 1,000 for 0.999 (that is option B's number, attached to the wrong $\beta$). If gradients suddenly grow while $v$ still remembers small ones, $\hat m/\sqrt{\hat v}$ becomes large and the loss can spike. Bias correction is still used, and sign descent only appears with a constant gradient (session 3 "Optimization", session 6 "Adam").
</details>

### Q12. Cross-entropy and the direction of KL
Session 1 shows that minimizing next-token cross-entropy is the same as minimizing $D_{KL}(p\|q_\theta)$. How does session 4 classify this direction?

- A. Mode-seeking, the same direction as the KL penalty of RLHF, which is why SFT and RL behave alike
- B. Symmetric, since $H(p)$ does not depend on $\theta$ and the two directions then have the same gradient
- C. Reverse KL, because the gradient is taken with respect to the model's own distribution $q_\theta$ rather than the data
- D. Mode-covering, as in SFT and logit distillation: infinite if the model gives zero mass to data

<details><summary>Answer</summary>

**D.** The expectation is over the data distribution $p$, so this is the forward, mode-covering KL. The $H(p)$ argument only shows that CE and KL share a gradient, not that KL is symmetric. RL and on-policy distillation use the other direction, $\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$, which is mode-seeking (session 1 "ML reminders", session 2 "Cross-entropy", session 4 "KL divergence").
</details>

### Q13. Why outputs get less diverse after RL
After RL, a model sampled at $T = 1$ gives less diverse answers than its SFT starting point. Which explanation fits sessions 2, 4 and 5?

- A. RL lowers perplexity on web text, and a lower perplexity always means a lower entropy over answers
- B. RL training lowers the default sampling temperature stored in the generation config, so the same logits are sampled more greedily
- C. RL maximizes reward on its own samples with a mode-seeking KL anchor, so the distribution itself sharpens
- D. RL minimizes a forward KL to the reference model, which pulls the policy toward the most frequent answer of the reference

<details><summary>Answer</summary>

**C.** Session 4 explains that RL's objective takes expectations under $\pi_\theta$ and uses $\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$, so it can drop answers and sharpens (illustrative 2.28 to 1.63 nats). Temperature changes how we sample, not what the model knows (sessions 2 and 5), and RL changes the logits, not the sampler. Session 2 also notes that post-training usually raises perplexity on web text (sessions 2, 4, 5).
</details>

### Q14. Distillation in post-training and in inference
Logit distillation appears in session 4 (post-training) and session 5 (reading fewer bytes). Which statement is consistent with both?

- A. The student matches the teacher's full distribution over a shared tokenizer, and being smaller it reads fewer bytes per token
- B. It speeds up decode mainly because the student runs its matrix products in FP4 instead of BF16
- C. It minimizes the reverse KL on the student's own samples, which is why session 4 counts it as on-policy training
- D. It can be done through a commercial API that returns only text, as long as the student has a larger vocabulary than the teacher

<details><summary>Answer</summary>

**A.** Session 5's example (cat 0.80, dog 0.15, car 0.05) shows why soft targets carry more information than one label, and its point is that a smaller model is cheaper in memory-bound decode. Session 4 adds that it needs logits and a shared tokenizer, so API distillation can only be sequence-level, and that it minimizes the forward KL on teacher data. Precision is a separate axis (sessions 4 and 5).
</details>

### Q15. Speculative decoding vs on-policy distillation
In both speculative decoding (session 5) and on-policy distillation (session 4), a small model samples tokens and a large model scores them. What is the key difference?

- A. Speculative decoding trains nothing and samples exactly from the large model; on-policy distillation uses the large model's log-probs to train the small one
- B. Both produce text distributed exactly as the large model would, but on-policy distillation does so at a tenth of the GPU hours
- C. Speculative decoding updates the draft model online using the rejected tokens as negatives, while on-policy distillation keeps the student frozen and only filters its samples
- D. On-policy distillation works across different tokenizers because it uses sampled text, while speculative decoding needs a shared tokenizer

<details><summary>Answer</summary>

**A.** Speculative decoding is lossless serving: accept with $\min(1, p/q)$, resample from $\max(0, p-q)$, no weights change. On-policy distillation is training: reward $\log\pi_T(y_t) - \log\pi_\theta(y_t)$ on the student's own tokens minimizes the reverse KL. Session 4 states on-policy distillation needs a shared tokenizer, and its output is the student's, not the teacher's (session 4 "Dense rewards from a teacher", session 5 "Several tokens per pass").
</details>

### Q16. Two meanings of rejection sampling
"Rejection sampling" appears in session 4 (rejection sampling fine-tuning) and session 5 (speculative decoding). Which statement is correct?

- A. In speculative decoding the rejected tokens are used as negative examples to update the draft model, as in DPO
- B. Rejection sampling fine-tuning accepts each sampled answer with probability $\min(1, p/q)$ before using it as an SFT target
- C. Both guarantee that the final samples come exactly from a target distribution, which is why both procedures are called rejection sampling in the course
- D. Fine-tuning keeps answers a checker accepts and trains on them; speculative decoding accepts tokens with $\min(1,p/q)$ and recovers exactly $p$

<details><summary>Answer</summary>

**D.** Rejection sampling fine-tuning (STaR, ReST, expert iteration) filters by a checker and has no negative signal. Speculative decoding's test is the classic sampling trick that makes accepted tokens distributed exactly as the large model, and it trains nothing. The shared name hides two different goals: improving a model versus serving one faster (session 4 "Learning from labels", session 5 "Several tokens per pass").
</details>

### Q17. A rolling KV cache that breaks
A model trained with full attention is served with a rolling KV cache that keeps only the last $w$ tokens. Perplexity explodes once the text exceeds $w$. Which fix works, and what does it give?

- A. Keep the first few tokens' keys and values plus the window; this stabilizes generation, but evicted content is still forgotten
- B. Replace RMSNorm with BatchNorm in the served model, so that statistics are recomputed over the tokens currently in the window
- C. Keep the first few tokens plus the window; since those tokens anchor the whole document, the model can recall everything that was evicted
- D. Raise the RoPE base so that positions beyond $w$ stay within the trained range, which restores both stability and recall of evicted tokens

<details><summary>Answer</summary>

**A.** Softmax weights must sum to 1, so heads with nothing to do dump weight on the first token (an attention sink); evicting it changes every head's behaviour. StreamingLLM keeps about four initial tokens plus the window. Session 6 is explicit that this makes generation stable, not memory longer, and BatchNorm is ruled out for decoders (session 5 "Reading fewer bytes", session 6 "Attention sinks").
</details>

### Q18. Sliding windows across layers
Mistral 7B uses a window of 4,096 in each of its 32 layers. Which statement is correct?

- A. Each layer caches at most 4,096 tokens, yet information can travel about $L \times w \approx 131$k positions through the stack
- B. Information can reach $w^L$ positions, since each layer multiplies the reach of the previous one
- C. Each token can only ever be influenced by the last 4,096 tokens, whatever the depth, since every layer has the same window
- D. Compute per token is linear in $w$, but the KV cache still grows with the full context length in every layer

<details><summary>Answer</summary>

**A.** A window caps both per-token cost and per-layer cache at $w$, while stacking lets information hop $w$ positions per layer, for $L\times w$ in total. That indirect path is not exact recall, so Gemma and gpt-oss interleave global layers, which alone need a full-length cache (session 2 interview, session 5 "Reading fewer bytes", session 6 "Sliding window").
</details>

### Q19. gpt-oss and the extra softmax logit
gpt-oss alternates local layers with a window of only 128 tokens and global layers, and it learns one extra logit per head in the softmax denominator. Why is the extra logit especially useful in this model?

- A. It acts as the MoE router's bias, balancing the load across experts in local layers
- B. A 128-token window soon evicts the first token, so heads need another way to put their weight nowhere
- C. It lets the local layers attend beyond the window by giving a virtual key to the evicted tokens
- D. It replaces RoPE in the local layers, since inside a 128-token window relative positions no longer carry useful information

<details><summary>Answer</summary>

**B.** Adding $e^b$ to the denominator is a virtual key with zero value, so a head can output almost nothing. With full attention the first token can serve as the sink, but a short sliding window evicts it, which is exactly the failure of session 5's window attention. It does not extend the window or touch routing (session 5 "attention sinks", session 6 "Attention sinks").
</details>

### Q20. Serving an MoE
Mixtral has 47B total and 13B active parameters. Which statement about serving it is correct?

- A. Only the 13B active parameters must be in GPU memory, since the other experts are loaded on demand for each token
- B. At batch 1 an MoE is compute bound because routing adds a large softmax over experts for every token
- C. At batch 1 decode reads about 13B weights; at batch 64 nearly every expert is hit, so it reads about 47B
- D. MoE reduces memory and compute by the same factor $E/K$, which is why it suits a single user on one GPU

<details><summary>Answer</summary>

**C.** Total parameters set memory (94 GB in bf16 must stay resident) and active parameters set compute per token. With 64 tokens the chance that an expert is idle is about $(6/8)^{64} \approx 10^{-8}$, so the bytes read approach 47B and the batch must be $E/K$ times larger to become compute bound. Session 5 reaches the same conclusion for DeepSeek-V3: MoE suits big providers (session 5 "Multi-GPU and MoE", session 6 "Serving").
</details>

### Q21. Why GSPO helps MoE
In session 4, GSPO replaces PPO/GRPO's per-token importance ratios with one sequence-level ratio, and it is said to help MoE models (session 6). Why?

- A. GSPO removes the router from the gradient computation, so that the experts are updated exactly as if the model were dense
- B. Rerouting a token to other experts can change its probability a lot, so per-token ratios are noisy and one ratio per answer is steadier
- C. GRPO's value network has to be as large as the policy, which becomes impossible to fit in memory when the policy has 256 experts
- D. MoE models cannot keep a separate reference model in memory, and GSPO is the only method in the course that drops the KL term

<details><summary>Answer</summary>

**B.** Token-choice routing (session 6) is discrete, so between $\pi_{\text{old}}$ and $\pi_\theta$ a token can land on different experts and its ratio can jump. GSPO uses the geometric mean of token ratios per answer. GRPO has no value network, and the reference model is an unrelated issue (session 4 "Verifiable rewards, GRPO", session 6 "Mixture of Experts").
</details>

### Q22. The cost of a language that tokenizes badly
The same message takes several times more tokens in Korean than in English with a given tokenizer. Which consequences follow from sessions 1, 2, 5 and 7?

- A. Generation becomes faster per character, because each Korean token is cheaper to compute when the tokenizer splits it into bytes
- B. Only the bill per message changes, since per-token latency and context capacity are fixed properties of the model, not of the language
- C. More memory-bound decode steps, a larger KV cache for the same text, less text in the usable context, and a higher bill
- D. Per-token perplexity becomes lower for Korean, which shows the model handles Korean better than English

<details><summary>Answer</summary>

**C.** Session 1 shows the imbalance ("Hello World" 2 tokens vs 5 in Korean) and lists cost, speed and effective context; session 2 notes up to 15x more tokens. Each token is one more memory-bound decode step and one more KV cache entry (session 5), and context rot means a fuller context also hurts quality (session 7). Per-token perplexity is not comparable across tokenizations (sessions 1, 2, 5, 7).
</details>

### Q23. Doubling the vocabulary
At fixed $d_{\text{model}}$, the vocabulary is doubled from 50k to 100k tokens. Which statement is correct?

- A. Head FLOPs per token ($2dV$) double while the lookup stays free, sequences get shorter, and per-token loss stops being comparable
- B. Sequences get longer, because the new merges split frequent words into more specific pieces
- C. Per-token loss drops for an equally good model, since bigger vocabularies make each token easier to predict
- D. Both the input embedding and the output head double their FLOPs per token, since both of them are $V \times d$ matrices applied to every token

<details><summary>Answer</summary>

**A.** The embedding is a lookup (0 FLOPs) but the head is a real matmul, and both matrices add $Vd$ parameters (sessions 2 and 3). More merges give longer tokens and shorter sequences (session 1), and each token carries more information, so per-token loss rises for an equally good model; bits per byte is the fair comparison (sessions 1, 2, 3).
</details>

### Q24. Comparing two pre-training runs
Two small pre-training runs differ both in tokenizer and in data filtering. How should you decide which data recipe is better?

- A. Compare the training loss at the end of the stable WSD phase, before the decay hides the differences
- B. Compare downstream benchmarks scored by the log-likelihood of the answer, not any validation loss
- C. Compare per-token validation perplexity, each run on its own held-out split, since both were trained on next-token loss
- D. Compare bits per byte, each run on its own held-out split, since bits per byte removes the effect of the tokenizer

<details><summary>Answer</summary>

**B.** Bits per byte fixes the tokenizer problem (session 2) but not the distribution problem: filters change what the held-out text looks like, so losses are not comparable. FineWeb's choices were judged on benchmarks, scored by log-likelihood because base models do not follow instructions (session 3). Mid-run WSD loss is also misleading, since much of the gain comes in the decay (sessions 1, 2, 3).
</details>

### Q25. Training is compute bound, decode is not
Session 3 says pre-training is compute bound, session 5 that decode is memory bound, on the same H100. What is the reason?

- A. Training also runs the backward pass, which needs no extra memory traffic, so the average arithmetic intensity of a training step is much higher
- B. Training reuses each loaded weight for many tokens of the batch; batch-one decode uses it for one token, an intensity near 1
- C. Training never reads activations from HBM, while decode reads them for every token of the context
- D. Training uses BF16 while decode uses FP32, so decode moves twice as many bytes per FLOP

<details><summary>Answer</summary>

**B.** Arithmetic intensity is FLOPs per byte moved. A training matmul over thousands of tokens reuses each weight thousands of times; decode at batch $B$ has intensity about $B$, so batch 1 reaches about 1/300 of peak. The backward pass also moves memory, and activations are stored in HBM during training (session 3 "Resources", session 5 "Cost of generation").
</details>

### Q26. Editing an agent's context
To save context, an agent harness deletes an old tool output from the middle of the conversation. Why can this cost more compute than it saves?

- A. The KV cache only stores the keys and values of the last token, so any edit at all forces the model to restart from the system prompt
- B. Removing content changes the model's weights stored in the provider's cache, which must then be reloaded from disk
- C. Only the tokens just before and after the removed chunk need new keys and values, but the harness cannot know which ones they are
- D. Every later token's keys and values depend on the whole prefix, so caches are reusable only up to the edit

<details><summary>Answer</summary>

**D.** Caching works because the causal mask keeps old keys and values fixed (sessions 2 and 5). Prefix caching reuses blocks only up to the first mismatch, since a token's KV depends on everything before it (session 5). Session 7 turns this into the append-only rule, and notes that compaction and removing thinking blocks break the cache the same way (sessions 2, 5, 7).
</details>

### Q27. Constrained decoding and function calling
BFCL shows that even strong models make function-calling errors (session 7). Would session 5's constrained generation, which masks tokens with an automaton built from the schema, fix them?

- A. Yes, and it also makes the tool schema in the system prompt unnecessary, since the automaton already tells the model what the tools do
- B. Yes: once the grammar is enforced, the model can only produce calls to the right function with valid arguments, so BFCL errors disappear
- C. No: constrained generation only works for JSON outputs, while tool calls are delimited by special tokens that the automaton cannot represent
- D. Partly: calls are guaranteed to parse, but not to use the right function, sensible arguments or to be needed at all

<details><summary>Answer</summary>

**D.** Masking guarantees syntactic validity, not semantic correctness. Session 7's BFCL failures are wrong function, wrong arguments and calling when the model should not, all syntactically valid. The model only knows a tool through its schema and description in the prompt; masking does not tell it what a tool means (session 5 "Constrained generation", session 7 "Tool calling").
</details>

### Q28. A new token that is never emitted
You add a new special token to mark tool calls and fine-tune with LoRA on agent trajectories. At inference the model never emits it. Which cause, consistent with sessions 1, 4 and 7, is most likely?

- A. The loss was computed only on assistant tokens, which excludes the tool calls emitted by the model
- B. The sampling temperature was too low, so the new token's probability was cut off by top-$p$
- C. The tool schemas were written in JSON Schema, which the chat template cannot serialize into the system turn of the conversation
- D. LoRA left the embedding and output rows frozen, so the new token's vectors were never trained

<details><summary>Answer</summary>

**D.** Special tokens are single ids with their own embedding and output rows (session 1). Session 4's "assistant never stops" bug has this exact cause for a new end token. Tool calls are generated by the model, so they are inside the trained assistant tokens (session 7's loss masking keeps them), and the schema is serialized by the template (sessions 1, 4, 7).
</details>

### Q29. Which tokens get loss
In SFT on multi-turn agent trajectories, which tokens should carry the loss?

- A. Every token, including the tool responses, so that the model also learns what the environment will return
- B. The tool responses only, since they hold the new information the agent has to absorb
- C. Only the final answer, since intermediate tool calls are just a means to it
- D. The assistant messages and tool calls, not the prompts, schemas or tool responses

<details><summary>Answer</summary>

**D.** It is session 4's rule (prompt labels set to $-100$, loss on answers only) applied to session 7's trajectories: train on what the model generates. Training on tool responses would teach it to invent tool outputs, and dropping tool calls would remove the very behaviour to learn (session 4 "SFT", session 7 "Building agents").
</details>

### Q30. RL for post-training vs RL for agents
Which statement correctly compares RL in session 4 with RL for agents in session 7?

- A. In both settings an action is a single token and transitions are stochastic, because the environment itself samples the next token
- B. Agent RL removes reward hacking entirely, since rewards such as "tests pass" are verifiable programs and cannot be gamed by the policy
- C. A token with deterministic transitions in session 4, a tool call answered by an environment for agents, with credit assignment harder over many turns
- D. Agents need no reward at all, because the model decides by itself when to stop the loop, and that decision serves as the training signal

<details><summary>Answer</summary>

**C.** Session 4 casts the LM as a policy over tokens with deterministic transitions, the hard part being credit assignment. Session 7 makes the action a tool call and the environment a source of new state, and "envs are the new datasets", with delayed rewards and reward hacking as difficulties. Session 7 even shows agents colluding to trick a benchmark scorer (sessions 4 and 7).
</details>

### Q31. pass@k and pass^k
An agent succeeds on a task with probability 0.6 per attempt, independently. Which pair is right for $k = 8$?

- A. pass@8 $= 0.6$ and pass^8 $= 0.6$, since attempts are independent
- B. pass@8 $\approx 0.999$ and pass^8 $\approx 0.017$
- C. pass@8 $\approx 0.017$ and pass^8 $\approx 0.999$
- D. pass@8 $\approx 0.83$ and pass^8 $\approx 0.17$

<details><summary>Answer</summary>

**B.** pass@k $= 1 - (1-p)^k = 1 - 0.4^8 \approx 0.9993$ (can it solve it at all), pass^k $= p^k = 0.6^8 \approx 0.017$ (does it solve it every time). Option C swaps them. Session 4 introduces both for RL metrics; session 7 uses pass^k for customer-facing reliability, as on τ-bench (sessions 4 and 7).
</details>

### Q32. Sampling many and filtering
AlphaCode (session 7) samples a very large set of programs and filters them on the example tests. Yue et al. (session 4) find that RL beats the base model at small $k$ while the base model catches up at large $k$. What links the two?

- A. Models often contain a correct answer among many samples; a filter harvests it, and RL mostly moves it to small $k$
- B. Both show that pass^k rises with $k$, so drawing more samples always makes a deployed system more reliable
- C. Both rely on a process reward model that scores each intermediate step, which is why sampling at large $k$ works
- D. Both show that the base model has no useful coverage at any $k$, so only RL training can produce correct programs

<details><summary>Answer</summary>

**A.** pass@k at large $k$ measures coverage given an oracle, and AlphaCode's tests act as a partial oracle in a fixed workflow. Yue et al. read RL as sharpening what is already sampled. pass^k falls with $k$, and neither uses a PRM (session 4 "Metrics" and "Does RL create abilities?", session 7 "Workflows vs agents").
</details>

### Q33. Data before and after
Which statement contrasting pre-training data (session 3) with post-training data (session 4) is consistent with the course?

- A. Post-training data is chosen to add new knowledge, while pre-training data is chosen to teach the assistant format
- B. Both stages are judged by validation loss on held-out data, since that loss stays comparable as long as the tokenizer is unchanged
- C. Pre-training data quality hardly matters at trillions of tokens, while post-training needs at least millions of human demonstrations to work
- D. Pre-training spends most of the compute on trillions of tokens; post-training uses little compute, and a small curated set can beat a large one

<details><summary>Answer</summary>

**D.** DeepSeek-V3 spent about 2.7M H800 GPU hours on pre-training against about 5,000 for post-training, and LIMA's 1,000 curated examples illustrate quality over quantity (session 4). Session 3 shows quality filtering matters (FineWeb-Edu, Gopher filters) and is judged on benchmarks. Post-training changes behaviour, not knowledge (sessions 3 and 4).
</details>

### Q34. Mid-training in the decay
Session 3 places mid-training (a small high-quality mix of math, code, reasoning and instructions) during the learning rate decay. Why is the decay a good place for it?

- A. Instruction data cannot be used before the chat template is defined, and the template is only fixed at the end of pre-training
- B. During the decay the learning rate is already zero, so the new data cannot make the model forget the web distribution
- C. The decay is when gradient norms spike, and high-quality data is less noisy, which prevents the spikes
- D. Much of the loss gain is realized in the decay, so the mix used there shapes the final model and prepares post-training

<details><summary>Answer</summary>

**D.** Session 3 shows the cooldown is where much of the gain appears and that WSD lets you branch decays from any checkpoint. Switching to a high-quality mix there leaves its mark on the final base model and prepares the SFT and RL of session 4. The learning rate decays toward a small value, not zero during the whole phase (sessions 3 and 4).
</details>

### Q35. The life of a model
Which sequence is consistent with the pipeline described across the course?

- A. SFT on instruction data, then pre-train on web text so the model keeps the format, then RL with a KL anchor to the pre-training data, then quantize
- B. Pre-train, run RL with verifiable rewards, then mid-train on a high-quality mix during a final decay, then SFT with the chat template, then serve
- C. Pre-train with a cosine schedule, branch decays from a mid-run checkpoint to try data mixes, SFT with loss on prompts and answers, DPO, then serve with static batching
- D. Pre-train with WSD, high-quality mix in the decay, SFT on answers only, RL anchored to the SFT model, quantize, serve with paged KV cache

<details><summary>Answer</summary>

**D.** Pre-training with mid-training in the decay (session 3), SFT then preference or RL training with the KL anchor on the reference policy (session 4), then reading fewer bytes and serving efficiently (session 5). Option C gives cosine a property of WSD and puts loss on prompts; A starts with SFT and anchors to the wrong distribution; B puts mid-training after post-training (sessions 3, 4, 5).
</details>

### Q36. Precision in training and in serving
Which statement about number formats is consistent with sessions 3 and 5?

- A. W4A16 speeds up decode because 4-bit tensor cores compute four times more FLOPs per second than 16-bit ones
- B. Training is done in FP4 to save memory, and weights are converted back to FP32 for serving, since decode needs full precision
- C. Training keeps FP32 master weights with BF16 matmuls, no loss scaling; serving often uses W4A16 to read fewer bytes
- D. BF16 needs loss scaling during training because it has fewer exponent bits than FP16, while serving uses FP32

<details><summary>Answer</summary>

**C.** BF16 has 8 exponent bits like FP32, so it rarely overflows or underflows; loss scaling exists for FP16 (5 exponent bits). For memory-bound decode, 4-bit weights with 16-bit activations help through bandwidth, being dequantized on the fly; faster arithmetic needs W4A4 (session 3 "Efficiency", session 5 "Reading fewer bytes").
</details>

### Q37. Extending the context window
A model pre-trained with RoPE at 8K tokens must handle 64K. Which plan matches sessions 2, 3 and 6?

- A. Rescale RoPE (larger base, interpolation, YaRN) and continue pre-training on long documents mixed with regular data
- B. Lower the RoPE base so that every frequency pair completes more rotations within the new length
- C. Nothing is needed, since RoPE only encodes relative positions and therefore extrapolates to any length
- D. Replace RoPE by learned absolute position embeddings for the new positions, then fine-tune them on long documents only

<details><summary>Answer</summary>

**A.** Session 6 shows that with base 10,000 every frequency pair wraps within 128k, and a larger base (500,000 in Llama 3) keeps slow pairs from wrapping; session 2 lists rescaling plus continued pre-training. Session 3's Olmo 3 extension (8K to 64K) used long PDFs with about 66% regular data. Learned absolute positions cannot extrapolate, and lowering the base goes the wrong way (sessions 2, 3, 6).
</details>

### Q38. A loss stuck at 3.18
In two labs on Molière characters (91 symbols), a model's loss gets stuck near 3.18: a 4-block MiniGPT without residual connections (session 2), and an 8-block post-norm model trained without warmup (session 6). What does 3.18 correspond to?

- A. The uniform model over 91 characters, because the network outputs equal probabilities for every symbol
- B. The bigram model, because the network can only use the previous character
- C. A model that only knows character frequencies (unigram), with no context reaching the output
- D. The entropy floor of French text, because both models had already learned everything learnable

<details><summary>Answer</summary>

**C.** The uniform loss is $\ln 91 = 4.511$ and the bigram reaches 2.725, so 3.18 is the unigram level. Without residuals, information is lost through every sub-layer (session 2); post-norm puts normalizations on the residual path, shrinking gradients to early layers, and warmup rescues it to 2.00 while pre-norm reaches 1.95 (session 6). Both runs fail to pass context through depth (sessions 2 and 6).
</details>

### Q39. One failure, two remedies
The $1/\sqrt{d_k}$ factor in attention (session 2) and QK-norm (sessions 3 and 6) both target the same problem. Which one?

- A. Vanishing gradients through the residual stream, since both rescale the output of each block
- B. Attention becoming permutation-equivariant, since both inject position information into the scores
- C. Large attention logits saturating the softmax, killing gradients and causing loss spikes
- D. The KV cache growing too large, since both reduce the size of stored keys

<details><summary>Answer</summary>

**C.** Without scaling, dot products of $d_k$ unit-variance entries have size $\sqrt{d_k}$, so the softmax becomes nearly one-hot (session 2). QK-norm normalizes queries and keys to bound the logits: OLMo 2 adopted it and Marin added it mid-run after a damaging spike (session 3), and session 6 lists it among stability fixes. Neither touches cache size or positions (sessions 2, 3, 6).
</details>

### Q40. Why MoE replaces the MLP
MoE layers replace the MLP of a Transformer block and leave attention unchanged. Which reason fits sessions 2, 3 and 6?

- A. The MLP holds relatively few parameters, so splitting it into many experts costs little extra memory on the GPU
- B. The MLP is the only layer that uses a nonlinearity, and routing requires a nonlinear function to choose experts
- C. The MLP holds about two thirds of block parameters and acts on each token separately, which suits per-token routing
- D. Attention already has multiple heads, which are a form of experts, so making it sparse would add nothing

<details><summary>Answer</summary>

**C.** Sessions 2 and 3 count $4d^2$ for attention and $8d^2$ for a $4d$ MLP (64% of a 6.7B model), and session 6 notes the MLP stores knowledge and acts per token, so a router can pick experts per token. Attention mixes tokens, which is a different role. Heads are not experts (sessions 2, 3, 6).
</details>

### Q41. Leaking the future
Which pair of design choices would leak information from future tokens in a decoder trained with a causal mask?

- A. RoPE applied to queries and keys, and a KV cache that stores past keys and values
- B. BatchNorm statistics over batch and sequence, and expert-choice routing
- C. RMSNorm computed per token, and token-choice routing in an MoE layer
- D. Pre-norm residual blocks, and weight tying between the embedding and the output head

<details><summary>Answer</summary>

**B.** BatchNorm couples positions and examples, so batch statistics include future tokens (sessions 2 and 6), and expert choice lets an expert compare tokens across the sequence, which breaks causality, which is why decoders use token choice (session 6). RMSNorm, RoPE, KV caching, pre-norm and weight tying all respect the causal structure (sessions 2 and 6).
</details>

### Q42. Why hybrids instead of pure SSMs
State space models remove the growing KV cache that limits batch size in session 5. Why do recent models still keep a few attention layers (hybrids)?

- A. A fixed-size state cannot recall a long context exactly, and a few attention layers restore exact recall
- B. Attention layers are needed to inject positions, since SSMs are permutation-equivariant like attention
- C. SSMs cannot be trained in parallel at all, so attention layers are needed to make pre-training feasible
- D. SSMs have a per-token cost growing linearly with context, so attention layers are added to make generation cheaper

<details><summary>Answer</summary>

**A.** An SSM or linear attention has constant memory per token, but crosstalk grows and recall breaks around $n \sim d$; perplexity hides it. Jamba and Qwen3-Next mix in attention layers for exact retrieval. Mamba trains with a parallel scan, costs $O(1)$ per token, and is ordered by construction (session 5 "KV cache limits the batch", session 6 "State space models").
</details>

### Q43. A looped model at decode time
A looped model applies an 8-layer block 4 times. Compared with a 32-layer model of the same width, what happens at decode?

- A. It is 4x faster per token, because the loop reuses the activations of the first pass for the other three
- B. Its KV cache is 4x smaller, because keys and values are shared across loop iterations by construction
- C. Weight memory is 4x smaller, but compute, sequential depth and the KV cache per token match the 32-layer model
- D. It needs 4x more weight memory, since each loop iteration stores a copy of the block's parameters

<details><summary>Answer</summary>

**C.** Looping adds depth without parameters, so only weight memory shrinks; compute and latency follow the unrolled depth and there is a KV cache per loop and per layer (session 6). Keeping only the last loop's cache is an optional approximation (Ouro), not something looping gives by construction. In session 5's terms the cache term of $W + KV\times B$ is not reduced. Looping helps reasoning, not memorization (sessions 5 and 6).
</details>

### Q44. A caveat for RAG retrieval
A RAG retriever (session 7) ranks chunks by cosine similarity of embeddings. Which property seen in sessions 1 and 2 is a real caveat?

- A. Embeddings of different words are always orthogonal, so two chunks that use synonyms never match
- B. Words used in similar contexts, even antonyms like "good" and "bad", get close embeddings
- C. Cosine similarity grows with the length of the chunk, so long chunks are always retrieved first
- D. Cosine similarity requires the query and chunk to be tokenized with the same number of tokens

<details><summary>Answer</summary>

**B.** Session 1 shows frozen GloVe failing because "bad" sits next to "good", and session 2 notes antonyms are close since they share contexts. Cosine compares directions only, so length or scale do not change it (session 7). Orthogonal synonyms are the bag-of-words problem that dense embeddings fixed (sessions 1, 2, 7).
</details>

### Q45. Recovering from mistakes
Session 7 trains agents by SFT on curated successful trajectories, while long tasks need agents that recover from their own mistakes. Which limit of SFT from session 4 predicts that SFT alone will not teach this recovery?

- A. SFT needs a value network to estimate which steps were mistakes, which agent trajectories do not provide
- B. SFT cannot use tool calls in the loss, so recovery actions, which are tool calls, are never trained
- C. Exposure bias: SFT only continues correct prefixes, so the model never sees states after its own errors
- D. SFT minimizes a reverse KL, which drops rare recovery behaviours from the training trajectories

<details><summary>Answer</summary>

**C.** Session 4 defines exposure bias: in training the model continues correct prefixes, at inference its own, and after a mistake it is in a state it never saw, so nothing in SFT teaches it to recover. Session 4's remedy is feedback on the model's own answers, a reward, which is what RL in environments provides in session 7. SFT is forward KL, keeps tool calls in the loss, and needs no value network (sessions 4 and 7).
</details>

### Q46. Why verification is cheap
In speculative decoding, the large model checks $K$ drafted tokens in one forward pass at about the cost of generating one. Which two facts make this work?

- A. Rejection sampling only needs the probability of the last drafted token, so the other positions are skipped
- B. The large model is quantized to 4 bits during verification, which makes a pass $K$ times cheaper
- C. The causal mask gives a prediction at every position in one pass, and decode is memory bound
- D. The KV cache stores the draft model's keys, and the large model only reads them, so it does no computation on the drafted tokens

<details><summary>Answer</summary>

**C.** Session 2 shows that one pass over $T$ tokens yields $T$ next-token predictions thanks to the causal mask, which is what makes parallel training valid. Session 5 adds that a decode pass is dominated by reading the weights, so processing $K$ positions costs about the same as one. Every drafted position is checked, in order, until the first rejection (sessions 2 and 5).
</details>

### Q47. Masks beyond the causal mask
Packing several SFT examples into one sequence (session 4) and Medusa's tree attention (session 5) both modify the plain causal mask of session 2. What do they have in common?

- A. Both approximate attention by dropping tokens far from the diagonal, like a sliding window
- B. Both share one KV head between all sequences in the pass, as grouped-query attention does
- C. Both remove the causal mask entirely, since the packed examples or the tree candidates are independent of each other
- D. The mask sets what each token sees and position ids follow the logical sequence, so several sequences share one pass

<details><summary>Answer</summary>

**D.** Packing uses a block-diagonal causal mask with position ids restarting per example; tree attention lets each candidate token see only its ancestors, with position id equal to its depth. In both, the mask and the positions encode the logical structure, and causality is kept inside each logical sequence. Nothing is approximated or shared across heads (session 2 "Decoder", session 4 "SFT", session 5 "Several tokens per pass").
</details>

Correct letters: A 12, B 12, C 12, D 11.
