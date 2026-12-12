# Practice quiz, Session 5: Decoding and inference optimization (44 questions)

### Q1. Latency metrics
A user pastes a 50,000-token code base and asks a yes/no question that the model answers in 3 tokens. Which metric captures almost all of their wait?

- A. Goodput, because the request must meet the provider's latency target to count
- B. GPU throughput, because the prompt tokens are summed over all users served
- C. TPOT, because each of the few output tokens has to read a very large KV cache
- D. TTFT, because the wait is dominated by the prefill of the long prompt

<details><summary>Answer</summary>

**D.** End-to-end latency is $\text{TTFT} + n\cdot\text{TPOT}$, and with $n=3$ the second term is tiny while TTFT includes processing 50k prompt tokens. TPOT matters for long answers, and goodput and GPU throughput are provider-side metrics, not what one user waits for (section 0).
</details>

### Q2. User side vs provider side
Which two metrics describe the provider side (cost) rather than the user side (latency)?

- A. TPOT and end-to-end latency
- B. GPU throughput and goodput
- C. TTFT and goodput
- D. TTFT and TPOT

<details><summary>Answer</summary>

**B.** GPU throughput (tokens per second summed over users, equivalent to tokens per dollar) and goodput (throughput counting only requests meeting latency targets) are the provider metrics. TTFT, TPOT and end-to-end latency are what a single user experiences (section 0).
</details>

### Q3. Temperature
The logits are divided by a temperature $T$ before the softmax. What happens as $T \to 0$?

- A. The distribution becomes a one-hot on the argmax token, which is greedy decoding
- B. Nothing changes, since dividing every logit by the same number preserves the softmax
- C. Low-probability tail tokens gain mass relative to the most likely token
- D. The distribution becomes uniform over the vocabulary, maximizing diversity

<details><summary>Answer</summary>

**A.** Dividing by a small $T$ amplifies the gaps between logits, so the largest one takes all the mass. Uniform is the $T\to\infty$ limit, and C describes $T>1$. B confuses division with subtraction: subtracting a constant preserves the softmax, dividing does not (section 1, Sampling).
</details>

### Q4. Why truncate the distribution
For a next-token distribution such as (Cat 0.35, Dog 0.25, Rat 0.15, ..., Chair 0.01, Car 0.01, Pool 0.005 and a long tail), what problem do top-k and top-p truncation address?

- A. Tail tokens are each unlikely but together carry real mass, and sampling one derails the text
- B. Sampling is non-deterministic, and truncation makes the output reproducible
- C. A softmax over the full vocabulary is too slow, and truncation saves compute
- D. The output must follow a format such as JSON, and truncation removes the tokens that would break it

<details><summary>Answer</summary>

**A.** The point of the example is that the long tail collectively has real probability, and drawing from it produces off-topic tokens. Truncation still samples, so it is not deterministic, it is not about speed, and format guarantees come from constrained generation with masks (section 1, Sampling).
</details>

### Q5. Greedy vs beam search
Prompt "I drank a cup of". First word: hot 0.45, coffee 0.40, the 0.15. After "hot": chocolate 0.40, tea 0.35, water 0.25. After "coffee": this 0.80, and 0.15, with 0.05. What does beam search with width 2 return for two words?

- A. "coffee this", since beam search ranks sequences by the last-step probability 0.80
- B. "hot tea", probability about 0.16, since the beam keeps the second-best word at each step
- C. "hot chocolate", probability 0.18, the same sequence greedy decoding finds
- D. "coffee this", probability 0.32, since its full-sequence probability beats the greedy path

<details><summary>Answer</summary>

**D.** The beam keeps "hot" and "coffee", extends both, and compares full-sequence probabilities: $0.40\times0.80=0.32$ beats $0.45\times0.40=0.18$. A gives the right words for the wrong reason, since beam search ranks by the product of probabilities, not the last factor (section 1, Greedy vs beam search).
</details>

### Q6. Drafting without a model
A user asks "Please rewrite this code but rename variable x to y". Which technique drafts candidate tokens for this request without any extra model or trained parameters?

- A. Constrained generation, which masks every token that does not appear in the prompt
- B. Prefix caching, which reuses the KV cache of the prompt blocks it shares with earlier requests from other users
- C. Prompt lookup decoding, which copies the tokens following a match of the last n-gram in the prompt
- D. Medusa, which adds heads that predict several future tokens from the last hidden state

<details><summary>Answer</summary>

**C.** Prompt lookup finds the last $n$ generated tokens in the prompt and drafts what followed them by copy, then the model verifies as in speculative decoding. It is free and ideal for editing. Medusa needs trained heads, prefix caching saves prefill but drafts nothing, and constrained generation is about formats (section 5, Prompt lookup decoding).
</details>

### Q7. Constrained generation
How does constrained generation guarantee that the output matches a JSON schema?

- A. It fine-tunes the model on JSON so that invalid outputs become very unlikely
- B. It tracks an automaton and masks to $-\infty$ every token leading to an invalid state
- C. It lowers the temperature so that structural tokens dominate the distribution
- D. It generates freely, checks the result with a parser and resamples the whole answer until it parses

<details><summary>Answer</summary>

**B.** The constraint is compiled into an automaton, and at each step a mask removes every token that would leave the language, so only valid continuations can be sampled. The other options make valid output more likely or retry, but none of them guarantees it (section 1, Constrained generation).
</details>

### Q8. Pushdown automaton
XGrammar compiles the grammar into a pushdown automaton rather than a finite automaton. Why?

- A. Regular expressions cannot be expressed as finite automata in general
- B. The adaptive token mask cache can only be indexed by stack states
- C. A pushdown automaton is faster to step through, which keeps masking cheap
- D. A stack is needed to handle nested structures such as arrays inside arrays

<details><summary>Answer</summary>

**D.** Grammars like JSON allow arbitrary nesting of brackets, which needs a stack to track. Regular expressions are exactly what finite automata handle, so A is false, and the speed of masking comes from the mask cache, not from the automaton type (section 1, XGrammar).
</details>

### Q9. Cheap masking
What makes XGrammar's token masking cheap enough not to slow decoding down?

- A. The mask is computed once per request, at the start of generation, and then kept fixed
- B. For most tokens, acceptance at an automaton node is precomputed, and only a few are checked at runtime
- C. The mask is computed inside the attention kernel, so it adds no extra memory traffic or kernel launch at all
- D. The vocabulary is restricted in advance to the characters that can appear in JSON text

<details><summary>Answer</summary>

**B.** The adaptive token mask cache stores, per automaton node, which "context-independent" tokens are accepted or rejected, and only the small set of "context-dependent" tokens must be checked against the full stack at runtime. A fixed mask per request could not follow the automaton as it moves through states (section 1, XGrammar).
</details>

### Q10. Naive generation
In the SmolLM2-135M experiment, a hand-written loop calls the model on the full sequence at every step, and the time per token grows linearly with the token index. How does the total time grow, and why?

- A. Quadratically, since step $t$ recomputes everything for all $t$ tokens so far
- B. Linearly, since each step is a single forward pass of the same model
- C. Exponentially, since each new token doubles the attention computation
- D. Linearly, since decode is memory bound and every step reads the same weights

<details><summary>Answer</summary>

**A.** Summing per-step costs proportional to $t$ gives a quadratic total (57.8 s for 300 tokens). With the KV cache in `model.generate`, the per-token time is flat and the total is linear (about 5 s). D describes the cached case, not the naive loop (section 2, Naive generation is quadratic).
</details>

### Q11. Why the KV cache is valid
Why is it valid to reuse the keys and values of past tokens instead of recomputing them at each step?

- A. The weights are frozen at inference, so any vector computed once from them stays valid for the rest of the generation
- B. Keys and values depend only on the token's identity, not on its position or context
- C. The queries of past tokens are cached as well, so their attention outputs stay fixed
- D. Under causal masking, $k_s$ and $v_s$ depend only on tokens up to $s$, so they never change

<details><summary>Answer</summary>

**D.** Causality is the key: nothing after position $s$ flows into the residual stream at $s$, so its keys and values are final. A is not enough, since with bidirectional attention new tokens would change past representations even with frozen weights. Past queries are not needed and not cached, and B is false because keys depend on the whole prefix through earlier layers (section 2, KV cache).
</details>

### Q12. KV cache size
Llama 3.1 8B has 32 layers and 8 KV heads of dimension 128, stored in bf16. What is its KV cache per token?

- A. 128 KiB
- B. 512 KiB
- C. 32 KiB
- D. 64 KiB

<details><summary>Answer</summary>

**A.** $2\,(k,v)\times 2\text{ bytes}\times 8\times128\times32 = 131{,}072$ bytes $=128$ KiB. 512 KiB is Llama 2 7B with 32 KV heads, and 64 KiB forgets either the factor for $k$ and $v$ or the 2 bytes (section 2 table, section 4 GQA).
</details>

### Q13. Decode on the roofline
On an H100 (3.35 TB/s, 989 TFLOP/s dense BF16), roughly what fraction of peak compute does single-sequence decode reach?

- A. About 1/30
- B. About 1/3000
- C. About 1/3
- D. About 1/300

<details><summary>Answer</summary>

**D.** Decode has $A_i\approx1$ FLOP per byte, and the ridge is at $989/3.35\approx300$, so on the bandwidth roof it reaches about $3.35$ TFLOP/s, about 1/300 of peak (section 2, Roofline).
</details>

### Q14. Prefill on the roofline
A 2,000-token prompt is prefilled for one user on an H100. Where does it sit on the roofline?

- A. Compute bound, but only if at least 300 users are batched together, as for batched decode
- B. Memory bound, because each prompt token brings its own KV cache to read
- C. Memory bound, because $A_i\approx 1$ for any single sequence whatever its length
- D. Compute bound, since each weight serves about $2L$ FLOPs, so $A_i\approx 2{,}000$, past the ridge

<details><summary>Answer</summary>

**D.** In prefill all $L$ prompt tokens share each weight load, giving $A_i\approx L$, well past the ridge of about 300. $A_i\approx1$ is for decode of a single token, and the need for batching (A) is a decode problem (section 2, Arithmetic intensity).
</details>

### Q15. Roofline formula
On the roofline plot, for an arithmetic intensity $A_i$ below the ridge, the attainable performance is:

- A. the memory bandwidth divided by $A_i$
- B. the memory bandwidth multiplied by $A_i$
- C. constant, equal to the compute peak of 989 TFLOP/s
- D. the compute peak divided by $A_i$

<details><summary>Answer</summary>

**B.** Left of the ridge the cores wait for data, so FLOP/s $=$ (bytes/s) $\times$ (FLOP/byte) $= 3.35\text{ TB/s}\times A_i$, a line of slope 1 in log-log. The constant peak only applies right of the ridge (section 2, Roofline).
</details>

### Q16. Limits of batching
Batching $B$ decoding sequences raises the arithmetic intensity on the weights to about $B$. What limits how large $B$ can get?

- A. Attention cost grows quadratically with $B$ because the sequences attend to each other
- B. The weights must be duplicated in GPU memory for every sequence added to the batch
- C. Above a handful of sequences, decode becomes compute bound and the step time explodes with the batch size
- D. Each sequence has its own KV cache, which cannot be shared, is read every step and fills memory

<details><summary>Answer</summary>

**D.** Weights are read once and shared by the batch, but every sequence adds its own cache to the bytes read and the memory used. In the Llama 2 7B table the KV cache is 84% of memory at $B=64$ and decode is still memory bound, so C is wrong (section 2, Batching and the KV cache bottleneck).
</details>

### Q17. Back-of-the-envelope throughput
Weights 14 GB, KV cache 1 GB per sequence, $B=16$, bandwidth about 3.35 TB/s. With the lecture's model, what is the provider throughput?

- A. About 100 tok/s
- B. About 1,600 tok/s
- C. About 3,800 tok/s
- D. About 16,000 tok/s

<details><summary>Answer</summary>

**B.** Memory $= 14 + 16\times1 = 30$ GB, step about 10 ms, user throughput about 100 tok/s, provider throughput $16\times100\approx1{,}600$ tok/s. 100 is the per-user figure, and 3,800 comes from forgetting the KV cache in the memory read each step (section 2, Memory, latency and throughput).
</details>

### Q18. Reading the batching table
For Llama 2 7B on one H100 with 2k tokens per sequence, going from $B=1$ to $B=64$, which statement matches the lecture's table?

- A. The step time stays near 4 ms, since weights dominate memory traffic at every batch size
- B. Per-user speed is unchanged, since the step time is set by reading the weights
- C. Per-GPU throughput grows about 64 times, since each weight read now serves 64 sequences
- D. Per-GPU throughput grows by more than 11 times while per-user speed drops by more than 5 times

<details><summary>Answer</summary>

**D.** Per GPU goes from 230 to 2,608 tok/s and per user from 230 to 41 tok/s, because the step time grows from 4.3 to 24.5 ms as the KV cache comes to dominate the bytes read. The growth is far from 64 times precisely because of the cache (section 2, Memory, latency and throughput).
</details>

### Q19. The latency/cost frontier
In the InferenceX plot of tokens per dollar against tokens per second per user, every hardware curve decreases. What explains this shape?

- A. At high interactivity prefill dominates the GPU time, and prefill is compute bound and expensive per generated token
- B. Higher interactivity requires lower-bit quantization, which reduces the tokens a dollar buys
- C. Higher per-user speed means smaller batches, so each byte read serves fewer tokens and cost per token rises
- D. Faster interconnects cost more per hour, so the fastest systems are more expensive per token

<details><summary>Answer</summary>

**C.** The frontier is the batching trade-off of the Llama 2 table: small batches give fast per-user decode but poor use of each weight read, large batches the reverse. There is no single model speed on a GPU, only a point on this curve (sections 0 and 2).
</details>

### Q20. What FlashAttention saves
What is the main saving of FlashAttention compared with naive attention?

- A. It caches keys and values across requests that share a common prefix
- B. It reduces attention from quadratic to linear FLOPs in the sequence length, as a sliding window would
- C. It never writes the $T\times T$ score and probability matrices to HBM, working in SRAM
- D. It replaces the softmax by a low-rank approximation, reducing the FLOPs

<details><summary>Answer</summary>

**C.** Naive attention is memory bound ($A_i\approx d/2$) because it materializes $Z$ and $P$ in HBM. FlashAttention is exact and does the same quadratic FLOPs, but fuses the kernels so only the output goes back to HBM. A is prefix caching (section 2, FlashAttention).
</details>

### Q21. Online softmax
Why can the attention output for one query be accumulated in a single pass over the keys, without storing the scores?

- A. The maximum score is known in advance from the previous decoding step, so the sums never need rescaling
- B. The output is a ratio of two sums, $\sum_s e^{z_s}$ and $\sum_s e^{z_s}v_s$, which can be accumulated
- C. The scores arrive in decreasing order, so the maximum is always the first one
- D. Softmax is a linear function of the scores, so it can be applied block by block

<details><summary>Answer</summary>

**B.** Writing $o = \sum_s e^{z_s}v_s / \sum_s e^{z_s}$ turns softmax-weighted averaging into two running sums $\ell$ and $\omega$, and the output is $\omega/\ell$ at the end. Softmax is not linear, and nothing guarantees the order or the max in advance (section 2, Online softmax).
</details>

### Q22. Rescaling in the robust online softmax
In the robust online softmax, a new block contains a score larger than the running max, so $m_j > m_{j-1}$. What happens to the $\ell$ and $o$ accumulated so far?

- A. They are multiplied by $e^{m_{j-1}-m_j}$, which is below 1, to express them relative to the new max
- B. They are divided by $e^{m_{j-1}-m_j}$, which increases them to match the new max
- C. They are discarded, and all the earlier blocks are reloaded from HBM and recomputed with the new max
- D. They are left unchanged, since the max cancels in the final ratio anyway

<details><summary>Answer</summary>

**A.** The old sums contain terms $e^{z_s-m_{j-1}}$; multiplying by $e^{m_{j-1}-m_j}$ turns them into $e^{z_s-m_j}$, consistent with the new block. D is tempting, but the max only cancels if numerator and denominator are all expressed relative to the same max, which is exactly what the rescaling ensures (section 2, Robust online softmax).
</details>

### Q23. Subtracting the max
Why do softmax implementations subtract the maximum score before exponentiating?

- A. To get a cheaper approximation of the softmax for long sequences
- B. To make the attention weights sparse by zeroing out the small scores
- C. To avoid overflow of $e^{z}$, with an unchanged result since $e^{-M}$ cancels
- D. To play the same role as the $1/\sqrt{d_H}$ scaling of the scores

<details><summary>Answer</summary>

**C.** This is the robust softmax: shifting all scores by $M$ multiplies numerator and denominator by the same $e^{-M}$, so the result is exact and the exponentials stay bounded by 1 (section 2, Robust softmax).
</details>

### Q24. Continuous batching
What does continuous batching do when one request in the batch emits `<eos>`?

- A. It moves the finished request's KV cache to CPU memory so it can be reused by prompt caching
- B. It leaves the slot idle until the longest request in the batch finishes, then starts a new batch
- C. It frees the request's KV cache and fills the slot with a new request, whose prefill is chunked
- D. It pads the finished request with extra tokens so that all sequences keep the same length

<details><summary>Answer</summary>

**C.** The free slot is filled right away, and the newcomer's prefill is split into chunks interleaved with the other requests' decode steps so they do not stall. B describes the static batching problem that continuous batching fixes (section 3, Continuous batching).
</details>

### Q25. Prefill/decode disaggregation
Why might a serving system run prefill and decode on different GPUs?

- A. Decode needs a full copy of the weights on every GPU, while prefill only needs the attention layers
- B. Prefill does not produce any KV cache, so nothing has to be transferred between the two
- C. Prefill is compute bound and decode memory bound, so mixing them on the same GPUs is inefficient
- D. Decode is compute bound and needs the GPUs with the highest FLOP rate available

<details><summary>Answer</summary>

**C.** The two phases have opposite hardware profiles, so disaggregation runs each where it fits, at the price of transferring the KV cache from prefill GPUs to decode GPUs. B is backwards: prefill is precisely what builds the cache (section 3, Continuous batching).
</details>

### Q26. PagedAttention
Which problem does PagedAttention (vLLM) solve?

- A. Long-context attention is slow, so it skips pages of distant tokens
- B. KV entries take too many bytes, so it stores them compressed in 4-bit pages
- C. Reserving contiguous memory for each request's maximum length wastes it through fragmentation
- D. The weights do not fit on one GPU, so it pages layers in and out from CPU memory as they are needed

<details><summary>Answer</summary>

**C.** Like OS paging, it splits the cache into fixed blocks mapped through a block table to any free physical block, so waste is at most one partial block per request. Less waste means more requests fit, a bigger batch and higher throughput. It changes neither the number of bytes per entry nor which tokens are attended (section 3, PagedAttention).
</details>

### Q27. Prefix caching
The stored prompt's blocks hash to `a4e 823 3bc 2cc a66 90f`, and a new request's blocks hash to `a4e 823 3bc 76a 8c5 90f`. How many blocks of KV cache can be reused?

- A. 3: only the first three blocks
- B. 2: the third block's cache also depends on the fourth block
- C. 4: the first three blocks plus the final block `90f`
- D. 0: prefix caching requires the whole prompt to match

<details><summary>Answer</summary>

**A.** Reuse stops at the first mismatch because a token's keys and values depend on everything before it, so `90f` has a different cache in the new context even though its text is identical. B gets causality backwards: a block depends on earlier blocks, not later ones (section 3, Prefix caching).
</details>

### Q28. Prompt caching vs prefix caching
Which statement correctly distinguishes prompt caching from prefix caching?

- A. They are the same mechanism, named differently by API providers and inference engines
- B. Prompt caching keeps one conversation's KV cache between turns, prefix caching reuses hashed KV blocks across requests
- C. Prompt caching reuses hashed KV blocks across users, prefix caching keeps one conversation's cache between turns
- D. Prompt caching stores the generated answers to repeated questions, while prefix caching stores the KV caches of shared prompts

<details><summary>Answer</summary>

**B.** Prompt caching avoids re-prefilling the conversation at each turn (billed cheaper, expires after minutes to an hour). Prefix caching hashes prompt blocks and recycles caches across requests that share a prefix, such as a system prompt. C swaps the two (section 3).
</details>

### Q29. Weight-only quantization
A W4A16 scheme stores weights in 4 bits and computes in 16 bits. Why does it speed up decode?

- A. 4-bit multiplications run faster than 16-bit ones on the tensor cores
- B. It reduces the number of FLOPs needed for each generated token
- C. It also divides the size of the KV cache by a factor of 4
- D. Decode is memory bound, and each step reads 4 times fewer bytes of weights

<details><summary>Answer</summary>

**D.** Weights are dequantized on the fly, so the arithmetic is unchanged and still 16-bit, but the step time is set by bytes read. Faster 4-bit arithmetic is the W4A4 case, and quantizing the cache is a separate trick (section 4, Weight quantization).
</details>

### Q30. Block-wise scales
In $W = S\,(W_q - C)$, why are the scale $S$ and center $C$ shared per block of weights rather than per whole tensor?

- A. Per-block scales take less memory than a single per-tensor scale
- B. Each block gets a grid fitted to its own range, better precision at the cost of storing more scales
- C. A single tensor-wide scale cannot represent zero on a 4-bit grid
- D. Blocks that have their own scales can skip dequantization entirely

<details><summary>Answer</summary>

**B.** With only 16 values available, fitting the grid to a small block's range keeps more resolution. Smaller blocks are more precise but add overhead, which GGUF k-quants reduce by quantizing the block scales themselves per super-block. A is backwards (section 4, Weight quantization).
</details>

### Q31. GQA
Llama 2 7B and Llama 3.1 8B both have 32 layers and 32 query heads of size 128, but Llama 3.1 8B has only 8 KV heads. What is the effect?

- A. The KV cache is divided by 4, since keys and values are stored in 4 bits
- B. The KV cache is unchanged, since GQA only reduces the computation of the queries
- C. The KV cache is divided by 32, since all the query heads share one single key and value head
- D. The KV cache is divided by 4, since each group of 4 query heads shares one key and value head

<details><summary>Answer</summary>

**D.** 32 query heads over 8 KV heads gives groups of 4, and the cache goes from 512 to 128 KiB per token. C describes MQA (Falcon 7B, one KV head), and A confuses GQA with cache quantization (section 4, GQA).
</details>

### Q32. MLA scores
How does MLA compute attention scores from its compressed cache without rebuilding the full keys?

- A. It caches $c_s = W_K^D x_s$ and moves the up-projection to the query: $z_s = ({W_K^U}^\top W_Q x)\cdot c_s$
- B. It shares one key and value head among each group of query heads, so fewer keys exist
- C. It caches only the keys of the most recent $w$ tokens and recomputes the older ones from the residual stream when needed
- D. It caches keys in low precision and dequantizes them on the fly before each dot product

<details><summary>Answer</summary>

**A.** The low-rank factorization $W_K\approx W_K^UW_K^D$ lets the up-projection be applied to the query once instead of to every cached key. D is KV quantization, B is GQA and C is sliding window, all different ways to shrink the cache (section 4, MLA).
</details>

### Q33. One latent for keys and values
Why does MLA enforce $W_V^D = W_K^D$?

- A. So that rotary position embeddings can be applied directly to the latent
- B. So that one latent vector per token and layer is cached for both keys and values
- C. So that attention stays exact despite the low-rank factorization
- D. So that keys and values share the same SVD, making the factorization lossless

<details><summary>Answer</summary>

**B.** With the same down-projection, $c_s$ serves both $z_s$ and $o = \mathrm{softmax}_s(z_s)W_V^Uc_s$, so the cache holds one small latent (576 numbers in DeepSeek-V3) instead of separate keys and values for 128 heads. The factorization is a low-rank approximation, not exact or lossless (section 4, MLA).
</details>

### Q34. Sliding window attention
Mistral 7B uses a sliding window of 4,096 tokens and has 32 layers. Which statement is correct?

- A. Tokens more than 4,096 positions back can never influence the current prediction
- B. The KV cache still grows with the full sequence, but each new token's attention costs a constant amount of compute and memory
- C. The cache stops growing at 4,096 tokens, and information can travel about $4{,}096\times32\approx131$K tokens back
- D. Information can reach back about $4{,}096 + 32$ tokens, one extra position per layer

<details><summary>Answer</summary>

**C.** Each layer looks $w$ tokens back at the previous layer's outputs, which themselves looked $w$ back, so the reach compounds to $w\times L$. Only the last $w$ tokens need to be kept, so the cache is capped, which is why A and B are wrong (section 4, Sliding window attention).
</details>

### Q35. Attention sinks
Window attention that caches only the most recent tokens breaks down once the text exceeds the cache. What does StreamingLLM keep to fix this?

- A. The KV of the first few tokens, which act as attention sinks, plus a recent window
- B. The tokens that received the highest attention scores in the last layer only
- C. The KV of every 32nd token, giving a sparse view of the whole history
- D. A compressed summary vector of all the evicted tokens, plus a recent window

<details><summary>Answer</summary>

**A.** The initial tokens receive strong attention even when they are not semantically important, and evicting them breaks the model. Keeping a few of them plus a recent window recovers performance and handles up to 4 million tokens (section 4, More tricks).
</details>

### Q36. Speculative decoding example
After "The cat sat on the", the draft model proposes "mat and fell asleep on it". In one pass, the large model predicts mat, and, fell, asleep, quickly at those positions. How many new tokens does this step produce?

- A. 7
- B. 4
- C. 5
- D. 6

<details><summary>Answer</summary>

**C.** "mat and fell asleep" are accepted (4), and the first disagreement "on" is replaced by the large model's "quickly" (1 more). The drafted "it" after the rejection is thrown away (section 5, Speculative decoding).
</details>

### Q37. Acceptance probability
A drafted token $x$ has draft probability $q(x)=0.5$ and large-model probability $p(x)=0.2$. With what probability is it accepted?

- A. 1
- B. 0.3
- C. 0.4
- D. 0.2

<details><summary>Answer</summary>

**C.** Acceptance is $\min(1, p(x)/q(x)) = \min(1, 0.2/0.5) = 0.4$. It would be 1 only if $p(x)\ge q(x)$; 0.2 is $p(x)$ alone and 0.3 is $|p-q|$ (section 5, Using rejection sampling).
</details>

### Q38. What rejection sampling guarantees
Speculative decoding with sampling accepts with $\min(1, p/q)$ and, on rejection, resamples from $\max(0, p-q)$. What distribution do the final tokens follow?

- A. An average of $p$ and $q$ weighted by the acceptance rate
- B. An approximation of $p$ whose error shrinks as the draft model improves
- C. The draft distribution $q$, corrected only on the rejected tokens
- D. Exactly the large model's distribution $p$

<details><summary>Answer</summary>

**D.** The scheme reproduces $p(x)$ exactly, so it is lossless. A better draft only increases how many tokens are accepted per pass, that is the speedup, not the quality (section 5, Using rejection sampling).
</details>

### Q39. Medusa
How does Medusa differ from standard speculative decoding?

- A. It replaces the separate draft model with extra heads on the last hidden state that predict tokens further ahead
- B. It skips the verification step and accepts the heads' predictions directly
- C. It uses a smaller copy of the model, obtained by distillation from the large one, as the draft that is then verified
- D. It drafts by copying n-grams from the prompt instead of running any model at all

<details><summary>Answer</summary>

**A.** Medusa heads predict the tokens after the next one, their top-k predictions are combined into candidates, and all are verified in one pass with tree attention, keeping the longest accepted prefix. D is prompt lookup, and verification is still there (section 5, Medusa).
</details>

### Q40. MoE and batch size
DeepSeek-V3 routes each token to 8 of 256 routed experts. Why does decoding need about 10,000 sequences in flight?

- A. Each expert sees about $B/32$ tokens per step and needs about 300 to reach the ridge, so $B\approx32\times300$
- B. Prefill is compute bound, so about 10,000 prompts are needed to saturate the GPUs
- C. Each expert must see every token, so the batch must cover all 256 experts about 40 times
- D. Decode is memory bound, so about 10,000 sequences are needed for the KV cache, rather than the weights, to dominate the bytes read

<details><summary>Answer</summary>

**A.** An expert's arithmetic intensity is the number of tokens it processes, and sparsity divides the per-expert batch by $256/8=32$. Reaching about 300 tokens per expert needs $B\approx 10{,}000$, which is $144$ GPUs $\times$ about 70 sequences. D has it backwards: a KV cache that dominates the bytes read is what limits batching, not its goal (section 6).
</details>

### Q41. Tree attention
The candidates "The cat sat on the mat", "The cat sat quietly" and "The cat ate the mouse" are flattened into "The cat sat on the mat quietly ate the mouse". What position id does "quietly" get, and what does it attend to?

- A. Position 3, and only "The cat sat" plus itself
- B. Position 6, and all previous tokens of the flattened sequence
- C. Position 3, and all previous tokens of the flattened sequence
- D. Position 6, and only "The cat sat" plus itself

<details><summary>Answer</summary>

**A.** Position ids follow depth in the tree ("The" 0, "cat" 1, "sat" 2, "quietly" 3), not the index in the flat sequence, and the mask lets each token see only its ancestors, so "quietly" does not see "on the mat" (section 5, Tree attention).
</details>

### Q42. MLA in the DeepSeek-V3 deployment
In DeepSeek-V3 decoding, each GPU holds the KV cache of about 70 sequences of 4,000 tokens, about 20 GB with MLA. What would happen with vanilla multi-head attention (4.8 MiB per token)?

- A. The cache would grow, but attention would become compute bound and therefore faster
- B. The cache would exceed 1 TB per GPU, so the batch would shrink and experts would fall far below the ridge
- C. The cache would roughly double to 40 GB, which still fits in the 80 GB of the GPU
- D. Nothing changes, since expert parallelism spreads each sequence's KV cache evenly over all 144 GPUs of the deployment

<details><summary>Answer</summary>

**B.** $70\times4{,}000\times4.8$ MiB is about 1.3 TB, impossible on an 80 GB GPU. Attention is data parallel, so each GPU keeps the caches of its own sequences (D is wrong). MLA is what allows the large batch that MoE sparsity requires (sections 4 and 6).
</details>

### Q43. BF16
Compared with FP16, what does BF16 change?

- A. It takes half the memory of FP16, at the cost of a smaller range
- B. It has the same layout as TF32 truncated to 16 bits by dropping exponent bits
- C. It has the same 8 exponent bits as FP32, so the same range, with 7 fraction bits instead of 10
- D. It has more fraction bits and fewer exponent bits, so more precision but less range

<details><summary>Answer</summary>

**C.** FP16 is 1/5/10 and BF16 is 1/8/7 (sign/exponent/fraction), so BF16 keeps FP32's range and gives up precision. Both are 16 bits, and going from TF32 (1/8/10) to BF16 drops fraction bits, not exponent bits (section 4, Weight quantization).
</details>

### Q44. Distillation
Why is a distilled student trained on the teacher's full distribution (cat 0.80, dog 0.15, car 0.05) rather than the hard label "cat", and what does distillation bring to inference?

- A. The hard label is noisier, and inference is faster because only the KV cache gets smaller
- B. The distribution shows which wrong classes are close, and the smaller student reads fewer bytes per token
- C. The distribution lets the student skip pretraining, and inference is faster because the student drafts tokens for the teacher
- D. The full distribution is cheaper to store than labels, and inference gets faster because the teacher is pruned afterwards

<details><summary>Answer</summary>

**B.** The soft targets carry more information than the label (a cat looks more like a dog than a car). For inference the gain is a smaller model, so fewer bytes read per token in a memory-bound decode (section 4, Distillation).
</details>

Correct letters: A 11, B 11, C 11, D 11.
