# Cheat sheet, Session 5: Decoding and inference optimization

The one idea behind everything: **decode is memory bound**. Producing one token means reading all the weights and the whole KV cache from HBM while doing about 2 FLOPs per weight. Every trick either does more work per byte read (batching, speculative decoding) or reads fewer bytes (KV cache compression, quantization, distillation).

## Metrics

- **TTFT** (time to first token): dominated by prefill of the prompt. **TPOT** (time per output token, inter-token latency): set by decode. **End-to-end latency** $= \text{TTFT} + n\cdot\text{TPOT}$ for $n$ output tokens. These three are user side.
- **GPU throughput** (tokens/s over all users, i.e. tokens per dollar) and **goodput** (throughput counting only requests that meet latency targets) are provider side.
- InferenceX plot (tokens per dollar vs tokens/s per user): every curve goes down. No single "speed" of a model on a GPU, only a latency/cost frontier, coming from batching against a memory-bound decode.

## Choosing the next token

- Logits $l_i$, optionally lowered by **penalties** (repetition, frequency) for tokens already generated. **Temperature:** $p_i = \exp(l_i/T)/\sum_j \exp(l_j/T)$. $T=1$ is the model's distribution, $T<1$ sharpens it ($T\to 0$ gives argmax, i.e. greedy), $T>1$ flattens it.
- **Top-k** and **top-p (nucleus)** truncation cut the long tail (Chair, Car, Pool...), tokens individually unlikely but collectively with noticeable mass, so that sampling does not derail. (The slides only name them. Beyond the course: top-k keeps the $k$ best, top-p the smallest set with cumulative mass $\ge p$, so its size adapts.)
- **Greedy vs beam search** ("I drank a cup of"): greedy takes hot (0.45) then chocolate (0.40), total 0.18. Beam width 2 keeps hot and coffee and finds "coffee this" $= 0.40\times 0.80 = 0.32$. Locally best is not globally best. Beam search approximates the most likely sequence at about (beam width) times the cost.
- **Constrained generation** (JSON, tool calls, regex): compile the constraint into an **automaton**, track its state, and **mask** to $-\infty$ the logits of every token that would lead to an invalid state. Output is guaranteed to parse.
- **XGrammar**: grammar to a **pushdown automaton** (a stack handles nesting). Most tokens are **context independent** (accept/reject precomputed per node), only a few **context dependent** ones are checked at runtime. Masking becomes nearly free.

## Cost of generation

- **Naive loop** (SmolLM2-135M, 300 tokens): rerun the full sequence each step, per-token time grows linearly (20 ms to 380 ms), total is quadratic, 57.8 s. `model.generate` with KV cache: flat 15 to 20 ms per token, about 5 s total.
- Attention: $q=W_Qx$, $k=W_Kx$, $v=W_Vx$, and $x_t \to x_t + W_O\sum_{s\le t}\mathrm{softmax}_s\!\left(q_t\cdot k_s/\sqrt{d_H}\right)v_s$. With causal masking $k_s, v_s$ depend only on tokens up to $s$, so they never change: cache them.
- **KV cache per token** $= 2\,(k,v) \times \text{bytes} \times n_{KV\,heads} \times d_{head} \times n_{layers}$. Llama 2 7B: $2\times2\times32\times128\times32 = 512$ KB per token, 2 GB at 4k context, for one sequence.
- **Prefill**: whole prompt in one pass, fills the cache, sets TTFT, compute bound. **Decode**: one token per pass, reads the cache, sets TPOT, memory bound.
- **Arithmetic intensity** $A_i$ = FLOPs per byte moved. $N\times N$ matmul: $A_i\approx N$. Prefill of $L$ tokens: each weight (2 bytes) used for $2L$ FLOPs, $A_i\approx L$. Decode: $A_i\approx 1$. Batch of $B$ decodes: $A_i\approx B$.
- **H100 SXM**: 3.35 TB/s HBM bandwidth, 989 TFLOP/s dense BF16 (1,979 is the sparse figure). 80 GB HBM, about 50 MB on chip. **Roofline**: performance $=\min(3.35\text{ TB/s}\times A_i,\ 989)$. **Ridge** at $989/3.35\approx 300$ FLOP/byte. Decode reaches about 1/300 of peak.

| Model | Attention | KV per token | 4k | 128k |
|---|---|---|---|---|
| Llama 2 7B | MHA, 32 KV heads × 128 | 512 KiB | 2 GiB | (64 GiB) |
| Falcon 7B | MQA, 1 × 64 | 8 KiB | | |
| Llama 3.1 8B | GQA, 8 × 128 | 128 KiB | 0.5 GiB | 16 GiB |
| DeepSeek-V3 (61 layers) | MLA, latent 576 | 69 KiB | 0.27 GiB | 8.6 GiB |
| DeepSeek-V3 if vanilla | MHA | 4.8 MiB | 19 GiB | 610 GiB |

- **Decode model**: $\text{Memory} = W + KV\times B$, step time $= \text{Memory}/\text{Bandwidth}$, user throughput $=\text{Bandwidth}/\text{Memory}$, provider throughput $= B\times$ user throughput. Example: 14 GB + 16 × 1 GB = 30 GB, about 10 ms, 100 tok/s per user, 1,600 tok/s per GPU.
- Llama 2 7B, 2k tokens, one H100: $B=1$ gives 230 tok/s user and GPU; $B=64$ gives 41 tok/s per user, 2,608 per GPU, KV is 84% of 82 GB. Provider gains more than 11×, user loses more than 5×. Each user has their own cache that cannot be shared: **the KV cache limits the batch**.

## FlashAttention (appetizer)

- Naive attention materializes $Z=QK^\top$ and $P=\mathrm{softmax}(Z)$, $T\times T$, in HBM: about $4T^2d$ FLOPs for $8T^2$ bytes moved in bf16 (4 passes over $T^2$ numbers of 2 bytes), $A_i\approx d/2$ FLOP/byte (64 for $d=128$), memory bound. FlashAttention tiles $K,V$ and $Q$ into SRAM (about 10× faster, thousands of times smaller than HBM), fuses everything, and never writes a $T\times T$ matrix. It is **exact**, not an approximation. GPT-2 attention: about 17 ms (PyTorch) vs 2 ms.
- **Online softmax**: $o = \sum_s e^{z_s}v_s / \sum_s e^{z_s}$ is a ratio of two sums, so accumulate $\ell \mathrel{+}= e^{z_s}$, $\omega \mathrel{+}= e^{z_s}v_s$, output $\omega/\ell$.
- **Robust softmax** subtracts $M=\max_s z_s$ to avoid overflow; $e^{-M}$ cancels.
- **Robust online softmax**, block $B_j$: $m_j=\max(m_{j-1},\max_{B_j}z_s)$, $\ell_j = e^{m_{j-1}-m_j}\ell_{j-1}+\sum_{B_j}e^{z_s-m_j}$, $o_j = e^{m_{j-1}-m_j}o_{j-1}+\sum_{B_j}e^{z_s-m_j}v_s$, result $o_J/\ell_J$. The factor $e^{m_{j-1}-m_j}\le 1$ rescales old sums to the new max.

## Serving many users

- Static batching wastes slots after short requests finish and mixes compute-bound prefill with memory-bound decode.
- **Continuous batching**: when a request emits `<eos>`, drop its cache and insert a new request immediately. Its prefill is **chunked** and interleaved with others' decode steps. Alternative: **prefill/decode disaggregation** on separate GPUs with KV cache transfer.
- **PagedAttention (vLLM)**: contiguous per-request reservation wastes memory three ways: reserved slots, internal fragmentation (never used up to max length), external fragmentation (gaps between requests). Like OS paging, the cache is split in fixed blocks (4 tokens in the figure) mapped by a **block table** to any physical block. Waste at most one partial block per request, so bigger batches, 2 to 4× throughput. Blocks can be shared.
- **Prompt caching**: keep a conversation's KV cache between turns (cheaper billing, expires after minutes to an hour). **Prefix caching**: hash prompt blocks, reuse matching blocks across requests, but only up to the **first mismatch**, since a token's KV depends on everything before it.
- Engines: **vLLM**, **SGLang**.

## Reading fewer bytes

- Formats (sign/exp/frac): FP32 1/8/23, FP16 1/5/10, BF16 1/8/7 (same range as FP32), FP8 E4M3 and E5M2, FP4 E2M1. More exponent = range, more fraction = precision.
- **Quantization** helps memory-bound decode. INT4: $-8..7$ evenly spaced. FP4: $\pm\{0,0.5,1,1.5,2,3,4,6\}$, denser near 0. Weights are about 0.01 to 0.1, so rescale: $W = S\,(W_q - C)$, scale $S$, center $C$, shared per block (smaller blocks: better precision, more overhead). **W4A16** saves memory and bandwidth (dequantize on the fly), **W4A4** also speeds compute with 4-bit units. GGUF k-quants quantize block scales per super-block. About 1% of weights matter much more (found from activations). PTQ vs quantization-aware training.
- **Distillation**: student matches the teacher's full distribution (cat 0.80, dog 0.15, car 0.05 says cat is closer to dog), and a smaller model reads fewer bytes.
- **GQA**: groups of query heads share one KV head (Llama 3.1: 32 query, 8 KV, cache /4). **MQA**: one KV head (Falcon). Minimal accuracy loss.
- **MLA** (DeepSeek-V2/V3): low-rank $W_K \approx W_K^UW_K^D$, cache $c_s = W_K^Dx_s$, score $z_s = ({W_K^U}^\top W_Qx)\cdot c_s$ (up-projection absorbed on the query side). Enforce $W_V^D = W_K^D$ so one latent serves keys and values, shared by all heads: 576 numbers per token per layer instead of $2\times128\times128$. DeepSeek-V2: 93.3% less KV cache, 5.76× max throughput vs DeepSeek 67B.
- **Sliding window** of $w$: linear attention cost, cache capped at $w$, reach $w\times L$ through layers (Mistral 7B: 4096, about 131K). Gemma 4: 5:1 local to global layers, only global layers keep a full cache.
- **KV cache quantization**, **cross-layer KV sharing** (another 2× over MQA), **attention sinks** (StreamingLLM keeps the first few tokens plus a recent window; pure window attention breaks once the text exceeds the cache).

## Several tokens per pass

- Checking $K$ tokens costs one pass, about as much as generating one (memory bound). **Speculative decoding**: draft with a small model, verify in one large-model pass, accept until the first disagreement and replace it with the large model's token. Example: 6 drafted, 4 accepted + 1 correction = 5 tokens per large pass. Greedy: identical output.
- **Rejection sampling**: accept drafted $x\sim q$ with $\min(1, p(x)/q(x))$, else resample from $\max(0, p-q)$ renormalized. Output is **exactly** $p$. Tokens after the first rejection are discarded.
- **Prompt lookup**: match the last $n$-gram in the prompt, draft the following $k$ tokens by copy. Free, great for editing.
- **Medusa**: extra heads on the last hidden state predict $t+1, t+2, \dots$; top-k per head form candidates, verified in one pass with tree attention, keep longest accepted prefix. Medusa-1 (frozen backbone, lossless) over 2.2×, Medusa-2 2.3 to 2.8×.
- **Tree attention**: flatten candidate tree into one sequence, mask so each token sees only its ancestors, position ids = depth in tree.

## Multi-GPU and MoE

- Data, pipeline, tensor, expert parallelism.
- **DeepSeek-V3**: 671B total, 37B active, 61 layers (3 dense + 58 MoE), 1 shared + 8 of 256 routed experts. Decode on 144 GPUs (EP144), about 2 routed experts each. Each expert sees $B\times 8/256 = B/32$ tokens; to reach the ridge (about 300) needs $B\approx 32\times300\approx 10{,}000$ sequences. Attention is data parallel (about 70 sequences per GPU), MoE is expert parallel; $144\times70\approx10{,}000$. Per GPU about 42 of 80 GB, KV about 20 GB ($70\times4000\times70$ KB): only possible thanks to MLA.

## Common confusions

- KV cache is not the model weights: weights are shared by all users, each sequence has its own cache.
- FlashAttention does not reduce FLOPs and is not approximate: it reduces HBM traffic.
- Batching raises provider throughput but lowers per-user speed.
- Prefix reuse stops at the first differing block, even if later blocks are identical text.
- GQA shares heads; MLA compresses into a low-rank latent; sliding window drops old tokens. Different axes.
- Speculative decoding with rejection sampling is lossless, not an approximation of $p$.
- Quantizing weights to 4 bits with 16-bit activations speeds decode through bandwidth, not faster arithmetic.

## If you remember only five things

1. Decode $A_i\approx 1$ (or $B$ with batching), ridge about 300 on H100: memory bound. Prefill $A_i\approx L$: compute bound.
2. KV cache per token $= 2\times\text{bytes}\times n_{KV}\times d_{head}\times n_{layers}$ (512 KB for Llama 2 7B), and it caps the batch.
3. Step time $= (W + KV\times B)/\text{bandwidth}$; batching trades per-user speed for provider throughput.
4. FlashAttention = tiling + robust online softmax, exact, no $T\times T$ in HBM. vLLM = paging + continuous batching + prefix caching.
5. Speculative decoding: accept with $\min(1,p/q)$, resample from $\max(0,p-q)$, exactly $p$. MoE needs huge batches ($B/32$ per expert), enabled by MLA.
