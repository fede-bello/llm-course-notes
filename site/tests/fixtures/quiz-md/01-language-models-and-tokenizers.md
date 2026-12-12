# Practice questions, session 1: Language models, intro and tokenizers (42 questions)

### Q1. Next-token prediction
In the course's framing of classical NLP tasks, what is predicting the next word $p(x_{L+1} \mid x_1 \dots x_L)$?

- A. A regression task, since the model outputs the embedding of the next word
- B. A ranking task, since it compares the ratio of two sentence probabilities
- C. A tagging task, since it assigns a label to the last word of the context
- D. A classification task over the vocabulary, with one class per possible word

<details><summary>Answer</summary>

**D.** The slide marks next-word prediction as "~ classification!": the output is a distribution over a finite set of classes, the vocabulary, only with tens of thousands of classes instead of two. Ranking with a ratio is the other use of a language model, scoring whole sentences, and tagging gives a class to every word of the input (section 1.1).
</details>

### Q2. n-gram perplexity
A bigram model estimated by raw counts on WikiText-2 has an infinite perplexity on the validation set. Why?

- A. Raw counts overweight frequent words, so rare words get a probability above one
- B. Some validation word pairs never occur in training, so they get probability zero
- C. The bigram model ignores word order, so it cannot assign a probability to a sentence
- D. The vocabulary of 33,277 words is too large for the softmax to be computed

<details><summary>Answer</summary>

**B.** About 21.7% of validation pairs are unseen in training, and a single zero probability makes the product zero and the perplexity infinite. There is no softmax in a count model, and a bigram model does use the order of the two words (section 1.1, companion post §2).
</details>

### Q3. Curse of dimensionality
For an n-gram model with a vocabulary of size $V$, how does the number of possible contexts grow?

- A. Like $(n-1)^V$, exponentially in the vocabulary size
- B. Like $V^2$, whatever the value of $n$
- C. Like $V^{n-1}$, exponentially in the context length
- D. Like $(n-1)\,V$, linearly in the context length

<details><summary>Answer</summary>

**C.** A context is a sequence of $n-1$ words, each chosen among $V$, so there are $V^{n-1}$ of them, while the corpus stays the same size. This is why at $n = 5$ about 95% of validation 5-grams are unseen. $V^2$ is the number of possible pairs, which only holds for bigrams (section 1.1).
</details>

### Q4. TF-IDF
In TF-IDF, each count $C_v$ is multiplied by $\log(N/N_v)$, where $N$ is the number of documents and $N_v$ the number containing word $v$. Which statement is true?

- A. A word that appears in every document gets a weight of exactly zero
- B. TF-IDF makes the representation sensitive to the order of the words in the text
- C. Two synonyms end up with similar TF-IDF vectors because they have similar idf values
- D. A word present in many documents, like "the", gets a larger weight than a rare word

<details><summary>Answer</summary>

**A.** If $N_v = N$ then $\log(N/N_v) = \log 1 = 0$, so words present everywhere carry no weight. Frequent words get small weights, not large ones. TF-IDF is still a reweighted bag of words: synonyms stay on orthogonal coordinates and order is still lost (section 1.3).
</details>

### Q5. Why TF-IDF barely helps
On IMDB with a logistic regression head, TF-IDF improves over raw counts by less than one point (87.6% to 88.4%). What is the best explanation?

- A. The learned per-word weight can absorb any fixed per-word rescaling of the input
- B. IMDB has too few documents for the idf values to be estimated reliably
- C. TF-IDF removes the word order information that the logistic regression relied on
- D. The idf of rare sentiment words like "boring" is negative, which cancels the gain

<details><summary>Answer</summary>

**A.** The logistic head already learns one weight $w_v$ per word, so multiplying feature $v$ by a constant idf just rescales what $w_v$ can learn anyway. The idf is never negative ($N_v \le N$), and the bag of words had no order information to lose (section 1.3).
</details>

### Q6. Averaging is a compressed bag of words
A deep averaging network with no hidden layer averages the word embeddings ($W$ learned from scratch) and applies a linear head. What is it equivalent to?

- A. An RNN with a linear cell, since averaging is a running sum over positions
- B. A model strictly more expressive than a bag of words, since $W$ has $D \times V$ parameters
- C. A logistic regression on word frequencies, with weight $h \cdot w_v$ for word $v$
- D. A neural n-gram model in the style of Bengio, since both use embeddings

<details><summary>Answer</summary>

**C.** The average is $\frac{1}{L}\sum_i e_i = Wf$ with $f$ the frequency vector, and the score $h \cdot Wf = \sum_v (h \cdot w_v) f_v$ is a linear function of the frequencies. The extra parameters add no expressive power, which is why the from-scratch DAN (88.1%) is no better than TF-IDF. Gains need hidden layers after the average or a pre-trained $W$ (section 1.4).
</details>

### Q7. Why Bengio beats counts
Bengio's neural language model with only 3 words of context beats an interpolated 5-gram model in perplexity. What is the main reason?

- A. It uses a longer context than the 5-gram model, so it sees more of the sentence
- B. Its attention mechanism selects the most relevant previous words for each prediction
- C. It stores every observed n-gram, so it never assigns zero probability to training text
- D. Similar words get similar embeddings, so unseen contexts are not dead ends

<details><summary>Answer</summary>

**D.** If "dog" has an embedding close to "cat", seeing "the cat is walking" already informs "the dog is walking", and the softmax never outputs zero. Its context (3 words) is shorter than the 5-gram's (4 words), it stores no table, and attention only arrives in 2014 (section 1.4).
</details>

### Q8. Cost of Bengio's model
Where does almost all of the training time of Bengio's neural language model go?

- A. The lookup of the context words in the embedding matrix
- B. Backpropagation through time across the sequence of hidden states
- C. The concatenation of the context embeddings into one vector
- D. The softmax over the full vocabulary at the output

<details><summary>Answer</summary>

**D.** The output layer computes a score for each of the 33,277 words and normalises over all of them, which dominates the cost. Embedding lookup and concatenation are cheap, and there is no recurrence in this model. Word2vec's negative sampling attacks exactly this softmax cost (section 1.4).
</details>

### Q9. Word2Vec pre-training
The Word2Vec diagram predicts a masked word from its surrounding words. After pre-training, what is kept for downstream use?

- A. Only the embedding matrix, the prediction network is discarded
- B. Neither, the masked-word predictions are used directly as text features
- C. Both the embeddings and the network, fine-tuned together on the labeled task
- D. Only the prediction network, which becomes the classification head

<details><summary>Answer</summary>

**A.** The slide crosses out the network in red: the point of the label-free task is to learn good embeddings $W$, which are then plugged into a downstream model. Keeping the whole encoder only comes later with ULMFiT and BERT (section 1.5).
</details>

### Q10. Embedding arithmetic
The vector closest to $v_\text{Paris} - v_\text{France} + v_\text{Spain}$ is $v_\text{Madrid}$. What does this suggest about the embedding space?

- A. The relation "capital of" is roughly a constant direction in the space
- B. The embeddings of Paris and Madrid have a cosine similarity close to 1
- C. The embeddings are close to one-hot vectors, so differences isolate single words
- D. One specific coordinate of each vector encodes whether the word is a capital

<details><summary>Answer</summary>

**A.** $\text{Paris} - \text{France} \approx \text{Madrid} - \text{Spain}$ means the same offset vector links each country to its capital. Meaning lives in directions, not in individual coordinates (the losses depend only on dot products and are invariant to rotations), and the printed Paris vector shows no readable coordinate (section 1.5).
</details>

### Q11. Negative sampling
In skip-gram with negative sampling, what does the loss $-\log\sigma(u_c \cdot v_w) - \sum_{i=1}^{k}\log\sigma(-u_{n_i}\cdot v_w)$ replace?

- A. The averaging of the context embeddings, by a sum over $k$ context words
- B. The subsampling of frequent words, by drawing $k$ random words instead
- C. The hidden layer of the network, which skip-gram did not have room for
- D. The full softmax over the vocabulary, by a binary real-or-fake classification

<details><summary>Answer</summary>

**D.** The full softmax $q(c \mid w)$ needs a sum over all words. Negative sampling turns it into a binary cross-entropy that separates the real pair $(w, c)$ from $k$ fake ones, so with $k=5$ each pair costs 6 dot products instead of 33,277. Word2vec has no hidden layer at all, and subsampling is a separate trick (companion post §5).
</details>

### Q12. Frozen vs fine-tuned embeddings
You train a sentiment classifier on IMDB on top of pre-trained GloVe embeddings, kept frozen, and compare it with the same model whose embeddings are trained from scratch. When does freezing the pre-trained embeddings pay off most?

- A. With many labeled reviews, since fine-tuning would overfit the pre-trained vectors
- B. With few labeled reviews, since most words never appear in them but keep a useful vector
- C. With few labeled reviews, since frozen vectors already separate positive and negative words
- D. Never, since fine-tuning can only add task information to the vectors

<details><summary>Answer</summary>

**B.** With only 100 labeled reviews most of the vocabulary is never seen during training, so a model trained from scratch knows nothing about those words, while frozen vectors still carry their pre-trained meaning (companion post: 69.2% from scratch, 75.2% frozen). With 20,000 reviews freezing is the worst option (83.3%). C is the tempting trap: pre-trained vectors put "good" and "bad" close together, so they do not separate sentiment by themselves (section 1.6).
</details>

### Q13. Why frozen GloVe hurts sentiment
Why is frozen GloVe a poor input for sentiment classification when many labels are available?

- A. GloVe's vocabulary does not contain most sentiment words, which become unknown
- B. GloVe is trained on labeled sentiment data from another domain, which biases it
- C. GloVe vectors are contextual, so the same word gets different vectors in each review
- D. Words in similar contexts, like "good" and "bad", get close vectors

<details><summary>Answer</summary>

**D.** Embeddings learned from co-occurrence follow the distributional hypothesis: "good" and "bad" appear in the same contexts, so the nearest neighbour of "bad" is "good". Fine-tuning moves "bad" next to "worse" and "awful". GloVe is static (one vector per word) and trained without labels (section 1.6).
</details>

### Q14. Vanishing gradients in RNNs
For a plain RNN $h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$, why is it hard to learn dependencies between distant words?

- A. The tanh activation is unbounded, so hidden states overflow on long sequences
- B. The gradient is a product of $L-t$ Jacobians, so it shrinks or explodes
- C. The embedding matrix is shared across positions, so early words are overwritten
- D. The softmax over the vocabulary dilutes the gradient by a factor $V$ at each step

<details><summary>Answer</summary>

**B.** Each step back multiplies the gradient by $\text{diag}(1-h_s^2)\,W_h$, so the signal from a word $L-t$ steps away is scaled exponentially in that distance. tanh is bounded in $(-1,1)$, and the softmax only sits at the output (section 1.6, companion post §7).
</details>

### Q15. LSTM
What property of the LSTM improves gradient flow compared with a plain RNN?

- A. It replaces tanh by a linear activation, so Jacobians are all identity matrices
- B. It attends to all previous hidden states, so no information is squeezed into one vector
- C. Its cell is updated additively, so the gradient through it is only scaled by the forget gate
- D. It processes all positions in parallel, so gradients reach early words in one step

<details><summary>Answer</summary>

**C.** With $c_t = f_t \odot c_{t-1} + i_t \odot g_t$, the path through the cell multiplies the gradient only by $f_t$. It helps (gradient 50 words back $1.9 \times 10^{-11}$ against $1.6 \times 10^{-17}$ for an RNN) but is not a cure. Parallel positions and one-step paths are what the transformer brings, and attention over states is Bahdanau's fix (section 1.6).
</details>

### Q16. ULMFiT
What does ULMFiT transfer from pre-training that Word2Vec did not?

- A. The whole LSTM encoder, pre-trained as a language model and then fine-tuned
- B. Only the word embeddings, but trained on a much larger general corpus
- C. A pre-trained transformer encoder with a `<CLS>` token for classification
- D. The output head, so the classifier needs no task-specific training at all

<details><summary>Answer</summary>

**A.** ULMFiT pre-trains an AWD-LSTM language model on general text, fine-tunes it as a language model on the target text, then fine-tunes a classifier with a new head. Word2Vec transfers only the embeddings. The `<CLS>` token is BERT's, and removing the task-specific head entirely is the GPT-2/GPT-3 step (section 1.6).
</details>

### Q17. Birth of attention
What problem did Bahdanau, Cho and Bengio's attention mechanism originally solve?

- A. The out-of-vocabulary problem for rare words in machine translation
- B. The fixed-length vector bottleneck between the encoder and the decoder in translation
- C. The lack of bidirectional context in language models used for classification
- D. The sequential computation of RNNs, which prevented parallel training over positions

<details><summary>Answer</summary>

**B.** RNN encoder-decoders squeezed the source sentence into one vector. Attention lets the decoder build a context $c_N = \sum_j \alpha_{N,j} h_j$ from all encoder states, so it "decides parts of the source sentence to pay attention to". Removing recurrence for parallelism is the later transformer step, bidirectionality is BERT's argument, and rare words are handled by BPE (section 1.7).
</details>

### Q18. `<CLS>` versus `<extract>`
BERT prepends a `<CLS>` token and GPT-1 appends an `<extract>` token, and the classifier reads that token's final state. Why at opposite ends?

- A. BERT is trained with next-token prediction, which requires the summary token to be first
- B. BERT is a decoder-only model and GPT-1 an encoder-only model, which reverses the order
- C. BERT's attention is bidirectional, GPT-1's is causal so only the last token sees all
- D. The position is arbitrary in both models, it was chosen for compatibility with their tokenizers

<details><summary>Answer</summary>

**C.** In a bidirectional encoder every position attends to every other, so a token at the start can summarise the whole text. In a causal decoder a token only sees what comes before it, so only the last one has seen the full input. BERT is the encoder and is trained with masked language modeling, not next-token prediction (section 1.7).
</details>

### Q19. What gets transferred
Which sequence correctly describes how the amount of transferred knowledge grew over time?

- A. Embeddings (word2vec), then all but the head (GPT-1), then whole encoder (ULMFiT), then no head (GPT-3)
- B. Embeddings (word2vec), then whole encoder (ULMFiT), then all but the head (BERT), then no head (GPT-3)
- C. All but the head (BERT), then whole encoder (ELMo), then embeddings (word2vec), then no head (GPT-3)
- D. Whole encoder (ULMFiT), then embeddings (word2vec), then all but the head (BERT), then no head (GPT-3)

<details><summary>Answer</summary>

**B.** First only the embeddings were pre-trained, then the whole encoder (ULMFiT, ELMo), then the whole transformer except a task head (BERT, GPT-1), and with GPT-3 even the head disappears because the task is written in the prompt and the answer is the next words. Option A swaps the middle two steps: transferring a whole encoder (ULMFiT) comes before transferring the whole transformer except the head (section 1.7, companion post §10.3).
</details>

### Q20. Cross-entropy and KL
Why does minimising the cross-entropy $-\sum_x p(x\mid c)\log q_\theta(x\mid c)$ give the same gradients as minimising $D_{KL}(p\,\|\,q_\theta)$?

- A. Because $q_\theta$ is a one-hot distribution on the observed token
- B. Because they differ by the entropy of $p$, which does not depend on $\theta$
- C. Because cross-entropy and KL divergence are equal for any distributions
- D. Because the KL divergence is symmetric in $p$ and $q_\theta$

<details><summary>Answer</summary>

**B.** $D_{KL} = \sum_x p\log p - \sum_x p\log q_\theta$, so $D_{KL} = L_{CE} - H(p)$, and $H(p)$ is constant in $\theta$, hence $\nabla_\theta L_{CE} = \nabla_\theta D_{KL}$. They are not equal (they differ by $H(p)$), KL is not symmetric, and it is $p$, not $q_\theta$, that becomes one-hot when we use an observed token (section 3.1).
</details>

### Q21. Cross-entropy on observed tokens
The true next-token distribution $p$ is unknown. When it is replaced by the token $\tilde x$ actually observed in the corpus, what does the cross-entropy loss become?

- A. $-\sum_x q_\theta(x \mid c)\log q_\theta(x \mid c)$
- B. $-\log p(\tilde x \mid c)$
- C. $\log p(\tilde x \mid c) - \log q_\theta(\tilde x \mid c)$
- D. $-\log q_\theta(\tilde x \mid c)$

<details><summary>Answer</summary>

**D.** With $p$ one-hot on $\tilde x$, only one term of the sum survives, $-\log q_\theta(\tilde x \mid c)$: the negative log-probability the model gave to the true next token. Option C is the per-token KL term, which needs the unknown $p$, and A is the entropy of the model's own prediction (section 3.1).
</details>

### Q22. Perplexity and cross-entropy
A language model has a perplexity of 20 on a text. What is its average cross-entropy per token, in nats?

- A. About 3.0, the natural logarithm of 20
- B. About 20, since perplexity equals the cross-entropy
- C. About 1.3, the base-10 logarithm of 20
- D. About 0.05, the inverse of the perplexity

<details><summary>Answer</summary>

**A.** Perplexity is $\exp(L_{CE})$, so $L_{CE} = \ln 20 \approx 3.0$ nats. The model is as uncertain as a uniform choice between 20 tokens. $1/20$ is the geometric mean of the probabilities given to the true tokens, not the loss, and $\log_{10}$ is the wrong base (section 3.2).
</details>

### Q23. Perplexity of a uniform model
A model always predicts the uniform distribution over a vocabulary of $V = 49\,152$ tokens. What is its perplexity on any text?

- A. $V = 49\,152$
- B. $\ln V \approx 10.8$
- C. $1/V$, the probability of each token
- D. $1$, since all tokens are treated equally

<details><summary>Answer</summary>

**A.** Every true token gets probability $1/V$, so the geometric mean of the inverse probabilities is $V$. A perplexity of $k$ means "as uncertain as a uniform choice among $k$ tokens", and here that is literally the case. $\ln V$ is the cross-entropy, not the perplexity (section 3.2).
</details>

### Q24. Comparing perplexities
A word-level model has perplexity 150 and a subword-level model has perplexity 30 on the same test text. What can you conclude?

- A. Nothing directly, since the total log-probability is divided by different counts
- B. The subword model is better, since a lower perplexity always means a better model
- C. They are equivalent, since perplexity is normalised and does not depend on the units
- D. The word model is better, since it needs fewer predictions to cover the text

<details><summary>Answer</summary>

**A.** Perplexity is $\exp$ of the total negative log-probability divided by the number of tokens. A subword tokenization has more tokens for the same text, so its per-token perplexity is lower even for an equally good model. To compare, you must normalise by the same unit, for example per word or per character (section 3.2).
</details>

### Q25. Shuffled sentences
You compute the perplexity of a good pre-trained LM on a set of sentences and on the same sentences with their words shuffled. What do you expect?

- A. Lower perplexity on the shuffled sentences, since frequent words come first
- B. Much higher perplexity on the shuffled sentences
- C. The same perplexity, since the sentences contain the same words
- D. Infinite perplexity on the shuffled sentences, since they are out of distribution

<details><summary>Answer</summary>

**B.** A causal LM conditions each token on the previous ones, so destroying the order makes the true next tokens much less predictable. "Same words, same score" is the bag-of-words intuition, which does not apply to a model that uses order. The softmax never outputs zero, so perplexity stays finite (section 3.2, exercise box).
</details>

### Q26. Backprop with shared nodes
In the computational graph of the lecture, $h = \tanh s$ feeds both $m = h \times k$ and $n = h + k$. How is $\partial L/\partial h$ obtained during backpropagation?

- A. As the sum of the gradients coming back through $m$ and through $n$
- B. As the average of the gradients coming back through $m$ and through $n$
- C. From the first child in topological order only, the other path being redundant
- D. As the product of the gradients coming back through $m$ and through $n$

<details><summary>Answer</summary>

**A.** By the multivariate chain rule, $\frac{\partial L}{\partial h} = \frac{\partial L}{\partial m}\frac{\partial m}{\partial h} + \frac{\partial L}{\partial n}\frac{\partial n}{\partial h}$: contributions from different paths add. Products appear along a single path, not across paths (section 3.3).
</details>

### Q27. AdamW versus Adam with L2
Why is adding $\lambda\|w\|^2$ to the loss not the same as AdamW's weight decay?

- A. Because L2 regularisation and weight decay differ by a factor of 2 even with plain SGD
- B. Because the L2 penalty is ignored by the momentum term, while AdamW includes it in $m_t$
- C. Because AdamW applies weight decay only to the embedding and output layers
- D. Because Adam divides the penalty gradient by $\sqrt{\hat v_t}$, so it decays weights unevenly

<details><summary>Answer</summary>

**D.** With an L2 term, $\lambda w$ goes into the gradient and gets rescaled by Adam's per-coordinate denominator, so weights with large past gradients are regularised less. AdamW subtracts $\eta\lambda w_t$ directly in the update, outside the adaptive rescaling. Loshchilov and Hutter point out that the two are equivalent for SGD (up to rescaling $\lambda$), which is exactly why A is wrong (section 3.5).
</details>

### Q28. Momentum in a ravine
In the momentum update $u_t = \beta u_{t-1} + (1-\beta) g_t$, $\Delta w_t = -\eta u_t$, why does the exponential average help in a narrow ravine?

- A. It increases the effective learning rate equally in every direction
- B. It uses curvature information from second derivatives to point towards the minimum
- C. It cancels the oscillating gradient components across the valley and accumulates those along it
- D. It rescales each coordinate by its typical gradient size, so steep and flat directions get similar steps

<details><summary>Answer</summary>

**C.** In a ravine the raw gradient mostly points across the valley and flips sign at each step, so averaging cancels it, while the small consistent component along the valley adds up. Per-coordinate rescaling is what Adam's second moment $v_t$ does, not momentum, and none of these methods use second derivatives (section 3.4).
</details>

### Q29. One epoch
LLM pre-training is often done for about one epoch. What is the main consequence the lecture draws?

- A. Weight decay becomes unnecessary, so AdamW reduces to Adam
- B. Overfitting becomes the main risk, since the model cannot revisit the data
- C. The learning rate no longer matters, since each gradient is used once
- D. Each token is seen once, so classical overfitting is less of a concern

<details><summary>Answer</summary>

**D.** With enough data that every token is seen once, the model cannot memorise the training set by repetition, so overfitting is less of an issue. The same slide still lists AdamW as the way to apply the weight penalty and stresses initialization, so the other knobs still matter (section 3.5).
</details>

### Q30. Tool calls
In the lecture's weather example, the user asks for the temperature in Paris and a `get_temperature` tool is described to the model with a JSON Schema. What happens?

- A. The client parses the user's question, calls the tool first, and adds the result to the system prompt
- B. The model executes the Python function on the provider's servers and returns the temperature as text
- C. The model writes the function's code in its answer, and the client copies it into a new script
- D. The model returns a structured tool call with arguments, the client runs it and sends the result back

<details><summary>Answer</summary>

**D.** The first call returns a `tool_calls` entry (`get_temperature`, `{"city": "Paris", "unit": "celsius"}`). The program runs the function, appends a `tool` message with the result, and a second call produces the final answer. The model never runs code itself, and it is the model, not the client, that decides to call the tool (section 2).
</details>

### Q31. Vocabulary size trade-off
Which is a cost of making the tokenizer vocabulary larger, all else equal?

- A. More unknown tokens at test time, since rare words are split less often
- B. Bigger embedding and output matrices, and many rarely trained tokens
- C. A higher risk of producing invalid UTF-8 when the model generates text
- D. Longer token sequences, so more forward passes to generate the same text

<details><summary>Answer</summary>

**B.** On the plot of sequence length against vocabulary size, a larger vocabulary shortens sequences but costs parameters in the $V \times D$ embedding and output matrices, and leaves many tokens with few training examples. Longer sequences are the cost of a small vocabulary, invalid UTF-8 is a risk of byte-level generation, and a larger subword vocabulary does not create unknown tokens (section 5.2).
</details>

### Q32. Byte-level BPE
According to the GPT-2 paper, why run BPE on bytes rather than on Unicode code points?

- A. Bytes give shorter sequences than code points, especially for non-Latin scripts
- B. A code point base vocabulary cannot represent emoji or Chinese characters
- C. Bytes need only 256 base symbols and can still encode any Unicode string
- D. Bytes guarantee that every generated sequence is valid Unicode text

<details><summary>Answer</summary>

**C.** A BPE over code points would need a base vocabulary of more than 130,000 symbols, far above typical vocabularies of 32,000 to 64,000, while bytes need 256 and cover everything. Bytes make non-Latin sequences longer, not shorter, and arbitrary byte sequences are not always valid UTF-8 (section 5.2).
</details>

### Q33. UTF-8 validity
You generate random byte strings and check how many are valid UTF-8. Why are many of them invalid?

- A. A continuation byte must follow a matching leading byte
- B. UTF-8 only uses byte values below 128, so any higher byte is illegal
- C. UTF-8 requires a byte-order mark at the beginning of every string
- D. Every UTF-8 character takes exactly 2 bytes, so odd-length strings are invalid

<details><summary>Answer</summary>

**A.** UTF-8 is variable length: the leading bits of the first byte say how many continuation bytes follow, and each continuation byte starts with `10`. A random sequence will often have a lone continuation byte or a truncated character. Bytes from 128 up are used for multi-byte characters, and ASCII takes 1 byte (section 5.1).
</details>

### Q34. UTF-8 lengths
How many bytes do "a", "γ" (Greek), "你" (Chinese) and "🌍" (emoji) take in UTF-8, in that order?

- A. 1, 2, 2, 4
- B. 1, 2, 3, 4
- C. 1, 1, 2, 2
- D. 1, 1, 3, 4

<details><summary>Answer</summary>

**B.** ASCII (up to U+007F) takes 1 byte, U+0080 to U+07FF (Greek, Cyrillic) 2 bytes, U+0800 to U+FFFF (most Chinese, Japanese, Korean) 3 bytes, and beyond U+FFFF (emoji) 4 bytes. This is one reason non-Latin text is already longer before any merges (section 5.1).
</details>

### Q35. Running BPE
Run BPE on `abcabcabd` (9 characters). First merge the most frequent pair into X. Then merge the most frequent pair of the new sequence into Y, breaking ties by taking the pair that occurs first from the left. What is the final sequence length and compression ratio?

- A. 5 tokens, ratio 1.8
- B. 3 tokens, ratio 3.0
- C. 4 tokens, ratio 2.25
- D. 6 tokens, ratio 1.5

<details><summary>Answer</summary>

**C.** "ab" occurs 3 times, so X = ab and the sequence becomes `XcXcXd` (6 tokens). Then "Xc" and "cX" both occur twice, Y = Xc = "abc", giving `YYXd`, 4 tokens, and a ratio $9/4 = 2.25$ (choosing "cX" instead would give `XYYd`, also 4 tokens). Option D stops after one merge. As in the slide's example, merges build on earlier merges and ties need a rule (section 5.3).
</details>

### Q36. Applying a trained BPE
Once BPE has been trained, how is a new text tokenized?

- A. By sampling one segmentation among all those the vocabulary allows
- B. By recounting pairs in the new text and merging its most frequent ones
- C. By applying the learned merges in the order they were learned
- D. By always matching the longest vocabulary entry from the left

<details><summary>Answer</summary>

**C.** The merges are an ordered list of rules, and tokenizing replays them in the training order on the new text. Recounting would give a different tokenization for every text. Longest match and sampling segmentations belong to other algorithms the slide only names (section 5.3).
</details>

### Q37. Splitting before BPE
Real tokenizers split the training text into substrings with a regex before running BPE. On "a cat, a car, a cap", what does this prevent?

- A. Gluing the leading space to the following word, as in " cat"
- B. Learning cross-word tokens like "a c", frequent here but meaningless
- C. Splitting "cat", "car" and "cap" all the way down into single characters
- D. Producing more than 256 base tokens when the text is not English

<details><summary>Answer</summary>

**B.** Without the split, "a c" occurs three times and BPE would happily merge it. With the split, merges never cross chunk boundaries. GPT-2 actually does glue the space to the next word (` cat`, ` car`), so A describes what the split produces, not what it prevents (section 5.4).
</details>

### Q38. Language imbalance
With the GPT-4o tokenizer, "Hello World" takes 2 tokens while its Korean equivalent takes 5. What is the main cause the lecture gives?

- A. Tokenizers are trained mostly on English, so other scripts get fewer merges
- B. Korean characters are outside Unicode, so they fall back to unknown tokens
- C. The special tokens of the chat format are counted only for non-English text
- D. Korean words are intrinsically longer, so any tokenizer needs more tokens for them

<details><summary>Answer</summary>

**A.** BPE merges follow the frequencies of the tokenizer's training corpus, which is mostly English, so non-English text is left in smaller pieces. The consequences are higher API cost, slower generation and less effective context for the same content. Korean is in Unicode, and byte-level BPE has no unknown tokens (section 5.5).
</details>

### Q39. Spelling
Why does an LLM struggle to count the letters "r" in "strawberry"?

- A. Its context window is too short to hold all the letters of a long word
- B. Its vocabulary has no single-letter tokens, so it cannot output individual letters
- C. It sees " strawberry" as one or a few tokens, so it never sees the individual letters
- D. Its softmax over 50,000 tokens spreads probability too thinly over letters

<details><summary>Answer</summary>

**C.** The model only receives token ids, so the internal spelling of a multi-letter token is not directly visible. Vocabularies do contain single letters (SmolLM2 splits " 2000" into single digits and rare names into short pieces). The lecture's exercise is to expose a letter-counting tool instead (sections 2 and 5.5).
</details>

### Q40. Vocabulary as fingerprint
A tokenizer's vocabulary contains single tokens for long phrases like "Nucleic acid amplification testing". What can you most safely infer?

- A. The tokenizer was designed by hand to include important domain terms
- B. These strings were very frequent in the corpus used to train the tokenizer
- C. The language model saw these phrases often during pre-training
- D. The tokenizer was trained with a larger target vocabulary than usual

<details><summary>Answer</summary>

**B.** BPE only creates long tokens for strings that occur very often in its own training corpus, so the vocabulary reflects that data. It says less about the model's training data, which can differ, as glitch tokens like "SolidGoldMagikarp" show (section 5.5).
</details>

### Q41. Chat format
How does the list of role-tagged messages sent to a chat API reach the model?

- A. Each message is encoded separately and the model attends across the message embeddings
- B. Only the last user message is tokenized, the rest is kept in a server-side memory
- C. They are serialized into one token sequence with special tokens
- D. The system message is turned into a fine-tuning step applied before generation

<details><summary>Answer</summary>

**C.** With GPT-4o, the conversation becomes `<|im_start|>system<|im_sep|>...<|im_end|><|im_start|>user...<|im_start|>assistant<|im_sep|>`, where each special token is one id and the sequence ends with the assistant header. The model then continues the sequence by ordinary next-token prediction until it emits the end token (section 5.6).
</details>

### Q42. Special tokens
Which statement about special tokens is correct?

- A. `<|im_start|>` is spelled out in characters, so it costs several tokens per message
- B. `<eos>` is a merge learned by BPE from the punctuation that ends sentences
- C. `<bos>` marks every word boundary, which is why the space is glued to the next word
- D. `<pad>` fills shorter sequences so that sequences of different lengths share a batch

<details><summary>Answer</summary>

**D.** Special tokens never come from the text: `<pad>` lets sequences of different lengths be stacked in one batch, `<eos>` tells generation to stop, and `<bos>` marks the beginning of the string, not word boundaries (the leading space comes from the pre-tokenization split). Chat tokens like `<|im_start|>` are each a single id, 200264 with GPT-4o, not a string of characters (sections 5.4 and 5.6).
</details>

Correct letters: A 11, B 11, C 10, D 10.
