# Session 1: Language models, intro and tokenizers

- **Date:** 2026-10-01
- **Lecturer:** David Louapre (Hugging Face)
- **Materials used:**
  - [Lecture 1 slides](https://nathanael-fijalkow.github.io/LLM-Course/david/lecture01.pdf) (79 slides, read page by page, with a text extraction to double check)
  - Hugging Face Space "Natural Language Processing before LLMs" by David Louapre, https://huggingface.co/spaces/dlouapre/nlp-before-llms . It is linked from the course site and presents itself as "a written version of the first lecture". It was published on 2026-10-21, after the session, and covers part 1 of the lecture (NLP before LLMs) in much more depth, with exercises, hints and checkpoint numbers. I read its text through the Space's `llms.txt` export. Below it is called "the companion post" and cited by its section numbers, like "(post §3.2)". The interactive D3 figures of the post could not be rendered, only their captions.

## Overview

This first session sets up the course and gives the background that the rest of it builds on. The course has eight sessions shared between David Louapre (DL) and Nathanaël Fijalkow (NF): intro and tokenizers (DL), transformers (NF), pre-training (DL), post-training (NF), inference (DL), alternative architectures (NF), agents (DL) and advanced topics (NF) (slides p. 7). The lecture has five parts: a fast history of NLP before LLMs, from bag of words to GPT-3 and InstructGPT; how to talk to an LLM through an API, including tool calls; a refresher on the ML needed to train LLMs (cross-entropy, perplexity, backprop, optimizers); a tour of the Hugging Face ecosystem; and tokenizers, with byte pair encoding in detail. The recurring philosophy is "learning by doing on small problems": almost every slide carries a yellow box with a small exercise (slides p. 5, 8). The homework is a short essay on one seminal paper.

## 0. Logistics and philosophy (slides p. 1 to 8)

The course runs on Thursday afternoons in changing locations, with a Discord server and a Hugging Face organisation for the class (p. 2). David Louapre introduces himself through images: a physics and ML background, years at Ubisoft working on AI for games, and the French science YouTube channel ScienceEtonnante (p. 3). At Hugging Face he works on mechanistic interpretability, LLM evaluation, agents for science, agents for learning and robotics (p. 4).

The quote attributed to Confucius, "I hear, and I forget. I see, and I remember. I do, and I understand" (p. 5), is followed by the question "How to learn in a world of code agents?" (p. 6), illustrated only by two pictures, a football player strapping a tracker to his ankle and the knight from the video game Dark Souls, with no text to say how to read them. The companion post (introduction) gives the intended point: you learn by doing, even more so now that agents can code for you, so the exercises should be done "without the help of a coding agent".

## 1. NLP before LLMs

### 1.1 The typical tasks (slides p. 10 to 13)

Classical NLP had four typical tasks: classification, translation, language modeling (used both for scoring the most probable sentence and for generation) and tagging (p. 10). Each of them is the learning of a probability distribution conditioned on a text $x_1 \dots x_L$, where $x_i$ are the words and $L$ is the length of the text, which is not fixed in advance.

**Classification** means learning $p(C \mid x_1 \dots x_L)$, the probability that the text belongs to class $C$ (p. 11). Examples are sentiment, spam and news topic. The slide shows the IMDB dataset (`stanfordnlp/imdb` on the Hub, 25k training rows, two classes) and the paper that introduced it, Maas et al. 2011, "Learning Word Vectors for Sentiment Analysis". The example review ("This film seemed way too long even at only 75 minutes...") is negative without containing an obviously negative word.

**Language modeling** means learning the probability of a whole sequence, $p(x_1 \dots x_L)$ (p. 12). It has two uses. The first is ranking candidate sentences, by looking at a ratio such as

$$\frac{p(x_1 \dots x_L)}{p(z_1 \dots z_K)},$$

where $z_1 \dots z_K$ is another candidate. A good model should prefer "General relativity was discovered by Albert Einstein" over "... by Alfred Einstein". The post (§1.2) gives the practical context: an automatic speech recognition system can produce two transcriptions that fit the audio, and a language model picks the more plausible one. The second use is generation, through the next-word probability

$$p(x_{L+1} \mid x_1 \dots x_L) = \frac{p(x_1 \dots x_{L+1})}{p(x_1 \dots x_L)}.$$

The slide notes in yellow that this is "~ classification!": predicting the next word is a classification over the vocabulary, with tens of thousands of classes instead of two. Going the other way, the chain rule rebuilds the full probability from the next-word probabilities, $p(x_1 x_2 x_3) = p(x_1)\,p(x_2 \mid x_1)\,p(x_3 \mid x_1 x_2)$ (post §1.2). Exercise box: "Build a Markov Chain ML on text8" (sic, an LM is meant).

**Translation** is the next-word prediction of the translation $y$ conditioned on the source sentence $x$ (p. 13):

$$p(y_{N+1} \mid y_1 \dots y_N;\ x_1 \dots x_L).$$

It is hard because the two sentences have different lengths and the word order can differ completely between languages. **Tagging** assigns a class to each word, as in part-of-speech tagging or named entity recognition, and the post writes it $p(t_i \mid x_1 \dots x_L)$ with $t_i$ the tag of word $i$. It is not developed further.

#### Companion post: n-grams, the first language models (post §2)

The slides only name the Markov chain exercise, but the post builds a section around it. The **unigram** model draws each word from its frequency, $p(x_i) = C(x_i)/N$, where $C(x_i)$ is the count of the word and $N$ the size of the corpus. The **bigram** (Markov chain) model assumes $p(x_i \mid x_1 \dots x_{i-1}) = p(x_i \mid x_{i-1}) = C(x_{i-1}, x_i)/C(x_{i-1})$, and an **n-gram** model conditions on the $n-1$ previous words, storing only the n-grams that actually occur.

On WikiText-2 (about 2 million training words, a vocabulary of 33,277 words with rare words replaced by `<unk>`), there are 618,405 distinct pairs out of about 1.1 billion possible ones. The unigram model has a validation perplexity of 996.5 (perplexity is defined in section 3.2), so it hesitates between about 1,000 words instead of 33,277. The bigram perplexity is infinite, because 21.7% of the validation pairs never occur in training and get probability zero, and at $n = 5$ the unseen fraction is 95.2%. This is the **curse of dimensionality**: the number of possible contexts grows like $V^{n-1}$ while the corpus stays the same size. The 5-gram samples read fluently only because the model copies long chunks of the training text.

Add-one smoothing does not fix it (validation perplexity 31,024 at $n=5$, close to a uniform guess). Interpolation, which mixes the $n$-gram estimate with the $(n-1)$-gram one recursively down to the unigram, gets 296.2 on validation and 277.7 on test at $n=5$, with almost all the gain coming from $n=1$ to $n=2$. Kneser-Ney smoothing, long the best counting model, reaches 219.3 on the test set. In the post's words: "Longer contexts should help a lot, yet with counts we can hardly use them."

### 1.2 Classification as encoder plus head (slide p. 14)

The diagram on p. 14 sets the pattern used for the whole first part. A classifier like a feed-forward network needs an input of fixed size, but texts have variable length. So the model is split into an **encoder**, which turns `<input text>` into a **representation** of fixed size, and a **head**, a small neural network that maps this representation to the label. Every model that follows is a different answer to "what is the encoder?".

### 1.3 Bag of words and TF-IDF (slides p. 15 to 16)

The simplest encoder is the **bag of words** (p. 15). Choose a vocabulary of size $V$ (the slide suggests $V = 10\,000$), count how many times each word appears in the text, and represent the text by the sparse vector of size $V$ of these counts. The slide example is "Great acting, great lighting and a flabbergasting soundtrack, but not even Zendaya could save this boring, boring plot.", whose table gives great 2, boring 2 and 1 for every other word, "Zendaya" and "flabbergasting" included, and the sparse vector shows these counts in a long row of zeros. The post (§3.2) adds that with a real vocabulary of 10,000 words, rare words like these would fall outside it and simply be ignored.

**TF-IDF** improves on raw counts by weighting each word by its inverse document frequency, $-\log f$, where $f$ is the fraction of documents that contain the word. With $N$ documents and $N_v$ of them containing word $v$, the entry for $v$ becomes

$$C_v \cdot \text{idf}(v), \qquad \text{idf}(v) = -\log\frac{N_v}{N} = \log\frac{N}{N_v}.$$

The intuition is that words present everywhere ("the", in 99% of IMDB reviews) carry no information, while rare words ("boring", in 6%) do.

Exercise box: "Train a bag-of-word + classifier model on IMDB reviews. Impact of V? TF-IDF? Logistic regression vs small NN?". The post (§3.2 to 3.3) gives the results. With a logistic head $p(\text{positive}) = \sigma(b + \sum_v w_v C_v)$, where $\sigma(z) = 1/(1+e^{-z})$ is the sigmoid, $w_v$ the weight of word $v$ and $b$ a bias, the bag of words reaches 87.6% test accuracy on IMDB. Binary presence gives 88.2% and TF-IDF 88.4%. TF-IDF helps by less than a point because a learned per-word weight can absorb any fixed per-word rescaling. The learned weights are readable ("worst", "waste", "awful" against "perfect", "excellent", "superb"), and the two most positive "words" turn out to be "7" and "8", from grades like "7/10": a shortcut found in the data.

**The first problem with bag of words** (p. 16): "Excellent movie, awesome soundtrack" and "Superb film, wonderful score" mean the same thing but have orthogonal vectors, since they share no word. For the bag of words, "superb" is as far from "excellent" as from "boring", so each word's weight must be learned separately from the labeled examples that contain it. The second problem is in the name: the order of the words is lost, so "I expected it to be terrible, but it was great" and "I expected it to be great, but it was terrible" get exactly the same vector (post §3.4). On a set of 13 hand-written "hard reviews" (negation, contrast, sarcasm, word order, synonyms, rare words), the bag of words gets 7 right.

### 1.4 Dense embeddings and how to aggregate them (slides p. 17 to 21)

The fix for the first problem is to map each word to a dense vector of dimension $D$, much smaller than $V$, through an **embedding matrix** $W_{dv} \in \mathcal{M}_{D \times V}(\mathbb{R})$ with one column per word (p. 17). The slide's example matrix lists rows of floats for "cat", "dog", "apple", "ocean"... "zebra", where "cat" and "dog" have visibly similar numbers. Looking up a word is multiplying $W$ by its one-hot vector. Similarity between words is measured by the **cosine similarity**

$$\text{sim}(A, B) = \cos\theta = \frac{A \cdot B}{\|A\|\,\|B\|},$$

and the slide's figure shows "coffee" and "tea" at a small angle and "ball" and "crocodile" at a large one. A good embedding is one where vector similarity reflects similarity of meaning.

Embeddings alone do not solve the variable-length problem: a text of $L$ words becomes $L$ vectors of size $D$. The question "How to aggregate embeddings?" (p. 18) has three simple answers:

- the average, of size $D$;
- a weighted average, of size $D$;
- the concatenation of the last $N$ vectors, of size $N \times D$.

**Concatenation gives the neural n-gram language model** (p. 19). Concatenate the embeddings of the last 4 words and feed them to a network that predicts the next word. This is Bengio et al. 2003, "A Neural Probabilistic Language Model", the first neural language model, whose abstract is on the slide. The red boxes around both the embeddings and the network mark the key idea: **joint learning of embeddings and head**. The post (§4.2) writes the model as

$$q(x_{L+1} = v \mid x_1 \dots x_L) = \text{softmax}\big(U \tanh(A c + b) + d\big)_v,$$

where $c$ is the concatenation of the context embeddings, $A, b$ are the hidden layer's weights and bias, $U, d$ those of the output layer, and $\text{softmax}(z)_v = e^{z_v}/\sum_w e^{z_w}$. Why does it beat counts? An unseen context is a dead end for an n-gram table, but if "dog" has an embedding close to "cat", having seen "the cat is walking" already says something about "the dog is walking". With only 3 words of context, this model reaches a test perplexity of 208.5 on WikiText-2, beating the interpolated 5-gram (277.7) and Kneser-Ney (219.3). Its embeddings come out meaningful without being asked to: the neighbours of "film" include "book", "novel" and "album". Almost all its training time goes into the softmax over the 33,277 words. Exercise box: "Train a character n-gram model on TinyShakespeare dataset for different n. Train a neural embedded version".

**Averaging gives the deep averaging network** (DAN, p. 20), from Iyyer et al. 2015, "Deep Unordered Composition Rivals Syntactic Methods for Text Classification". The boxed passage of the paper describes it in three steps: average the embeddings of the tokens, pass the average through one or more feed-forward layers, classify on the last layer. The post (§4.3) adds a neat observation. The average of the embeddings is $\frac{1}{L}\sum_i e_i = W f$, where $f = C/L$ is the vector of word frequencies, so averaging is a bag of words compressed by $W$. With a purely linear head $h$, the score $h \cdot W f = \sum_v (h \cdot w_v) f_v$ is just a logistic regression on frequencies, with per-word weight $h \cdot w_v$. Learning $W$ jointly with a linear head therefore gains nothing over section 1.3. Gains can only come from hidden layers after the average, or from starting with an already good $W$. Trained from scratch on IMDB, the DAN gets 88.1%, no better than TF-IDF.

Slide p. 21 asks the question that leads to pre-training: in the DAN, embeddings and head are learned jointly on the labeled task. **Can we split the training?**

### 1.5 Word2Vec: pre-training the embeddings (slides p. 22 to 26)

The answer is to learn $W$ on a different task for which there is a lot of data: **pre-training** (p. 22). The task needs no labels: predict a masked word from its fixed-size context, as in "she poured hot `<MASK>` into her mug". The diagram concatenates the 3 words on each side into a representation of size $6D$, feeds it to a network that predicts the masked word, and then crosses out the network in red: only the embeddings are kept. The paper is Mikolov et al. 2013, "Efficient Estimation of Word Representations in Vector Space", whose abstract claims high-quality vectors from a 1.6 billion word dataset in less than a day.

The **Word2Vec demo** (p. 23 to 26) loads the pre-trained `GoogleNews-vectors-negative300.bin` with a memory map, keeping only the first 10,000 words (array of shape (10000, 300)). The first words of the file are `</s>`, "in", "for", "that", "is", "on", "##", "The", "with" and "said". "Paris" is index 2575, and its embedding is printed as a list of 300 small floats with no visible meaning per coordinate. Cosine similarities: cat/dog 0.761, Paris/dog $-0.012$, Paris/France 0.633. Then **embedding arithmetic**: the word whose vector best matches $v_\text{Paris} - v_\text{France} + v_\text{Spain}$ (by dot product with the normalised candidate vector) is "Madrid". So $\text{Paris} - \text{France} \approx \text{Madrid} - \text{Spain}$: the "capital of" relation is roughly a constant direction. The 3D figure "Analogy by Vector Arithmetic" illustrates this with toy axes Gender, Age and Royalty, where man → king and woman → queen are parallel arrows.

Exercise boxes: "Investigate word2vec / Glove arithmetics", "Use averaged Word2Vec embeddings + classifier on IMDB review. Impact of TF-IDF weighting? Test on sarcastic reviews", "Train your own Word2Vec on text8".

#### Companion post: how word2vec actually trains (post §5)

The slide shows a "concat" model, which is closer to Bengio's model. The post describes the two real word2vec models: **CBOW** predicts the middle word from the *average* of the context embeddings, and **skip-gram** predicts each context word from the middle word. Neither has a hidden layer, which is what makes them fast. Skip-gram learns two matrices, the embeddings $v_w$ (columns of $W$) and output vectors $u_c$, with

$$q(c \mid w) = \frac{e^{u_c \cdot v_w}}{\sum_{c'} e^{u_{c'} \cdot v_w}}.$$

The sum over the vocabulary is removed by **negative sampling** (Mikolov et al. 2013b): for each real pair $(w, c)$, draw $k$ fake context words $n_i$ and minimise

$$\mathcal{L} = -\log\sigma(u_c \cdot v_w) - \sum_{i=1}^{k}\log\sigma(-u_{n_i}\cdot v_w),$$

which is a binary cross-entropy "real or fake" per pair. With $k=5$ each pair costs 6 dot products instead of 33,277. Frequent words are also subsampled. All of this rests on the **distributional hypothesis**, that words in similar contexts have similar meanings (Harris 1954, Firth 1957). GloVe (Pennington et al. 2014) reaches similar vectors by fitting $w_i \cdot \tilde w_j + b_i + \tilde b_j \approx \log X_{ij}$ to the co-occurrence counts $X_{ij}$, and Levy and Goldberg (2014) showed that skip-gram with negative sampling implicitly factorises a matrix of pointwise mutual information shifted by $\log k$, so predicting and counting are close cousins.

Two caveats on analogies: the search must exclude the words of the question, otherwise "king − man + woman" mostly returns "king", and meaning lives in directions rather than coordinates, since the losses only involve dot products and are unchanged by a rotation. On Mikolov et al.'s analogy test set, restricted to the 30,000 most frequent words, GloVe gets 79.2% on semantic and 70.6% on syntactic questions.

### 1.6 Transfer learning and its limits (slides p. 27 to 32)

Plugging pre-trained embeddings into the DAN is **transfer learning**: pre-training plus a downstream task (p. 27). The green box around the embeddings and the red box around the head mark which part comes from pre-training and which is trained on the task. The open question is "Fine-tuning vs Freezing?": keep $W$ fixed, or let the downstream training modify it.

The post's experiments (§5.5) answer it. With all 20,000 labeled IMDB reviews, training from scratch gives 87.6%, frozen GloVe 83.3% and fine-tuned GloVe 88.1%: pre-training barely helps when labels are plentiful. Frozen GloVe is bad because its nearest neighbour of "bad" is "good" (they appear in the same contexts), and fine-tuning moves "bad" next to "worse" and "awful". With only 100 labeled reviews the picture flips: 69.2% from scratch, 75.2% frozen, 73.4% fine-tuned. Pre-training pays off when labels are scarce, because most words never appear in 100 reviews but still have a meaningful pre-trained vector.

**The limit of averaging** (p. 28) is shown with a sarcastic review: "Wow, what a masterpiece. Two hours of pure brilliance, and I only checked my watch twenty times... A perfect film if you love naps." An average of word vectors sees "masterpiece", "brilliance", "perfect" and must call it positive. The post (§6) adds polysemy: a static embedding gives "score" one vector, whether it is a film's music or a match result, and the dominant meaning in the training text wins.

**Recurrent neural networks** (p. 29) read the words in order. The figure shows a state $h_0$ updated by an RNN cell with each word embedding $x_1 \dots x_4$ ("the film was superb"), and the last state $h_4$, circled, is the "fixed size representation of the whole text" fed to a classifier. The slide names the problem, gradient flow during training, and the solutions, LSTM and GRU.

The post (§7) fills this in. The RNN update is $h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$, so $\partial h_L/\partial h_t$ is a product of $L-t$ Jacobians $\text{diag}(1-h_s^2)\,W_h$, which shrinks (or explodes) exponentially with the distance. The LSTM adds a cell updated additively, $c_t = f_t \odot c_{t-1} + i_t \odot g_t$, where $\odot$ is the componentwise product, $f_t$ and $i_t$ are the forget and input gates (vectors in $(0,1)$) and $g_t$ is a candidate update, so the gradient through the cell is only multiplied by the forget gate. On untrained networks, the gradient 50 words back is $1.6 \times 10^{-17}$ for an RNN and $1.9 \times 10^{-11}$ for an LSTM: better, but not a cure. An LSTM classifier gets 87.2% on IMDB, no better than the bag of words, yet it is the first model to tell apart the two reviews with the same words, and shuffling the test words now costs it 4.6 points. As a language model, an LSTM reaches a test perplexity of 155.8 on WikiText-2.

**Pre-training the whole encoder** (p. 30): learn word embeddings (Word2Vec, GloVe), train the RNN on a pre-training task while fine-tuning the embeddings, then train the classifier on the downstream task while fine-tuning the RNN. **ULMFiT** (p. 31, Howard and Ruder 2018) is the recipe that made this work. The abstract on the slide reports an 18 to 24% error reduction on six text classification tasks, and that with only 100 labeled examples it matches training from scratch on 100 times more data. The highlighted sentence says the model is AWD-LSTM, "a regular LSTM (with no attention, short-cut connections, or other sophisticated additions)". The figure shows the three stages: (a) LM pre-training on general text, (b) LM fine-tuning on the target text, (c) classifier fine-tuning with a new softmax head, each layer having its own learning rate $\eta^l$. The post (§8) says ULMFiT took IMDB to 95.4%, and notes the related idea of **contextual embeddings** (ELMo, Peters et al. 2018), where the LSTM states serve as word vectors that depend on the sentence.

> **Beyond the course.** The small plots next to each stage of the ULMFiT figure are learning-rate schedules. ULMFiT uses *discriminative fine-tuning* (a different learning rate per layer, with the paper suggesting $\eta^{l-1} = \eta^l / 2.6$), *slanted triangular learning rates* (a short linear warm-up followed by a long linear decay), and *gradual unfreezing* (unfreeze the last layer first, then one more layer each epoch) to avoid catastrophic forgetting of the pre-trained knowledge. (source: J. Howard and S. Ruder, "Universal Language Model Fine-tuning for Text Classification", ACL 2018, https://arxiv.org/abs/1801.06146)

The **summary slide** (p. 32) closes the pre-transformer story: encoder plus downstream classifier, bag of words vs embeddings, concat vs average vs RNN, and transfer learning as "pre-train the encoder on a generic task, train classifier (+ fine-tune encoder) on downstream task".

### 1.7 Attention, transformers, BERT and GPT (slides p. 33 to 41)

**The birth of attention** (p. 33) is Bahdanau, Cho and Bengio 2014, "Neural Machine Translation by Jointly Learning to Align and Translate". Translation models of the time were encoder-decoders that squeezed the source sentence into a fixed-length vector, which the abstract calls "a bottleneck". The highlighted excerpt explains the fix: a weight $\alpha_{ij}$ (or energy $e_{ij}$) reflects the importance of the encoder annotation $h_j$ for the decoder's next state, so "the decoder decides parts of the source sentence to pay attention to", and the encoder no longer has to encode everything into one vector. The post (§9.2) writes the context vector as a softmax-weighted average of all encoder states,

$$c_N = \sum_{j=1}^{L}\alpha_{N,j}\,h_j,\qquad \alpha_{N,j} = \frac{\exp(e_{N,j})}{\sum_{k}\exp(e_{N,k})},$$

with the simplest score being the dot product $e_{N,j} = s_N \cdot h_j$ between the decoder state $s_N$ and the encoder state $h_j$. In the post's toy experiment (reversing strings of digits), a GRU encoder-decoder without attention reverses no string of 30 digits correctly, while the same model with attention gets 82.1% of them right. Its attention weights form an anti-diagonal, the alignment of a reversal, learned without supervision (shifted by one position, which the post explains by the GRU state also holding the previous digit).

**Attention is all you need** (p. 34, Vaswani et al. 2017) removes the recurrence and keeps only attention. The slide's Table 2 shows the Transformer (big) reaching 28.4 BLEU on English-German and 41.8 on English-French, better than all previous models including ensembles, for a training cost of $2.3 \times 10^{19}$ FLOPs, and the base model 27.3 and 38.1 for $3.3 \times 10^{18}$. Slide p. 35 reads the architecture figure in the language of the lecture: the encoder (red) does $x_1 \dots x_N \to h_1 \dots h_N$, and the decoder (green) computes $p(y_{N+1} \mid y_1 \dots y_N;\ h_1 \dots h_L)$. This is exactly the translation formula of section 1.1 with the source replaced by its encoded states. The post (§10.1) stresses that the transformer was invented for translation, not for chatbots, and that it fixes the two costs of recurrence: gradients between distant words now go through one step, and all positions are computed in parallel.

**BERT** (p. 36 to 37, Devlin et al. 2018) keeps only the encoder. Its abstract on the slide reports GLUE 80.5 (+7.7 points), MultiNLI 86.7%, SQuAD v1.1 F1 93.2 and SQuAD v2.0 F1 83.1, and argues that the "major limitation" of previous models is that standard language models are unidirectional. BERT is pre-trained with two classifier tasks: **masked language modeling** (predict `<MASK>` tokens from both sides) and next sentence prediction. To get a fixed-size representation of the whole text, a special **`<CLS>` token** is prepended: $x_\text{CLS}\,x_1 \dots x_L \to h_\text{CLS}\,h_1 \dots h_L$, and the classifier reads $h_\text{CLS}$. This brings back the encoder-plus-head box of section 1.2. Exercise boxes, both placed on the encoder: "Build a Pangram-like detector" and "Build a cheap Jev-clone". The post's bonus exercises at the end of §10 spell them out: fine-tune BERT to tell human-written reviews from reviews written by a language model, and reproduce JEV, "very popular in the past few weeks, as a 'general purpose classifier'", starting from a BERT model.

> **Beyond the course.** Jev is a classification model released in early access by the startup TypeSafe in September 2026. It is transformer-based but not autoregressive: given up to 64,000 tokens of text and a question defined at request time, it returns a yes/no, a choice from a list or a 0 to 10 score, with probabilities, instead of generated text. Pangram Text, by Pangram Labs, is a commercial transformer classifier trained to tell text written by LLMs from text written by humans. (sources: "Models Built to Do One Thing Well", The Batch, DeepLearning.AI, 25 September 2026, https://www.deeplearning.ai/the-batch/models-built-to-do-one-thing-well ; B. Emi and M. Spero, "Technical Report on the Pangram AI-Generated Text Classifier", 2024, https://arxiv.org/abs/2402.14873)

**GPT-1** (p. 38, Radford et al. 2018) keeps the decoder side instead: masked (causal) self-attention, pre-trained by next-token prediction. Since in a causal model only the last token has seen the whole text, a special **`<extract>` token** is appended: $x_1 \dots x_L\,x_\text{ext} \to h_1 \dots h_L\,h_\text{ext}$, and the head reads $h_\text{ext}$. **GPT-2** (p. 39, Radford et al. 2019, "Language Models are Unsupervised Multitask Learners") is the same causal architecture without any task-specific head. The abstract on the slide: 1.5B parameters, trained on WebText, state of the art on 7 of 8 language modeling datasets in a zero-shot setting, 55 F1 on CoQA without using its 127,000+ training examples, and performance improving log-linearly with capacity. **GPT-3** (p. 40, Brown et al. 2020, "Language Models are Few-Shot Learners") scales to 175 billion parameters and does tasks from a few examples in the prompt without gradient updates. **InstructGPT** (p. 41, Ouyang et al. 2022) fine-tunes GPT-3 on labeler demonstrations and then with reinforcement learning from human feedback, and the abstract reports that outputs of the 1.3B InstructGPT are preferred to those of the 175B GPT-3.

The post (§10.3) ties this to the lecture's second question, what can be transferred: first only the embeddings (word2vec), then the whole encoder (ULMFiT, ELMo), then everything but the head (BERT, GPT-1), and with GPT-3 even the head disappears, because the task is written in the prompt and the answer is just the next words.

#### Companion post: the scoreboard

The numbers quoted above, gathered from §2 to §8 of the post (its own table in §6 stops before the LSTM).

| Model | WikiText-2 test perplexity | IMDB test accuracy |
|---|---|---|
| Unigram | 941.7 | |
| 5-gram, interpolated | 277.7 | |
| Kneser-Ney 5-gram (published) | 219.3 | |
| Bengio's model, 3 words of context | 208.5 | |
| LSTM language model | 155.8 | |
| Bag of words, counts / TF-IDF | | 87.6% / 88.4% |
| Deep averaging network, from scratch (§4.3) / frozen GloVe / fine-tuned GloVe | | 88.1% / 83.3% / 88.1% |
| LSTM classifier | | 87.2% |
| ULMFiT (published) | | 95.4% |

Language modeling improved at each step, while on classification nothing beat the bag of words until the whole encoder was pre-trained.

## 2. LLM conversations and API (slides p. 42 to 47)

This part is entirely notebook screenshots. The first one calls the OpenAI chat completions endpoint with a raw HTTP POST (p. 43): the URL `https://api.openai.com/v1/chat/completions`, an `Authorization: Bearer` header, and a JSON payload with the model name (`"gpt-5.6"`, answered by `gpt-5.6-sol`) and a list of messages. Each message has a role and a content, here a `system` message "You are a helpful assistant." and a `user` message "What is 17 + 25?". The response is JSON with a `choices` list whose first message has role `assistant` and content `'42'`, a `finish_reason` of `'stop'`, and a `usage` block (24 prompt tokens, 4 completion tokens, 28 in total). The same call through the `openai` Python library (p. 44) returns a typed `ChatCompletion` object with the same fields.

The interesting point is that the interface is a de facto standard. Hugging Face **Inference Providers** (p. 45) lists open models (Qwen3.8-27B, DeepSeek-V4.1-Flash, GLM-5.3 and GLM-5.3-Flash, Kimi-K3, Llama-3.1-8B-Instruct, gemma-4-31B-it, Qwen3.5-9B) served by several providers (novita, cerebras, ovhcloud, deepinfra, fireworks-ai, baseten, together, nscale...), with input and output prices per million tokens, context length, latency, throughput, and whether they support tools and structured output. Prices go from \$0.02 in and \$0.05 out per million tokens for Llama-3.1-8B-Instruct to \$3 in and \$15 out for Kimi-K3, and most contexts are around a million tokens (1,048,576). The same `openai` client can target them by changing `base_url` to `https://router.huggingface.co/v1` and using an `HF_TOKEN` (p. 46). With the model `Qwen/Qwen3.8-27B`, the answer is `'\n\n42'`, and the message also has a `reasoning` field ("We need answer simple arithmetic. Then final."), with 11 reasoning tokens among its 15 completion tokens. So a reasoning model's "thinking" is just more generated tokens, returned separately. The same two messages also cost 69 prompt tokens here against 24 with OpenAI, a first hint that the count depends on the model's tokenizer and chat format (section 5).

**Tool calls** (p. 47). The script uses the same `openai` client on the Hugging Face router with `Qwen/Qwen3.8-27B`, and the user asks "What is the temperature in Paris right now?". A Python function `get_temperature(city, unit="celsius")`, a fake weather service, is described to the model by a JSON Schema: name, description, and parameters (`city` a string, `unit` an enum of celsius or fahrenheit, `city` required). The loop has two calls. In the first, the model sees the tool and answers with a `tool_calls` entry instead of text: function `get_temperature`, arguments `{"city": "Paris", "unit": "celsius"}`, plus a call id. The program parses the arguments, runs the function (result 18 degrees), and appends a message with role `tool`, the matching `tool_call_id` and the JSON result. In the second call, the model reads the tool result and writes the final answer, "It's currently 18°C (64°F) in Paris." The model never runs code itself: it emits a structured request, and the client executes it. Exercise box: "Create a tool for counting the letters in words and expose it", a nod to the spelling problems caused by tokenization (section 5).

## 3. ML reminders for training LLMs (slides p. 48 to 57)

The **lifecycle** of an LLM has three phases: pre-training, post-training and inference (p. 49), each of which gets its own session later.

### 3.1 Pre-training loss for a causal LM (slides p. 50 to 51)

A causal LM sees a context $c$ (the previous tokens) and must predict the next token $x$ (p. 50). The true distribution of the next token is $p(x \mid c)$ and the model's approximation is $q_\theta(x \mid c)$, with parameters $\theta$. "From KL to cross-entropy to KL" (p. 51) gives the loss. The **Kullback-Leibler divergence** measures how well $q$ approximates $p$:

$$D_{KL}(p \,\|\, q_\theta) = \sum_x p(x \mid c)\,\log\frac{p(x \mid c)}{q_\theta(x \mid c)}.$$

Splitting the log, $D_{KL} = \sum_x p \log p - \sum_x p \log q_\theta$. The first term is minus the entropy of $p$ and does not depend on $\theta$. The second is the **cross-entropy**

$$L_{CE} = -\sum_x p(x \mid c)\,\log q_\theta(x \mid c) = -\log q_\theta(\tilde x \mid c),$$

where the second equality holds when we replace the unknown $p$ by the one observed next token $\tilde x$ from the corpus, which is a sample from $p$ (equivalently, $p$ becomes a one-hot vector on $\tilde x$). Since the entropy term is constant in $\theta$,

$$\nabla_\theta L_{CE} = \nabla_\theta D_{KL}.$$

So training with the cross-entropy loss on observed tokens is minimising the KL divergence to the true next-token distribution. The post (§2.2) explains the same argument with an interactive figure and frames it as maximum likelihood: averaged over a corpus, minimising $-\log q_\theta(\tilde x \mid c)$ is maximising the likelihood of the text.

### 3.2 Evaluation: perplexity (slide p. 52)

A natural score of a model on a text of $N$ tokens is the geometric mean of the probabilities it gave to each true next token,

$$\Big(\prod_{i} q_\theta(x_i \mid x_{<i})\Big)^{1/N},$$

where $x_{<i}$ denotes all tokens before position $i$. Its inverse is the **perplexity**:

$$\mathcal{P} = \Big(\prod_i \frac{1}{q_\theta(x_i \mid x_{<i})}\Big)^{1/N} = \exp(L_{CE}),$$

with $L_{CE}$ the average cross-entropy per token. Intuitively, a perplexity of $k$ means the model is as uncertain as a uniform choice among $k$ tokens: a uniform model over a vocabulary of size $V$ has perplexity $V$. In practice it is computed as a sum of log-probabilities, because the product of thousands of probabilities underflows (post §2.2). The post also warns that perplexities computed on different units (words, characters, subword tokens) cannot be compared directly, since they divide the same total log-probability by different counts. Exercise box: "Compute perplexity of a LM on sentences vs their shuffled version" (shuffled sentences should get a much higher perplexity).

### 3.3 Backpropagation (slides p. 53 to 54)

A neural network is a **computational graph**, a directed acyclic graph of elementary operations (p. 53). The example graph has inputs $x_1, x_2, x_3$ and parameters $w_1, w_2, w_3, a$. It computes products $p_i = x_i w_i$, sums $s = p_1 + p_2$ and $t = p_2 + p_3$, then $h = \tanh s$ and $k = \tanh t$, then $m = h \times k$ and $n = h + k$, then $r = m + n$ and $q = a \times x_1$, the prediction $\hat y = r + q$, the error $e = \hat y - y$ with target $y$, and finally the loss $L = e^2$. Some nodes feed several others (both $h$ and $k$ feed $m$ and $n$, and $x_1$ feeds both $p_1$ and $q$), which is why gradients from different paths must be added.

"Backpropagation is the chain rule" (p. 54). Take one node $F$ with inputs $x_1 \dots x_n$ and parameters $w_1 \dots w_k$, producing $z = F(x_1 \dots x_n; w_1 \dots w_k)$. If you already know $\partial\mathcal{L}/\partial z$, the gradient of the loss with respect to the node's output, then

$$\frac{\partial \mathcal{L}}{\partial w_i} = \frac{\partial \mathcal{L}}{\partial z}\frac{\partial F}{\partial w_i}\quad\text{(the gradients we want)},\qquad \frac{\partial \mathcal{L}}{\partial x_j} = \frac{\partial \mathcal{L}}{\partial z}\frac{\partial F}{\partial x_j}\quad\text{(needed for backprop)}.$$

The second set is passed further back, to the nodes that produced the $x_j$. Starting from $\partial \mathcal{L}/\partial \mathcal{L} = 1$ at the output and walking the graph in reverse topological order, every node only needs its own local derivatives. That is why a framework only has to know the derivative of each elementary operation.

### 3.4 Optimizers (slides p. 55 to 56)

Gradient descent moves the parameters against the gradient. The first slide (p. 55) contrasts a smooth convex bowl, where (stochastic) gradient descent rolls straight to the minimum, with a picture of a realistic loss surface, rugged and full of local structure. The second (p. 56) shows three trajectories starting from the same point on a steep, narrow ravine. The orange one zigzags from wall to wall with shrinking amplitude before reaching the bright minimum, the blue one drops into the valley and then curves along it, and the green one glides almost directly to the minimum. The slide does not say which colour is which optimizer, so the point to keep is the contrast: in a ravine the raw gradient points mostly across the valley, and a method that only follows it bounces between the walls. Next to the plot are the update rules, where $g_t$ is the gradient at step $t$, $\eta$ the learning rate and $w_t$ the weights:

- **SGD:** $\Delta w_t = -\eta\, g_t$.
- **Momentum:** $u_t = \beta u_{t-1} + (1-\beta) g_t$, $\Delta w_t = -\eta\, u_t$. The exponential average $u_t$ cancels the oscillating components of the gradient across the valley and accumulates the consistent component along it.
- **AdamW:** $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$, $\Delta w_t = -\eta\,\dfrac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} - \eta\lambda w_t$. The first moment $m_t$ is momentum, the second moment $v_t$ rescales each coordinate by its typical gradient size, so steep and flat directions get comparable steps. The last term is weight decay with coefficient $\lambda$.

Exercise box: "Implement optimizers and test on the Rosenbrock function", a classic test function whose minimum sits in a long, narrow, curved valley.

> **Beyond the course.** The slide writes $\hat m_t$ and $\hat v_t$ without defining them. They are the *bias-corrected* moments of Adam, $\hat m_t = m_t/(1-\beta_1^t)$ and $\hat v_t = v_t/(1-\beta_2^t)$. Because $m_0 = v_0 = 0$, the raw averages are biased towards zero in the first steps, and dividing by $1-\beta^t$ removes this bias. The paper's default values are $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. (source: D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015, https://arxiv.org/abs/1412.6980)

### 3.5 Regularization and stability (slide p. 57)

The slide lists the issues: vanishing and exploding gradients, overfitting, and three remarks about LLMs. First, pre-training is often done in about **1 epoch**: with enough data each token is seen once, so classical overfitting is less of a concern. Second, the weight penalty is applied through **AdamW**. Third, **initialization** matters. The paper shown is Loshchilov and Hutter, "Decoupled Weight Decay Regularization", whose abstract explains that $L_2$ regularization and weight decay are equivalent for SGD but not for adaptive methods like Adam. Adding $\lambda\|w\|^2$ to the loss puts $\lambda w$ inside the gradient, where Adam divides it by $\sqrt{\hat v_t}$, so weights with large historical gradients are regularized less. AdamW instead subtracts $\eta\lambda w_t$ directly in the update, outside the adaptive rescaling, which is the last term of the formula above.

> **Beyond the course.** The slide only names initialization (and the homework list includes "Glorot 2010 On initialisation (Xavier)"). The idea of Glorot and Bengio is to choose the variance of the initial weights so that the variance of activations in the forward pass and of gradients in the backward pass stay roughly constant from layer to layer, which prevents them from vanishing or exploding at the start of training. Their compromise is $\text{Var}(W) = 2/(n_\text{in} + n_\text{out})$, where $n_\text{in}$ and $n_\text{out}$ are the numbers of inputs and outputs of the layer. (source: X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks", AISTATS 2010, https://proceedings.mlr.press/v9/glorot10a.html)

## 4. The Hugging Face ecosystem (slides p. 58 to 64)

The Hub (p. 59) hosts Models, Datasets, Spaces (apps and demos), Posts and Docs. The libraries (p. 60) are **Transformers** (models), **Tokenizers**, **Datasets**, then **PEFT** (Parameter Efficient Fine Tuning), **TRL** (Transformers Reinforcement Learning, for post-training) and **Trackio** (experiment tracking).

The notebook walk-through goes from data to a next-token prediction:

1. **Load a dataset** (p. 61): `load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")` returns a `Dataset` with one feature `text` and 4,358 rows. Row 3 is a Wikipedia paragraph about the actor Robert Boulter, with WikiText's formatting (spaces around punctuation, `@-@` for a hyphen).
2. **Load a tokenizer** (p. 62): `AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")` has a vocabulary of 49,152 tokens. Calling it on the text gives a list of `input_ids`, and `convert_ids_to_tokens` shows the pieces: "ĠRobert", "ĠB", "oul", "ter", "Ġis", "Ġan", "ĠEnglish"... The character "Ġ" marks a leading space, so the space belongs to the following word. Rare names are split ("Boulter" → "B", "oul", "ter"), and numbers are split into single digits, with the space as a token of its own (" 2000" → "Ġ", "2", "0", "0", "0").
3. **Load a model** (p. 63): `AutoModelForCausalLM.from_pretrained` prints a `LlamaForCausalLM` with `embed_tokens: Embedding(49152, 576)` (so $V = 49\,152$ and $D = 576$, the $W$ matrix of section 1.4, stored transposed), then 30 `LlamaDecoderLayer`s, each with self-attention projections (q and o of size 576 → 576, k and v of size 576 → 192), an MLP with gate and up projections 576 → 1536 and a down projection 1536 → 576 with SiLU activation, and two RMSNorm layers. The transformer itself is the topic of session 2.
4. **Next-token prediction** (p. 64): for the prompt "FACT: The capital of France is the city of", the logits have shape `[1, 11, 49152]`, that is (batch size, number of tokens, vocabulary size): one distribution over the vocabulary for every position. The softmax of the last position gives " Paris" 0.750, " St" 0.030, " Lou" 0.010, " Versailles" 0.010, "\n" 0.009, then single letters. Even a 135M-parameter model has the fact, and the alternatives are plausible prefixes (" St" for Saint-something, " Lou" for Louvre or Louis).

Exercise box: "Use SmolLM2-135M to score sentences (cf Alfred Einstein)", which closes the loop with section 1.1: the probability of a sentence is the product of its next-token probabilities.

> **Beyond the course.** The k and v projections are three times smaller than q (192 against 576) because SmolLM2 uses *grouped-query attention*: its config has 9 query heads of dimension 64 ($9 \times 64 = 576$) sharing 3 key-value heads ($3 \times 64 = 192$), so each key and value head serves 3 query heads. This shrinks the key-value cache at inference time with little loss in quality. (sources: SmolLM2-135M `config.json`, https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json ; J. Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", EMNLP 2023, https://arxiv.org/abs/2305.13245)

## 5. Tokenizers (slides p. 65 to 77)

The model works on a sequence of integer ids from a fixed vocabulary, so we need a way to cut any text into units. The lecture tries three candidates before settling on a compromise.

### 5.1 Words, characters, bytes (slides p. 66 to 68)

**Words** (p. 66) fail on rare words and on new words at test time: any word outside the vocabulary becomes unknown, the problem of "Zendaya" and "flabbergasting" in the bag of words.

**Characters** (p. 67) means Unicode code points, accessed in Python with `ord` and `chr`. The example sentence, "At Café Cosmos, friends greeted the world, Hello, Γεια σου, Привет, שלום, مرحبًا, नमस्ते, 你好, こんにちは, 안녕하세요, and raised their cups to friendship ☕❤️🌍", mixes Latin with accents, Greek, Cyrillic, Hebrew, Arabic, Devanagari, Chinese, Japanese, Korean and emoji. The slide also shows one row of a Unicode version table: Unicode 18.0 (September 2026) has 175 scripts and 172,808 characters (+13,007 new ones), the additions including the Proto-cuneiform, Jurchen and Seal scripts and 9 emoji, next to a grid of proto-cuneiform signs (code points around U+12557 to U+125EB). So a character vocabulary is huge and keeps growing, while many of its symbols are almost never used.

**Bytes** (p. 68): encode the text in **UTF-8** and use the 256 possible byte values as the vocabulary. UTF-8 is a variable-length encoding. The table gives the layout: code points U+0000 to U+007F (ASCII) take 1 byte `0yyyzzzz`, U+0080 to U+07FF take 2 bytes `110xxxyy 10yyzzzz`, U+0800 to U+FFFF take 3 bytes `1110wwww 10xxxxyy 10yyzzzz`, and U+010000 to U+10FFFF take 4 bytes `11110uvv 10vvwwww 10xxxxyy 10yyzzzz`. The leading bits of the first byte say how many bytes follow, and continuation bytes always start with `10`. Two consequences: non-Latin text costs more bytes per character (2 for Greek or Cyrillic, 3 for most Chinese, Japanese and Korean, 4 for emoji), and **not every byte sequence is a valid Unicode string**, since a continuation byte cannot appear alone. A model that generates bytes can therefore produce invalid text. Exercise box: "Generate random byte strings and check how many are valid UTF-8".

### 5.2 Tokenization is compression (slide p. 69)

The plot on p. 69 puts sequence length on the vertical axis and vocabulary size on the horizontal one. Bytes sit at the top left (tiny vocabulary of 256, very long sequences), Unicode characters in the middle, words at the bottom right (short sequences, huge vocabulary), and a red question mark marks the sweet spot we want: a moderate vocabulary with reasonably short sequences. This is the **vocab size vs sequence length trade-off**. Longer sequences cost compute (attention over every token, one forward pass per generated token), while a larger vocabulary costs parameters in the embedding and output layers and leaves many tokens rarely trained.

The excerpt from the GPT-2 paper explains how GPT-2 got there. BPE (Sennrich et al. 2015) is a "practical middle ground between character and word level language modeling". A BPE over Unicode code points would need a base vocabulary of over 130,000 symbols, too large compared with the usual 32,000 to 64,000 tokens, while a byte-level BPE only needs a base vocabulary of 256 and can still encode any Unicode string. But plain byte-level BPE wastes merges on variants like "dog.", "dog!", "dog?", so GPT-2 prevents BPE from merging across character categories, with an exception for spaces. The result combines "the empirical benefits of word-level LMs with the generality of byte-level approaches".

### 5.3 Byte pair encoding (slides p. 70 to 71)

**Byte pair encoding** (BPE) learns the vocabulary from a training set (p. 70). Start with a base set of tokens as vocabulary, then repeat:

1. count the occurrences of each pair of adjacent tokens;
2. pick the most frequent pair;
3. add it to the vocabulary as a new token (a *merge*);
4. substitute it everywhere in the training set.

Stop when the vocabulary reaches the target size. The worked example (p. 71) starts from the string `ababcaabcababcacbcababaca`, 25 characters with vocabulary $\{a, b, c\}$:

| Step | Merge (count) | Sequence | Length |
|---|---|---|---|
| start | | `ababcaabcababcacbcababaca` | 25 |
| 1 | d = ab (7) | `ddcadcddcacbcddaca` | 18 |
| 2 | e = ca (3) | `ddedcddecbcddae` | 15 |
| 3 | f = dd (3) | `fedcfecbcfae` | 12 |
| 4 | g = cf (2) | `fedgecbgae` | 10 |

The final vocabulary has 7 tokens and the **compression ratio** is $25/10 = 2.5$. Two things are worth noticing. Merges build on earlier merges (f = dd is "abab", g = cf is "cabab"), so frequent long strings end up as single tokens. And ties are possible: at step 2, "dd", "dc" and "ca" each occur 3 times in `ddcadcddcacbcddaca`, and the slide picks "ca". At step 4, "fe" and "cf" both occur twice in `fedcfecbcfae`, and the slide picks "cf". The slide does not state a tie-breaking rule, and a different choice gives a different vocabulary. To tokenize a new text, the learned merges are applied in the order they were learned.

### 5.4 Some technicalities (slide p. 72)

Real tokenizers add **pre-cleaning, regex and normalization**, and **split the training set into substrings** before running BPE, so that merges never cross the boundaries of these chunks. The example is "a cat, a car, a cap". Without splitting, BPE could learn tokens that straddle words, like "a " (the red boxes around "a ") or even "a c" (boxes around "a c"), which are frequent in this text but meaningless. The Tiktokenizer screenshot shows what GPT-2 really does: 8 tokens, `a`, ` cat`, `,`, ` a`, ` car`, `,`, ` a`, ` cap` (ids 64, 3797, 11, 257, 1097, 11, 257, 1451). The space is glued to the start of the following word, and punctuation is separate. Exercise box: "Implement BPE on TinyShakespeare. Compression ratio as a function of vocab size? Try without the split and compare".

> **Beyond the course.** The split used by GPT-2 is a single regular expression applied before BPE, from the released `encoder.py`: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`. It separates common English contractions, then runs of letters, runs of digits and runs of other symbols, each optionally preceded by one space, and finally whitespace. This is how "the space belongs to the next word" and "no merge across character categories" are implemented in practice. (source: OpenAI, `gpt-2/src/encoder.py`, https://github.com/openai/gpt-2/blob/master/src/encoder.py)

### 5.5 Language imbalance and other effects (slides p. 73 to 75)

**Language imbalance** (p. 73): with the GPT-4o tokenizer, "Hello World" takes 2 tokens, while its Korean equivalent "안녕 세상아" takes 5 (8 tokens in total with the newline). Tokenizers are trained mostly on English, so other languages and scripts get fewer merges and more tokens per word. This means higher API cost, slower generation and less effective context for the same content. Exercise box: "Compare the first article of the Universal Declaration of Human Rights in different languages / different tokenizers".

> **Beyond the course.** Petrov et al. measured this systematically on parallel text (the same content translated into many languages) and found that the tokenized length of the same text can differ by up to 15 times between languages for some tokenizers, and that even character-level and byte-level models show gaps of over 4 times for some language pairs, because UTF-8 itself gives more bytes to non-Latin scripts. (source: A. Petrov, E. La Malfa, P. H. S. Torr, A. Bibi, "Language Model Tokenizers Introduce Unfairness Between Languages", NeurIPS 2023, https://arxiv.org/abs/2305.15425)

**Impact of tokenizer** (p. 74). The slide lists the consequences:

- language imbalance;
- coding, arithmetic and file formats, where how digits, indentation and punctuation are cut changes what the model sees;
- spelling tricks: a model that sees " strawberry" as one or two tokens never sees its letters, which is why counting letters is hard (hence the tool exercise of section 2);
- the tokenizer runs on CPU and adds to the **time to first token**;
- the vocabulary can be extended during fine-tuning (new special tokens, new domain words);
- there are other algorithms, **unigram** and **WordPiece**;
- tokenizer-free approaches are an open question.

The screenshot is the Hugging Face blog post "tokenizers v1: encode, decode and scaling, measured" (Arthur Zucker, Simon Brandeis, Luc Georges, Lysandre, September 21, 2026). The visible text argues that tokenization, historically cheap compared with the model, is becoming a bottleneck as models get faster and workloads grow, so "your GPUs should never sit idle waiting for the CPU to complete its tokenization". Exercise box: "Tokenize every number from 0 to 99 999 and plot the number of tokens needed for various tokenizers".

> **Beyond the course.** The slide only names the alternatives to BPE. **WordPiece** (used by BERT) also builds the vocabulary by merges, but instead of the most frequent pair it merges the pair with the highest score $\text{freq}(ab)/\big(\text{freq}(a)\,\text{freq}(b)\big)$, which favours pairs whose parts are rare on their own. **Unigram** tokenization (Kudo 2018, implemented in SentencePiece) goes the other way: it starts from a large candidate vocabulary and prunes the pieces whose removal hurts the likelihood least, and it defines a probability over all the possible segmentations of a word, which allows sampling different segmentations during training ("subword regularization"). (sources: T. Kudo, "Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates", ACL 2018, https://arxiv.org/abs/1804.10959 ; Hugging Face LLM Course, chapter 6, "WordPiece tokenization", https://huggingface.co/learn/llm-course/chapter6/6, and "Unigram tokenization", https://huggingface.co/learn/llm-course/chapter6/7)

> **Beyond the course.** On numbers, Singh and Strouse compared the GPT-3.5 and GPT-4 tokenizers, which have separate tokens for 1, 2 and 3 digit numbers cut from left to right, with Llama and PaLM, which use one token per digit (as SmolLM2 does in section 4). Forcing right-to-left grouping of digits, by writing numbers with comma separators, largely improved arithmetic accuracy, and the errors with left-to-right grouping followed systematic patterns. (source: A. K. Singh and D. J. Strouse, "Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs", 2024, https://arxiv.org/abs/2402.14903)

> **Beyond the course.** On tokenizer-free approaches, two examples. CANINE (in the homework list) works directly on Unicode characters and downsamples the long sequence inside the model. ByT5 shows that a standard T5 transformer with minimal changes can read UTF-8 bytes directly, competitive with token-level models and more robust to noise and better on spelling-sensitive tasks, at the cost of longer sequences. (sources: J. H. Clark et al., "CANINE: Pre-training an Efficient Tokenization-Free Encoder for Language Representation", TACL 2022, https://arxiv.org/abs/2103.06874 ; L. Xue et al., "ByT5: Towards a token-free future with pre-trained byte-to-byte models", TACL 2022, https://arxiv.org/abs/2105.13626)

**Fun with tokenizers** (p. 75, titled "Fun with ~~flags~~ tokenizers"). Two anecdotes. In the `text-davinci-003` tokenizer, "SolidGoldMagikarp" is a single token (id 43453). Next to it is a list of the 50 tokens closest to the centroid of the GPT-J embeddings, full of strange strings (" SolidGoldMagikarp", "embedreportprint", " TheNitromeFan", "RandomRedditorWithNo"...). The second anecdote is a tweet by Susan Zhang about the Baichuan tokenizer: of its 64k vocabulary, about 28k tokens contain Chinese characters and about 1.5k are 3 characters or longer, and many of the long ones are phrases like "Epidemic prevention", "Nucleic acid amplification testing", "Xi Jinping", "Communist Party of China", "Copyright belongs to the original author". The takeaway is that a vocabulary is a fingerprint of its training data: long tokens exist only because those strings were very frequent in the tokenizer's corpus. Exercise box: "Check / reproduce this?".

> **Beyond the course.** The "SolidGoldMagikarp" story comes from Rumbelow and Watkins. While looking for tokens near the centroid of the embedding space, they found tokens like " SolidGoldMagikarp" and " TheNitromeFan" that made GPT-3 models behave erratically (refusing to repeat them, or answering with unrelated words). The usual explanation, put forward in the post and its follow-ups, is that these strings, apparently usernames frequent in some Reddit data, were frequent in the tokenizer's training data but almost absent from the model's training data, so their embeddings were barely trained and stayed near their initial values, close to the centroid. Such "glitch tokens" show that the tokenizer and the model can be trained on different data. (source: J. Rumbelow and M. Watkins, "SolidGoldMagikarp (plus, prompt generation)", LessWrong, 2023, https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation)

### 5.6 Special tokens (slide p. 76)

Tokenizers reserve **special tokens** that never come from text: `<bos>` (beginning of string), `<eos>` (end of string, which tells generation to stop), and `<pad>` (padding, to put sequences of different lengths in the same batch). Chat models add tokens for the conversation format, here `<|im_start|>`, `<|im_sep|>` and `<|im_end|>`. The Tiktokenizer screenshot with GPT-4o shows the exact text the model sees for the conversation of section 2: `<|im_start|>system<|im_sep|>You are a helpful assistant<|im_end|><|im_start|>user<|im_sep|>What is 17+25?<|im_end|><|im_start|>assistant<|im_sep|>`, 23 tokens, where each special token is a single id (200264 for `<|im_start|>`, 200266 for `<|im_sep|>`, 200265 for `<|im_end|>`). This is the link between the two halves of the lecture: the list of role/content messages sent to the API is just serialized into one token sequence, ending with the assistant header, and the model continues it like any next-token prediction until it emits the end token.

### 5.7 A formal view of BPE (slide p. 77)

The last technical slide shows Zouhar et al., "A Formal Perspective on Byte-Pair Encoding" (ETH Zürich and Johns Hopkins). BPE looks like a greedy heuristic, and the paper formalises the problem it solves as maximising a "compression utility" over sequences of merges. Using submodular function theory, it proves that greedy BPE is a $\frac{1}{\sigma(\mu^\star)}\big(1 - e^{-\sigma(\mu^\star)}\big)$-approximation of the optimal merge sequence $\mu^\star$, where $\sigma(\mu^\star)$ is the total backward curvature, with an empirical lower bound around 0.37. It also speeds up BPE from $O(NM)$ to $O(N\log M)$, with $N$ the sequence length and $M$ the number of merges. The slide is shown without comment, and the message is simply that greedy BPE has a provable approximation guarantee.

## 6. Homework (slide p. 78)

The slide announces "10-12 seminal papers in the field of pre-LLM NLP or ML" and lists 10 of them. Choose one, read it carefully, and write a short essay: why it is interesting, what surprised you, and an idea for a pedagogical exercise or experiment around it. Format: Markdown plus LaTeX, at most 8,000 characters, "No AI". The list: Bengio 2003 (neural probabilistic LM), Glorot 2010 (initialization), Mikolov 2013 (word2vec), Bahdanau 2014 (attention for NMT), Kingma 2014 (Adam), Sutskever 2014 (seq2seq), Sennrich 2016 (BPE for rare words), Radford 2018 (GPT-1), Raffel 2020 (T5), Clark 2022 (CANINE, spelled "Clarck" on the slide). The slide is marked "WIP, see Discord", and the next session is on 29/10.

## Key takeaways

- Classical NLP tasks are all conditional distributions over text. Next-token prediction is a classification over the vocabulary, and translation is next-token prediction conditioned on a source.
- The central problem before transformers was turning a variable-length text into a fixed-size representation for a head: counting (bag of words, TF-IDF), concatenating the last words (n-grams, Bengio), averaging (DAN), reading in order (RNN, LSTM), and finally a special token (`<CLS>` in BERT, `<extract>` in GPT-1).
- Dense embeddings let similar words share statistical strength, which fixes the curse of dimensionality of n-gram counts. Their geometry encodes relations as directions (Paris − France + Spain ≈ Madrid).
- Transfer learning grew step by step: pre-trained embeddings (word2vec), pre-trained encoders (ULMFiT, ELMo), pre-trained transformers fine-tuned with a head (BERT, GPT-1), and finally no task-specific training at all (GPT-2, GPT-3), then instruction tuning (InstructGPT). Pre-training helps most when labels are scarce.
- Attention was born to remove the fixed-size bottleneck of RNN encoder-decoders, and transformers kept attention while dropping recurrence, which fixes gradient flow and parallelism.
- Training a causal LM with cross-entropy on observed tokens minimises the KL divergence to the true next-token distribution, and perplexity is $\exp$ of the average cross-entropy.
- Backprop is the chain rule on a computational graph, and AdamW combines momentum, per-coordinate rescaling and decoupled weight decay.
- An LLM API is a list of role-tagged messages serialized with special tokens into one sequence. Tool calls are structured outputs that the client executes and feeds back.
- Tokenization trades vocabulary size against sequence length. Byte-level BPE with a pre-tokenization regex gives a fixed, moderate vocabulary that can encode any string.
- Tokenizers have visible side effects: language imbalance, digit handling in arithmetic, spelling blindness, glitch tokens, and vocabularies that reflect their training corpus.

## Self-check questions

1. **Why is next-word prediction "a classification task"?** Because it outputs a probability distribution over a finite set (the vocabulary), exactly as a classifier does over its classes. Only the number of classes differs (tens of thousands instead of a few).
2. **Why does an n-gram model's perplexity become infinite on held-out text, and how does Bengio's model avoid it?** Any n-gram never seen in training gets probability zero, and one zero is enough to make the product of probabilities zero and the perplexity infinite. The neural model computes probabilities from embeddings with a softmax, so every word gets a non-zero probability, and similar contexts get similar predictions.
3. **Show that averaging embeddings is a compressed bag of words.** $\frac{1}{L}\sum_i e_i = W f$ with $f$ the vector of word frequencies, so the average is the bag-of-words vector multiplied by $W$. With a linear head and $W$ learned jointly, it is just a logistic regression on frequencies.
4. **When does freezing pre-trained embeddings beat fine-tuning them?** When labeled data is very scarce (100 reviews in the companion post): most words never appear in the labeled data, and frozen vectors keep their pre-trained meaning. With many labels, fine-tuning is better, partly because pre-trained vectors put antonyms like "good" and "bad" close together.
5. **Why is $\nabla_\theta L_{CE} = \nabla_\theta D_{KL}(p\|q_\theta)$?** $D_{KL} = -H(p) + H(p, q_\theta)$, and the entropy $H(p)$ of the data distribution does not depend on $\theta$.
6. **A model has perplexity 20 on a text. What does that mean, and what is the average cross-entropy?** On average, it is as uncertain as a uniform choice between 20 tokens, and the average cross-entropy is $\ln 20 \approx 3.0$ nats per token.
7. **How do BERT and GPT-1 get a fixed-size vector for classification, and why do they put the special token at different ends?** BERT prepends `<CLS>`, GPT-1 appends `<extract>`. BERT's attention is bidirectional, so a token at the start sees everything. GPT-1's attention is causal, so only the last token has seen the whole text.
8. **Run two BPE merges on `aaabdaaabac`.** "aa" is the most frequent pair (4 occurrences, counting overlaps in "aaa"), giving Z = aa and `ZabdZabac` (left-to-right replacement). Then "Za" and "ab" both occur twice: taking Y = ab gives `ZYdZYac`. Different tie-breaking gives a different vocabulary.

## Further reading

Papers shown or cited on the slides:

- A. Maas et al., "Learning Word Vectors for Sentiment Analysis", ACL 2011 (IMDB dataset), https://aclanthology.org/P11-1015/
- Y. Bengio, R. Ducharme, P. Vincent, C. Jauvin, "A Neural Probabilistic Language Model", JMLR 2003, https://www.jmlr.org/papers/v3/bengio03a.html
- M. Iyyer et al., "Deep Unordered Composition Rivals Syntactic Methods for Text Classification", ACL 2015, https://aclanthology.org/P15-1162/
- T. Mikolov et al., "Efficient Estimation of Word Representations in Vector Space", 2013, https://arxiv.org/abs/1301.3781
- J. Howard and S. Ruder, "Universal Language Model Fine-tuning for Text Classification", ACL 2018, https://arxiv.org/abs/1801.06146
- D. Bahdanau, K. Cho, Y. Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate", ICLR 2015, https://arxiv.org/abs/1409.0473
- A. Vaswani et al., "Attention Is All You Need", NeurIPS 2017, https://arxiv.org/abs/1706.03762
- J. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL 2019, https://arxiv.org/abs/1810.04805
- A. Radford et al., "Improving Language Understanding by Generative Pre-Training" (GPT-1), 2018, https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
- A. Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2), 2019, https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- T. Brown et al., "Language Models are Few-Shot Learners" (GPT-3), NeurIPS 2020, https://arxiv.org/abs/2005.14165
- L. Ouyang et al., "Training language models to follow instructions with human feedback" (InstructGPT), NeurIPS 2022, https://arxiv.org/abs/2203.02155
- I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization" (AdamW), ICLR 2019, https://arxiv.org/abs/1711.05101
- R. Sennrich, B. Haddow, A. Birch, "Neural Machine Translation of Rare Words with Subword Units" (BPE), ACL 2016, https://arxiv.org/abs/1508.07909
- V. Zouhar et al., "A Formal Perspective on Byte-Pair Encoding", Findings of ACL 2023, https://arxiv.org/abs/2306.16837
- The homework list adds: Glorot and Bengio 2010, Kingma and Ba 2014, Sutskever et al. 2014 (https://arxiv.org/abs/1409.3215), Raffel et al. 2020 (T5, https://arxiv.org/abs/1910.10683), Clark et al. 2022 (CANINE).

Course companion:

- D. Louapre, "Natural Language Processing before LLMs", Hugging Face Space, 2026, https://huggingface.co/spaces/dlouapre/nlp-before-llms

Outside sources used in the "Beyond the course" blocks:

- D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015, https://arxiv.org/abs/1412.6980
- X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks", AISTATS 2010, https://proceedings.mlr.press/v9/glorot10a.html
- J. Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", EMNLP 2023, https://arxiv.org/abs/2305.13245
- OpenAI, GPT-2 `encoder.py`, https://github.com/openai/gpt-2/blob/master/src/encoder.py
- A. Petrov et al., "Language Model Tokenizers Introduce Unfairness Between Languages", NeurIPS 2023, https://arxiv.org/abs/2305.15425
- T. Kudo, "Subword Regularization", ACL 2018, https://arxiv.org/abs/1804.10959
- Hugging Face LLM Course, chapter 6, WordPiece https://huggingface.co/learn/llm-course/chapter6/6 and Unigram https://huggingface.co/learn/llm-course/chapter6/7
- SmolLM2-135M configuration, https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json
- "Models Built to Do One Thing Well" (Jev), The Batch, 2026, https://www.deeplearning.ai/the-batch/models-built-to-do-one-thing-well
- B. Emi and M. Spero, "Technical Report on the Pangram AI-Generated Text Classifier", 2024, https://arxiv.org/abs/2402.14873
- A. K. Singh and D. J. Strouse, "Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs", 2024, https://arxiv.org/abs/2402.14903
- J. H. Clark et al., "CANINE", TACL 2022, https://arxiv.org/abs/2103.06874
- L. Xue et al., "ByT5", TACL 2022, https://arxiv.org/abs/2105.13626
- J. Rumbelow and M. Watkins, "SolidGoldMagikarp (plus, prompt generation)", LessWrong 2023, https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation
