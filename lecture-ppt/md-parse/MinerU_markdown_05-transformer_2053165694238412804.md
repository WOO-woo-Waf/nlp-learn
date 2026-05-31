# CS310 Natural Language Processing

# ⾃然语⾔处理

# Lecture 05 - Transformer

Instructor: Yang Xu 

主讲⼈：徐炀

xuyang@sustech.edu.cn 

# Overview

• Motivation 

• Transformer Basics 

• Transformer Details 

• Extensions 

# Overview

• Motivation 

• RNNs, Encoder-Decoder, and Attention 

• Transformer Basics 

• Transformer Details 

• Extensions 

# Common RNN Architecture for NLP


POS tagging, NER


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/d27efc792b22ac4f7717142157c6f2b923469493e30a7eb5fd36024fb9188442.jpg)



a) sequence labeling



Sentiment analysis


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/12e8de80dcdf198ff61577a57c05d9289bd9d425eded636fe9554f2c01a61c04.jpg)



b) sequence classification


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/65331729002fb50578aadfc9334f31875fb93038812d4a02bdae0e54346ba5e2.jpg)



c) language modeling


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/5bed735fd197f3e529f75521dd833e00ffc0737c5748c7acd5b7ed573b97929a.jpg)


# Encoder-decoder: also called sequence-to-sequence network

Take an input sequence and translate it to an output sequence of different length 

Applications: summarization, question answering, dialogue, and particularly useful for machine translation 

# Encoder-Decoder

• Three conceptual components: an encoder, a context vector, and a decoder 

Encoder a and gener contextua 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/0dd0dee00c43d4d545815d38c2f814e253c18b21e582be38c7061768563c30ce.jpg)


Decoder accepts ? as input and generate a sequence of new representations $\pmb { h ^ { \prime } } _ { 1 : m } ,$ from which an output sequence $y _ { 1 : m }$ is obtained 

# Encoder-Decoder RNN for Machine Translation

Encoder generates a contextualized repre emb 

$$
\pmb {h} _ {t} ^ {d} = g \big (y _ {t - 1}, \pmb {h} _ {t - 1} ^ {d}, \pmb {c} \big) \qquad \hat {y} _ {t} = \mathrm{softmax} \left(f \big (\pmb {h} _ {t} ^ {d} \big)\right)
$$

$$
y _ {t} = \arg \max _ {w \in V} \hat {y} _ {t}
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/a2608581758d44ee2595cdb072e5d1a0ef27573cf52efc6af41e52e27a18fcdb.jpg)


First decoder RNN cell uses ? as its initial hidden state $h _ { 0 } ^ { d }$ ? is made available to all time steps to preserve its influence 

# Attention in Encoder-Decoder

• Bottleneck problem: the last hidden state ${ h _ { n } ^ { e } }$ from the encoder must represent everything about the input meaning -- It is difficult because earlier information at the beginning (especially for long sentence) may not be well represented 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/7a40b597ca6d7122cf7ff6c44d86f0a3a2fd8a212dac14c225477128b87865aa.jpg)


• Attention mechanism is a solution: allowing the decoder to get information from all the hidden states of encoder, not just the last one 

• Idea: Create the context vector ? by taking a weighted sum of all the encoder states $\boldsymbol { h } _ { 1 } ^ { e } , \ldots , \boldsymbol { h } _ { n } ^ { e }$ 

• The weights attend to a particular part of input that is relevant for the token currently being produced by the decoder 

# Attention in Encoder-Decoder

• Attention idea: replaces the static context ? with a dynamically derived one $\mathbf { } c _ { i } ,$ which is different for each decoding step ? 


Decoder


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/ba94773f5c778d23bf4649ea0433ac11fecebf3bea2ca0aa13d24d19656bfe7e.jpg)


The context used for decoding at step 1 $( c _ { 1 } )$ is different from the one for step 2 $\left( c _ { 2 } \right)$ 

Hidden state used for decoding at step i: 

$$
\pmb {h} _ {i} ^ {d} = g \big (y _ {i - 1}, \pmb {h} _ {i - 1} ^ {d}, \pmb {c} _ {i} \big)
$$

$\pmb { c } _ { i }$ should capture how relevant each encoder ${ h _ { j } ^ { e } }$ is to the decoder state $\pmb { h } _ { i - 1 } ^ { d } ,$ using some score: score $\left( \pmb { h } _ { i - 1 } ^ { d } , \pmb { h } _ { j } ^ { e } \right)$ 

Simplest option -- dot-product attention: 

$$
\mathrm{score} \big (\pmb {h} _ {i - 1} ^ {d}, \pmb {h} _ {j} ^ {e} \big) = \pmb {h} _ {i - 1} ^ {d} \cdot \pmb {h} _ {j} ^ {e}
$$

Measures relevance by similarity between vectors 

# Dot-Product Attention

$$
\mathrm{score} \big (\pmb {h} _ {i - 1} ^ {d}, \pmb {h} _ {j} ^ {e} \big) = \pmb {h} _ {i - 1} ^ {d} \cdot \pmb {h} _ {j} ^ {e}
$$

• Score from dot-product reflects the degree of similarity between two vectors 

• Normalize the scores with a softmax to obtain vector of weights, $\alpha _ { i j } ,$ that tells the proportional relevance of each encoder state $\pmb { h } _ { j } ^ { e }$ to the decoder state $\pmb { h } _ { i - 1 } ^ { d }$ (: 

$$
\alpha_ {i j} = \mathrm{softmax} \left(\mathrm{score} \big (\boldsymbol {h} _ {i - 1} ^ {d}, \boldsymbol {h} _ {j} ^ {e} \big)\right) = \frac {\exp \left(\mathrm{score} \big (\boldsymbol {h} _ {i - 1} ^ {d} , \boldsymbol {h} _ {j} ^ {e} \big)\right)}{\sum_ {k} \exp \left(\mathrm{score} \big (\boldsymbol {h} _ {i - 1} ^ {d} , \boldsymbol {h} _ {k} ^ {e} \big)\right)}
$$

• Finally, given the $\alpha _ { i j } ,$ we can compute the dynamic context vector $c _ { i }$ by taking a weighted average of all encoder hidden states: 

$$
\pmb {c} _ {i} = \sum_ {j} \alpha_ {i j} \pmb {h} _ {j} ^ {e}
$$

# Encoder-Decoder with Attention

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/69b38a2e318ceb9b46a1cff8f4134e3bbb78e200732edcb5b5ce99992131c165.jpg)


What if $\pmb { h } _ { i - 1 } ^ { d } , \pmb { h } _ { j } ^ { e }$ are of different dimensions? 

Need a more sophisticated scoring function, such as bilinear: 

$$
\mathrm{score} \big (\pmb {h} _ {i - 1} ^ {d}, \pmb {h} _ {j} ^ {e} \big) = \pmb {h} _ {i - 1} ^ {d} \pmb {W} _ {s} \pmb {h} _ {j} ^ {e}
$$

The self-attention defined in transformer architecture is a modification on dot-product attention 

# Overview

• Motivation 

• Transformer Basics 

• Self-Attention; MultiHead Attention 

• Transformer Blocks 

• Positional Embedding 

• Transformer Details 

• Extensions 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/ec9565323841515bb7dec0dee765cffda113763f1702a68ad956c84c063ce261.jpg)


# Self-Attention: Motivation

• S1: The book cover is orange. 

• S2: The book is about orange. 

• Which orange means color and which means fruit? 

• Needs a mechanism to look at the context to “compute” meanings of words 

• Self-attention is such a mechanism: given the representations (vectors) of words from previous layer, look broadly in the context and integrate them into the output representations (vectors) for the next layer 

# Causal Self-Attention: Attending to preceding context

• In causal, or backward looking self-attention, context is any of the prior words (In bidirectional self-attention, context can include future words) 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/c5980bb079e5dec4f3f994c83dcbd97e283930c323addfa926df953610c2948d.jpg)


When processing $x _ { i }$ , it has access to $x _ { 1 } , x _ { 2 } , \dots , x _ { i } ,$ , but no access to beyond: 

$$
x _ {i + 1}, \dots
$$

# Self-Attention (version 1): Using Dot-Product

• Recall: the intuition of attention is to compare an item with other items in a way to reveal their relevance. 

• In causal self-attention, a word is compared to its preceding words; the result is then used to compute the output for current word 

• Our old friend dot-product: 

score ① $\left( x _ { i } , x _ { j } \right) = x _ { i } \cdot x _ { j } \ \forall j \leq i$ 

② Normalize to a probability distribution: 

$$
\alpha_ {i j} = \operatorname{softmax} \big (\boldsymbol {x _ {i}} \cdot \boldsymbol {x _ {j}} \big) = \frac {\exp (x _ {i} \cdot x _ {j})}{\sum_ {k} \exp (x _ {i} \cdot x _ {k})} \forall j \leq i
$$

③ Compute output $a _ { i }$ as the weighted average: $\begin{array} { r } { { \pmb a } _ { i } = \sum _ { j \leq i } \alpha _ { i j } { \pmb x } _ { j } } \end{array}$ 

Note: $\alpha _ { i j }$ is likely to be highest for $i = j , \mathsf { i . e . }$ , a word is most similar to itself 

# Self-Attention (version 2): query, key, and value

• Considering three different roles each input token plays during the attention process: 

• Query: Current focus of attention when comparing to all the other preceding inputs; 

• Key: As a preceding input being compared to; 

• Value: Contribute “meaning” to the output for the current focus of attention. 

• Introduce weight matrices $W ^ { Q } , W ^ { K }$ , and $W ^ { V }$ to project each input vector $x _ { i }$ into a representation of its role as a key, query, and value: 

$$
\pmb {q} _ {i} = \pmb {x} _ {i} \pmb {W} ^ {Q}; \quad \pmb {k} _ {i} = \pmb {x} _ {i} \pmb {W} ^ {K}; \quad \pmb {v} _ {i} = \pmb {x} _ {i} \pmb {W} ^ {V}
$$

Dimensio 

$$
\left. \begin{array}{c} \text {ons:} \quad \text {input}   x _ {i} \\ \text {output}   y _ {i} \\ \text {intermediate}   a _ {i} \end{array} \right\} \in \mathbb {R} ^ {d}
$$

$$
\left. \begin{array}{l} \boldsymbol {q} _ {i} \\ \boldsymbol {k} _ {i} \end{array} \right\} \in \mathbb {R} ^ {d _ {k}} \\ \boldsymbol {v} _ {i} \in \mathbb {R} ^ {d _ {v}}
$$

$$
\begin{array}{r} \pmb {W} ^ {Q} \in \mathbb {R} ^ {d \times d _ {k}} \\ \pmb {W} ^ {K} \in \mathbb {R} ^ {d \times d _ {k}} \\ \pmb {W} ^ {V} \in \mathbb {R} ^ {d \times d _ {v}} \end{array}
$$

$$
\begin{array}{l} d = 5 1 2, \\ d _ {k} = d _ {v} = 6 4 \\ \end{array}
$$

# Self-Attention (version 2): query, key, and value

• To compute score between a current focus of attention $\boldsymbol { x } _ { i } ,$ and a preceding element $\scriptstyle { x _ { j } , }$ use the dot-product between its query vector $\pmb q _ { i }$ and key vector $k _ { j }$ : 

$$
\operatorname{score} \left(x _ {i}, x _ {j}\right) = \boldsymbol {q} _ {i} \cdot \boldsymbol {k} _ {j}
$$

• Normalize the scores into $\alpha _ { i j }$ using softmax (same as version 1) 

• Compute the output ${ \pmb { a } } _ { i }$ as the weighted sum of value vectors ?: 

Note: similar to version 1, $\alpha _ { i j }$ is also likely to be highest for ? = ? 

Note: ? = 512, $d _ { k } = d _ { v } = 6 4$ 

How do 64-d vectors (?&) end up in 512-d (?')? -- Concatenation (explained in multihead attention) 

$$
\pmb {a} _ {i} = \sum_ {j \leq i} \alpha_ {i j} \pmb {v} _ {j}
$$

• To fix numeric issues in exponentiating large values, scale down the dot-product by the size of embedding: 

$$
\mathrm{score} (x _ {i}, x _ {j}) = \frac {\pmb {q} _ {i} \cdot \pmb {k} _ {j}}{\sqrt {d _ {k}}},
$$

# Self-attention example

$\alpha _ { i 2 }$ : The relevance of “book” to “orange” 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/576691494cffd9cd3cb465065ad67875ca5538cc1feee93035cc40259682cabb.jpg)


# Self-Attention Final Version

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/339a0d7b4b700b3ac199a701f4d3851d66a05c11447237d43608191ca67039d5.jpg)


$$
\pmb {q} _ {i} = \pmb {x} _ {i} \pmb {W} ^ {Q}
$$

$$
\pmb {k} _ {i} = \pmb {x} _ {i} \pmb {W} ^ {K}
$$

$$
\pmb {v} _ {i} = \pmb {x} _ {i} \pmb {W} ^ {V}
$$

$$
\operatorname{score} \left(x _ {i}, x _ {j}\right) = \frac {\boldsymbol {q} _ {i} \cdot \boldsymbol {k} _ {j}}{\sqrt {d _ {k}}}
$$

$$
\alpha_ {i j} = \operatorname{softmax} \left(\operatorname{score} \left(\boldsymbol {x} _ {i}, \boldsymbol {x} _ {j}\right)\right)
$$

$$
\forall j \leq i
$$

$$
\pmb {a} _ {i} = \sum_ {j \leq i} \alpha_ {i j} \pmb {v} _ {j}
$$

# Parallelizing Self-Attention using Matrices

• Given a sequence of ? input tokens, then the input embedding is $\pmb { X } \in \mathbb { R } ^ { N \times d }$ (? could be 512, 1024, 2048, 4096, or more) 

• Compute the query, key, and value vectors for ? tokens all at once: 

$$
\boldsymbol {Q} = \boldsymbol {X} \boldsymbol {W} ^ {Q}; \quad \boldsymbol {K} = \boldsymbol {X} \boldsymbol {W} ^ {K}; \quad \boldsymbol {V} = \boldsymbol {X} \boldsymbol {W} ^ {V}
$$

• Resulting in three matrices: $Q \in \mathbb { R } ^ { N \times d _ { k } }$ , $K \in \mathbb { R } ^ { N \times d _ { k } }$ , and $V \in \mathbb { R } ^ { N \times d _ { v } }$ 

• Then the attention score can be computed by $Q K ^ { \top }$ , resulting in $N { \times } N$ scores 

• The output: 

$$
\pmb {A} = \mathrm{SelfAttention} (Q, K, V) = \mathrm{softmax} \left(\frac {\pmb {Q} \pmb {K} ^ {\top}}{\sqrt {d _ {k}}}\right) \pmb {V}
$$

Note two issues: 1) $Q K ^ { \top }$ results in a $N { \times } N$ score matrix, in which the future needs be masked 2) $\pmb { A } \in \mathbb { R } ^ { N \times d }$ and $V \in \mathbb { R } ^ { N \times d _ { v } }$ , if $d \neq d _ { v } ,$ then need concatenation (multihead) 

# Parallelizing Self-Attention using Matrices

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/ec1f4655c715ddc9bba922582cdb5084c058ca2e39b4596bdc932b9eba2c6839.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/4844683012200ab14596743b792b255b769d1e4d4956c5210c4ec5a77e38e7c7.jpg)


Source: https://jalammar.github.io/illustrated-transformer/ 

# Masking Out the Future

• Problem of self-attention: $Q K ^ { \top }$ results in a score for each query to every key, including those that come after the query (future) 

• Cheating -- Guessing the next word that is already known 

• Fix: Zero out the upper-triangular portion (set to −∞, which softmax will turn to 0), thus eliminating any knowledge of words from the future 


N


<table><tr><td>q1·k1</td><td>-∞</td><td>-∞</td><td>-∞</td></tr><tr><td>q2·k1</td><td>q2·k2</td><td>-∞</td><td>-∞</td></tr><tr><td>q3·k1</td><td>q3·k2</td><td>q3·k3</td><td>-∞</td></tr><tr><td>q4·k1</td><td>q4·k2</td><td>q4·k3</td><td>q4·k4</td></tr></table>

N 

$$
\boldsymbol {A} = \mathrm{softmax} \left(\mathrm{mask} \left(\frac {\boldsymbol {Q} \boldsymbol {K} ^ {\top}}{\sqrt {d _ {k}}}\right)\right) \boldsymbol {V}
$$

# Multihead Attention

• Motivation: Different words relate to other words in the sentence in many different ways simultaneously 

• Ex. syntactic, semantic, and discourse relationships between verb and its argument 

Difficult for a single self-attention model to capture all these relations 

• Solution: multihead self-attention layers 

• Parallel layers at the same depth; each with its own parameters 

• Each head, $i ,$ has its own query, key, and value matrices: 

$$
\pmb {W} _ {i} ^ {Q} \in \mathbb {R} ^ {N \times d _ {k}}, \pmb {W} _ {i} ^ {K} \in \mathbb {R} ^ {N \times d _ {k}}, \mathrm{and} \pmb {W} _ {i} ^ {V} \in \mathbb {R} ^ {N \times d _ {v}}
$$

• Given input $\pmb { X } \in \mathbb { R } ^ { N \times d }$ ,They produce $Q _ { i } \in \mathbb { R } ^ { N \times d _ { k } } , K _ { i } \in \mathbb { R } ^ { N \times d _ { k } }$ , and $V _ { i } \in \mathbb { R } ^ { N \times d _ { v } }$ 

• In the original paper, number of heads $h = 8 , d = 5 1 2 , d _ { k } = d _ { v } = 6 4$ 

• The output of each head is of shape $N \times d _ { v } ;$ the outputs from ℎ heads are concatenated to $N \times h d _ { v }$ 

# Multihead Attention

• Finally, use yet another linear projection $W ^ { O } \in \mathbb { R } ^ { h d _ { v } \times d }$ to reshape to original dimension ? for each token 

$$
\begin{array}{l} Q _ {i} = X W _ {i} ^ {Q} \\ \boldsymbol {K} _ {i} = \boldsymbol {X} \boldsymbol {W} _ {i} ^ {K} \\ V _ {i} = X W _ {i} ^ {V} \\ \end{array}
$$

$$
\mathbf {h e a d} _ {i}
$$

$$
= \operatorname{SelfAttention} (\boldsymbol {Q} _ {i}, \boldsymbol {K} _ {i}, \boldsymbol {V} _ {i})
$$

$$
\boldsymbol {A} = \operatorname{MultiheadAttention} (\boldsymbol {X})
$$

$$
= \left(\mathbf {h e a d} _ {1} \oplus \mathbf {h e a d} _ {2} \dots \oplus \mathbf {h e a d} _ {h}\right) W ^ {0}
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/5bae3408ceaf4cfe14f98bbf55d31e05858267ce6de67d5c2aca6750dd5c3239.jpg)


# Why do we need multiple attention heads?

• Each head may attend to the context for different purposes: heads can represent different linguistic relationships. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/9519d1f38b6a564700813c34a780370ba1c122f797aff23bce1bbb69485b5dc6.jpg)


# Overview

Motivation 

• Transformer Basics 

• Self-Attention; MultiHead Attention 

• Transformer Blocks 

• Positional Embedding 

• Transformer Details 

• Extensions 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/248a3f44ef8b733bfd957e4530c770c9fc404c58599479389e4f587b2dc2d7d2.jpg)


# Transformer Blocks

• A Transformer block = Self-attention layer + 

• 1) Feedforward layer + 2) Residual connections + 3) Layer normalization 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/117892fe23a841e505f4753e789215323557e9b1b12edbce7b7649db29ce42cb.jpg)


Feedforward layer contains ? position-wise networks: 

Each is a 2-layer fully-connected net 

• Parameters are different from layer to layer 

Same weights applied to each token position at the same layer 

$d = 5 1 2 , d _ { f f } = 2 0 4 8$ 

# Transformer Blocks: Residual Connections

• Residual connections pass information from lower layer to higher layer without going through the intermediate layer 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/3ef22182bc2565398036820efd02cc23c4210d39c7d3962ed65a86f86ec2d250.jpg)


Implemented by adding a layer’s input directly to its output before passing it forward 

Allowing activations to directly go forward and gradients to directly go backward 

# Transformer Blocks: Layer Normalization

• Layer normalization (Ba et al., 2016): keep the values of hidden layer in range that facilitates gradient descent 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/baa3378ba47434e3c1ed044a8fc550ee9cbe0773a67581f4f7e9f5b3bf5b90bb.jpg)


Input: the vector for a particular position, ? 

Output: the vector normalized, ?M 

First, compute the mean and standard deviation over the elements of ?: 

$$
\mu = \frac {1}{d} \sum_ {i = 1} ^ {d} x _ {i} \qquad \sigma = \sqrt {\frac {1}{d} \sum_ {i = 1} ^ {d} (x _ {i} - \mu) ^ {2}}
$$

Then, normalize by subtracting and dividing: 

$$
\widehat {\boldsymbol {x}} = (\boldsymbol {x} - \mu) / \sigma
$$

Finally, add learnable parameters ?, ? 

$$
\mathrm{LayerNorm} = \gamma \widehat {\boldsymbol {x}} + \beta
$$

# Transformer Blocks: All Together

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/a2865cc4157a836ef33b9300ef68936c23f8b583ad7d8f757d735e52354bc5ef.jpg)


Input: ?, output: ? 

$$
\boldsymbol {O} = \operatorname{LayerNorm} (\boldsymbol {X} + \operatorname{SelfAttention} (\boldsymbol {X}))
$$

$$
\boldsymbol {H} = \operatorname{LayerNorm} (\boldsymbol {O} + \operatorname{FFN} (\boldsymbol {O}))
$$

break down: 

Output ? 

$$
\boldsymbol {H} = \operatorname{LayerNorm} (\boldsymbol {T} ^ {5})
$$

$$
\pmb {T} ^ {5} = \pmb {T} ^ {4} + \pmb {T} ^ {3}
$$

$$
\boldsymbol {T} ^ {4} = \operatorname{FFN} (\boldsymbol {T} ^ {3})
$$

$$
\boldsymbol {T} ^ {3} = \operatorname{LayerNorm} (\boldsymbol {T} ^ {2})
$$

$$
\pmb {T} ^ {2} = \pmb {X} + \pmb {T} ^ {1}
$$

$$
\boldsymbol {T} ^ {1} = \operatorname{SelfAttention} (\boldsymbol {X})
$$

Input ? 

# Transformer Blocks

• A bit difference between encoder and decoder 

For encoder: 

$$
\boldsymbol {X} _ {l} ^ {\prime} = \text { LayerNorm } (\mathrm{MHA} (\boldsymbol {X} _ {l - 1}) + \boldsymbol {X} _ {l - 1}),
$$

$$
\boldsymbol {X} _ {l} = \operatorname{LayerNorm} (\operatorname{FFN} (\boldsymbol {X} _ {l} ^ {\prime}) + \boldsymbol {X} _ {l} ^ {\prime}),
$$

(“MHA” for Multi-Head Self-Attention) 

For decoder: 

$$
\boldsymbol {Y} _ {l} ^ {\prime} = \text { LayerNorm } (\text { MaskedMHA } (\boldsymbol {Y} _ {l - 1}) + \boldsymbol {Y} _ {l - 1}),
$$

$$
\boldsymbol {Y} _ {l} ^ {\prime \prime} = \operatorname{LayerNorm} (\operatorname{CrossMHA} (\boldsymbol {Y} _ {l} ^ {\prime}, \boldsymbol {X} _ {L}) + \boldsymbol {Y} _ {l} ^ {\prime}),
$$

$$
\boldsymbol {Y} _ {l} = \operatorname{LayerNorm} \left(\operatorname{FFN} \left(\boldsymbol {Y} _ {l} ^ {\prime \prime}\right) + \boldsymbol {Y} _ {l} ^ {\prime \prime}\right),
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/04ae9835f21abcdb6b5884aa6fc3258977b81cccf3e25fbb7adc47a5cae62e77.jpg)


# Overview

• Motivation 

• Transformer Basics 

• Self-Attention; Multihead Attention 

• Transformer Blocks 

• Positional Embedding 

• Extensions 

# Input Embeddings for Token and Position

• Input embedding to a transformer block ?: a matrix of shape ?×? 

• It has two components: token embedding + positional embedding 

Token embedding: One-hot vectors ⇒ dense vectors 

Problem: token embeddings are not position-dependent 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/10026aff1547e88e382a1f36d30a9bb6dc86b5f6e98f308b4719636fdb04248b.jpg)



X


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/6c30193224b292197ca0fe62e3e4c9b6a9dd3c66136f547a147a736a88a87270.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/d92abad91065ffc93dc3c8349727da597d615e0f69af0cb2c67d586292e456dc.jpg)



×


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/f0498a8f814b47970b6d0dddf26f3fb88974fad646ee62f6cc2f60c6ccd95740.jpg)


# Necessity of Positional Embedding

• Word order matters. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/93aa6702d8109d7e526c962e6b0efc770e6cf82ebf3b43ed3469b8722af929ce.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/751cbaf96e7a162a7adfb0b5175be44fb33a0dcee6cd0cc1626382ad88b31430.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/1d2ffe834187ed4166e6b41da16c152f38a58a06a86e952c77084ddaab1e2e6b.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/7f30c0555b124e88c2111e7b81e54fbfcac331aa3b7a7203972ecdeaadebf663.jpg)


S1: ⽼王 被 ⽼李 批评 了

Wang 

by 

Li 

criticized 

S2: ⽼李 被 ⽼王 批评 了

Li 

by 

Wang 

criticized 

?! 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/33337315521682bb7f35b58ebcfe16a094e2aa047c9257e97f44474d39d2a4aa.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/f32ba5803d89697c3fb3b2b737247215e991766a29bd6daf917a985227648ce5.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/6772de3dd82e7233799bfbbb1d5a85d305909d4dd24bcfcb28e2bf3fdf3420dd.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/6a7c0c46fa9ac65247d9a3deb5d98faf77db658ab084e0ad1e896d078074d854.jpg)


representation for “批评” in two sentences

$$
a _ {4} = \alpha_ {4 1} v _ {1} + \alpha_ {4 2} v _ {2} + \alpha_ {4 3} v _ {3}
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/f737b7aee054777a3e5d3c814813c690e81cde0d1e353ea55efacae6cc71f3ca.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/35f1aeb7a4b0e9dbdb24b14837b02727ac3e7073590c3e190fa0e16e2b398353.jpg)


$$
a _ {4} = \alpha_ {4 1} v _ {1} + \alpha_ {4 2} v _ {2} + \alpha_ {4 3} v _ {3}
$$

Cannot tell who criticized whom by looking at the output 

# Positional Embedding

• Simplest method: learned absolute position (used in GPT-2) 

• Randomly initialize embeddings for each possible input position 

$$
\pmb {X} _ {J a n e t} = \pmb {E} _ {I D (J a n e t)} + \pmb {P} _ {i}
$$

$E _ { i }$ and $P _ { i }$ are of same dimension ? 

Drawback: Initial positions (small values) dominate the training data; later positions (large values) are poorly trained 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/9dd88227d421b89b5d5e345a274bd6737b0a6e49b779cfdd0008b5cdefac5526.jpg)


# Absolute Positional Embedding

• Sinusoidal (正弦曲线) positional embedding by concatenating sine and cosinefunctions of varying periods (First used in the 2017 Attention paper)

$$
\boldsymbol {P} _ {i} = \left[ \begin{array}{c} \sin (i / 1 0 0 0 0 ^ {2 * 1 / d}) \\ \cos (i / 1 0 0 0 0 ^ {2 * 1 / d}) \\ \sin (i / 1 0 0 0 0 ^ {2 * 2 / d}) \\ \cos (i / 1 0 0 0 0 ^ {2 * 2 / d}) \\ \vdots \\ \sin (i / 1 0 0 0 0 ^ {2 * \frac {d}{2} / d}) \\ \cos (i / 1 0 0 0 0 ^ {2 * \frac {d}{2} / d}) \end{array} \right] \Bigg \} _ {\substack {d \\ (= 512)}}
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/b5efbc211c0284c9b632406542b5654f8d93ffd1ca45ca143b40940bb9a8c410.jpg)



pos 4 is “closer” to pos 7 than pos 17


# Alternative: Rotary Position Embedding (RoPE)

• Construct a rotation matrix to encode relative positions (Su et al., 2021) 

$$
\boldsymbol {R} _ {\Theta , m} ^ {d} = \left( \begin{array}{c c c c c c c} \cos m \theta_ {1} & - \sin m \theta_ {1} & 0 & 0 & \dots & 0 & 0 \\ \sin m \theta_ {1} & \cos m \theta_ {1} & 0 & 0 & \dots & 0 & 0 \\ 0 & 0 & \cos m \theta_ {2} & - \sin m \theta_ {2} & \dots & 0 & 0 \\ 0 & 0 & \sin m \theta_ {2} & \cos m \theta_ {2} & \dots & 0 & 0 \\ \vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\ 0 & 0 & 0 & 0 & \dots & \cos m \theta_ {d / 2} & - \sin m \theta_ {d / 2} \\ 0 & 0 & 0 & 0 & \dots & \sin m \theta_ {d / 2} & \cos m \theta_ {d / 2} \end{array} \right) \begin{array}{l l} & \text {Here,} m \text {is the} \\ & \text {index of input} \\ & \text {embedding} \\ & x _ {m} \end{array}
$$

Position ?: $\pmb q _ { i } = \pmb { x } _ { i } \pmb { W } ^ { Q } \pmb { R } _ { \theta , i } ,$ position ?: $\begin{array} { r } { \pmb { k } _ { i } = \pmb { x } _ { j } \pmb { W } ^ { K } \pmb { R } _ { \theta , } } \end{array}$ 

Then attention $A _ { i j } = { q _ { i } k _ { i } ^ { \top } } = x _ { i } W ^ { Q } R _ { \theta , i } { \left( x _ { j } W ^ { K } R _ { \theta , j } \right) } ^ { \top } = x _ { i } W ^ { Q } R _ { \theta , i } { R _ { \theta , j } ^ { \top } } W ^ { K \top } x _ { j } ^ { \top }$ 

# Rotary Position Embedding (RoPE) cont.

$\bullet { \cal A } _ { i j } = q _ { i } k _ { j } ^ { \top } = x _ { i } W ^ { Q } R _ { \theta , i } R _ { \theta , j } ^ { \top } W ^ { K \top } x _ { j } ^ { \top } = x _ { i } W ^ { Q } R _ { \theta , i - j } W ^ { K \top } x _ { j } ^ { \top }$ 

• Attention is modeled by the rotation matrix $R _ { \theta , i - j } ,$ , which includes relative positional information 

• Advantages of RoPE: 

• Dot product between $q _ { i }$ and $k _ { j } ^ { \top }$ depend only on relative distance, allowing the model to understand ordering. 

• Generalize better to longer context lengths. 

• Multiplication can be efficiently implemented. 

# Overview

Motivation 

• Transformer Basics 

• Extensions 

# Drawbacks of Self-Attention

• Quadratic computing time in self-attention 

• Computing all pairs of interactions means that computation grows quadratically with sequence length 

• For RNN models, it only grow linearly 

• Total number of operation grows in $O ( n ^ { 2 } d )$ 

• For smaller models, $d \approx 1 0 0 0$ ; for larger models, $d > 1 0 0 0 0$ 

• For short input, $n \approx 5 1 2$ 

• For long input (e.g., long documents), $n > 5 0 0 0 0$ 

# Improvements to Attention Mechanism

• Grouped query attention (GQA) 

• Instead of giving every query head its own keys and values, GQA lets several query heads share the same key-value projections. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/def0a3add05a1649a5f728943de353409272a0799e899dcae6b0c3021b161ad0.jpg)



Example models: Llama3-8B, Qwen3-4B, Gemma3-27B etc.


# Improvements to Attention Mechanism

• Multi-Head Latent Attention (MLA) 

• MLA is similar to GQA, but the difference is that MLA shrinks the cache by compressing what gets stored rather than sharing heads. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/843fefec0abd8af084380d4edc6340beaec1f2593ba0956c3dc85a392155d324.jpg)


Example models: 

DeepSeek-V3, Kimi-K2, 

GLM-5 etc. 

# Improvements to Attention Mechanism

• Sliding Window Attention (SWA) 

• SWA reduces the computation cost by limiting the attention window: Instead of attending to the entire prefix, each token only attends to a fixed window of neighbors. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/727a9243ab36cb04e9ba5468793a680ec57b7cb226b6f0a4fe003cbf00fd5936.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/6f35e7c96f80ff1d6d5d1983e285e59f020d9fc34d2f3305d29f3644540b481c.jpg)


Example models: 

OLMo3-32B, MiMo-V2- 

Flash 

# Hardware and system-level optimization

• FlashAttention and v2 (Dao et al., 2022) 

• v1: Reorders attention computation and leverages classical techniques (tiling, recomputation) to speed it up. 

• v2: Better parallelism, work partitioning, and fewer non-matmul FLOPs. 

• PagedAttention (Woosuk Kwon et al., 2023) 

• Attention bottleneck: KV-cache -- attention keys and values generated for previous tokens take large GPU memory space. 

• PagedAttention optimizes memory usage by partitioning KV cache into blocks, and access them through a lookup table. 

# Visual Transformer (ViT)

Dosovitskiy et al., 2020 

• Vision Transformer (ViT) is a transformer designed for vision tasks 


Vision Transformer (ViT)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/d673b8df-0770-4d77-9675-8d18f5f874da/27db5817b3651874c53be2c40527175cdf53904e718e163d2655e6db3a47e2f9.jpg)


# Vision Transformers

https://en.wikipedia.org/wiki/Vision_transformer#/media/File:Vision_Transformer.gif 

# Reference



• Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). Attention is all you need. Advances in neural information processing systems, 30. 





• Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ... & Amodei, D. (2020). Scaling laws for neural language models. arXiv preprint arXiv:2001.08361. 





• Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer normalization. arXiv preprint arXiv:1607.06450. 





• Shen, S., Yao, Z., Gholami, A., Mahoney, M., & Keutzer, K. (2020, November). Powernorm: Rethinking batch normalization in transformers. In International conference on machine learning (pp. 8741-8751). PMLR. 

