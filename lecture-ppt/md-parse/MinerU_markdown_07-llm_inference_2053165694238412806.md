# CS310 Natural Language Processing

# ⾃然语⾔处理

# Lecture 07: LLM Inference

Instructor: Yang Xu 

主讲⼈：徐炀

xuyang@sustech.edu.cn 

# Overview

• Generation and KV Cache 

• Decoding Strategies 

• Optimizing Decoding 

• Acceleration Frameworks 

# How LMs generate new tokens

• At each time step ?, the model takes a sequence of tokens as input $\{ x \} _ { < t }$ and outputs a new token $\widehat { x } _ { t }$ , by sampling a word from the probability distribution $p ( x _ { t } | \boldsymbol x _ { < t } )$ 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/abc35d03c7329d6c00ae0fad5195e4e0d440a50e21a35611b4e480b4736c18d8.jpg)


# KV Cache

• KV cache stores intermediate key (K) and value (V) for reuse during inference, resulting in substantial speed-up when generating. 

• Example 

• Suppose an LLM is given an input: “Hello world” 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/e7461177a9ea99cb1eaba442c648d228133524149c763370fd94f916e509a208.jpg)


# Key-Value (KV) Cache

• Computation needed for generating at step 2 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/a3e22286083624119f68abb731e7d2ae18390955b08d235f84a6de6755341aa1.jpg)


<table><tr><td>Hello</td><td>world</td><td></td></tr></table>

$$
\begin{array}{c c} \boldsymbol {x} _ {1} & \boldsymbol {x} _ {2} \end{array}
$$

$$
\pmb {q} _ {1} = \pmb {x} _ {1} \cdot \pmb {W} ^ {Q} \qquad \pmb {k} _ {1} = \pmb {x} _ {1} \cdot \pmb {W} ^ {K}
$$

$$
\pmb {v} _ {1} = \pmb {x} _ {1} \cdot \pmb {W} ^ {V}
$$

$$
\boldsymbol {q} _ {2} = \boldsymbol {x} _ {2} \cdot \boldsymbol {W} ^ {Q} \quad \boldsymbol {k} _ {2} = \boldsymbol {x} _ {2} \cdot \boldsymbol {W} ^ {K}
$$

$$
\boldsymbol {v} _ {2} = \boldsymbol {x} _ {2} \cdot \boldsymbol {W} ^ {V}
$$

Probability 

distribution for next token 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/9d46471a3d66ca44202a9edee2e58d8cb7cc2dcaae425637167dea11aa4acde4.jpg)


LMHead 

$$
\boldsymbol {Q} \cdot \boldsymbol {K} ^ {\mathsf {T}}
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/129248cf647c98dae9c83e715695c2508b66643e3da9377ff973d05fd6536602.jpg)


Output: $a _ { 1 } { \pmb v } _ { 1 } + a _ { 2 } { \pmb v } _ { 2 } = { \pmb h } _ { 2 }$ 

Softmax( 

$$
\left. \boldsymbol {q} _ {2} \cdot \boldsymbol {k} _ {1} \mid \boldsymbol {q} _ {2} \cdot \boldsymbol {k} _ {2} \right|)
$$

Attention scores: $( a _ { 1 } , a _ { 2 } )$ 

# KV Cache

• Next generation at step 3 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/2bfc175656e9c1aa58c8885d372160832d28672a899c83858f426e499fbe3fc6.jpg)


<table><tr><td>Hello</td><td>world</td><td>,</td><td></td></tr></table>

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/ec3e8fa71cc2bdbbf07c719aec8ff9e0373b15002eeb217c273756f1cd81dfc0.jpg)


Assume $x _ { 3 } = " , "$ is picked from the p.d. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/863039fb0a2c00e08b138bd6c2ca13fdf59310c45f815c4b5c04e731d5844f7c.jpg)


$$
\begin{array}{l} \boldsymbol {k} _ {1} = \boldsymbol {x} _ {1} \cdot \boldsymbol {W} ^ {K} \\ \boldsymbol {v} _ {1} = \boldsymbol {x} _ {1} \cdot \boldsymbol {W} ^ {V} \\ \boldsymbol {k} _ {2} = \boldsymbol {x} _ {2} \cdot \boldsymbol {W} ^ {K} \\ \boldsymbol {v} _ {2} = \boldsymbol {x} _ {2} \cdot \boldsymbol {W} ^ {V} \\ \end{array}
$$

These are already computed in previous iter 

$$
\pmb {q} _ {3} = \pmb {x} _ {3} \cdot \pmb {W} ^ {Q}
$$

$$
\left. \begin{array}{l} \pmb {k} _ {3} = \pmb {x} _ {3} \cdot \pmb {W} ^ {K} \\ \pmb {v} _ {3} = \pmb {x} _ {3} \cdot \pmb {W} ^ {V} \end{array} \right\}
$$

The only new K-V that need to be computed 

$$
\boldsymbol {Q} \cdot \boldsymbol {K} ^ {\mathsf {T}}
$$

$$
\pmb {h} _ {2} = a _ {1} \pmb {v} _ {1} + a _ {2} \pmb {v} _ {2} + a _ {3} \pmb {v} _ {3}
$$

Softmax( 

$$
\left| \boldsymbol {q} _ {3} \cdot \boldsymbol {k} _ {1} \right| \boldsymbol {q} _ {3} \cdot \boldsymbol {k} _ {2} \left| \boldsymbol {q} _ {3} \cdot \boldsymbol {k} _ {3} \right|
$$

Attention: $( a _ { 1 } , a _ { 2 } , a _ { 3 } )$ 

# KV Cache Implementation

A PyTorch impl. of GPT-2 as an example 

• Algorithm-wise, change the forward() of MultiHeadAttention class 

• forward(self, x) ⇒ forward(self, x, use_cache=False) 

```python
...
keys_new = W_key(x), values_new = W_value(x)
if use_cache:
    if cache is None:
    cache["k"], cache["v"] = keys_new, values_new
    else:
    cache["k"] = concatenate(cache["k"], keys_new)
    cache["v"] = concatenate(cache["v"], values_new)
    keys, values = cache["k"], cache["v"]
else:
    keys, values = keys_new, values_new 
```

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/366fba2303ed57d761efbf19d0baf06986f989897a119cfb1f5a0bab8fd14cea.jpg)


Add to cache 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/44b8d0b9f5d43a31852448eab24124e8974e499bfab6665bde007dfa74db65ae.jpg)


Retrieve form cache 

# KV Cache Implementation

• Engineering-wise, register cache[“k”] and cache[“v”] as PyTorch buffers, rather than regular torch.tensor, so that they move along device. 

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, ...):
    ...
    self.register_buffer("cache_k", None, persistent=False)
    self.register_buffer("cache_v", None, persistent=False) 
```

• To learn more, watch: Understanding PyTorch Buffers 

# KV Cache Implementation

• Take care of positions by setting a counter to remember how many tokens have been cached: current_pos = 0 

• Modify the forward(self, input) of GPTModel class 

```python
...
seq_len = len(input)
if use_cache:
    pos_ids = [current_pos, current_pos+1, ..., current_pos+seq_len-1]
    current_pos += seq_len 
```

else: 

```python
pos_ids = [0, 1, 2, ..., seq_len-1]
pos_emb = position_embedding(pos_ids) 
```

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/874697df07ce9005c49cd37bb57ed59c268d7c317f95d71eae3534682d7b4d8f.jpg)


Start at current_pos and count seq_len steps 

# KV Cache Implementation

• Positions are different when use_cache = False vs. True 

Use_cache = True 

Current generation step: 

<table><tr><td>hi</td><td>ok</td><td>...</td><td>the</td></tr></table>

current_pos = t 

Next generation step: 

<table><tr><td>hi</td><td>ok</td><td>...</td><td>the</td><td>fun</td></tr></table>

current_pos = t+1 

The position id for step t+1 should be [t+1] 

Use_cache = False 

<table><tr><td>hi</td><td>ok</td><td>...</td><td>the</td></tr></table>

positions ids = [0, 1, …, t] 

# KV Cache Implementation

• In addition, the mask tensor should also be adjusted 

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, ...):
    ...
    self.register_buffer("mask",
    torch.triu(torch.ones(ctx_len, ctx_len)))
    ...
    def forward(self, x, use_cache):
    if use_cache:
    mask_bool = self.mask.bool()[
    current_pos:current_pos + seq_len, :seq_len]
    ]
    else:
    mask_bool = self.mask.bool()[:seq_len, :seq_len] 
```

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/d2d7bb9dc11fbaba1f853fa096408457904a27e9fb7d0eb14a5f46767c6a8b04.jpg)


# Use KV Cache in Generation

• With KV Cache implemented in the model, modify the generation function generate() 

Without KV Cache: 

```python
def generate(model, inputs, max_tokens):
    for _ in [0, max_tokens-1]:
    logits = model(inputs, use_cache=False)
    next_id = argmax(logits)
    inputs = concatenate(inputs, next_id)
return inputs 
```

With KV Cache: 

```python
def generate(model, inputs, max_tokens):
    logits = model(inputs, use_cache=True)

for _ in [0, max_tokens-1]:
    next_id = argmax(logits)
    inputs = concatenate(inputs, next_id)
    # Feed model only the new token
    logits = model([next_id], use_cache=True)

return inputs 
```

# Further optimizing KV cache

• Tip 1: Pre-allocate memory 

• Rather than concatenating tensors repeatedly (e..g, via torch.cat()), we can pre-allocate sufficiently large tensor to reduce overhead. 

```python
max_seq_len = 1024
cache_k = torch.zeros(
(batch_size, num_heads, max_seq_len, head_dim), device=device)
cache_v = torch.zeros(
(batch_size, num_heads, max_seq_len, head_dim), device=device) 
```

• During generation, simply write into slices of these tensors. 

# Further optimizing KV cache

• Tip 2: Truncate cache using a sliding window 

• Use a sliding window to maintain only the last window_size tokens in cache. 

```python
window_size = 512
cache_k = cache_k[:, :, -window_size:, :]
cache_v = cache_v[:, :, -window_size:, :] 
```

# KV Cache advantages and disadvantages

• Good: Computational efficiency 

• Without cache, the new query at step ? must attend to the previous ? − 1 keys, which scales in $O ( n ^ { 2 } )$ 

• With cache, each (key, value) is computed once and then reused, reducing to linear time ? ? 

• Bad: Memory cost increases linearly 

• Each new token appends to the KV cache 

• For long sequence and large models, it consumes significant amount of GPU memory 

• Solution: Truncate the cache 

# Overview

• Generation and KV Cache 

• Decoding from LMs 

• Greedy decoding; beam search 

• Random sampling: temperature, top-k, top-p, re-ranking 

• Optimizing Decoding 

• Acceleration Frameworks 

# Decoding from Language Model

• The decoding strategies largely determine how tokens are selected. 

$$
\hat {x} _ {t} = g \big (p (x _ {t} | x _ {<   t}) \big) \quad g (\cdot) \text {is the decoding algorithm}
$$

• An “obvious” choice for ?(⋅) is to greedily select the token of highest probability. 

• But it is not necessarily the optimal way. 

# Decoding formulation

• At time step ?, the LM computes a vector of scores (e.g., logits) for each token in the vocabulary, $S \in \mathbb { R } ^ { V }$ 

$$
S = f (\{y _ {<   t} \}) \quad f (\cdot) \text {is the language model}
$$

• Then, compute a probability distribution ? over these scores with a softmax function: 

$$
p (y _ {t} = w | \{y _ {<   t} \}) = \frac {\exp (S _ {w})}{\sum_ {w ^ {\prime} \in V} \exp (S _ {w ^ {\prime}})}
$$

• The decoding algorithm defines a function to select a token from this distribution 

$$
\hat {y} _ {t} = g \big (p (y _ {t} = w | \{y _ {<   t} \}) \big)
$$

? ⋅ is the decoding algorithm 

# Common decoding strategies

• Greedy decoding: Selects the highest probability token in $p ( y _ { t } | y _ { < t } )$ 

$$
\hat {y} = \arg \max _ {w \in V} p (y _ {t} = w | y _ {<   t})
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/54d26f4b71e9bd278d4d40eb276407d66c59bf6c78cad97fcdc23f8a472e6671.jpg)


# Greedy decoding

• Problem: 

• The selected chosen are extremely predictable. 

• The resulting text is generic and often very repetitive. 

• Deterministic: with the same context, and same LM, greedy decoding will always generate the same output sequence. 

• Use case: beam search is an extension of greedy decoding, which works well in tasks like machine translation 

• because the output to be generated in target language is conditioned on a very specific content in source language. 

# Beam search

• To overcome the limit of greedy decoding: the word with high probability at step t might turn out to be a wrong choice once we get to step ? + 1. 

• Beam search: maintains multiple choices until later when we can check which one is correct. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/843a4c0f7932f6b3a517e02341b6d8440c98ea0ceb9ebc8708e429008872bcc3.jpg)


decoding ⇒ searching the space of possible generations, represented as a search tree: 

branches: the action of generating a token. 

nodes: states of having generated a particular prefix. 

Greedy decoding fails to find the globally most probable sequence: ok ok EOS 

$$
. 4 \times . 7 \times 1. 0
$$

# Beam search

• Instead of choosing the best token at each step, we keep ? possible tokens at each step. 

• Fixed -size memory footprint ? is called beam width. 

• At the initial step, use softmax to compute probabilities of the entire ? , and select the best - ? options (hypotheses) 

• Each of ? × ? hypotheses is scored by ? ? $| ? , ? %$ : product of probabilities along the path ⇒ pruned down to ? best 

• The searching frontier is always of size ? . 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/f446bec7df775c8218046ac1501d02bac180d1095c11080c0106b4f6b7372276.jpg)


# Beam search

• Each of the ? best hypotheses is extended by being passed to distinct decoders, 

• which each computes a softmax over the entire vocabulary to extend the hypothesis to every possible next token. 

• But only ? best among these ?×? extensions are kept. 

• The searching continues until an EOS is generated, which means a complete candidate has been found. 

• At this point, remove the hypothesis from the search frontier and the beam size reduces by 1. 

• Search continues until the beam reduces to 0. 

# Beam search

• Use the chain rule of log probabilities to maintain the best ? hypotheses. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/28696f996e64e99f9ed453b701ffb96bf4630b278d6e6dece2591009ee4c87a2.jpg)


# Beam search example

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/bc39ea2fb0eb61bf5953d4fbf37377a065a5de00950bb774d6903d684526f0c2.jpg)


# Problem of greedy decoding

Examples from Holtzman et. al., 2020 

https://arxiv.org/abs/1904.09751 

# Context:

In a shocking finding, scientist discovered a herd of unicorns living in a remote, previously unexplored valley, in the Andes Mountains. Even more surprising to the researchers was the fact that the unicorns spoke perfect English. 

# Generated continuation:

using beam search on GPT-2 

The study, published in the Proceedings of the National Academy of Sciences of the United States of America (PNAS), was conducted by researchers from the Universidad Nacional Autónoma de México (UNAM) and the Universidad Nacional Autónoma de México (UNAM/Universidad Nacional Autónoma de México/ Universidad Nacional Autónoma de México/ Universidad Nacional Autónoma de México/ Universidad Nacional Autónoma de México... 

# Scale Does Not Solve Repetition!


I'm tired.I'm tired.I'm tired.I'mtired.I'm tired.I'm tired.I'm tired.I'm tired.I'mtired.I'm tired.I'm tired.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/f6ddda97d08a032dabe417d92f879add6c2bf4b858c2f758e307bc0e67f6cb9b.jpg)



Examples from Holtzman et. al., 2020, https://arxiv.org/abs/1904.09751


Even a 175 billion parameter LM still repeats when decoding for the most likely string 

# Why does repetition happen?

• Repetition has a self-amplification effect! 


I don't know.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/bfee18601960ad69e588c5e0adab535f1d449838aa8811013ad3f049f0a197f4.jpg)



Idon't know.I don't know.I don't know.I don't know.I don't know.I don't know.


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/9ee13d2f29660254f32198c7537ffcc8833f773f7208ba7588fdb0231da6b124.jpg)



Examples from Holtzman et. al., 2020, https://arxiv.org/abs/1904.09751


# Is the most likely string really reasonable?


Beam Search Text is Less Surprising


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/a716a417533629c230e5cad0115f74040ebd004eeb4336c01b1daf637cdda602.jpg)


It fails to match the uncertainty distribution for human written text 

Human languages are not always predictable … 

Examples from Holtzman et. al., 2020, https://arxiv.org/abs/1904.09751 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/10885d4c8673cd447dc15af437a7e8eec9d7a957efc46e856e7aabeba24a6e67.jpg)


# Overview

• Generation and KV Cache 

• Decoding from LMs 

• Greedy decoding; beam search 

• Random sampling: temperature, top-k, top-p 

• Advanced: Contrastive decoding; re-ranking 

• Optimizing Decoding 

• Acceleration Frameworks 

# Random sampling

• Random sampling is the most common method for decoding in LLMs. 

• Formalize: Generate a sequence of tokens $\left\{ w _ { 1 } , w _ { 2 } , \ldots , w _ { N } \right\}$ until the end-ofsentence (EOS) token is reached, and each step is to choose ? by sampling from the multinomial distribution $p ( x )$ . 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/c237b52aeaa2878a00fde6e715fc0a69053f54097174580f9b33f7b81b4bb499.jpg)


Multinomial: a prob. distr. of multiple mutually exclusive outcomes. Each token in vocabulary is an outcome. 

Wikipedia link 

# Random sampling’s problem

• However, it turns out that random sampling doesn’t work well either. 

• Main problem: the distribution ? ? is a long-tailed one: 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/5c7b0d9ffb1ccc9fd9c1b0cc23287feb6a410eb1ab040a24cd87975fa703e9ac.jpg)


• there are many odd, low-prob tokens in the tail 

they constitute a large enough portion that they get chosen often enough ⇒ resulting in odd/strange/weird sentences. 

• In other words, greedy decoding is too boring, and random sampling is too random. 

When will you start sending this stuff for register until someone else orders? If anyone wants to order, we would like to keep the next batch of binders as being a vaiible sample.It ASKED for the logistics and cost of shipping. I wish for a refund if actions like this are to set us back another beat. Are there any instructions for understanding the CDl CAL 0519-019? If there are, I'd be very keen to find them. 

Examples from Holtzman et. al., 2020, https://arxiv.org/abs/1904.09751 

# Sampling from multinomial distr.

• Sampling proportionally ⇒ throw a dice that has uneven likelihood of each outcome. 

• Example: 3 tokens with probabilities [0.2, 0.5, 0.3] 

• 1. Calculate cumulative probability (or, cumulative distribution function, CDF) 

• CDF = 0.2, 0.2 + 0.5,0.2 + 0.5 + 0.3 = [0.2,0.7,1.0] 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/2c41bf01b9a5d3e269d742851a46373ccfaaf36f41b5f39e4394d5691d33a74e.jpg)


# Sampling from multinomial distr.

• 2. Generate a random number ? from a uniform distribution [0,1) 

• Select the first index ? such that $\mathrm { C D F } [ i ] \geq r ,$ i.e., which bin ? falls into. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/63163ed261578e3642282b4cb938cdc2ea674c52218d0f2131f1749da25590ee.jpg)


# Temperature sampling

• Temperature sampling is to reshape the probability distribution to increase the probabilities of the high-prob tokens and decrease the probabilities of the lowprob tokens. 

• Result: less likely to generate low-prob rare tokens. 

• Implementation: dividing the logits by a temperature parameter ? before passing it to softmax, $\tau \in ( 0 , 1 ]$ 

$$
\pmb {y} = \mathrm{softmax} (\pmb {u} / \tau)
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/ee5a5d2d4be93e503eb0c5b6f83871c6d9d37e50d2d961321afb7ab0dc62201a.jpg)



(a)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/4e58d6e948be1ca118142ac860050ee993ee364436863015fdd3a9f5ec45a95c.jpg)



(b)


# Temperature sampling

• When $\tau = 1$ , normal softmax 

• When $\tau < 1$ , dividing by ? makes the large logits larger 

• When $\tau \approx 0 .$ , it makes the probability of the most likely word approach 1 


close to greedy normal softmax close to uniform


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/f46494cb6e0b08ba4bb28d98f3e59c4bd8a928d778a4ee7959ece6bb214fdc05.jpg)


# Temperature sampling intuition

• Add a temperature hyperparameter ? to the softmax to rebalance $P _ { t }$ 

Before: $P ( y _ { t } = w | \{ y _ { < t } \} ) = \frac { \exp ( S _ { w } ) } { \sum _ { w ^ { \prime } \in V } \exp ( S _ { w ^ { \prime } } ) }$ 

After: ? ?! = ?| ?%! = ∑1!∈) exp ?1!/? $P ( y _ { t } = w | \{ y _ { < t } \} ) = \frac { \exp ( S _ { w } / \tau ) } { \sum _ { w ^ { \prime } \in V } \exp ( S _ { w ^ { \prime } } / \tau ) }$ 

• “High temperature melts matter” 

• High temperature $\tau > 1 { : } P _ { t }$ becomes more uniform, more diverse output, higher entropy; 

• Low temperature $\tau < 1 { : } P _ { t }$ becomes more sp $\mathsf { i k } \gamma ,$ less diverse output, lower entropy; 

# Top-? sampling

• Top-? is a simple generalization of greedy decoding. 

• Instead of choosing the single most probable token, it truncates the distribution to the top ? most likely words, renormalize to produce a legitimate probability distribution, and then carry out random sample from within these ? words. 

• When ? = 1, top-? is identical to greedy decoding. 

• Setting ? to larger values leads to generating words that are not the most probable, but are still probable enough 

• ⇒ results in more diverse but still high-enough-quality text 

# Top-k samplingDecoding: Top-k samplin

# Solution: Top-k sampling

Only sample from the top k tokens in the probability distribution 

• Common values are k = 50 (but it’s up to you!) 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/4b9c47fc5b93eb93c8f70e8ca3e1026f63fd2459b6d585e920bf85fb89ce29d1.jpg)


• Increase k yields more diverse, but risky outputs 

• Decrease k yields more safe but generic outputs 

# Top-? sampling problems

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/51b8f71bc14655ab0dbd48e9a92285ddc8fe1a19a9b2a8939e73760f79ba2c79.jpg)


Top-k sampling’s problem: The probability p-k sampling can cut off too qudistributions are dynamic: 

• When the distribution ? ? is flatter, a small ? removes many viable options -- cut off too quickly 

• When the distribution ? ? peakier, a large ? allows for too many sampling can also cut o-- cut off too slowly 

# Top-? (nucleus) sampling

• Solution: Top-p sampling 

• Sample from all tokens in the top ? cumulative probability mass (i.e., where mass is concentrated) 

• Varies ? depending on the uniformity of $p ( w )$ 

• Not to keep the top-? words, but the top-? percent of probability mass. 

# Top-p (nucleus) sampling

Solution: Top-p sampling 

· Sample from all tokens in the top p cumulative probability mass (i.e., where mass is concentrated) 

· Varies k depending on the uniformity of $p ( w )$ 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/93df923c32fcc9453503bbaa9362ff09732cae769b0cedbbe8909ea74e88e356.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/ce53dfc7db06d27d7a04d9fdf3f135016dbfb7c3f5d555ac5923f20244562344.jpg)


$$
\begin{array}{l} \operatorname{cumsum} (p) \\ = 0. 9 5 \\ \end{array}
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/29fe77cd97d8e249d8165a74589ab0337f75ee520903ce15a5f68ad42c7850b4.jpg)


larger ? for flatter distr. 

smaller ? for peakier distr. 

# How to reduce repetition?

• Even with random sampling applied, there still could be repetitions in generated tokens. 

• Simple solution: do not repeat previously generated tokens. 

• Further discount the logits of previously generated tokens: 

$$
p (y _ {t} = w | \{y _ {<   t} \}) = \frac {\exp (S _ {w} / (\tau \cdot I (w \in \mathcal {H}))))}{\sum_ {w ^ {\prime} \in V} \exp (S _ {w ^ {\prime}} / (\tau \cdot I (w \in \mathcal {H})))}
$$

$$
I (w \in \mathcal {H}) = \left\{ \begin{array}{l l} \theta , & \quad \text {if} w \in \mathcal {H} \\ 1, & \quad \text {otherwise} \end{array} \right.
$$

ℋ is a list of generated tokens. 

? = 1 is equivalent to temperature sampling; ? = 1.2 yields a good balance. 

# Improving decoding: Re-ranking

• What if I decode a bad sequence from my model? 

• Solution: Decode a bunch of sequences (.e.g., 10 candidates), and define a score to approximate quality of sequences and re-rank by this score 

• Simplest option: perplexity 

• Beware that repetitive texts are of low perplexity 

• Re-rank based on a variety of properties: 

• Style, discourse, entailment, logical consistency, etc. 

# Constrastive Decoding

• Constrastive decoding (CD): Select tokens that are highly probable in a large “expert” model but improbable in a smaller “amateur” model. 

• Calculate probability difference: $p _ { \mathrm { L a r g e L M } } ( \cdot ) - p _ { \mathrm { S m a l l L M } } ( \cdot )$ 

• Prioritize tokens that have high expert-amateur contrast. 

• Other related work: 

• Contrastive search: Encourage diversity while maintaining coherence in the generated text 

Li et al., https://aclanthology.org/2023.acl-long.687/ 

Su et al., https://github.com/yxuansu/SimCTG 

# How to adjust the decoding hyper-params?

• Temperature 

• Lower (< 0.5): Best for accuracy-focused tasks like code generation, factual Q&A, or data extraction. 

• Medium (0.5 - 0.7): Good for balanced tasks, such as summarization. 

• Higher (> 0.7): Best for creative writing, brainstorming, or roleplay. 

# How to adjust the decoding hyper-params?

• Top-k 

• Lowering ? to keep responses(generations) precise and safe. 

• Higher ? allows for more varied, potentially creative outputs. 

• Top-p 

• Lower ? limits the model to the most likely tokens. 

• Higher ? allows for picking from a wider range of words. 

# Overview

• Generation and KV Cache 

• Decoding Strategies 

• Optimizing Decoding 

• Speculative decoding and variants 

• Cost-aware decoding 

• Acceleration Frameworks 

# Speculative Decoding

Leviathan et al., 2023, https://arxiv.org/abs/2211.17192 

• Speculative (推测)

• Example The world highest mountain is Mount Everest 

• “世 界 最 ⾼ 峰 是 _” ⇒ hard

• “世 界 最 ⾼ 峰 是 珠 ” ⇒ easy

• For easier tasks, a smaller model can already decode the correct word. 

• We can use smaller models (faster) to generate some tokens as a guess, and then use a larger model to evaluate them: to see if each token is the highest-prob one. 

# Speculative Decoding

• Large model $M _ { p } , x \sim p ( x )$ ; small model $M _ { q } , x \sim q ( x )$ 

• $\mathsf { P r e f i x } = { } ^ { \prime \prime }$ 我与⽗亲不相见已⼆年余了，我最不能” (忘记的是他的背影)

• Step 1: $M _ { q }$ generates 3 tokens: $\left[ x _ { 1 } , x _ { 2 } , x _ { 3 } \right] = { } ^ { \prime \prime }$ 忘记他”

• $M _ { p }$ < evaluates and finds that $p ( x _ { 3 } )$ is not the highest-prob token 

• Reject $x _ { 3 } ,$ adjust and resample $t \sim p ^ { \prime } ( x ) , t = { } ^ { \prime \prime } \not \exists { \cdot } { \mathcal { Y } } ^ { \prime \prime }$ ⇒ [x1,x2,t] = “忘记的”, prefix += [x1,x2,t]

• Step 2: $M _ { q }$ generates 3 tokens: $\left[ x _ { 1 } , x _ { 2 } , x _ { 3 } \right] = { } ^ { \prime \prime }$ 日⼦是”

• $M _ { p }$ < evaluates and finds that $p ( x _ { 1 } ) , p ( x _ { 2 } )$ are not the highest-prob tokens 

• Reject $x _ { 1 } , x _ { 2 } ,$ adjust and resample $t \sim p ^ { \prime } ( x ) , t = { } ^ { u } / { \Psi } ^ { \prime \prime }$ $\Rightarrow [ x _ { 3 } , t ] = { } ^ { \# } \not \equiv 1 + t ^ { \prime \prime }$ , prefix $\mathbf { \Sigma } + = [ x _ { 3 } , t ]$ 

# Speculative Decoding

• Step 3: $M _ { q }$ generates 3 tokens: $\left[ x _ { 1 } , x _ { 2 } , x _ { 3 } \right] = { } ^ { \prime \prime }$ 的背影”

• $M _ { p }$ evaluates and finds all tokens are correct. 

• Generation completed. 

• $M _ { q }$ has generated 3+3+3=9 tokens, $M _ { p }$ has evaluated 3 times. 

• It can be cheaper than letting $M _ { p }$ (large model) to directly generate 8 tokens. 

# Non-autoregressive decoding

Cai et al., 2024, https://arxiv.org/pdf/2401.10774 

• Addressing the issues with speculative decoding: Need to maintain a separate draft model (small). 

• Medusa: Augment LLM inference by adding extra decoding heads to predict multiple subsequent tokens in parallel. 

• Multiple heads on top of last hidden state. 

• Each head generates multiple top predictions for its designated position. 

• Predictions are assembled into candidates. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/dcd343b99e74a047d8d269741ab36a1e619d8e8d8700b5f9cb9518d5ee788053.jpg)


# Medusa: heads

Cai et al., 2024, https://arxiv.org/pdf/2401.10774 

• Given the original model’s last hidden state $h _ { t }$ at position $t ,$ add ? decoding heads 

• The ?-th head is used to predict the token at the (? + ? + 1)-th position of the next tokens 

(the original LMHead predicts the next (? + 1)-th position) 

• ?-th prediction: $p _ { t } ^ { ( k ) }$ ; original prediction: $p _ { t } ^ { ( 0 ) }$ 

• Head is a single-layer FFN + residual connection: 

$$
p _ {t} ^ {(k)} = \mathrm{softmax} \left(W _ {2} ^ {(k)} \cdot \left(\mathrm{SiLU} (W _ {1} ^ {(k)} \cdot h _ {t}) + h _ {t}\right)\right),
$$

$$
\mathrm{where} W _ {2} ^ {(k)} \in \mathbb {R} ^ {d \times V}, W _ {1} ^ {(k)} \in \mathbb {R} ^ {d \times d}.
$$

${ W } _ { 1 } ^ { ( k ) }$ initialized to zero; ?!(() i ${ W } _ { 2 } ^ { ( k ) }$ nitialized identically to the original LMHead’s unembedding layer. 

# Medusa: tree-attention

Cai et al., 2024, https://arxiv.org/pdf/2401.10774 

• Heads make multiple probability predictions for the subsequent ? + 1 tokens. 

• They make multiple length-(? + 1) candidates; for each candidate, we need to verify if it is correct. 

• To strike a balance between quality and efficiency, employ a tree-structured attention to process multiple candidates concurrently. 

• For the ?-th head, its $\tan \rho \cdot S _ { k }$ predictions are the basis for candidate formation 

• Candidates are created by Cartesian product of the to $\boldsymbol { \mathsf { P } } ^ { - S } \boldsymbol { k }$ predictions from each head. 

• Example: with $s _ { 1 } = 2$ and $s _ { 2 } = 3$ , it results in a total of $2 \times 3 = 6$ candidates. 

# Medusa: tree-attention

• Example: 

• Top-2 predictions from the first head and top-3 predictions from the second head form 2×3 = 6 candidates 

• Each of these candidates corresponds to a distinct branch within the tree 

• Attention mask is designed to permit attention flow from the current token to its antecedent token. 

Cai et al., 2024, https://arxiv.org/pdf/2401.10774 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/ffa129b4e9e2afa4e5e86cde190f7946267095daaf0ef3c155a58013c0449e86.jpg)


# Medusa: training

Cai et al., 2024, https://arxiv.org/pdf/2401.10774 

• Two levels 

• Medusa-1: Train Medusa heads with a frozen backbone model, use the crossentropy loss between the prediction of Medusa heads and ground truth: 

• Given ground truth token $y _ { t + k + 1 }$ at position $t + k + 1$ , the loss for the ?-th head is $\mathcal { L } _ { k } = - \log p _ { t } ^ { ( k ) } ( y _ { t + k + 1 } )$ 

• Observation: $\mathcal { L } _ { k }$ is larger when ? is larger – This is reasonable because the prediction of the ?-th token is more uncertain when ? is larger. 

$$
\mathcal {L} _ {\mathrm{MEDUSA-1}} = \sum_ {k = 1} ^ {K} - \lambda_ {k} \log p _ {t} ^ {(k)} (y _ {t + k + 1}).
$$

# Medusa: training

Cai et al., 2024, https://arxiv.org/pdf/2401.10774 

• Medusa-2: joint training of Medusa heads and the backbone model. 

• To keep the backbone model’s next-token prediction capability, need to add the original cross-entropy loss to the Medusa-1 loss: 

$$
\mathcal {L} _ {\mathrm{MEDUSA-2}} = \mathcal {L} _ {\mathrm{LM}} + \lambda_ {0} \mathcal {L} _ {\mathrm{MEDUSA-1}}.
$$

• Empirically, 5 Medusa heads are sufficient. 

• With optimized tree attention, 3 or 4 heads may be enough for inference. 

# Cost-aware decoding

FrugalGPT, Chen et al., 2023, https://arxiv.org/abs/2305.05176 

frugal: 节俭，朴素

• LLM APIs have different pricing structures (GPT-5, Claude 4.6, Gemini 3.0, …) 

• Challenging for users to decide which APIs to use, especially under limited budget. 

• FrugalGPT: an algorithm framework that adaptively selects which LLM to use for different query inputs to reduce cost and improve accuracy. 

• Main components: a LLM router, a scorer, and a stop judger 

• Given a user query ?, the router is invoked to select an LLM to get an anwer ?$ 

• The scorer takes ? and ?$ and generates a quality measurement ? ?, ?$ 

• The judger determines whether (i) to stop and return ?$, or (ii) to repeat the process of invoking router and scorer. 

# FrugalGPT example

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/4e6dc7ad0ba4c627b0c0079a9c634cff0b39033a4cf84583255bdd1df457d28e.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/fe6fdd0b126ae5ac8fede454feade4bceb5757ab4b902c30dec621e26076a841.jpg)


FrugalGPT, Chen et al., 2023, https://arxiv.org/abs/2305.05176 

The standard usage sends queries to a single LLM, which can be expensive. 

FrugalGPT, adaptively decides which LLMs to trigger for different user queries to reduce the total cost. 

# FrugalGPT details

FrugalGPT, Chen et al., 2023, https://arxiv.org/abs/2305.05176 

• The router: given the previous LLM service $k ^ { \prime }$ , select the next service to use $k =$ $\sigma ( \boldsymbol { k } ^ { \prime } )$ , where ?: $\{ \emptyset , 1 , \dots , K \} \to \{ \emptyset , 1 , \dots , K \}$ is a permutation of all LLM services. 

• It sends the query $q$ to the ?th service to obtain an output $f _ { k } ( q )$ 

• For simplicity, use query-agnostic permutation $\sigma ( \cdot )$ 

• Example: GPT-4, GPT-Neo, GPT-J, ? = 3 

• Invokes: $1 ^ { \mathsf { s t } } \mathsf { i s } \mathsf { G P T - l } , 2 ^ { \mathsf { n d } }$ is $G P T - N e o , 3 ^ { \mathsf { r d } }$ is $\mathsf { G P T } \mathsf { - } 4 , 4 ^ { \mathsf { t h } }$ and beyond are $\emptyset$ 

• This corresponds to the permutation $\sigma ( { \mathrm { G P T } } { - } J ) = { \mathrm { G P T } } { - } { \mathrm { N e o } } , \sigma ( { \mathrm { G P T } } { - } { \mathrm { N e o } } ) =$ $\mathrm { G P T } { - } 4 , \sigma ( \mathrm { G P T } { - } 4 ) = \emptyset$ 

• Another routing instance may be different. 

# FrugalGPT details

FrugalGPT, Chen et al., 2023, https://arxiv.org/abs/2305.05176 

• The scorer: denoted by $g _ { i } ( \cdot , \cdot ) \colon \mathcal { Q } \times \mathcal { A }  [ 0 , 1 ]$ , generates a quality measurement given a query and answer produced by LLM service ?. 

• A small masked language model DistilBERT is adopted. Smaller (66m params), cheaper, and faster, while still providing reliable measurement. 

• The stop judger: responsible for deciding when to stop and return the answer to the user. 

• Threshold-based: return answer ?$ if $g _ { i } ( q , \widehat { a } ) > \tau _ { i } ,$ , otherwise go back to router. 

• Threshold $\tau _ { i }$ controls the trade-offs between performance and cost. 

# FrugalGPT details

FrugalGPT, Chen et al., 2023, https://arxiv.org/abs/2305.05176 

• Challenges: Huge search space for router permutation. 

• Let ? be maximum number of LLM services to call for a query, then an exhaustive search over the permutation takes $O ( K ^ { L } )$ computation. 

• Formulated as an optimization problem: 

$$
\max _ {\sigma (\cdot), \boldsymbol {\tau}} \mathbb {E} [ r (q, f _ {z} (q)) ]
$$

$$
s. t. \mathbb {E} \left[ \sum_ {z ^ {\prime}: z ^ {\prime} = \sigma^ {(t ^ {\prime})} (\varnothing), t ^ {\prime} \leq t} c _ {z ^ {\prime}} (q) \right] \leq b,
$$

$$
t \in [ L ], z = \sigma^ {(t)} (\varnothing), g _ {z} (q, f _ {z} (q)) > \tau_ {z},
$$

$$
\forall t ^ {\prime} <   t, z ^ {\prime} = \sigma^ {(t ^ {\prime})} (\varnothing), g _ {z ^ {\prime}} (q, f _ {z ^ {\prime}} (q)) \leq \boldsymbol {\tau} _ {z ^ {\prime}}
$$

First constraint ensures that the average cost is bounded by the budget. 

Even if ? ⋅ is fixed, the optimization problem is non-convex w.r.t. the threshold ?. 

The problem is NP-hard. 

# FrugalGPT details

FrugalGPT, Chen et al., 2023, https://arxiv.org/abs/2305.05176 

• To overcome the obstacles: 

• (i) Prune the search space of $\sigma ( \cdot )$ by ignoring consecutive selection of LLMs with small answer disagreement, reducing complexity from $O ( K ^ { L } )$ to $O ( m ^ { L } )$ . 

• (ii) Find the optimal threshold vector ? with a grid-search approximation. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/07d05e5b45752037dfebebf1e99e716926de549d31beca7de7b14d03dbdf65a3.jpg)


Llama3-70B (cheaper) outperforms GPT-4 Turbo on 5% and produces identical generations on 87% of qurries. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/318b07ac587ba6de41fc70867a88d929e37f31e4c9498a76a4a5d92b8bd9f5b1.jpg)


# Overview

• Generation and KV Cache 

• Decoding Strategies 

• Optimizing Decoding 

• Acceleration Frameworks 

# vLLM

API docs: https://docs.vllm.ai/en/stable/, paper: https://arxiv.org/pdf/2309.06180 

• vLLM is a fast and easy-to-use library for LLM inference and serving. 

• It optimizes KV cache memory management using PagedAttention. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/f9207e7b06bbc71e83233f56160c43f1b5071a586115b0bab2dc85670e1fba67.jpg)


A centralized Scheduler: coordinate the execution of distributed GPU workers. 

KV Cache manager: manages KV cache in a paged fashion. 

PagedAttention: partitions KV cache into KV blocks 

# vLLM

API docs: https://docs.vllm.ai/en/stable/, paper: https://arxiv.org/pdf/2309.06180 

• KV blocks: The key and value vectors are spread across blocks, not contiguous on physical memory. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/63ba47f416ddb38c6328a73ac764dcad459dd9ef8639cd06ec6d98c099187971.jpg)


Causing memory waste without using blocks: 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/ec46142b50ef9aae2a45f89382c3885cd3d4ccb00a4ba9e9bb80dbe7ddb0f046.jpg)


# vLLM

Docs: https://docs.vllm.ai/en/stable/, paper: https://arxiv.org/pdf/2309.06180 

• vLLM separates logical and physical KV blocks 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/f9ae766176a94a22fc6210ce60efb6464f251f648f06a3a324b865a07e08b4bc.jpg)


# SGLang

Docs: https://docs.sglang.io/ 

• A high-performance serving framework for large language models and multimodal models. 

• SGLang specializes for complex, agentic, and multi-turn inputs by utilizing RadixAttention for efficient caching across. 

• while vLLM excels in general-purpose, high-throughput serving with broad model support. 

# Both frameworks are convenient to use

# • vLLM example

```python
import vllm

# 符合 LLaMA-2 Chat 格式的三个提示
prompts = [
    '[INST] How are you? [/INST]', 
    '[INST] 1 + 1 = ? [/INST]', 
    '[INST] Can you tell me a joke? [/INST]', 
]

# 初始化 vLLM 的模型
model = vllm.LLM(model='meta-llama/Llama-2-7b-chat-hf')

# 设置 vLLM 的解码参数
sampling_params = vllm.SamplingParams(
    temperature=0, # 温度设置为 0 表示贪心搜索
    max_tokens=2048, # 新生成 token 数上限
    presence_penalty=0, # 存在惩罚系数
    frequency_penalty=0, # 频率惩罚系数
)
```

# Both frameworks are convenient to use

# • vLLM example

```python
out = model.generate(prompts, sampling_params=sampling_params)
for prompt, it in zip(prompts, out):
    print(f'input = {prompt!r}\noutput = {it.outputs[0].text!r}') 
```

# • Or run deploy model on server

```shell
python -m vllm.entrypoints.api_server --port 8000 --model
↔ meta-llama/Llama-2-7b-chat-hf --dtype bfloat16 --tensor-parallel-size 1 
```

# Both frameworks are convenient to use

# • SGLang example


python


```python
from sglang import Engine

# Initialize the engine
engine = Engine(model_path="meta-llama/Meta-Llama-3.1-8B-Instruct")

# Define batch prompts
prompts = [
    "What is the capital of France?",
    "Explain quantum entanglement in simple terms."
]

# Execute batch inference
outputs = engine.generate(prompts, sampling_params={"temperature": 0.7})
for output in outputs:
    print(output["text"]) 
```

# Launch a server:

# bash

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/bd4d6c25-1377-4605-a01c-140b73c946a8/6e6f42b259acd390f1bea73eb3bce3be879c76adb5fd1a05e863ef4d02195dd6.jpg)


python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8 