# CS310 Natural Language Processing

# ⾃然语⾔处理

# Lecture 06: Pretraining Large Language Models

Instructor: Yang Xu 

主讲⼈：徐炀

xuyang@sustech.edu.cn 

# Overview

• Data 

• Model Architectures 

• Pretraining Process 

# Overview

# • Data

• Pretraining Tasks 

• Data 

• Tokenization 

• Model Architectures 

• Pretraining Process 

# What is pretraining?

• “Pretraining” is a term used in machine learning 

• Prefix “pre-” means “happening before…” 

• The initial, resource-intensive phase in ML where a model is trained on massive, unlabeled data to learn broad patterns … 

• Applied not just to LLMs, but also vision models and other … 

• Outcome of pretraining: A model with general knowledge that requires less, task-specific data to become highly proficient through fine-tuning. 

# Learning tasks for pretraining LLMs

• Task: Predicting the next token. 

• Using the language modeling head (LMHead) 

• LMHead = Unembedding + Softmax 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/bc122370417ba2109178b716ccda1e9842213d7c7165cb1f2db9d0bfedc6f9e3.jpg)


# LM Head

• LMHead = Unembedding + Softmax 

Use the embedding matrix ? transposed as the unembedding matrix: ?! ∈ ℝ " ×$ $E ^ { \top } \in \mathbb { R } ^ { | V | \times d }$ 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/3cd77337a4c48809012a7d865dbaeae7ae3867150bb7ba0b51f54f8641004b8c.jpg)


t $\mathbb { s } ; \pmb { u } = \pmb { h } _ { N } ^ { L } \cdot \pmb { E } ^ { \top }$ 

ability distribution: 

$$
\widehat {\boldsymbol {y}} = \operatorname{Softmax} (\boldsymbol {u})
$$

# Use LM Head’s output to predict

• At each position $t ,$ take as input the word sequence $w _ { 1 : t } ,$ compute a probability distribution $\widehat { \boldsymbol { y } } _ { t } ,$ , and then compute the cross-entropy loss between this distribution and the actual next word ${ \bf y } _ { t } [ w _ { t + 1 } ]$ 

$y _ { t }$ is a one-hot vector of length $| V |$ : 

（21 $y _ { t } [ w = w _ { t + 1 } ] = 1$ 

$y _ { t } [ w \neq w _ { t + 1 } ] = 0$ 

Cross-entropy loss: 

• $\begin{array} { r } { L _ { C E } = - \sum _ { w \in V } \pmb { y } _ { t } [ w ] \log \widehat { \pmb { y } } _ { t } = - \log \widehat { \pmb { y } } _ { t } [ w _ { t + 1 } ] } \end{array}$ 

• Then average over entire sequence: $\scriptstyle { \frac { 1 } { T } } \sum _ { t = 1 } ^ { T } L _ { C E }$ 

Sequence length ? is large: 

? = 2048 or 4096 for GPT3 or GPT3.5 

GPT4: 8192; GPT4 Turbo: 128000 

Source: https://www.scriptbyai.com/token-limit-openai-chatgpt 

# Other pretraining tasks

• Masked Language Modeling (MLM): Predict the masked tokens in a sequence, with bidirectional attentions. (used in BERT and its variants) 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/eb149618888daee0487328a88aad2a0e08dd7b4f89b9b77628e15a289b18bb43.jpg)


$$
\mathcal {L} _ {\mathrm{MLM}} = - \frac {1}{| M |} \sum_ {i \in M} \log P (x _ {i} | \mathbf {z} _ {i})
$$

$$
= - \frac {1}{3} [ \log P (l o n g | \mathbf {z} _ {2})
$$

$$
+ \log P (t h a n k s | \mathbf {z} _ {4}) + \log P (t h e | \mathbf {z} _ {7}) ]
$$

The masked tokens 

$$
M = \{l o n g, t h a n k s, t h e \}
$$

have been sampled: 

$$
l o n g \Rightarrow [ \mathrm{MASK} ]
$$

$$
t h a n k s \Rightarrow [ \text { MASK } ]
$$

$$
t h e \Rightarrow a p r i c o t
$$

# MLM and bidirectional self-attention

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/328c85422fe62f5735e69c62ea2513f54ad27fd830a8aa4a3488989f393eb9dd.jpg)


Different from causal self-attention, bidirectional self-attention allows the attention mechanism to range over the entire input, i.e., can look at future tokens. 

$$
\boldsymbol {Q} \boldsymbol {K} ^ {\mathsf {T}}
$$

<table><tr><td>q1·k1</td><td>q1·k2</td><td>q1·k3</td><td>q1·k4</td></tr><tr><td>q2·k1</td><td>q2·k2</td><td>q2·k3</td><td>q2·k4</td></tr><tr><td>q3·k1</td><td>q3·k2</td><td>q3·k3</td><td>q3·k4</td></tr><tr><td>q4·k1</td><td>q4·k2</td><td>q4·k3</td><td>q4·k4</td></tr></table>

N 

$$
\boldsymbol {A} = \operatorname{softmax} \left(\text {mask} \left(\frac {\boldsymbol {Q} \boldsymbol {K} ^ {\top}}{\sqrt {d _ {k}}}\right)\right) \boldsymbol {V}
$$

$$
\boldsymbol {A} = \operatorname{softmax} \left(\frac {\boldsymbol {Q} \boldsymbol {K} ^ {\top}}{\sqrt {d _ {k}}}\right) \boldsymbol {V}
$$

# Other pretraining tasks

Du et al., 2022, https://aclanthology.org/2022.acl-long.26.pdf 

• General Language Modeling (GLM): Randomly blank out spans of tokens and train the model to sequentially reconstruct the spans. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/492870022781039bba3acbd88658d216f640c4925f4a1d86e71d382fdf6f7d30.jpg)


# Data for pretraining

Reference: A Survey of Large Language Models, https://arxiv.org/pdf/2303.18223 

• Sources of data: General text + Specialized text 

• General text: 

• Webpages: CommonCrawl, Wikipedia, … 

• Conversation text: PushShift.io Reddit corpus, … 

• Books: The Pile (containing Books3, Bookcorpus2), Gutenburg, … 

• Webpages ⇒ diverse knowledge and enhance generalization capabilities 

• Conversation ⇒ enhance conversational competence and QA performances 

• Books ⇒ provide formal long text, beneficial for learning linguistic knowledge and long-term dependencies 

# Data for pretraining

Reference: A Survey of Large Language Models, https://arxiv.org/pdf/2303.18223 

• Specialized text: 

• Multilingual text: 

To enhance multilingual abilities in understanding and generation. 

BLOOM and PALM (46 and 122 languages) 

FLM (Chinese and English in equal proportions) 

• Scientific text: 

To enhance the understanding of scientific knowledge for LLMs. 

E.g., arXiv papers, science textbooks, math webpages 

• Code: 

To enable LLMs to generate high-quality and accurate programs. 

E.g., public software repositories such as Github 

# Data recipes examples

Reference: A Survey of Large Language Models, https://arxiv.org/pdf/2303.18223 


T5 (11B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/2578ec88ff6cac95cb6148c37ee2a8384e7f96e9ace4c358c5b292a9d3bad3da.jpg)



Falcon (40B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/8858d9d809010a7794ebc8b9056d62efd23dd0cfada70212f0b8f7c875e8ae6c.jpg)



LLaMA (65B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/650a8f5962885a05cb36d8e5baf63f69cfdc8975f017e9740e6ebfacbfe716ef.jpg)



GPT-3 (175B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/9cbd29daf9ff0e1713d74f33470e32b1827cf397794b3885d0c8bc8d378b4b64.jpg)



MT-NLG (530B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/764d496f2b24d9aba01abc35fbcd561d1e668d32121bf9228f4dc3a2d533a56c.jpg)



Gopher (280B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/33b27dbbdb5b6c6d55519cd40b5152424744127c5516fadfe7c37724577b27d8.jpg)



Chinchilla (70B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/17aaf0a537972f71ff35f58a3da54831de831b828b242be03fc39e29fbe5860a.jpg)



Yi (34B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/4693a345ddb28331a8ac82fa4d73ea0b5c822c0b061031727ea11c0adb95f225.jpg)



PaLM (540B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/f771e25209fcc628a3352dd94e041d41fd2f07bd43977d0ad3491a5dcc4deeaa.jpg)



LaMDA (137B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/0643337c678405fc02faa8d5b4ae1495fd12de1346699e0b22e7938065cd1a88.jpg)



Galactica (120B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/8e96336115d7ef54fe09f0119d3fdfa90aab1958056bdb4e2c2e858a7de8c9cb.jpg)



GPT-NeoX (20B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/d661f386a64738a757bfe97995ae2617d2349d23ca517bef2f546181d176f318.jpg)



CodeGen (16B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/3a4490b57d02ceeb9b036b344eb969f1c18e531aaa90afb6fcaa78783496c23f.jpg)



StarCoder 2 (15B)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/9991c9edc2996d55ee72b2a542eb6e95348e0063a15e62f26219d524384734c9.jpg)


Webpages 

Conversation Data 

Books&News 

Scientific Data 

Code 

C4 (800G,2019),OpenWebText (38G,2023),Wikipedia (21G, 2023) 

the Pile - StackExchange (41G,2020) 

BookCorpus (5G,15)，Guteberg(-,1)，Ctories-R(1G,9),CEWS(78G019),RELEWs (G,1) 

the Pile - ArXiv (72G,2020), the Pile - PubMed Abstracts (25G,2020) 

BigQuery (-,2023), the Pile - GitHub (61G, 2020) 

# Data recipes examples

# • Olmo 3 recipes

Reference: Olmo3 Technical Report, https://arxiv.org/pdf/2512.13961 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/984bf697e531c63c8a6c641fb0f1ca2d542cbebf4edb7030da1dbe774c1dee11.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/48914eb4a17b0f86f69fbdf3036c9dfdac5ec9b6d2abed60354dd0d0389ced6d.jpg)


Base Data: Pretrain: Dolma 3 Mix Midtrain: Dolma 3 Dolmino Mix Long-ctx: Dolma 3 Longmino Mix 

# Examples of datasets

• E.g., Common Crawl: A series of snapshots of the entire web with billions of webpages 

• E.g., Colossal Clean Crawled Corpus (C4; Raffel et al., 2020): 156 billion tokens • Mostly patent text documents, Wikipedia, and news sites (according to Dodge et al., 2021) 

• E.g., MNBVC (Massive Never-ending BT Vast Chinese corpus)超⼤规模中⽂语料集

• Needs a LOT of data preprocessing work! 

# Data preprocessing

Reference: A Survey of Large Language Models, https://arxiv.org/pdf/2303.18223 

# Raw Corpus

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/d04232752b8e474e24a3b766437fae59e04e118ad112e66e860f22c09234a498.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/a0030f262b580b55b253f332a586913745f3cc807aed16d6860f7cf5d4ebd71b.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/c7b40e89e25ca74af59eff3878088a805fa7ff69aa544f34bfdf8d095b41188e.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/eca94dfaadfe4a70b0d263bee1f9d9baca1d082dd8d08f015c7df9d6fc479c68.jpg)


# Filtering & Selection

. Language Filtering 

. Metric Filtering 

· Statistic Filtering 

. Keyword Filtering 

Alice is writing a paper about LLMs. #$& Alice is writing a paper about LLMs. 

# De-duplication

· Sentence-level 

· Document-level 

· Set-level 

Alice is writing a paper about LLMs. Alice is writing a paper about LLMs: 

# Privacy Reduction

· Detect Personality Identifiable Information (PII) 

· Remove P1I 

Replace('Alice') is writing a paper about LLMs. 

# Tokenization

· Reuse Existing Tokenizer 

· SentencePiece 

·Byte-level BPE 

Encode ('[Somebody] is writing a paper about LLMs. '） 

# Filtering and Selection: Remove low-quality data

Language-based: e.g., EN-CN 

Metric-based: e.g., perplexity 

• Statistic-based: e.g., sentence length 

# Data preprocessing

Reference: A Survey of Large Language Models, https://arxiv.org/pdf/2303.18223 

# Raw Corpus

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/8a3556f10066d51ca69a123099829924b5b044f0908b567634306647eb4a93e7.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/64c5a52a306a6a9972d48aad7a24f8d3367e47ed1051721d33b38bbd78f249dd.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/e1208948f57497b3a9fc7fc321f539135d9af5051640e67bcee817a74c87d5c0.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/36571c99f3b76733ba536205571af8a3cdbb92f7c1964eabb891bd4e6cff30f3.jpg)


# Filtering & Selection

. Language Filtering 

. Metric Filtering 

· Statistic Filtering 

. Keyword Filtering 

Alice is writing a paper about LLMs. #$& Alice is writing a paper about LLMs. 

# De-duplication

· Sentence-level 

· Document-level 

· Set-level 

Alice is writing a paper about LLMs. Alice is writing a paper about LLMs: 

# Privacy Reduction

· Detect Personality Identifiable Information (PII) 

· Remove PII 

Replace('Alice')is writing a paper about LLMs. 

# Tokenization

· Reuse Existing Tokenizer 

· SentencePiece 

·Byte-level BPE 

Encode ('[Somebody] is writing a paper about LLMs. '） 

Duplicate data in corpus may cause the training process to become unstable, and reduce the diversity of language models. 

• Sentence level, document-level, dataset-level. 

# Data preprocessing

Reference: A Survey of Large Language Models, https://arxiv.org/pdf/2303.18223 

# Raw Corpus

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/7ae6c774942a526f6434dad54d69fc500d4c6e24b5bd7ccc34643a268daa5411.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/93b0e41c43de8e8295e0f5072f7e5a9b41dd56350ebe08ebfc4e0649ab79dfa0.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/e3b6673cb81eebebb020d0790f82597f72e28d3acfab05c2a2a39d6a834930d2.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/5baf7d04fa809a766e69458d52c2ea9d3e53dcd2a5606f4f9479b264f643a064.jpg)


# Filtering & Selection

. Language Filtering 

. Metric Filtering 

· Statistic Filtering 

. Keyword Filtering 

Alice is writing a paper about LLMs. #$& Alice is writing a paper about LLMs. 

# De-duplication

· Sentence-level 

· Document-level 

· Set-level 

Alice is writing a paper about LLMs. Alice is writing a paper about LLMs: 

# Privacy Reduction

· Detect Personality Identifiable Information (PII) 

· Remove PII 

Replace('Alice')is writing a paper about LLMs. 

# Tokenization

· Reuse Existing Tokenizer 

· SentencePiece 

·Byte-level BPE 

Encode ('[Somebody] is writing a paper about LLMs.'） 

# Remove personally identifiable information (PII)

• Key word spotting: names, addresses, phone numbers … 

# Data preprocessing

Reference: A Survey of Large Language Models, https://arxiv.org/pdf/2303.18223 

# Raw Corpus

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/4d5818f0fbb576a4cffe0919c227841b5bbce5f245526f203cbff3ca2bd9acc5.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/89d062cf02ad02b2c73fc6af44270a60b761792bd78eb9820ba44be00fc32f88.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/5d4f626cfafc05dd3f425b2da2fe00b1bcf9444477788566251cf88fadff1ec8.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/94147af5eccd003a550fbb35cb70fe50fb344a5511b0efaa421d96b16b78dcc2.jpg)


# Filtering & Selection

. Language Filtering 

. Metric Filtering 

· Statistic Filtering 

. Keyword Filtering 

Alice is writing a paper about LLMs. #$& Alice is writing a paper about LLMs. 

# De-duplication

· Sentence-level 

· Document-level 

· Set-level 

Alice is writing a paper about LLMs. Alice is writing a paper about LLMs: 

# Privacy Reduction

· Detect Personality Identifiable Information (PII) 

· Remove P1I 

Replace('Alice') is writing a paper about LLMs. 

# Tokenization

· Reuse Existing Tokenizer 

· SentencePiece 

·Byte-level BPE 

Encode ('[Somebody] is writing a paper about LLMs. '） 

Segment raw text into sequences of individual tokens, which will be subsequently used as the inputs of LLMs. 

# Tokenization 词元化

• Tokenization: raw string ⇒ sequence of tokens 

• Token (词元): the basic information processing unit of LLMs

• Traditional NLP uses vocabulary-based tokenization 

• Problems: Too many low-frequency tokens, out-of-vocabulary (OOV) 

• Solutions in most LLMs: Subword tokenizer 

• Examples: Byte-Pair Encoding (BPE) tokenization, WordPiece, SentencePiece, Unigram etc. 

# Byte-Pair Encoding (BPE) tokenization

• BPE was initially developed for text compression. 

• First used for pretraining GPT v1, and later GPT-2, RoBERTa, BART etc. 

• Basic procedure: 

• Initialize a set of characters (letters and boundary symbols) from corpus. 

• Iteratively merge the token pairs with the highest frequency, replacing them with new tokens. 

• Repeat until a pre-defined vocab size is reached. 

# BPE example

• All unique English word in a corpus: 

[“loop”, “pool”, “loot”, “tool”, “loots”] 

• Initial vocab: $[ { } ^ { 6 6 } ] { } ^ { 3 } , { } ^ { 6 6 } { } ^ { 3 9 } , { } ^ { 6 6 } { } ^ { 3 9 } , { } ^ { 6 6 } { } ^ { 3 9 } , { } ^ { 6 6 } { } ^ { 3 9 } ]$ , with vocab size |V|=5 

• Assume the words frequencies are: 

Token pairs with the highest frequency: 

(“o”, “o”) occurs 15+10+10+5+8 = 48 times 

It should be merged: 

$$
\left(" 0", \quad " 0"\right) \Rightarrow " 0 0"
$$

Updated vocab: 

[“l”, “o”, “p”, “t”, “s”, “oo”] 

# BPE example

• Updated corpus: 

$$
(“ l ”, “ o o ”, “ p ”, 1 5),
$$

$$
(“ p ”, “ o o ”, “ l ”, 1 0),
$$

$$
(“ l ”, “ o o ”, “ t ”, 1 0),
$$

$$
(" t", \text {``oo''}, \text {``l''}, 5),
$$

$$
(" l", " o o", " t", " s", 8)
$$

Highest frequency pair: 

(“l”, “oo”) occurs 15+10+8 = 33 times 

It should be merged: 

$$
\left(" l"," o o"\right) \Rightarrow " l o o"
$$

Updated vocab: 

$$
\begin{array}{l} \text {["l","o","p","t","s",} \\ \text {``oo","loo"} ] \end{array}
$$

# BPE example

• Updated corpus: 

$$
(" l o o", " p", 1 5),
$$

$$
(“ p ”, “ o o ”, “ l ”, 1 0),
$$

$$
(“ l o o ”, “ t ”, 1 0),
$$

$$
(“ t ”, “ o o ”, “ l ”, 5),
$$

$$
\left(" l o o", \text { " } t", \text { " } s", 8\right)
$$

Highest frequency pair: 

(“loo”, “t”) occurs 10+8 = 18 times 

It should be merged: 

$$
\left(" l o o"," t"\right) \Rightarrow " l o o t"
$$

Updated vocab: 

$$
\begin{array}{l} \text {["l","o","p","t","s",} \\ \text { "oo","loo","loot" ]} \end{array}
$$

Current vocab size |V|=8 

…Repeat until a certain |V| is reached 

# Overview

• Data 

• Model Architectures 

• Architecture Variants 

• Pretraining Process 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/a99e5de03a6903651d7506fe2870b9c99d2bbbedce2268f59a52a949309ea60e.jpg)


# Architecture terminology: Decoder-only

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/4155b336b3932685515afb17973254b6863c3470cb2c76b5f812a4e3d02e3077.jpg)


Transformer model has a stacked architecture of multiple layers of transformer blocks 

The input to all the other layers is the output ? from the layer below 

# Terminology:

decoder-only model: it is only half of the encoder-decoder model in the original work (Attention is all you need paper, 2017) 

# Architecture: Encoder-decoder

# Encoder

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/960098067e23be8756880d6537ce75271772ad5eb736c9ef32a185604e6be93f.jpg)


# Decoder

The original work is for machine translation task 

• In the encoder, the self-attention is bidirectional; 

• In the decoder, the self-attention is causal, i.e., future words are masked out 

It was later that the paradigm for causal language model was defined using only the decoder part 

# Architecture: Mixture of Experts (MoE)

• How to train faster? -- Replace every FFN layer of the transformer model with an MoE layer 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/88307da3d55bd1128e90e659f23ac0e114da21d5a02e1d2f9cff5fa40d89fde1.jpg)


Each MoE layer has ? experts: 

$$
E _ {1}, E _ {2}, \ldots , E _ {K}
$$

Each $E _ { i }$ is an FFN 

Each token $\mathbf { \boldsymbol { x } } _ { t }$ is passed through a router, or gate ?, computing the weight of each expert 

$$
G (\boldsymbol {x} _ {t}) = \operatorname{softmax} \left(\operatorname{topk} \left(\boldsymbol {x} _ {t} \cdot \boldsymbol {W} ^ {G}\right)\right)
$$

# Architecture: Mixture of Experts (MoE) cont.

• Only top k experts will be selected (other non-selected experts will be placed with weight 0) 

$$
G (\pmb {x} _ {t}) = \mathrm{softmax} \Bigl (\mathrm{topk} (\pmb {x} _ {t} \cdot \pmb {W} ^ {G}) \Bigr)
$$

• $G ( x _ { t } )$ is in the form: $[ G ( \pmb { x } _ { t } ) _ { 1 } , \dots , G ( \pmb { x } _ { t } ) _ { k } ]$ 

• The output is the weighted sum of all selected experts 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/403db8bc743e97bcc0b38f45e5139ef8fde319f1822f93b4d071928dbbb918d9.jpg)


$$
\operatorname{MoELayer} (\pmb {x} _ {t}) = \sum_ {i = 1} ^ {K} G (\pmb {x} _ {t}) _ {i} \cdot E _ {i} (\pmb {x} _ {t})
$$


Comparison of Model Architecture


<table><tr><td></td><td>LLaMA-3.1 (405B)</td><td>DeepSeek (67B)</td><td>DS-V2 (236B)</td><td>DS-V3 (671B)</td></tr><tr><td>MoE</td><td>No</td><td>No</td><td>162 experts</td><td>257 expert</td></tr><tr><td># of layers</td><td>126</td><td>95</td><td>60</td><td>61</td></tr><tr><td>Hidden dimension d</td><td>16384</td><td>8192</td><td>5120</td><td>7168</td></tr><tr><td># of attention heads</td><td>128</td><td>64</td><td>128</td><td>128</td></tr></table>

# Variance on Normalization

• Original transformer: Layer normalization 

$$
\mu = \frac {1}{d} \sum_ {i = 1} ^ {d} x _ {i} \quad \sigma = \sqrt {\frac {1}{d} \sum_ {i = 1} ^ {d} (x _ {i} - \mu) ^ {2}}
$$

$$
\operatorname{LayerNorm} (\boldsymbol {x}) = \gamma \widehat {\boldsymbol {x}} + \beta \quad \widehat {\boldsymbol {x}} = (\boldsymbol {x} - \mu) / \sigma
$$

• More advanced methods: 

• Root Mean Square Layer Normalization: RMSNorm 

$$
\operatorname{RMSNorm} (\boldsymbol {x}) = \gamma \frac {\boldsymbol {x}}{\operatorname{RMS} (\boldsymbol {x})}
$$

$$
\operatorname{RMS} (\pmb {x}) = \sqrt {\frac {1}{d} \sum_ {i = 1} ^ {d} x _ {i} ^ {2}}
$$

• RMSNorm has better speed and performance 

• Used in Gopher, Chinchilla, LLaMA 3.1, DeepSeek 

# Variance on Normalization cont.

• DeepNorm 

• Scale the residual connection with some factor ? 

$$
\operatorname{DeepNorm} (\boldsymbol {x}) = \operatorname{LayerNorm} \left(\alpha \cdot \boldsymbol {x} + \operatorname{Sublayer} (\boldsymbol {x})\right)
$$

• where Sublayer represents FFN or Self-Attention (MHA) 

• More robust training effect, deeper networks (>1000) 

• Used in GLM-130B 

# Position of Normalization

• Pre-Norm: normalization placed before residual connection, to every sublayer 

$$
\operatorname{PreNorm} (\boldsymbol {x}) = \boldsymbol {x} + \operatorname{Sublayer} (\operatorname{Norm} (\boldsymbol {x}))
$$

• Pros: Training is more robust 

• Cons: Less performant than Post-Norm 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/b2c058ac1a9437c3e30b4cacbff19e41182637e5b1945aab6566f3e3917d4d30.jpg)


# Position of Normalization

• Post-Norm: normalization placed after residual connection 

$$
\operatorname{PostNorm} (\boldsymbol {x}) = \operatorname{Norm} \left(\boldsymbol {x} + \operatorname{Sublayer} (\boldsymbol {x})\right)
$$

• Used in original transformer 

• Pros: Training is faster to converge 

• Cons: Sometimes makes training less robust 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/de83721eae05cd801715f53fe1e05cd9eba945d69fb80a2c40b6a99c36be21dc.jpg)


# Comparison of Model Architecture cont.

<table><tr><td></td><td>LLaMA-3.1 (405B)</td><td>DeepSeek (67B)</td><td>DS-V2 (236B)</td><td>DS-V3 (671B)</td></tr><tr><td>MoE</td><td>No</td><td>No</td><td>162 experts</td><td>257 expert</td></tr><tr><td># of layers</td><td>126</td><td>95</td><td>60</td><td>61</td></tr><tr><td>Hidden dimension d</td><td>16384</td><td>8192</td><td>5120</td><td>7168</td></tr><tr><td># of attention heads</td><td>128</td><td>64</td><td>128</td><td>128</td></tr><tr><td>Normalization</td><td>Pre RMSNorm</td><td>Pre RMSNorm</td><td>Pre RMSNorm</td><td>Pre RMSNorm</td></tr></table>

# Overview

• Data 

• Model Architectures 

• Pretraining Process 

# Train: Scaling Laws

• Scaling laws: LLMs’ performance (measured by loss) scales as a power law with each of the three factors: model size, dataset size, and training time 

$$
L (C) = \left(\frac {C _ {c}}{C}\right) ^ {\alpha_ {C}}
$$

$$
L (D) = \left(\frac {D _ {c}}{D}\right) ^ {\alpha_ {D}}
$$

$$
L (N) = \left(\frac {N _ {c}}{N}\right) ^ {\alpha_ {N}}
$$

Loss ? as a function of: 

Number of non-embedding parameters ? 

Dataset size ? 

Compute budget ? (In each case the other two factors are held constant) 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/f6c86d3b954a269d546ab033e858dcbdcd4580000b3fca4e886fb745cbf7fecc.jpg)



PF-days, non-embedding


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/8ce907f5ff273237953e41eb9363b2c75fe203d5b1571685ec118ad29a58dfbd.jpg)



tokens


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e6fa7590-1d50-4690-bdc2-0030d1087cde/1c09783438805569508d80307f2b6e21f3951c1857a3c9ecd031748bb64d83d2.jpg)



non-embedding


# Training: Estimate # of Parameters

• The number of non-embedding parameters ? can be estimated: 

• ? ≈ 2? ⋅ ?KLMNO ⋅ 2?LPPQ + ?RR ≈ 12?KLMNO?I 

• (Assuming $d = d _ { \mathrm { a t t n } } = d _ { \mathrm { f f } } )$ 

• For GPT-3, with $n = 9 6$ layers and $d = 1 2 2 8 8 , N \approx 1 2 \times 9 6 { \times } 1 2 2 8 8 ^ { 2 } \approx$ $1 . 7 4 \times 1 0 ^ { 1 1 }$ 

• That is 174 billion parameters $( \mp 1 2 )$ 