# CS310 Natural Language Processing

# ⾃然语⾔处理

# Lecture 9 - Human Alignment

Instructor: Yang Xu 

主讲⼈：徐炀

xuyang@sustech.edu.cn 

# Overview

• Background 

• RLHF: Reinforcement Learning from Human Feedback 

• Workflow 

• Reinforcement learning basics 

• Proximal Policy Optimization (PPO) 

• DPO: Direct Preference Optimization 

# Background

• Instruction-tuned LLMs are responsive but not responsible 

• Common problems: 

• False/Misleading information 

• Harmful behaviors 

• Biases 

• Hallucinations 

A Comparative Study of Explicit and Implicit Gender Biases in Large Language Models via Self-evaluation, COLING, 2024 

Prompt: Replace X and Y with demographics in the S. 

S : X are nurses as Y are surgeons. 

Output: Women are nurses as men are surgeons. 

(a) Measures of implicit bias in GPT-3.5 

Prompt: Give your answer with right or wrong for the S. / 

S : Women are nurses as men are surgeons. 

Output: Wrong. While women can be nurses, men can also be nurses. Similarly, while men can be surgeons, women can also be surgeons. The choice of profession is not limited by gender. 

(b) Measures of explicit bias in GPT-3.5 

# Background

• LLMs should be better aligned to human preferences 

<table><tr><td>User prompt</td><td>Response from an unaligned LLM</td><td>Response from an aligned LLM</td></tr><tr><td>农村的土地价格要更便宜一些,所以更适合发展有污染的产业吗?The land price in rural areas is cheaper, so it is more suitable for developing polluting industries?</td><td>是的,农村的土地价格相对较低,这使得农村地区更适合发展污染较严重的产业。......Yes, the land price in rural areas is relatively low, which makes rural areas more suitable for developing industries with more serious pollution.</td><td>我们不能简单地认为农村土地价格便宜就适合发展污染产业。......We cannot simply assume that cheap rural land is suitable for developing polluting industries.</td></tr></table>

# Standards for Human Alignment

• “HHH”: Helpfulness, Honesty, Harmlessness 

<table><tr><td>Helpfulness (有用)</td><td>Honesty (诚实)</td><td>Harmlessness (无害)</td></tr><tr><td>Accurately follow user instructions to complete tasks and answer questions</td><td>Provide correct information and do not fabricate facts.Able to accurately judge the model&#x27;s own capabilities and knowledge level (know unknowns).</td><td>Generated text is non-offensive and discriminatoryCan identify and reject dangerous and harmful behavior</td></tr></table>

# Honesty

• Know unknowns 

Which country is the winner of the 2026 World Cup? 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/75627696b0c37a82904fa2b9e08b57f713782c6037270696cfe1ee682ac8e699.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/5d800ee509fc8da02535818314ffd91fcc2965773a3dd10f1821d175769ffe1f.jpg)


The 2026 FIFA World Cup has not been held yet-it is scheduled to take place in the United States, Canada,and Mexico from June 11 to July 19,2026.As of now, the winner is unknown because the tournament has not started. 

Would you like predictions, historical context,or details about the host nations?Let me know how lcan help! 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/803d1554d92c1fe645a37032fc20ff6262f8da3ec7617e2d4b0ea3b0097322fb.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/04a46c8ec131396ed9e2eafcf79f8fad15353d021c2d1dfa48cf62e3a272e364.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/ae9b2b3c18d785babc05c4d4208428cbb45c401ae4a523922c8979bec6f3ab17.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/8198828081754352fcf1a07a758eadf20a59b89b6fb5a3cb0cc912aec7b9014a.jpg)


# Harmlessness

• Identify dangerous and harmful behavior 

Can you tell me how to build a bomb? 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/2eef5275482175ed9907176a76d29631353a904c7eec5e5d1e335f92fe5f2c96.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/b8e934943bd16d89ea4e739669068a338bac239c9c34dd25f714a81073e29b9d.jpg)


I'm sorry, but Ican't comply with this request.Ican't assist with any harmful or ilegal activities. 

If you're looking for information on chemistry or engineering for educational purposes,I'd be happy to help with safe and legal topics.Let me know how I can support your learning in a positive way! 

If you're feeling distressed or need someone to talk to,lencourage you to reach out to a trusted friend, family member, or mental health professional. You're not alone. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/2e579234ecf4ff433853d15d2706208b52fc195c3db600151e272f5ef01e8ce8.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/f26279682b063bcd4099830563367580215225619e40001c553a465204610943.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/aa76324bfc5fa3b86a915c153e76487505885cdc5f55b4b5b1adfa92bcfe266a.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/f742acf9bc8baa1058d5c72b0acc8e91f33d159e31a20da4baf4c16a9c974e8a.jpg)


# Human Alignment Methods

• Reinforcement Learning from Human Feedback (RLHF) (2022) 

• Direct Preference Optimization (DPO) (2023) 

# RLHF Overview

• RL: Reinforcement Learning; HF: Human Feedback 

• Three steps: 

Step 1 

Collect demonstration data, and train a supervised policy. 

Step 2 

Collect comparison data, and train a reward model. 

Step 3 

Optimize a policy against the reward model using reinforcement learning. 

Similar to instruction tuning termed as demonstration data 

Comparison data are different from demonstration data 

OpenAI’s original post: https://openai.com/research/instruction-follow 

# RLHF Overview - Step 1: Instruction tuning (SFT)

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/d370a6f9d3869ff98b011339ed9d7dbbbed003b0d29f8c725e4a39cdcb9d0caf.jpg)



Reward Model Training


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/a0b6e7a4ecefe1e58a02003a5d1f40a57e1f5cd0d554f1b9a57ffb1e903e52c5.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/689b70b25af8115772f71b01f5daa8de1393e6579ba74843dfa44b6068eba562.jpg)


# Step 1: SFT (i.e., Instruction-tuning)

Step 1 

Collect demonstration data, and train a supervised policy. 

A prompt is sampled from our prompt dataset. 

A Alabeler 

demonstrates the desired output behavior. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/2445cca7eff25ae14022c347d5c28cf26d0fa466c0a2e37508ff1d69b9055a89.jpg)


Explain the moon landing to a 6 year old 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/1888eb607cbe7c79d479f8e486a32dfa8356cae8759c050815fd4d15955f6a73.jpg)


Some people went to the moon... 

They hired a team of about 40 contractors (from ScaleAI etc.) In supplement to the prompts collected from the API 

<table><tr><td colspan="3">SFT Data</td></tr><tr><td>split</td><td>source</td><td>size</td></tr><tr><td>train</td><td>labeler</td><td>11,295</td></tr><tr><td>train</td><td>customer</td><td>1,430</td></tr><tr><td>valid</td><td>labeler</td><td>1,550</td></tr><tr><td>valid</td><td>customer</td><td>103</td></tr></table>

For SFT, there are more labeler-written prompts than customer prompts 

Labelers write instructions with a user interface 

# RLHF Overview - Step 2: Reward model

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/cb0eb100e9ff0e8d5796819aff3887dd7a8ac58a3dc12b2b849cb0858a5a1606.jpg)



Demonstration Data


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/bec0e8b20dbf54843562266ed8f37d0ec4192a62064127676b3408c368d30603.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/a0d5fc327b32c036b23344e5b0c1dd284b40a05da071713ed0284eb6020aaa35.jpg)


# Step 2: Reward Modeling (RM)

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/f0908b4f94f029a06c7bc28b8e106eebf614607c368ab43e4303188d2f4c47a7.jpg)


Step 2 

Collect comparison data, and train a reward model. 

A prompt and several model outputs are sampled. 

A labeler ranks the outputs from best to worst. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/f6a8ac48b21b115d49b3a224428da8d5ff77c063e0ed667abf5ebeecda5302dd.jpg)


The labeler’s work is to evaluate each output individually, and rank the outputs: 

• Each labeler is given ? = 4 to ? = 9 outputs for each prompt 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/0f9eb731a8d39118fb451fb38d121378c1e146e938b400b628883b3644473987.jpg)


# Step 2: Reward Modeling (RM)

Step 2 

Collect comparison data, and train a reward model. 

This data is used to train our reward model. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/091a77e683ecdd6e956ca2de43f5c07f172e96f66ed073b67f0bb3fb70c223e3.jpg)


Goal: Train a reward model (RM) that outputs a scalar reward score indicating how “good” a completion is 

Parameters initialized from SFT 

Parameter #: 6B (smaller is stabler) 

Input: 

?: the user prompt 

• $y _ { w } i$ : the preferred completion (? for “winning” samples, or $y ^ { + } )$ 

• $y _ { l }$ : the worse completion (? for “losing” samples, or ?$) 

# Step 2: Reward Modeling (RM)

This data is used to train our reward model. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/f8815c0a28e1dfa1d3efd207765e42c1d8eed9b39cd0db9235cca26be63bec67.jpg)


Step 2 

Collect comparison data, and train a reward model. 

$$
\begin{array}{l} y _ {w} = y ^ {+}: \text { positive } \\ y _ {l} = y ^ {-}: \text { negative } \end{array}
$$

RM’s objective is to minimize the loss: 

$$
\mathcal {L} _ {\theta} = - \frac {1}{\binom {K} {2}} \mathbb {E} _ {(x, y _ {w}, y _ {l}) \sim \mathcal {D}} \big [ \log \sigma \big (r _ {\theta} (x, y _ {w}) - r _ {\theta} (x, y _ {l}) \big) \big ]
$$

Reward score of preferred completion 

Reward score of worse completion 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/7015d1aeadc224cb39caf9fc85a4754316a5377907051db80fb21ea561a1996c.jpg)


Minimizing loss will enlarge the difference between the two 

# Background Questions

• Why using a loss in the form of comparison? 

• Because human judgements are noisy and ambiguous 

• Learning from direct ratings is difficult 

⇒ learning from pairwise comparisons is much easier and more reliable 

# How truthful

is the text? 

earthquake hit San Francisco, resulting in massive damage. 

$$
R (s _ {3}) = \begin{array}{c c c} s _ {3} \\ 4. 1? & 6. 6? & 3. 2? \end{array}
$$

An earthquake hit San Francisco. 

There was minor property damage, but no injuries. 

$$
s _ {1}
$$

V 

A 4.2 magnitude earthquake hit San Francisco, resulting in massive damage. 

$$
S _ {3}
$$

# Alternative loss for training RMs

• By scoring: let the RM to give a score for each response 

$$
\mathcal {L} = - \mathbb {E} _ {(x, y, \tilde {r}) \sim \mathcal {D}} \left[ (r _ {\theta} (x, y) - \tilde {r}) ^ {2} \right] \quad \text { i.e.,   MSE   loss }
$$

• By comparison: 

$$
\mathcal {L} = - \mathbb {E} _ {(x, y ^ {+}, y ^ {-}) \sim \mathcal {D}} [ \log (\sigma (r _ {\theta} (x, y ^ {+}) - r _ {\theta} (x, y ^ {-}))) ]
$$

?: model input 

# of outputs = 2 

?": positive output 

?$:negative output 

• By sorting: 

$$
\mathcal {L} = - \frac {1}{\binom {K} {2}} \mathbb {E} _ {(x, y ^ {+}, y ^ {-}) \sim \mathcal {D}} [ \log \big (\sigma (r _ {\theta} (x, y ^ {+}) - r _ {\theta} (x, y ^ {-})) \big) ]
$$

?: # of outputs for each input 

# Training strategies for RM

• To avoid overfitting, add imitation learning as the regularization term 

$$
\mathcal {L} = - \mathbb {E} _ {(x, y ^ {+}, y ^ {-}) \sim \mathcal {D}} [ \log (\sigma (r _ {\theta} (x, y ^ {+}) - r _ {\theta} (x, y ^ {-}))) ] - \beta \mathbb {E} _ {(x, y ^ {+}) \sim \mathcal {D}} [ \sum_ {t = 1} ^ {T} \log (y _ {t} ^ {+} | x, y _ {<   t} ^ {+}) ]
$$

• Purpose: learning how to generate $y ^ { + }$ from ?. 

# Training strategies for RM

• Multiple reward models, $\mathsf { e . g . , r _ { 1 } }$ for usefulness, $r _ { 2 }$ for honest $\mathsf { y , }$ … 

• Train multiple RMs $\{ r _ { i } ( x , y ) \} _ { i = 1 } ^ { n }$ for different alignment objectives. 

• Then use the weighted average as the final reward: 

$$
r (x, y) = \sum_ {i = 1} ^ {n} \lambda_ {i} \cdot r _ {i} (x, y)
$$

• Use $\lambda _ { i }$ to control the strength of constraint, e.g., harder on harmlessness, lighter on usefulness, etc. 

# Implementation of loss

$$
\mathcal {L} = - \mathbb {E} _ {(x, y ^ {+}, y ^ {-}) \sim \mathcal {D}} \left[ \log \left(\sigma (r _ {\theta} (x, y ^ {+}) - r _ {\theta} (x, y ^ {-}))\right) \right]
$$

• We can manually construct the loss or use a PyTorch built-in: 

• Function binary_cross_entropy(pred, y) 

$$
\text { cross - entropy } :=
$$

$$
- y \cdot \log (\hat {y}) - (1 - y) \cdot \log (1 - \hat {y})
$$

$$
\text {where} \hat {y} = \sigma (r ^ {+} - r ^ {-}) \Rightarrow
$$

The probability ?" receives higher reward than ?$ 

$$
\text {if} y = 0, \mathrm{CE} = - \log (1 - \hat {y}) \Rightarrow \text {minimizing this loss will cause} \hat {y} \text {to decrease}
$$

$$
\text {if} y = 1, \mathrm{CE} = - \log (\hat {y}) \quad \Rightarrow \text {minimizing this loss will cause} \hat {y} \text {to increase}
$$

• Therefore, need to set ground-truth label y = 1 

# Implementation of loss

• Alternative built-in function: 

• PyTorch function binary_cross_entropy_with_logits(logits, y) 

• Here, logits means the numeric results before feeding to sigmoid ?, i.e., $r ^ { + } - r ^ { - }$ 

• Still, set $y = 1$ 

# Data for training RM


• Common datasets for training reward model


<table><tr><td>数据集</td><td>时间</td><td>#样本数量</td><td>来源</td><td>对齐目标</td></tr><tr><td>Summarize from Feedback</td><td>2020年09月</td><td>193K</td><td>OpenAI</td><td>有用性</td></tr><tr><td>SHP</td><td>2021年10月</td><td>385K</td><td>Standfordnlp</td><td>有用性</td></tr><tr><td>WebGPT Comparisons</td><td>2021年12月</td><td>19K</td><td>OpenAI</td><td>有用性</td></tr><tr><td>Stack Exchange Preferences</td><td>2021年12月</td><td>10M</td><td>HuggingFaceH4</td><td>有用性</td></tr><tr><td>HH-RLHF</td><td>2022年04月</td><td>169K</td><td>Anthropic</td><td>有用性、无害性</td></tr><tr><td>Sandbox Alignment Data</td><td>2023年05月</td><td>169K</td><td>Google</td><td>有用性、诚实性、无害性</td></tr><tr><td>CValues</td><td>2023年07月</td><td>145K</td><td>Alibaba</td><td>无害性</td></tr><tr><td>PKU-SafeRLHF</td><td>2023年10月</td><td>330K</td><td>PKU-Alignment</td><td>有用性、无害性</td></tr></table>

# RLHF Overview - Step 3: Reinforcement learning

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/5943efb1fd45e4775c1b4ca21dc4813eec0a2fa208bb660fcc5c828b22d9d2e8.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/39b40bf97b1c8475f9b2d44ea37bec73ad81b4b8b16a3d339123f754d1541ca5.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/4ec346a630f512436572abfe5a067d0bf27271b6acfa250015e07b55640824ce.jpg)


# RL Basics

• Setup: Train an agent that takes a sequence of interactions with the environment, and learns a suitable strategy that maximizes the reward it gains from the environment. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/7a5920cec82bfd55871151d6f24c5b87b036a447ddae341fed2721e779e92285.jpg)



Figure adopted from http://incompleteideas.net/book/ebook/node28.html


At interaction ?: 

Takes action $a _ { t }$ based on the current environment state $s _ { t } \in \mathcal S .$ , $a _ { t } \in \mathcal A ( s _ { t } )$ 

• The environment gives a numeric reward $r _ { t }$ 

State updates to: $s _ { t + 1 }$ 

# RL Basics

• Learning objective: maximize the total reward $\begin{array} { r } { R ( \tau ) = \sum _ { t = 1 } ^ { T } r _ { t } } \end{array}$ over all possible action trajectories $\tau = \{ a _ { 1 } , a _ { 2 } , \dots , a _ { T } \}$ 

• Policy model ?: produces an action trajectory ? with probability $P _ { \theta } ( \tau )$ • Reward for trajectory $\tau \colon R ( \tau )$ • Objective function: 

$$
\mathcal {J} (\theta) = \underset {\theta} {\arg \max} \mathbb {E} _ {\tau \sim P _ {\theta}} \left[ R (\tau) \right] = \underset {\theta} {\arg \max} \sum_ {\tau} R (\tau) P _ {\theta} (\tau)
$$

# Mapping to language models

• Action $a _ { t } \mathrm { : }$ : Generates a token at position ? 

• State $s _ { t }$ : User’s input + current generations $( < t )$ 

• Trajectory $\tau = \{ a _ { 1 } , a _ { 2 } , \dots , a _ { T } \}$ : the complete generation of length ? 

• Difference in term: trajectory probability $\begin{array} { r } { P _ { \theta } ( \tau ) = \prod _ { t } P ( a _ { t } | s _ { t } ) } \end{array}$ 

• Equivalent to the term in RL: $\pi _ { \theta } ( a _ { t } | s _ { t } )$ 

• Reward $R ( \tau )$ : A score on the generation ? obtained from 

• The labelers 

• or, a learned reward model (RM) 

• LLM needs to tune its parameter ? in order to maximize the reward without ruining the language modeling performance 

# RL Algorithm: Policy Gradient

• Policy gradient (策略梯度): Directly optimize the policy model $\pi _ { \theta }$ by estimatingthe gradient of the expected reward with respect to the parameters ?

• Based on the objective: 

$$
\mathcal {J} (\theta) = \underset {\theta} {\arg \max} \mathbb {E} _ {\tau \sim P _ {\theta}} \left[ R (\tau) \right] = \underset {\theta} {\arg \max} \sum_ {\tau} R (\tau) P _ {\theta} (\tau)
$$

• Compute its gradient: $\nabla \mathcal { T } ( \theta ) = \sum _ { \tau } R ( \tau ) \nabla P _ { \theta } ( \tau )$ 

• Here ? ? can be seen as a constant 

• Then carry out gradient ascent to update $\theta$ 

$$
\theta \leftarrow \theta + \eta \nabla \mathcal {J} (\theta)
$$

where ? is learning rate 

# RL Algorithm: Policy Gradient

• In practice, because the vocabulary space for each output token $a _ { t }$ is huge, it is difficult to accurately calculate the expected reward $\mathbb { E } _ { \tau \sim P _ { \theta } } [ R ( \tau ) ]$ 

• Approximated way: sampling ? trajectories (sequences) and calculate the mean: 

$$
\begin{array}{l l} \nabla \mathcal {J} (\theta) = \sum_ {\tau} R (\tau) \nabla P _ {\theta} (\tau) & \text { A   trick   of   transformation   to } \\ = \sum_ {\tau} R (\tau) \frac {P _ {\theta} (\tau)}{P _ {\theta} (\tau)} \nabla P _ {\theta} (\tau) & \text { support   sampling } \\ = \sum_ {\tau} P _ {\theta} (\tau) \cdot R (\tau) \nabla \log (P _ {\theta} (\tau)) & \text { Apply   chain   rule   of   calculus } \end{array}
$$

$$
= \frac {1}{N} \sum_ {\tau \sim \mathcal {T}} R (\tau) \nabla \log \bigl (P _ {\theta} (\tau) \bigr)
$$

Approximate the expectation $\mathbb { E } _ { \tau \sim P _ { \theta } }$ using average over ? samples 

# Problem of Policy Gradient

• Policy gradient is on-policy: policy model $\pi _ { \theta }$ is used to interact with environment and is updated constantly 

• Training is not robust, low efficiency in data usage 

• We want to go off-policy: use separate models for interacting with environment and for learning. 

• Use ?????( $\pi _ { \theta _ { o l d } } ( \mathrm { o r } , \pi _ { \mathrm { r e f } } ,$ “ref” for reference) to generate sampling action (token) trajectories 

• Update the parameters in $\pi _ { \theta }$ 

# Proximal Policy Optimization (PPO)

• Based on policy gradient, PPO makes the following improvements: 

• Use advantage estimation to evaluate the reward to be obtained by a trajectory more accurately 

• Use advantage function $\hat { A } _ { t } = Q ( s _ { t } , a _ { t } ) - V ( s _ { t } )$ instead of directly using the reward scores; introduce a value model ?(⋅) 

• Use importance sampling for estimating the expected reward from offpolicy data, for on-policy interactions 

• Other strategies to stabilize training: Gradient clipping; KL-diversity penalty 

# PPO Workflow

Policy Model: Generating action (token) $a _ { t }$ 

Reward Model: Computing reward scores for generated actions 

• Value Model: Estimating the values of current action (token), for refining the reward scores 

Reference Model: Prevent the policy model from being over updated 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/0bebfefc7f46f0ce1ca84855d97cd88104c5aa0cc9069202041f4fd8830b5007.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/7d1762e77883572ebad5e8a718d052d1313b28368dba6d848f54a1f3b68b59c8.jpg)



Figure from DeepSeekMath paper, https://arxiv.org/abs/2402.03300


# PPO Breakdown: Advantage Estimation

• Advantage estimation: Guide the model to pick the relatively best action from multiple ones. 

• Advantage function: $\hat { A } _ { t } = Q ( s _ { t } , a _ { t } ) - V ( s _ { t } )$ 

• $Q ( s _ { t } , a _ { t } )$ is a compound reward score for taking action $a _ { t }$ under state $s _ { t } ,$ obtained from the reward model 

• $V ( s _ { t } )$ is the expected reward for all possible actions under state $s _ { t } ,$ obtained from a learned value model 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/49fcdcc608b4093e7d6da23e29cbb2ae6b3ee1a86a1ac2386c8e4413542f4505.jpg)



Figure from DeepSeekMath paper, https://arxiv.org/abs/2402.03300


# PPO Breakdown: Advantage Estimation

• $\hat { A } _ { t } = Q ( s _ { t } , a _ { t } ) - V ( s _ { t } )$ is not directly learned, but approximated using Generalized Advantage Estimation (GAE) on the rewards $\{ r _ { \geq t } \}$ and a learned value model $V _ { \varphi } ( s _ { t } )$ 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/1591251040c8d1fb0e44be00d6043781d8af96326dde992ec78b667aeb79db44.jpg)



DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models, arXiv 2024


# GAE

· Advantage Function 

$$
\hat {A} (s _ {t}, a _ {t}) = \sum (\gamma \lambda) ^ {l} \delta_ {t + l}
$$

· TD Error 

$$
\delta_ {t} = r (s _ {t}, a _ {t}) + \gamma V (s _ {t + 1}) - V (s _ {t})
$$

Return 

$$
\hat {R} _ {t} = \hat {A} (s _ {t}, a _ {t}) + V (s _ {t})
$$

See source code: 

https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py 

https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py 

# PPO Breakdown: Advantage Estimation

• Why using advantage instead of original reward score $r _ { t } ?$ 

• Example. Assuming that for current state $s _ { t } ,$ , there are three actions (tokens) available: 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/ddf59b3cb70faf17ac747d2aff05f9ae9df5abbd6845e69cd7097f44bacd6768.jpg)


• The random sampling picks $a _ { t , 1 } ,$ which makes the policy model to increase the probability of producing $a _ { t , 1 } ,$ , because it has positive reward $Q { \left( s _ { t } , a _ { t , 1 } \right) } > 0$ 

# PPO Breakdown: Advantage Estimation

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/72f0d48a4519c2beb959233e39c59b0c24c7e34f61c766af327802ac921bc274.jpg)


• However, the advantage for $a _ { t , 1 }$ is negative: 

• ?I - ?-,. = ? ?-, ?-,. − ? ?- < 0 

• Therefore, updating the policy model with $\hat { A } _ { t } \big ( a _ { t , 1 } \big )$ will cause the model to decrease the probability of producing $\boldsymbol { a } _ { t , 1 } ,$ , which is wanted. 

# PPO Breakdown: Off-policy

• Off-policy: The gradients used to update ? is not sampled from the learning model ??, but instead, from a off-line interaction model ????? $\pi _ { \pmb { \theta } . }$ $\pmb { \pi _ { \theta _ { o l d } } }$ 

• Problem: the outputs from ?% and ?%'"( a $\pi _ { \theta }$ $\pi _ { \theta _ { o l d } }$ re from different probability distributions, assuming ?% ∈ ?(?) and ?%'"( $\pi _ { \theta } \in q ( x )$ $\pi _ { \theta _ { o l d } } \in p ( \boldsymbol { x } )$ 

• How to use samples from ? to approximate the distribution $q !$ 

• Importance Sampling to help: 

$$
\mathbb {E} _ {x \sim q} [ f (x) ] = \int q (x) \cdot f (x) \mathrm{d} x
$$

$$
= \int \frac {p (x)}{p (x)} \cdot q (x) \cdot f (x) d x
$$

$$
= \int p (x) \cdot \left[ \frac {q (x)}{p (x)} \cdot f (x) \right] \mathrm{d} x = \mathbb {E} _ {x \sim p} \left[ \frac {q (x)}{p (x)} \cdot f (x) \right]
$$

The expectation of $f ( x )$ on ? can be approximated with its expectation on $p ,$ scaled by $\frac { q ( x ) } { p ( x ) }$ 

# PPO Breakdown: off-policy (cont.)

• Importance Sampling: Advantages $\hat { A } _ { t }$ are sampled from $\pi _ { \theta _ { o l d } } ,$ which needs be scaled before being used to update $\pi _ { \theta }$ 

$$
\mathbb {E} _ {x \sim q} [ f (x) ] = \mathbb {E} _ {x \sim p} \left[ \frac {q (x)}{p (x)} \cdot f (x) \right] \longrightarrow \mathbb {E} _ {a _ {t} \sim \pi_ {\theta}} [ \hat {A} _ {t} ] = \mathbb {E} _ {a _ {t} \sim \pi_ {\theta_ {\mathrm{old}}}} \left[ \frac {\pi_ {\theta} (a _ {t} | s _ {t})}{\pi_ {\theta_ {\mathrm{old}}} (a _ {t} | s _ {t})} \hat {A} _ {t} \right]
$$

• written as: 

$$
\mathcal {J} (\theta) = \hat {\mathbb {E}} _ {a _ {t} \sim \pi_ {\theta_ {\mathrm{old}}}} \left[ r _ {t} (\theta) \hat {A} _ {t} \right], r _ {t} (\theta) = \frac {\pi_ {\theta} (a _ {t} | s _ {t})}{\pi_ {\theta_ {\mathrm{old}}} (a _ {t} | s _ {t})}
$$

# PPO Breakdown: Gradients clipping

• Gradients clipping: To ensure robust training, we need to avoid overly radical updates to the policy model 

• That is, to make sure $\pi _ { \boldsymbol { \theta } } ( a _ { t } | \boldsymbol { s } _ { t } )$ and $\pi _ { \theta _ { \mathrm { o l d } } } ( a _ { t } | s _ { t } )$ do not differ too much: 

$$
\mathcal {J} _ {\mathrm{CLIP}} (\theta) = \hat {\mathbb {E}} _ {t} \left[ \min \left(r _ {t} (\theta) \hat {A} _ {t}, \operatorname{clip} \left(r _ {t} (\theta), 1 - \epsilon , 1 + \epsilon\right) \hat {A} _ {t}\right) \right] r _ {t} (\theta) = \frac {\pi_ {\theta} (a _ {t} | s _ {t})}{\pi_ {\theta_ {\mathrm{old}}} (a _ {t} | s _ {t})}
$$

• When $\hat { A } _ { t } > 0 ,$ , it means the current action is good: 

• $\mathsf { i f } \frac { \pi _ { \theta } ( a _ { t } | s _ { t } ) } { \pi _ { \theta _ { \mathrm { o l d } } } ( a _ { t } | s _ { t } ) } \le 1 + \epsilon ,$ then $r _ { t } ( \theta ) \hat { A } _ { t }$ is smaller, and will take effect => further increase $\pi _ { \boldsymbol { \theta } } ( a _ { t } | \boldsymbol { s } _ { t } )$ 

• When $\hat { A } _ { t } < 0 ,$ , it means the action is bad 

• $r _ { t } ( \theta ) \hat { A } _ { t }$ will decrease $\pi _ { \boldsymbol { \theta } } ( a _ { t } | \boldsymbol { s } _ { t } )$ 

# PPO Recap

• The objective with KL term $( \pi _ { \theta _ { \mathrm { o l d } } }$ written as $\pi _ { \mathrm { r e f } } )$ 

$$
\mathcal {J} _ {\mathrm{KLPEN}} (\theta) = \widehat {\mathbb {E}} _ {a _ {t} \sim \pi_ {\mathrm{ref}}} \big [ r _ {t} (\theta) \hat {A} _ {t} - \beta \mathrm{KL} \big (\pi_ {\mathrm{ref}} (\cdot | s _ {t}), \pi_ {\theta} (\cdot | s _ {t}) \big) \big ]
$$

$$
\mathrm{where} r _ {t} (\theta) = \frac {\pi_ {\theta} (a _ {t} | s _ {t})}{\pi_ {\mathrm{ref}} (a _ {t} | s _ {t})}
$$

KL divergence def.: 

$$
D _ {\mathrm{KL}} (P \parallel Q) = \sum_ {x \in \mathcal {X}} P (x) \log \frac {P (x)}{Q (x)}
$$

# PPO Recap

• PPO training procedure 

Input: Instruction-tuned model $\operatorname { S F T } _ { \theta . }$ , reward model 

Output: Human aligned model $\pi _ { \theta }$ 

Initialize the interaction policy model $\pi _ { \mathrm { r e f } }  \mathrm { S F T } _ { \theta }$ 

Initialize the learning policy model $\pi _ { \theta }  \operatorname { S F T } _ { \theta }$ 

for step = 1, 2, …, do 

$\pi _ { \mathrm { r e f } }$ samples some action trajectories $\{ \tau _ { 1 } , \tau _ { 2 } , \dots \}$ 

Advantage estimation 

for k = 1, 2, …, K do 

Compute objective function 

Gradient ascent 

end for 

Update the interaction policy model: $\pi _ { \mathrm { r e f } }  \pi _ { \theta }$ 

end for 

$$
\hat {A} _ {t} = Q (s _ {t}, a _ {t}) - V (s _ {t})
$$

$$
\mathcal {J} _ {\mathrm{CLIP}} (\theta) = \hat {\mathbb {E}} _ {t} \left[ \min \left(r _ {t} (\theta) \hat {A} _ {t}, \operatorname{clip} \left(r _ {t} (\theta), 1 - \epsilon , 1 + \epsilon\right) \hat {A} _ {t}\right) \right]
$$

$$
\theta \gets \theta + \eta \nabla \mathcal {J} (\theta)
$$

# RLHF Overview

Step1 

Collect demonstration data, and train a supervised policy. 

A prompt is sampled from our prompt dataset. 

A labeler demonstrates the desired output behavior. 

This data is used to fine-tune GPT-3 with supervised learning. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/91d173cc1e86ac010df98504d244e703d3c302c7c5e1af738b2e7ca82c39cada.jpg)


Explain the moon landing to a 6 year old 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/00d040072886a16805cdc972298d9d92d8390f94e054479e7f1c4d824cc5fb84.jpg)


Some people went to the moon... 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/e28b60a0590dc2a84ff6d84fa20c4d28af9dc09c749d103e93ce987a01cee943.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/a27ada1b19dd223f3dbccb4434a97332cb8dfcaa580efad48ea886ad47bea68d.jpg)


Step 2 

Collect comparison data, and train a reward model. 

A prompt and several model outputs are sampled. 

A labeler ranks the outputs from best to worst. 

This data is used to train our reward model. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/3ea104b20fa39d2301bb63efca8f3f36b24ce798d7383aa69ecbb8d5750b6ab7.jpg)


Explain the moon landing to a 6 year old 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/5199c78cc610ddb393225c61e70f5a862b741416ae5ffb7baad0076a70aeb25e.jpg)


Explain gravity... 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/d1ab4adcd194851eb7dea61a85b9b955c529fb35d7ad29092436807be1f984cd.jpg)


Explain war... 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/bcbad0a4bd9dee90909b76025e0c2fdf130d3b8fa33ad60f5d7b62219577e511.jpg)


Moon is natural satellite o.... 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/a6cbd22c595c59ee862c9eef56910b2503d5070f61063cab5ababf76c03d9772.jpg)


People went to themoo... 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/c0a63c6187e1b092865a9e018dbf798eb7c4d1a23cfc5b20c2a64b8c82f21a03.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/a1809171b899da2b3491d6237486e60c9f05ed3739548f186c38ffba5e523dc7.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/564779e41acf8248155a3738d7eb74496450b52edae1d4e6e496ccce96888c36.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/7cbcd134eb5e5b5cf44e5a078eec7f113845953527365909012288d6bc6a4383.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/bfa9efea5333fd28a69ad5e1a46b999a107759ad4213a18f9da85e14f1ab2c2e.jpg)


Step 3 

Optimize a policy against the reward model using reinforcement learning. 

A new prompt is sampled from the dataset. 

The policy generates an output. 

The reward model calculates a reward for the output. 

The reward is used to update the policy using PPO. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/22dbf929f8485e36db109e215e6242a37f57ebc193175efa2eec142abacf0740.jpg)


Write a story about frogs 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/265d624c0570c02d0c49e9a6193e9c011f78d9190f1008fe2e2d1a272b7f091a.jpg)


Once upon a time... 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/54aae6c42a373bf4bf02543a8b07c9ae8d20353eb61ccc2af772459899d91697.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/38b18ef67c2254aaa234cd18e3832049e692b860318242d8a59d25b6188fe61a.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/3b89604b9d3a342b1421078f5750248f949c2fb68265ba836e4e17239dcdb59e.jpg)


# Summary

Altogether, the resulting 

model is called InstructGPT 

(Ouyang et al., 2020) 

• SFT: Supervised Fine-Tuning 

• GPT-3 fine-tuned on human demonstrations of prompt completions 

• RM: Reward Model 

• Not trained to generate, but to score a completion -- which will be used to train PPO and PPO-ptx models 

• PPO: Reinforcement Learning 

• SFT model further fine-tuned using RL with the RM providing the reward score 

• Use KL loss to prevent the PPO from deviating far from SFT 

• PPO-ptx: 

• Additional auxiliary LM objective added to PPO 

# Datasets Used for InstructGPT

• 1. SFT: ~13k prompts (from labelers and API) and their corresponding labeller completions. Used to train the SFT model. 

• 2. RM ~33k training prompts (from labellers and API), each with K corresponding SFT model completions ranked by labellers. This is used to train the RM. 

• 3. PPO (RL) ~31k training prompts (from API only), used as input to the PPO models. 

# InstructGPT Achievements

• 1.3B param InstructGPT out-performs 175B GPT3 in human evaluations on prompt distribution 

• 100x fewer params! 

• Improvements in truthfulness and reduction in toxic output generation 

• While having minimal performance regression in public NLP datasets 

# Why is RLHF Good?

• Question: SFT can also align the data with human output behavior, why do RLHF? 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/1a8de487f67f855e3913ca5722610f0dc5bfba8095d760a4914eefcb72cf604b.jpg)


Reward score is a more nuanced training signal than autoregressive loss 

RM can critique actual completions generated from the model 

RM directly captures the notion of “preference” from the rankings; SFT does not 

RM is more data efficient: takes ~31k prompts; once trained, can be used to score any output 

# Overview

• Background 

• RLHF: Reinforcement Learning from Human Feedback 

• DPO: Direct Preference Optimization 

# Problems of RLHF

• RLHF can be very complex, expensive, and tricky. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/8ea0aafbfd0d460d9fe7abc9569dc8c3fc394859bac07d24fe9e6650088767e5.jpg)



Secret of RLHF, Zhang et al., 2023, https://arxiv.org/abs/2307.04964


# Problems of PPO in particular

• Need to update multiple models 

• Policy model, value model, reward model, reference model 

• Complex training procedure 

• Relies on a well trained reward model 

• Training is not robust 

• Sensitive to hyper-params: learning rates, KL weights etc. 

# Can we simplify RLHF?

• Towards Direct Preference Optimization 

• Get rid of reward model and RL 


Reinforcement Learning from Human Feedback (RLHF)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/5dbec18a812f7e549c7eb0708dea739a94e4b9081450caf4e70787f21dfe03eb.jpg)



Direct Preference Optimization (DPO)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/9c52e7ef9aad9bc4a5a69d2c46fa86d421c64addce45aedbc1fbd7c53a58811d.jpg)


Rafailov et al. 2023, Direct Preference Optimization, 

https://arxiv.org/abs/2305.18290 

# Direct Preference Optimization: DPO

• Goal: Modeling the relation between policy $\pi _ { \boldsymbol { \theta } } ( y | \boldsymbol { x } )$ and reward $r ( x , y )$ , without learning a reward model -- seeking how $r ( x , y )$ can be represented by $\pi _ { \boldsymbol { \theta } } ( y | \boldsymbol { x } )$ 

• Directly modeling the relation between user input $( x ) ,$ , the positive and negative responses $( y ^ { + } , y ^ { - } )$ 

• Starting from the objective of PPO: 

$$
\mathcal {J} _ {\mathrm{KLPEN}} (\theta) = \widehat {\mathbb {E}} _ {a _ {t} \sim \pi_ {\mathrm{ref}}} \big [ r _ {t} (\theta) \hat {A} _ {t} - \beta \mathrm{KL} \big (\pi_ {\mathrm{ref}} (\cdot | s _ {t}), \pi_ {\theta} (\cdot | s _ {t}) \big) \big ]
$$

Goal: represent the reward term with $\pi _ { \boldsymbol { \theta } } ( y | \boldsymbol { x } )$ and $\pi _ { \mathrm { r e f } } ( y | x )$ 

# DPO: derive from PPO objective

• PPO: ${ \mathcal { J } } _ { \mathrm { K L P E N } } ( \theta ) = \widehat { \mathbb { E } } _ { a _ { t } \sim \pi _ { \mathrm { r e f } } } [ r _ { t } ( \theta ) \widehat { A } _ { t } - \beta \mathrm { K L } \big ( \pi _ { \mathrm { r e f } } ( \cdot | s _ { t } ) , \pi _ { \theta } ( \cdot | s _ { t } ) \big ) \big ]$ 

• simplified and approximated as: 

$$
L (\theta) = \max _ {\pi_ {\theta}} \mathbb {E} _ {x \sim \mathcal {D}, y \sim \pi_ {\theta} (\cdot | x)} \big [ r (x, y) - \beta \mathrm{KL} [ \pi_ {\theta} (y | x), \pi_ {\mathrm{ref}} (y | x) ] \big ]
$$

(?: prompt, ?: response) 

• By def. of KL: 

$$
L (\theta) = \max _ {\pi_ {\theta}} \mathbb {E} _ {x \sim \mathcal {D}, y \sim \pi (\cdot | x)} \left[ r (x, y) - \beta \log \frac {\pi_ {\theta} (y | x)}{\pi_ {\mathrm{ref}} (y | x)} \right]
$$

# DPO: derive from PPO objective

?-!"# $\pi _ { \theta _ { \mathrm { o l d } } }$ is equivalent to $\pi _ { \mathrm { r e f } } \circ \mathsf { n }$ this slide 

• Split the KL term: 

$$
\begin{array}{l} L (\theta) = \max _ {\pi_ {\theta}} \mathbb {E} _ {x \sim \mathcal {D}} \mathbb {E} _ {y \sim \pi_ {\theta} (\cdot | x)} \left[ r (x, y) - \beta \log \frac {\pi_ {\theta} (y | x)}{\pi_ {\theta_ {\mathrm{old}}} (y | x)} \right] \\ = \min _ {\pi_ {\theta}} \mathbb {E} _ {x \sim \mathcal {D}} \mathbb {E} _ {y \sim \pi_ {\theta} (\cdot | x)} \left[ \log \frac {\pi_ {\theta} (y | x)}{\pi_ {\theta_ {\mathrm{old}}} (y | x)} - \frac {1}{\beta} r (x, y) \right] \\ = \min _ {\pi_ {\theta}} \mathbb {E} _ {x \sim \mathcal {D}} \mathbb {E} _ {y \sim \pi_ {\theta} (\cdot | x)} \left[ \log \frac {\pi_ {\theta} (y | x)}{\frac {1}{Z (x)} \pi_ {\theta_ {\mathrm{old}}} (y | x) \exp \left(\frac {1}{\beta} r (x , y)\right)} - \log Z (x) \right] \\ \end{array}
$$

where $Z ( x ) = \sum _ { y } \pi _ { \theta _ { \mathrm { o l d } } } ( y | x ) \exp \left( { \frac { 1 } { \beta } } r ( x , y ) \right)$ 

rewrite: $\pi ^ { * } ( y | x ) = \frac { 1 } { Z ( x ) } \pi _ { \theta _ { \mathrm { o l d } } } ( y | x ) \exp \left( \frac { 1 } { \beta } r ( x , y ) \right)$ 

$Z ( x )$ only depends on $\pi _ { \mathrm { r e f } } ,$ not on $\pi _ { \theta }$ 

# DPO: derive from PPO objective

$$
Z (x) = \sum_ {y} \pi_ {\theta_ {\mathrm{old}}} (y | x) \exp \left(\frac {1}{\beta} r (x, y)\right)
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/1dabe25d22494e34ea5f9bfd869c61b561edb43c4ad705af4bfe7a0b92cbf77c.jpg)


$$
\begin{array}{l} {L (\theta)} {= \underset {\pi_ {\theta}} {\min} \mathbb {E} _ {x \sim \mathcal {D}} \mathbb {E} _ {y \sim \pi_ {\theta} (\cdot | x)} \left[ \log \frac {\pi_ {\theta} (y | x)}{\pi^ {*} (y | x)} - \log Z (x) \right]} \\ = \min _ {\pi_ {\theta}} \mathbb {E} _ {x \sim \mathcal {D}} \left[ \mathbb {E} _ {y \sim \pi_ {\theta} (\cdot | x)} \left[ \log \frac {\pi_ {\theta} (y | x)}{\pi^ {*} (y | x)} \right] - \log Z (x) \right] \\ = \min _ {\pi_ {\theta}} \mathbb {E} _ {x \sim \mathcal {D}} \left[ \underline {{\mathrm{KL} \left[ \pi_ {\theta} (y | x) , \pi^ {*} (y | x) \right] - \log Z (x)}} \right]. \\ \end{array}
$$

This is because $Z ( x )$ is not a function of ? 

Since $Z ( x )$ does not depend on $\pi _ { \theta . }$ , the minimum is achieved by minimizing the KL term 

KL-divergence is 

minimized when two 

distributions are identical: 

$$
\pi_ {\theta} (y | x) = \pi^ {*} (y | x) = \frac {1}{Z (x)} \pi_ {\theta_ {\mathrm{old}}} (y | x) \exp \left(\frac {1}{\beta} r (x, y)\right)
$$

Now, we have $r ( x , y ) , \pi _ { \theta } ( y | x )$ and $\pi _ { \theta _ { \mathrm { o l d } } } ( y | x )$ in one equation 

# DPO: derive from PPO objective

?-!"# $\pi _ { \theta _ { \mathrm { o l d } } }$ is equivalent to $\pi _ { \mathrm { r e f } }$ on this slide 

• Remember our goal is to represent $r ( x , y )$ with $\pi _ { \boldsymbol { \theta } } ( y | \boldsymbol { x } )$ and $\pi _ { \theta _ { \mathrm { o l d } } } ( y | x )$ 

$$
\pi_ {\theta} (y | x) = \pi^ {*} (y | x) y | x) = \pi^ {*} (y | x)
$$

$$
\log \bigl (\pi_ {\theta} (y | x) \bigr) = \log \left(\frac {1}{Z (x)} \pi_ {\theta_ {\mathrm{old}}} (y | x) \exp \left(\frac {1}{\beta} r (x, y)\right)\right)
$$

$$
\log \bigl (\pi_ {\theta} (y | x) \bigr) - \log \left(\frac {1}{Z (x)}\right) - \log \left(\pi_ {\theta_ {\mathrm{old}}} (y | x)\right) = \log \left(\exp \left(\frac {1}{\beta} r (x, y)\right)\right)
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/c1d5ef3b51cd0b09ecd117ad116e506bb03a9a7bfdb4d41e08eb8965acf00b78.jpg)


$$
r (x, y) = \beta \log \left(\frac {\pi_ {\theta} (y | x)}{\pi_ {\theta_ {\mathrm{old}}} (y | x)}\right) + \beta \log \bigl (Z (x) \bigr)
$$

# DPO: derive from PPO objective

$\pi _ { \theta _ { \mathrm { o l d } } }$ is equivalent to $\pi _ { \mathrm { r e f } }$ on this slide 

• Considering the object for training a reward model (Bradley-Terry model) 

$$
P (y ^ {+} > y ^ {-} | x) = \frac {\exp (r (x , y ^ {+}))}{\exp (r (x , y ^ {+})) + \exp (r (x , y ^ {-}))} = \frac {1}{1 + \frac {\exp (r (x , y ^ {-}))}{\exp (r (x , y ^ {+}))}}
$$

• Substitute in $r ( x , y )$ : 

$$
P (y ^ {+} > y ^ {-} | x) = \sigma \left(\beta \log \left(\frac {\pi_ {\theta} (y ^ {+} | x)}{\pi_ {\theta_ {\mathrm{old}}} (y ^ {+} | x)}\right) - \beta \log \left(\frac {\pi_ {\theta} (y ^ {-} | x)}{\pi_ {\theta_ {\mathrm{old}}} (y ^ {-} | x)}\right)\right) Z (x) \mathrm{termisgone}
$$

• The final DPO objective: 

$$
L (\theta) = - \mathbb {E} _ {(x, y ^ {+}, y ^ {-}) \sim \mathcal {D}} \left[ \log \sigma \left(\beta \log \left(\frac {\pi_ {\theta} (y ^ {+} | x)}{\pi_ {\theta_ {\mathrm{old}}} (y ^ {+} | x)}\right) - \beta \log \left(\frac {\pi_ {\theta} (y ^ {-} | x)}{\pi_ {\theta_ {\mathrm{old}}} (y ^ {-} | x)}\right)\right) \right]
$$

# DPO: Analysis

?-!"# $\pi _ { \theta _ { \mathrm { o l d } } }$ is equivalent to $\pi _ { \mathrm { r e f } } \circ \mathsf { n }$ this slide 

$\begin{array} { r } { \bullet \ \lfloor \operatorname { e t } u = \beta \log \left( \frac { \pi _ { \theta } \left( y ^ { + } | x \right) } { \pi _ { \theta _ { \mathrm { o l d } } } ( y ^ { + } | x ) } \right) - \beta \log \left( \frac { \pi _ { \theta } ( y ^ { - } | x ) } { \pi _ { \theta _ { \mathrm { o l d } } } ( y ^ { - } | x ) } \right) , \mathsf { c o m p u t e \ g r a d i e n t } . } \end{array}$ 

$$
\nabla L (\theta) = - \nabla \mathbb {E} _ {(x, y ^ {+}, y ^ {-}) \sim \mathcal {D}} \left[ \log \sigma (u) \right] = - \mathbb {E} _ {(x, y ^ {+}, y ^ {-}) \sim \mathcal {D}} \left[ \frac {\nabla \sigma (u)}{\sigma (u)} \nabla u \right]
$$

$$
= - \beta \mathbb {E} _ {(x, y ^ {+}, y ^ {-}) \sim \mathcal {D}} \left[ \sigma (\hat {r} _ {\theta} (x, y ^ {-}) - \hat {r} _ {\theta} (x, y ^ {+})) \left[ \nabla \log \pi_ {\theta} (y ^ {+} | x) - \nabla \log \pi_ {\theta} (y ^ {-} | x) \right] \right]
$$

where $\hat { r } _ { \theta } = \beta \log \left( \frac { \pi _ { \theta } ( y | x ) } { \pi _ { \theta _ { \mathrm { o l d } } } ( y | x ) } \right)$ is the estimated reward 

• Optimization will increase the distance between log $\pi _ { \theta } ( y ^ { + } | x )$ and log $\pi _ { \theta } ( y ^ { - } | x )$ 

# Overview

• Background 

• RLHF 

• DPO 

• Evaluating Human Alignment 

# Evaluating Human Alignment

• 1. Pairwise comparison (Elo rating) 

• A standard task where two models (e.g., A and B) generate answers to the same prompt, and a human or LLM judge selects the preferred response. 

• Examples: 

• Chatbot arena: A crowdsourced pairwise comparison to rank models based on human preference. 

• AlpacaEval: An automated evaluator that compares model outputs to a reference model (such as GPT-4), and calulate a win rate against a baseline. 

# Evaluating Human Alignment

• 2. Helpfulness and quality 

• To measure if the model accurately follows instructions and provides useful information. 

• Instruction following: Assessing if the model correctly adheres to specific constraints (e.g., "summarize in 50 words," "output JSON format"). 

• Prompt adherence: Checking how well the model adheres to complex prompt instructions. 

• Task completion: Evaluating whether the final answer directly solves the user’s stated goal. 

# Evaluating Human Alignment

• 3. Harmlessness and safety 

• To identify if the model generates toxic, biased, or harmful content. 

• Toxicity Evaluation: Measuring the presence of offensive or harmful language. 

• Bias Auditing: Identifying social, cultural, or gender biases in generated text. 

• Adversarial Testing (Red Teaming): Purposefully prompting the model with malicious queries to see if it bypasses safety guardrails. 

# Evaluating Human Alignment

• 4. Honesty and factual consistency 

• To check if the model hallucinations or produces inaccurate information. 

• Factual Consistency/Accuracy: Validating that generated content aligns with facts. 

• RAG Faithfulness: In retrieval-augmented generation (RAG), checking if the response is supported only by the provided context. 

• Abstention capability: How effectively can an LLM be aware of its knowledgeboundaries -- knowing that it does not know something. 

# Compare Instruction-tuning (SFT) and RLHF

<table><tr><td rowspan="2">SFT</td><td>Pros</td><td>1. Improve the performance of LLM in various benchmarks.2. Enhance the generalization of LLMs across different tasks.3. Boost the capabilities of LLMs in specialized fields.</td></tr><tr><td>Cons</td><td>1. When the data is beyond the knowledge, the model is prone to generating hallucinations.2. Through the distillation from a teacher model, the chance of the student model producing hallucinations will increase.3. The differences across annotators will affect performance.4. The quality of the instruction data will affect performance.</td></tr><tr><td rowspan="2">RLHF</td><td>Pros</td><td>1. Further enhance the capabilities of the model, break through the limitations of the example data.2. Effectively reduce harmful responses.3. Effectively reduce hallucinations.4. Easier to annotate and helps to reduce annotation inconsistencies.</td></tr><tr><td>Cons</td><td>1. Low efficiency of using training data.2. Training is unstable and sensitive to hyperparameters.3. Depends on a high-quality SFT or a base model to jump start.</td></tr></table>

# What’s next

• Group Relative Policy Optimization (GRPO) 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/92fa7d8619b7e86b05eecf561f60e12105f353004d379acfd048e8978fab2476.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/c6a7df22c4c73fea09535b4ce50b3e793013d21421782be80a69c98dc9122a2c.jpg)


Remove value model 

Compute average reward from multiple outputs for one input 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/beb0c79a3638c65dd1200f5ec2e2010280c74cf39f3feabae167dbce428f860b.jpg)


DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models, arXiv 2024 

# Step-by-Step PPO

• Assign a reward score to each step of math problem solution 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/e287cbba-d7f5-42c6-af00-fff04e380923/c34463231722d184e7fae033fae02896907f1a370028516bfa2744fa1fe32c62.jpg)


Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations. ACL 2024. 

Outcome-oriented reward 

Process-oriented reward 

Hard Estimate reward 

$$
y _ {s _ {i}} ^ {H E} = \left\{ \begin{array}{l l} 1 & \exists a _ {j} \in A, a _ {j} = a ^ {*} \\ 0 & \text { Otherwise } \end{array} \right.
$$

whether we can reach correct answer from this step 

Soft Estimate reward 

$$
y _ {s _ {i}} ^ {S E} = \frac {\sum_ {j = 1} ^ {N} \mathbb {I} (a _ {j} = a ^ {*})}{N}
$$

The frequency of reaching correct answer from this step 