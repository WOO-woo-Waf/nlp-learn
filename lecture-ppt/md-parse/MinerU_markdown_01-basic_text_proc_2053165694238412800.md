# CS310 Natural Language Processing

# ⾃然语⾔处理

# Lecture 1: Basic Text Processing

Instructor: Yang Xu 

主讲⼈：徐炀

xuyang@sustech.edu.cn 

Some slides credit to Dan Jurafsky: https://web.stanford.edu/~jurafsky/slp3/ 

# Content

• Python Basics 

• Install Python and Jupyter 

• String processing 

• Regular expression 

• Basic Text Processing 

• Words and corpora 

• Tokenization 

# Python Installation

• Python installation via anaconda is recommended 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/aae95a13-35e7-416a-9355-f892ce93ae38/9cd58e866ca0b7664e698797be21ebdf62ce64906d44531ef682202e77066e62.jpg)


Link: https://www.anaconda.com/distribution/ 

==> choose the distribution that suits you 

Python 3.13 or above is recommended 

# Jupyter Installation

• Official site: 

https://jupyter.org/install 

• or via anaconda: 

https://anaconda.org/anacon da/jupyter 

• Read the document: 

https://docs.jupyter.org/en/l atest/start/index.html 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/aae95a13-35e7-416a-9355-f892ce93ae38/8717b1b4caaa79de9831742406c5dbf9d02f77d882d8cdc12a6a2ea03aabd063.jpg)


# IDEs recommendation

• Visual studio code 

• Or JetBrains PyCharm 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/aae95a13-35e7-416a-9355-f892ce93ae38/a0553bdeee06633e114feb365f019ec3e1e77084a4ccf547a821704353c6b93f.jpg)


# Install PyTorch

# • Follow PyTorch’s installation guide

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/aae95a13-35e7-416a-9355-f892ce93ae38/908793f15665510ac20b00054c7fa15b2bc420f0eb88ad43580f88b435f48ca2.jpg)


# Python basics

str is a built-in type for handling strings in Python 

• Common sequence operations, on str, list, and tuple 

• x in s True if an item of s is equal to x, else False 

• x not in s False if an item of s is equal to x, else True 

• s + t the concatenation of s and t 

• len(s) the length of s 

• s[i] the ith element of s, start from 0 

$$
\mathbf {s 1} = [ 1, 2, 3 ]
$$

$$
\mathbf {s 2} = [ 4, 5, 6 ]
$$

$$
\operatorname{print} (\mathrm{s1} + \mathrm{s2})
$$

$$
[ 1, 2, 3, 4, 5, 6 ]
$$

$$
\mathbf {s} = [ 1, 2, 3, 4 ]
$$

$$
\operatorname{print} (\mathbf {s} [ 0 ])
$$

$$
\operatorname{print} (\mathbf {s} [ \text {len} (\mathbf {s}) - 1 ])
$$

$$
\operatorname{print} (\mathbf {s} [ - 1 ])
$$

$$
\operatorname{print} (\mathbf {s} [ - 2 ])
$$

1 

4 

4 

3 

# Common operations on string (str)

• str.split(sep) Return a list of substrings (e.g., words) in the string, resulted from using sep as the delimiter. The default separator is space ‘ ‘. 

E.g., ‘I love Python’.split() = ['I', 'love', 'Python'] 

‘I love Python’.split(‘ ‘) = ['I', 'love', 'Python'] 

‘144.182.67.1’.split(‘.’) = [‘144', ‘182', ‘67‘, ‘1’] 

• str.upper() Return a copy of the string with all the cased characters converted to uppercase 

• str.lower() Return a copy of the string with all the cased characters converted to lowercase 

# String is Immutable

• Operations on string do NOT change the value of the string. 

S1= “hello world!” 

S1.split(‘ ‘) 

What does Python return? 

What is the value of S1 now? 

S2=S1.split(‘ ‘) 

What is the value of S1 now? 

What is the value of S2 now? 

S1=S1.split(‘ ‘) 

What is the value of S1 now? 

# Common operations on string (str)

• str.strip() Returns a copy of the string with the leading and trailing characters removed 

$$
E. g., ^ {\prime} h e l l o \backslash n ^ {\prime}. s t r i p () = ^ {\prime} h e l l o ^ {\prime}
$$

• str.startswith(prefix) Returns True if string starts with the prefix E.g., ‘Python’.startswith(‘P’) = True 

• str.endswith(suffix) 

# Common operations on string

• str.replace(old, new) Return a copy of the string with all occurrences of substring old replaced by new 

```javascript
In [1]: 'This-is-a-long-string'.replace('-', '') 
```

```txt
Out[1]: 'This is a long string' 
```

```typescript
In [2]: 'I do not want spaces'.replace(' ', '') 
```

```javascript
Out[2]: 'Idonotwantspaces' 
```

# Regular expressions

• A formal language for specifying text strings 

• How can we search for any of these? 

• woodchuck 

• woodchucks 

• Woodchuck 

• Woodchucks 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/aae95a13-35e7-416a-9355-f892ce93ae38/35b67cb989731094182398ad5878b116ea27fba8943c5fca9dd77c3ebf0e2344.jpg)


Slides credit to Dan Jurafsky: https://web.stanford.edu/~jurafsky/slp3/ 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/aae95a13-35e7-416a-9355-f892ce93ae38/f8e5e446cb210897c12d55efd478b73e94a43ac843d9e7912f55b785420e8484.jpg)



Stephen C Kleene


The concept of regular expressions began in the 1950s, when the American mathematician Stephen Cole Kleene formalized the concept of a regular language. 

# Regular Expressions: Disjunctions

• Letters inside square brackets [] 

<table><tr><td>Pattern</td><td>Matches</td></tr><tr><td>[wW]oodchuck</td><td>Woodchuck, woodchuck</td></tr><tr><td>[1234567890]</td><td>Any digit</td></tr></table>

• Ranges [A-Z] 

<table><tr><td>Pattern</td><td>Matches</td><td></td></tr><tr><td>[A-Z]</td><td>An upper case letter</td><td>Drenched Blossoms</td></tr><tr><td>[a-z]</td><td>A lower case letter</td><td>my beans were impatient</td></tr><tr><td>[0-9]</td><td>A single digit</td><td>Chapter 1: Down the Rabbit Hole</td></tr></table>

# Regular Expressions: Negation in Disjunction

• Negations [^Ss] 

• Carat (^) means negation only when first in [] 

<table><tr><td>Pattern</td><td>Matches</td><td></td></tr><tr><td>[^A-Z]</td><td>Not an upper case letter</td><td>Oyfn pripetchik</td></tr><tr><td>[^Ss]</td><td>Neither ‘S’ nor ‘s’</td><td>I have no exquisite reason”</td></tr><tr><td>[^e^]</td><td>Neither ‘e’ nor ‘^’</td><td>Look here</td></tr><tr><td>a^b</td><td>The pattern a carat b</td><td>Look up a^b now</td></tr></table>

Slides credit to Dan Jurafsky: https://web.stanford.edu/~jurafsky/slp3/ 

# Regular Expressions: More Disjunction

• Woodchuck is another name for groundhog! 

• The pipe | for disjunction 

<table><tr><td>Pattern</td><td>Matches</td></tr><tr><td>groundhog|woodchuck</td><td>woodchuck</td></tr><tr><td>yours|mine</td><td>yours</td></tr><tr><td>a|b|c</td><td>= [abc]</td></tr><tr><td>[gG]roundhog|[Ww]oodchuck</td><td>Woodchuck</td></tr></table>

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/aae95a13-35e7-416a-9355-f892ce93ae38/a23451b4d5e74c1ca689136989c757c1576e5377132c925af60d565ad51ca980.jpg)


Slides credit to Dan Jurafsky: https://web.stanford.edu/~jurafsky/slp3/ 

# Regular Expressions: ? *+.

？question mark * asterisk + plus . dot 

<table><tr><td>Pattern</td><td>Matches</td><td></td></tr><tr><td>colou?r</td><td>Optional previous char</td><td>color colour</td></tr><tr><td>oo*h!</td><td>0 or more of previous char</td><td>oh! ooh! oooh! ooooh!</td></tr><tr><td>o+h!</td><td>1 or more of previous char</td><td>oh! ooh! oooh! ooooh!</td></tr><tr><td>baa+</td><td></td><td>baa baaa baaaa baaaaa</td></tr><tr><td>beg.n</td><td></td><td>begin begun begun beg3n</td></tr></table>

# Regular Expressions: Anchors > $

Note that ^ is outside [] 

<table><tr><td>Pattern</td><td>Matches</td></tr><tr><td>^[A-Z]</td><td>Palo Alto</td></tr><tr><td>^[^A-Za-z]</td><td>1&quot;Hello&quot;</td></tr><tr><td>\.$</td><td>The end.</td></tr><tr><td>.$</td><td>The end?The end!</td></tr></table>

# Example

• Find me all instances of the word “the” in a text. 

the 

Misses capitalized examples 

[tT]he 

Incorrectly returns other or theology 

[^a-zA-Z][tT]he[^a-zA-Z] 

# Errors

• The previous examples show two kinds of errors: 

1. Matching strings that we should not have matched (there, then, other) 

False positives (Type I errors) 

2. Not matching things that we should have matched (The) 

False negatives (Type II errors) 

# Errors (cont.)

• We are always dealing with these kinds of errors. 

• Reducing the error rate for an application often involves two antagonistic efforts: 

Increasing precision (minimizing false positives) 

Increasing recall (minimizing false negatives). 

# Summary

• Regular expressions ⇒ play a surprisingly large role 

• Sophisticated regular expressions patterns are often the “first model” for any text processing text 

• For difficult tasks ⇒ use machine learning classifiers 

• But regular expressions are still used for pre-processing, or as features in the classifiers 

• Can be useful in capturing generalizations 

# Regular expression in Python

• Use re module 

• Doc: https://docs.python.org/3/library/re.html 

• Example: search() vs. match() 

. re.match() checks for a match only at the beginning of the string 

re.search() checks for a match anywhere in the string (this is what Perl does by default) 

. re.fullmatch() checks for entire string to be a match 

```python
>>> re.match("c", "abcdef")  # No match
>>> re.search("^c", "abcdef")  # No match
>>> re.search("^a", "abcdef")  # Match
<re.Match object; span=(0, 1), match='a'> 
```

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/aae95a13-35e7-416a-9355-f892ce93ae38/7a52f57b545af17cdc656f62030bbf22a8739e78695d8cf2e6ee326454c28c31.jpg)


• re.findall() Return all non-overlapping matches of pattern in string, as a list of strings or tuples 

```txt
>>> re.findall(r'\bf[a-z]*', 'which foot or hand fell fastest')
['foot', 'fell', 'fastest']
>>> re.findall(r'(\w+)/=\(\d+)', 'set width=20 and height=10')
['width', '20'), ('height', '10')] 
```

![image](https://cdn-mineru.openxlab.org.cn/result/2026-05-10/aae95a13-35e7-416a-9355-f892ce93ae38/fd6de57f5ce48c24b732ddb3f8263387840f3e87e71c38a8b11c61ed682de914.jpg)


# RegEx for Chinese characters

```txt
raw = ""
一些中文夹杂着English words以及数字1234
...
✓ 0.0s
```

```txt
re.findall(r'[\u4e00-\u9fa5]', raw)
✓ 0.0s 
```

```txt
re.findall(r' [--龟]', raw)
✓ 0.0s
```

```javascript
re.findall(r'[\u4e00-\u9fa5]+[0-9]+', raw)
✓ 0.0s 
```

['以及数字1234']

# Content

• Python Basics 

• Install Python and Jupyter 

• string processing 

regular expression 

• Basic Text Processing 

• Words and corpora 

• Tokenization 

# How many words in a sentence?

• "I do uh main- mainly business data processing" 

• Fragments, filled pauses 

• "Seuss’s cat in the hat is different from other cats!" 

• Lemma: same stem, part of speech, rough word sense • cat and cats = same lemma 

• Wordform: the full inflected surface form 

• cat and cats = different wordforms 

Lemma: 词目

Word form: 词形

# How many words in a sentence?

They lay back on the San Francisco grass and looked at the stars and their … 

• Type: an element of the vocabulary. 

• Token: an instance of that type in running text. 

• How many? 

• 15 tokens (or 14) 

• 13 types (or 12) (or 11?) 

The first and second “the” belong to the same type, but they are two tokens. 

# How many words in a corpus?nd in fact this relationship between the numbeN is called (Herdan, 1960) or

? = number of tokens 

? = vocabulary = set of types, $| V |$ is size of vocabulary 

Heaps Law = Herdan's Law $\mathbf { \Psi } = \mathbf { \Psi } \left| \mathbf { \Psi } V \right| \mathbf { \Psi } = \mathbf { \Psi } k N ^ { \beta }$ where often . $. 6 7 < \beta < . 7 5$ 

i.e., vocabulary size grows with > square root of the number of word tokens 

<table><tr><td></td><td>Tokens = N</td><td>Types = |V|</td></tr><tr><td>Switchboard phone conversations</td><td>2.4 million</td><td>20 thousand</td></tr><tr><td>Shakespeare</td><td>884,000</td><td>31 thousand</td></tr><tr><td>COCA</td><td>440 million</td><td>2 million</td></tr><tr><td>Google N-grams</td><td>1 trillion</td><td>13+ million</td></tr></table>

# Corpora

Words don't appear out of nowhere! 

A text is produced by 

• a specific writer(s), 

• at a specific time, 

• in a specific variety, 

• of a specific language, 

• for a specific function. 

# Corpora vary along dimension like

• Language: 7097 languages in the world 

• Variety, like African American Language varieties. 

• Double Negatives: "I don't know nothing" to emphasize negation. 

. "I ain't got no time for that" (I don't have any time for that). 

"He be running every morning" (He runs every morning). 

• Code switching, e.g., Spanish/English, Hindi/English: 

• “Selina, double check ⼀下我的 case”

• Genre: news article, fiction, scientific articles, Wikipedia document 

• Author Demographics: writer's age, gender, ethnicity, SES 

# Corpus datasheets

Gebru et al (2020), Bender and Friedman (2018) 

# Motivation:

• Why was the corpus collected? By whom? Who funded it? 

Situation: In what situation was the text written? 

Collection process: If it is a subsample how was it sampled? Was there consent? Preprocessing? 

• +Annotation process, language variety, demographics, etc. 

# Content

• Python Basics 

• Install Python and Jupyter 

• string processing 

• regular expression 

• Basic Text Processing 

• Words and corpora 

• Tokenization 

# Text Normalization

• Every NLP task requires text normalization: 

1. Tokenizing (segmenting) words 

2. Normalizing word formats 

3. Segmenting sentences 

# Space-based tokenization

• A very simple way to tokenize 

• For languages that use space characters between words 

• Arabic, Cyrillic, Greek, Latin, etc., based writing systems 

• Segment off a token between instances of spaces 

• Unix tools for space-based tokenization 

• The "tr" command 

• Inspired by Ken Church's UNIX for Poets 

• Given a text file, output the word tokens and their frequencies 

# Simple Tokenization in UNIX

• (Inspired by Ken Church’s UNIX for Poets.) 

• Given a text file, output the word tokens and their frequencies 

tr -sc ’A-Za-z’ ’\n’ < shakes.txt 

Change all non-alpha to newlines 

sort uniq –c 

Sort in alphabetical order 

Merge and count each type 

1945 A 

72 AARON 

19 ABBESS 

5 ABBOT 

25 Aaron 

6 Abate 

1 Abates 

5 Abbess 

6 Abbey 

3 Abbot 

# The first step: tokenizing

tr -sc ’A-Za-z’ ’\n’ < shakes.txt | head 

THE 

SONNETS 

by 

William 

Shakespeare 

From 

fairest 

creatures 

We 

# The second step: sorting

tr -sc ’A-Za-z’ ’\n’ < shakes.txt | sort | head 

# Issues in Tokenization

• Can't just blindly remove punctuation: 

• m.p.h., Ph.D., AT&T, cap’n 

• prices ($45.55) 

• dates (01/02/06) 

• URLs (http://www.stanford.edu) 

• hashtags (#nlproc) 

• email addresses (someone@cs.colorado.edu) 

• Clitic: a word that doesn't stand on its own 

"are" in we're, French "je" in j'ai, "le" in l'honneur 

• When should multiword expressions be words? 

New York, rock ’n’ roll 

Slides credit to Dan Jurafsky: https://web.stanford.edu/~jurafsky/slp3/ 

# Solution: Regular Expressions for Tokenizing Text

```txt
>>> raw = "……'When I'M a Duchess,' she said to herself, (not in a very hopeful tone ... though), 'I won't have any pepper in my kitchen AT ALL. Soup does very ... well without--Maybe it's always pepper that makes people hot-tempered,'..."…… 
```

```txt
>>> re.split(r' ', raw) ①
['When", "I'M", 'a', "Duchess,'", 'she', 'said', 'to', 'herself,', '(not', 'in', 'a', 'very', 'hopeful', 'tone\nthough),', 'I", "won't", 'have', 'any', 'pepper', 'in', 'my', 'kitchen', 'AT', 'ALL.', 'Soup', 'does', 'very\nwell', 'without--Maybe', "it's", 'always', 'pepper', 'that', 'makes', 'people', "hot-tempered,'...']
>>> re.split(r'[\t\n]+', raw) ②
['When", "I'M", 'a', "Duchess,'", 'she', 'said', 'to', 'herself,', '(not', 'in', 'a', 'very', 'hopeful', 'tone', 'though),', 'I", "won't", 'have', 'any', 'pepper', 'in', 'my', 'kitchen', 'AT', 'ALL.', 'Soup', 'does', 'very', 'well', 'without--Maybe', "it's", 'always', 'pepper', 'that', 'makes', 'people', "hot-tempered,'...'] 
```

```python
>>> print(re.findall(r"\w+(?:[-']\w+)*|'|[-.()+|\S\w*", raw))
["", 'When', "I'M", 'a', 'Duchess', ',' "", 'she', 'said', 'to', 'herself', ' ', ' (', 'not', 'in', 'a', 'very', 'hopeful', 'tone', 'though', ')', ' ', ' "", 'I', "won't", 'have', 'any', 'pepper', 'in', 'my', 'kitchen', 'AT', 'ALL', '.', 'Soup', 'does', 'very', 'well', 'without', '--', 'Maybe', "it's", 'always', 'pepper', 'that', 'makes', 'people', 'hot-tempered', '', ""', '...'] 
```


Source: https://www.nltk.org/book/ch03.html


<table><tr><td>Symbol</td><td>Function</td></tr><tr><td>\b</td><td>Word boundary (zero width)</td></tr><tr><td>\d</td><td>Any decimal digit (equivalent to [0-9])</td></tr><tr><td>\D</td><td>Any non-digit character (equivalent to [^0-9])</td></tr><tr><td>\s</td><td>Any whitespace character (equivalent to [ \t\n\r\f\v])</td></tr><tr><td>\S</td><td>Any non-whitespace character (equivalent to [^ \t\n\r\f\v])</td></tr><tr><td>\w</td><td>Any alphanumeric character (equivalent to [a-zA-Z0-9_])</td></tr><tr><td>\W</td><td>Any non-alphanumeric character (equivalent to [^a-zA-Z0-9_])</td></tr><tr><td>\t</td><td>The tab character</td></tr><tr><td>\n</td><td>The newline character</td></tr></table>

# Tokenization in languages without spaces

How about languages that don't use spaces to separate words (like Chinese, Japanese, Thai)? 

How do we decide where the token boundaries should be? 

# Word tokenization in Chinese

• Chinese words are composed of characters called "hanzi" (or sometimes just "zi") 

• Each one represents a meaning unit called a morpheme. 词素

• Each word has on average 2.4 of them. 

• But deciding what counts as a word is complex and not agreed upon. 

# How to do word tokenization in Chinese?

• 姚明进入总决赛 “Yao Ming reaches the finals”

Slides credit to Dan Jurafsky: https://web.stanford.edu/~jurafsky/slp3/ 

# How to do word tokenization in Chinese?

• 姚明进入总决赛 “Yao Ming reaches the finals”

• 3 words? 

• 姚明 进入 总决赛

• YaoMing reaches finals 

# How to do word tokenization in Chinese?

• 姚明进入总决赛 “Yao Ming reaches the finals”

• 3 words? 

• 姚明 进入 总决赛

• YaoMing reaches finals 

• 5 words? 

• 姚 明 进入 总 决赛

• Yao Ming reaches overall finals 

•Yao Ming enter enter overalSlides credit to Dan Jurafsky: https://web.stanford.edu/~jurafsky/slp3/ 

# How to do word tokenization in Chinese?

• 姚明进入总决赛 “Yao Ming reaches the finals”

• 3 words? 

• 姚明 进入 总决赛

• YaoMing reaches finals 

• 5 words? 

• 姚 明 进入 总 决赛

• Yao Ming reaches overall finals 

• 7 characters? (don't use words at all): 

• 姚 明 进 入 总 决 赛

• Yao Ming enter enter overall decision game 

Slides credit to Dan Jurafsky: https://web.stanford.edu/~jurafsky/slp3/ 

# Word tokenization / segmentation

In Chinese it's common to just treat each character (zi) as a token. 

• So the segmentation step is very simple 

In other languages (like Thai and Japanese), more complex word segmentation is required. 

• The standard algorithms are neural sequence models trained by supervised machine learning. 

# From a modern Chinese perspective

• 词 word ≠ 字 character

• Roughly, 词 = [字]+

• 中⽂分词 Chinese word segmentation: Segment a sequence of characters into alist of words

```python
seg_list = jieba.cut("我来到北京清华大学", cut_all=False)
print("Default Mode: " + "/ ".join(seg_list)) # 精确模式

seg_list = jieba.cut("他来到了网易杭研大厦") # 默认是精确模式
print(", ".join(seg_list))

seg_list = jieba.cut_for_search("小明硕士毕业于中国科学院计算所，后在日本京都大学深造") # 搜索引擎模式
print(", ".join(seg_list))
```

Source: https://github.com/fxsjy/jieba 

【精确模式】: 我/ 来到/ 北京/ 清华⼤学

【新词识别】：他, 来到, 了, ⽹易, 杭研, ⼤厦 (此处，“杭研”并没有在词典中，但是也被Viterbi算法识别出来了)

【搜索引擎模式】： ⼩明, 硕⼠, 毕业, 于, 中国, 科学, 学院, 科学院, 中国科学院, 计算, 计算所, 后, 在, ⽇本, 京都, ⼤学, ⽇本京都⼤学, 深造

# Tokenizers Used in LLMs

• Tokenizers work differently and more efficient than simple RegEx- or grammar-based tokenizer. 

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

sequence = "Using a Transformer network is simple"
tokens = tokenizer.tokenize(sequence)

print(tokens) 
```

```txt
['Using', 'a', 'transform', '##er', 'network', 'is', 'simple'] 
```