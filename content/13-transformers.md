%% Transformers | Deep learning | violet | The network behind nearly all of today’s AI, taken apart piece by piece, and built from scratch.

=== self-attention | Self-attention | 2 | seq2seq, vectors

“The animal didn’t cross the street because it was too tired.” What is “it”? To understand a word, you look at the others. Self-attention lets every word do that.

## Query, key, value

Think of a library. You come with a question (**query**). Each book has a label on its back (**key**) and a content (**value**). You compare your question with all labels and take a mixture of contents, mostly from the books that fit best.

Each word makes all three from its vector, with three learned matrices:

$$Q = XW_Q \qquad K = XW_K \qquad V = XW_V$$

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

@diagram self-attention | How “it” finds out what it means

1. **Compare:** the dot product of my query with every key.
2. **Scale:** divide by $\sqrt{d_k}$. With many dimensions, dot products grow large, the softmax becomes nearly 0 or 1, and hardly any gradient is left.
3. **Softmax:** shares that add up to 1.
4. **Mix:** the weighted average of the values is my new vector.

```py run From scratch, and by PyTorch
import torch, torch.nn.functional as F
torch.manual_seed(0)
x = torch.randn(4, 8)                                        # 4 words, 8 numbers each
Wq, Wk, Wv = (torch.randn(8, 8) for _ in range(3))
q, k, v = x @ Wq, x @ Wk, x @ Wv
scores = q @ k.T / 8 ** 0.5
scores = scores.masked_fill(torch.ones(4, 4).triu(1).bool(), -torch.inf)   # don’t look at later words
share = scores.softmax(-1)
print(share.round(decimals=2))
same = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
print("same as PyTorch:", torch.allclose(share @ v, same, atol=1e-5))
```

## The mask

A model that writes text mustn’t look at words that come later. The mask sets their scores to minus infinity, so their share is 0. This is **causal** attention. That is why the table above is empty in the upper right corner.

## Why is it so good?

- **Any distance in one step.** Word 1 and word 1,000 are directly connected. A recurrent network needs 999 steps.
- **All at once.** No waiting for the previous word, so graphics cards run at full speed.
- **Flexible.** The connections depend on the content and aren’t fixed, as in a convolution.

## The price

Every word looks at every other: $n^2$ comparisons. Ten times the text is a hundred times the work. [Efficient attention](#efficient-attention) deals with that.

And attention by itself knows no order. Shuffle the words, and the results are just shuffled too. That’s why we need [positions](#positions).

?? Why divide by the square root of the dimension?
- To save memory
+ So the scores don’t get so large that the softmax puts everything on one word
- To hide later words
>> With large scores, the softmax saturates and its gradient nearly vanishes.

@src Vaswani and others: Attention is all you need | https://arxiv.org/abs/1706.03762
@src Jay Alammar: The illustrated transformer | https://jalammar.github.io/illustrated-transformer/
@src 3Blue1Brown: Attention in transformers | https://www.3blue1brown.com/lessons/attention

=== multi-head | Multi-head attention | 2 | self-attention

One look at a sentence isn’t enough. One head may follow grammar, another who “it” is, a third the previous word. So let several look at once.

## Many small heads

Split the vector into $h$ parts. Each head has its own small query, key and value, and does its own attention. Join the results and mix them with one more matrix.

$$\text{head}_i = \text{Attention}(XW_Q^i, XW_K^i, XW_V^i) \qquad \text{out} = [\text{head}_1; \dots; \text{head}_h] W_O$$

With 768 numbers and 12 heads, each head works with 64. The work is about the same as for one large head.

```py run Twelve heads in one tensor operation
import torch
from torch import nn

class Attention(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.heads, self.qkv, self.out = heads, nn.Linear(size, 3 * size, bias=False), nn.Linear(size, size, bias=False)
    def forward(self, x):
        b, n, size = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, size // self.heads).permute(2, 0, 3, 1, 4)
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, n, size))

layer = Attention(768, 12)
print(tuple(layer(torch.randn(2, 10, 768)).shape), f"{sum(p.numel() for p in layer.parameters()):,} weights")
```

## What do heads learn?

People have looked inside. Some heads attend to the previous word, some to the start of the sentence, some connect a verb with its object. Others seem to do nothing, and many can be removed without harm.

Don’t trust attention maps as explanations. A high share means that information *could* flow, not that it decided the answer. See [looking inside](#interpret-networks).

## Self and cross

- **Self-attention:** query, key and value come from the same text.
- **Cross-attention:** the query comes from one side, and key and value from the other. That is how a decoder reads the input, and how an image generator listens to your description.

## Sharing keys and values

Writing text needs the keys and values of all earlier words in memory. To save space, several heads can share them:

| Variant | Keys and values |
|---|---|
| Multi-head (MHA) | one set for each head |
| **Grouped-query (GQA)** | one set for a group of heads. The usual choice today |
| Multi-query (MQA) | one set for all |
| **Latent (MLA)** | stored compressed, unpacked when needed. DeepSeek |

?? A layer has size 1,024 and 16 heads. How large are the vectors in each head?
- 1,024
+ 64
- 16
>> 1,024 / 16 = 64. The heads share the size between them.

@src Clark and others: What does BERT look at? | https://arxiv.org/abs/1906.04341
@src Ainslie and others: GQA | https://arxiv.org/abs/2305.13245
@src The annotated transformer | https://nlp.seas.harvard.edu/annotated-transformer/

=== positions | Where is each word? | 3 | self-attention

Without help, “dog bites man” and “man bites dog” are the same to a transformer. Positions tell it the order, and they decide how long a text it can handle.

## Add a pattern

The first transformer added a fixed pattern of sine waves of different speeds to each word. Think of clock hands: the second hand tells near positions apart, and the hour hand far ones.

$$PE_{(p, 2i)} = \sin\left(p / 10000^{2i/d}\right) \qquad PE_{(p, 2i+1)} = \cos\left(p / 10000^{2i/d}\right)$$

@chart positions-wave | Each position gets its own fingerprint

**Learned positions** (GPT-2, BERT) store one vector for each place. Simple, but place 1,025 doesn’t exist if you trained on 1,024.

## Turn instead: RoPE

What matters is usually the **distance** between two words, not their absolute place. **Rotary position embedding** turns query and key by an angle that grows with the position. The dot product of two turned vectors depends only on the *difference* of the angles, so only on the distance.

```py run Only the distance counts
import numpy as np
def turn(v, position, base=10_000):
    pairs = v.reshape(-1, 2)
    angle = position / base ** (np.arange(len(pairs)) / len(pairs))
    c, s = np.cos(angle), np.sin(angle)
    return np.c_[pairs[:, 0] * c - pairs[:, 1] * s, pairs[:, 0] * s + pairs[:, 1] * c].ravel()
rng = np.random.default_rng(0); q, k = rng.normal(size=(2, 8))
for a, b in ((3, 1), (103, 101), (3, 2)):
    print(f"positions {a} and {b}: {turn(q, a) @ turn(k, b):.4f}")
```

Nearly all current language models use RoPE.

## Longer than in training

A model trained on 8,000 tokens fails at 100,000, because it meets angles it has never seen. Ways out:

- **Stretch the angles** (position interpolation, YaRN), then train a little on long texts.
- **ALiBi:** subtract a penalty from the score that grows with the distance. No angles at all.

A long window doesn’t mean that the model *uses* everything in it well. Things in the middle of a very long text are often missed. See [context engineering](#context-engineering).

## Images and video

Patches have two coordinates, and videos three. One gives each part of the vector its own direction: some numbers for the row, some for the column, some for the time.

?? What makes RoPE special?
- It needs learned weights for each position
+ The score between two words depends on their distance, not on their absolute position
- It works without a softmax
>> Both vectors are turned. In the dot product, only the difference of the two angles remains.

@src Su and others: RoFormer (RoPE) | https://arxiv.org/abs/2104.09864
@src Press and others: ALiBi | https://arxiv.org/abs/2108.12409
@src Peng and others: YaRN | https://arxiv.org/abs/2309.00071

=== transformer-block | The transformer block | 2 | multi-head, init-norm

A transformer is one block, repeated. If you understand the block, you understand the whole thing. A large language model just has more and wider ones.

## Two steps

1. **Attention:** words exchange information.
2. **Feed-forward:** each word thinks for itself. A small network with one wide hidden layer, usually four times as wide.

Around each step there’s a normalisation and a [shortcut](#cnn-architectures).

@diagram transformer-block | A word’s way through one block

$$\mathbf{x} \leftarrow \mathbf{x} + \text{Attention}(\text{Norm}(\mathbf{x})) \qquad \mathbf{x} \leftarrow \mathbf{x} + \text{FFN}(\text{Norm}(\mathbf{x}))$$

A useful picture: the shortcut path is a **conveyor belt** that runs from the first layer to the last. Each block reads from it and adds something to it.

## Before and after

1. **Tokens to vectors:** an embedding table.
2. **Blocks:** 12 in a small model, 100 or more in a large one.
3. **Vectors to words:** a last norm and a matrix give one score for each token of the vocabulary. Softmax turns them into probabilities.

## Where are the weights?

```py run Count the weights of a GPT-2
def weights(vocabulary, size, layers, places, wide=4):
    embedding = vocabulary * size + places * size
    attention = 4 * size * size + 4 * size
    feed_forward = 2 * wide * size * size + (wide + 1) * size
    norms = 2 * 2 * size
    total = embedding + layers * (attention + feed_forward + norms) + 2 * size
    return total, layers * feed_forward / total
total, share = weights(50257, 768, 12, 1024)
print(f"{total:,} weights, {share:.0%} of them in the feed-forward parts")
```

That is exactly the size of the smallest GPT-2. About half the weights sit in the feed-forward parts. Much of what the model *knows* seems to be stored there.

## What changed since 2017

| Part | Then | Today |
|---|---|---|
| Norm | after each step | **before** it, which is more stable |
| Kind of norm | LayerNorm | RMSNorm |
| Activation | ReLU | SwiGLU |
| Position | sine | RoPE |
| Heads | full | grouped, or latent |
| Bias terms | yes | mostly left out |
| Feed-forward | one network | often a [mixture of experts](#moe) |

Surprisingly little, for such a fast field. Most of the progress came from data, size and training.

?? What does the feed-forward part do that attention doesn’t?
- It connects words with each other
+ It processes each position by itself, with a bend
- It adds positions
>> Attention moves information between words. The feed-forward part works on what has arrived.

@src Vaswani and others: Attention is all you need | https://arxiv.org/abs/1706.03762
@src LLM Visualization | https://bbycroft.net/llm
@src Stanford CS336: Language modeling from scratch | https://cs336.stanford.edu/
@src Sebastian Raschka: The big LLM architecture comparison | https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison

=== model-families | Encoders, decoders, and both | 2 | transformer-block

BERT, GPT and T5 all come from the same block. They differ in what each word may see, and in what they were trained to do. That decides what they’re good at.

## Three families

@diagram families | Who may look at whom?

| | **Encoder** | **Decoder** | **Encoder–decoder** |
|---|---|---|---|
| Sees | everything, in both directions | only what came before | the input fully, the output so far |
| Training | fill in hidden words | predict the next word | restore broken text |
| Examples | BERT, RoBERTa, ModernBERT | GPT, Claude, Llama, Qwen | T5, BART, Whisper |
| Good for | classify, search, find names | write, chat, nearly everything | translate, speech to text |
| Size today | small and fast | from tiny to gigantic | medium |

## Encoders

BERT hides 15% of the words and guesses them from both sides. That gives very good vectors for understanding, but it can’t write fluently. For fixed tasks with many texts, a small encoder remains the most economical choice.

## Decoders

One simple goal, “what comes next?”, turned out to be enough. A model that can continue *any* text can answer questions, translate and write code, because all of these are texts that go on in a certain way. That’s why this family won.

```py run Three masks
import torch
n = 5
encoder = torch.ones(n, n).int()
decoder = torch.ones(n, n).tril().int()
prefix = decoder.clone(); prefix[:, :2] = 1                  # the first two are input that everyone may read
for name, m in (("encoder", encoder), ("decoder", decoder), ("input + output", prefix)):
    print(name); print("\n".join(" ".join("■" if v else "·" for v in row) for row in m))
```

Each row shows what one word may see.

## Which one do I choose?

- **Search by meaning, similarity:** an encoder, trained for [embeddings](#embeddings-search).
- **Sort texts into fixed classes, at scale:** a small encoder, fine-tuned.
- **Free text, conversation, new tasks without training:** a decoder.
- **Speech or image to text:** an encoder for the signal and a decoder for the words.

?? You need vectors for 50 million documents to search them. Which family fits best?
+ An encoder
- A large decoder that writes summaries
- An encoder–decoder
>> It reads each document once, in both directions, and gives one vector. Small, fast and cheap.

@src Devlin and others: BERT | https://arxiv.org/abs/1810.04805
@src Raffel and others: T5 | https://arxiv.org/abs/1910.10683
@src Warner and others: ModernBERT | https://arxiv.org/abs/2412.13663
@src Hugging Face: Transformer architectures | https://huggingface.co/learn/llm-course/chapter1/6

=== tokenisation | Tokens | 1 | text-as-numbers

A language model doesn’t read letters or words. It reads **tokens**: pieces of text, often three or four letters long. Many of its strange mistakes start here.

## Why pieces?

- **Whole words:** millions of them, and any new word is unknown.
- **Letters:** only a few, but texts get very long.
- **Pieces:** common words stay whole, rare ones are put together from parts. Nothing is ever unknown.

## Byte-pair encoding

Start with single letters. Find the pair that occurs most often, and glue it together. Repeat a few ten thousand times.

@diagram bpe | Glue the most common pair

```py run Learn a tokeniser
from collections import Counter
words = {tuple("lower"): 5, tuple("lowest"): 3, tuple("newer"): 6, tuple("wider"): 3, tuple("new"): 4}
for _ in range(6):
    pairs = Counter()
    for word, n in words.items():
        for pair in zip(word, word[1:]): pairs[pair] += n
    best = max(pairs, key=lambda p: (pairs[p], p))
    merged = {}
    for word, n in words.items():
        out, i = [], 0
        while i < len(word):
            step = 2 if word[i:i + 2] == best else 1
            out.append("".join(word[i:i + step])); i += step
        merged[tuple(out)] = n
    words = merged
    print("+".join(best), pairs[best], end=" | ")
print("\n", list(words))
```

After six steps, “lower” and “newer” are whole pieces, found by counting alone. The rare “wider” is still cut into letters.

Other methods: **WordPiece** (BERT) and **Unigram** (in SentencePiece). Real vocabularies have 30,000 to 250,000 tokens. Most work on **bytes**, so that every script and emoji can be written.

## What follows from this

- **Letters are hidden.** “How many r’s are in strawberry?” is hard for a model that sees two or three pieces. It never saw the letters.
- **Numbers are cut oddly.** 1234 may be “123” and “4”, which makes arithmetic harder. Some models cut numbers into single digits or fixed groups.
- **Languages aren’t equal.** A tokeniser trained mostly on English needs two to several times as many tokens for the same sentence in Hindi or Burmese. That means slower, more expensive, and less room.
- **You pay by token.** A rough guide for English: 100 tokens are about 75 words.

## Special tokens

Some tokens aren’t text, but signals: start, end, “now the user speaks”, “now a tool is called”. The **chat template** puts them in the right places. A wrong template makes a good model stupid, and people often look for the mistake elsewhere.

Never let user input be read as special tokens.

?? Why do language models often fail at counting letters?
- They can’t count at all
+ They see tokens, not letters
- The vocabulary is too small
>> “strawberry” may arrive as two or three numbers. The model would have to remember how each piece is spelled.

@src Karpathy: Let’s build the GPT tokenizer | https://github.com/karpathy/minbpe
@src Sennrich and others: Neural machine translation of rare words with subword units | https://arxiv.org/abs/1508.07909
@src Petrov and others: Language model tokenizers introduce unfairness between languages | https://arxiv.org/abs/2305.15425
@src Hugging Face: The tokenizers library | https://huggingface.co/learn/llm-course/chapter6/1

=== build-a-gpt | Build a small GPT | 2 | transformer-block, tokenisation, training-loop

Now put the pieces together. In about 40 lines, you get a real transformer that learns to write from nothing. It’s small, but it’s the same machine as the large ones.

## The plan

1. Text → numbers. We use single letters.
2. Embedding + position → blocks → scores for the next letter.
3. Training: cut out pieces of text. The answer to each letter is the letter after it.
4. Writing: predict, draw one, add it, repeat.

```py run A complete GPT
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(1)
torch.set_num_threads(1)

names = """anna emma olivia mia sofia lena marie laura julia clara nina sara lea maria elena luisa paula ida
frida greta martha rosa helena johanna amalia theresa isabella valentina carlotta aurora stella luna bella
nora hanna liv ella elsa ada alma lisa eva vera irina marina katarina alina carina sabrina melina selina""".split()
letters = "." + "".join(sorted(set("".join(names))))
to_number = {c: i for i, c in enumerate(letters)}
mixed = [names[i] for i in torch.randint(0, len(names), (3000,))]        # random order, so it can’t learn the list
data = torch.tensor([to_number[c] for c in "." + ".".join(mixed) + "."])

SIZE, HEADS, LAYERS, PLACES = 48, 4, 2, 16

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(SIZE), nn.LayerNorm(SIZE)
        self.qkv, self.join = nn.Linear(SIZE, 3 * SIZE), nn.Linear(SIZE, SIZE)
        self.think = nn.Sequential(nn.Linear(SIZE, 4 * SIZE), nn.GELU(), nn.Linear(4 * SIZE, SIZE))
    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, HEADS, -1).permute(2, 0, 3, 1, 4)
        x = x + self.join(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, n, SIZE))
        return x + self.think(self.norm2(x))

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.place = nn.Embedding(len(letters), SIZE), nn.Embedding(PLACES, SIZE)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.norm, self.head = nn.LayerNorm(SIZE), nn.Linear(SIZE, len(letters))
    def forward(self, t):
        return self.head(self.norm(self.blocks(self.token(t) + self.place(torch.arange(t.shape[1])))))

model = GPT()
print(f"{sum(p.numel() for p in model.parameters()):,} weights")
optimiser = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(501):
    start = torch.randint(0, len(data) - PLACES - 1, (32,))
    x = torch.stack([data[s:s + PLACES] for s in start]); y = torch.stack([data[s + 1:s + PLACES + 1] for s in start])
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    optimiser.zero_grad(); loss.backward(); optimiser.step()
    if step in (0, 100, 500): print(f"step {step}: loss {loss.item():.2f}")

model.eval(); t = torch.zeros(1, 1, dtype=torch.long)
with torch.inference_mode():
    for _ in range(400):
        p = F.softmax(model(t[:, -PLACES:])[0, -1] / 0.9, dim=-1)
        t = torch.cat([t, torch.multinomial(p, 1)[None]], dim=1)
written = "".join(letters[i] for i in t[0]).strip(".").split(".")[:-1]
print("first ones:", *written[:10])
print("not in the list:", *sorted(set(written) - set(names)))
```

At the start, the loss is about $\ln(\text{letters})$: pure guessing. In the end, it writes names. Most are from the list. A few are new, made of the same sounds.

## Honest remarks

With 50 names and 60,000 weights, this model mostly learns by heart. There’s also no validation set, which would be the next thing to add. What you should take away is the **structure**.

## Grow it

Give it a book instead of names, more layers, a graphics card, and an hour. It writes text in the style of the book. Then replace the letters with [tokens](#tokenisation), train on a part of the web, and you have a GPT-2. After that come [much more data](#pretraining) and [teaching it to be helpful](#sft).

## Try this

1. Remove the positions. What happens to the names?
2. Set `is_causal=False`. The loss falls to almost zero, and the model writes nonsense. Why?
3. Change the 0.9 to 0.1 and to 2.0.

?? You forget the causal mask during training. The loss is wonderfully low. Why is the model useless?
- It is overfitted
+ It could see the next letter and just copied it. When writing, there’s nothing to copy
- The learning rate is wrong
>> This is a leak from the future, built into the network.

@src Karpathy: Let’s build GPT, from Zero to Hero | https://karpathy.ai/zero-to-hero.html
@src Karpathy: nanochat | https://github.com/karpathy/nanochat
@src Raschka: Build a large language model from scratch | https://github.com/rasbt/LLMs-from-scratch

=== efficient-attention | Faster attention | 3 | multi-head, gpus

Attention compares everything with everything. For a hundred thousand tokens, that is ten billion comparisons in every layer. Four ideas make it bearable.

## 1. Don’t compute twice: the KV cache

To write a new token, the model needs the keys and values of all earlier ones. They never change, so keep them. Each new token then costs one row instead of the whole table.

@diagram kv-cache | What is kept, and what is new

```py run The same answer with less work
import torch, torch.nn.functional as F
torch.manual_seed(0)
W = torch.randn(3, 16, 16); x = torch.randn(200, 16)
work_full = work_cache = 0; K = V = torch.empty(0, 16)
for n in range(1, 201):
    q, k, v = (x[:n] @ w for w in W); work_full += n * n
    full = F.softmax(q @ k.T / 4 + torch.full((n, n), -torch.inf).triu(1), -1) @ v
    q1, K, V = x[n - 1:n] @ W[0], torch.cat([K, x[n - 1:n] @ W[1]]), torch.cat([V, x[n - 1:n] @ W[2]]); work_cache += n
    cached = F.softmax(q1 @ K.T / 4, -1) @ V
print("same result:", torch.allclose(full[-1:], cached, atol=1e-4), f"| comparisons {work_full:,} against {work_cache:,}")
```

The price is memory. For each token: 2 × layers × heads for keys × size of a head × bytes.

@chart kv-memory | How large does the cache get?

## 2. Smaller keys and values

[Grouped-query and latent attention](#multi-head) shrink the cache four to eight times or more, with little loss.

## 3. Use the hardware well: FlashAttention

The table of scores is large, and moving it to memory and back takes longer than the calculation. **FlashAttention** works in small blocks that fit into the fastest memory, and never writes the whole table down. The result is exactly the same, several times faster. PyTorch uses it by itself in `scaled_dot_product_attention`.

## 4. Look at less

- **Sliding window:** only the last few thousand tokens. Over several layers, information still travels further.
- **Local and global in turns:** most layers look nearby, and every few layers one sees all.
- **Sparse, learned:** the model picks the blocks that matter.
- **Linear attention:** leave out the softmax, so the order of multiplication can change, and the cost grows with $n$ rather than $n^2$. It’s cheaper, but less precise at finding exact details. See [state space models](#state-space).

## Which one helps when?

| Problem | Helps most |
|---|---|
| Writing is slow | KV cache, smaller keys and values, [speculative decoding](#inference) |
| Reading long inputs is slow | FlashAttention, sparse attention, [caching the prefix](#inference) |
| Memory is full | smaller or quantised cache, sliding window |

?? What does FlashAttention change in the result?
- It is slightly less exact
+ Nothing. It is only computed in a cleverer order
- It leaves out distant words
>> It’s an exact method. Sliding windows and linear attention are approximations.

@src Dao and others: FlashAttention | https://arxiv.org/abs/2205.14135
@src Sebastian Raschka: Coding the KV cache | https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms
@src PyTorch: scaled_dot_product_attention | https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
@src Beltagy and others: Longformer | https://arxiv.org/abs/2004.05150

=== moe | Mixture of experts | 3 | transformer-block

A larger model knows more, but every token has to go through all of it. What if only the part that is needed woke up?

## The idea

Replace the feed-forward part with many of them, the **experts**, and a small **router**. For each token, the router picks the best two or so. Only those compute.

@diagram moe | The router sends each token to two experts

A model can then have a trillion weights, of which each token uses only some thirty billion. So there are two sizes: **total** and **active** weights. Knowledge grows with the first, and computing time with the second. Memory grows with the first too, since any expert may be needed at any moment.

```py run Route tokens to experts
import torch
from torch import nn
torch.manual_seed(0)
class MoE(nn.Module):
    def __init__(self, size, experts, active):
        super().__init__()
        self.active, self.router = active, nn.Linear(size, experts, bias=False)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(size, 4 * size), nn.GELU(), nn.Linear(4 * size, size)) for _ in range(experts))
    def forward(self, x):
        share, chosen = self.router(x).topk(self.active, dim=-1)
        share, out = share.softmax(-1), torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            token, slot = (chosen == i).nonzero(as_tuple=True)
            out[token] += share[token, slot, None] * expert(x[token])
        self.load = torch.bincount(chosen.flatten(), minlength=len(self.experts))
        return out
layer = MoE(64, experts=8, active=2); layer(torch.randn(1000, 64))
count = lambda m: sum(p.numel() for p in m.parameters())
print(f"weights in total {count(layer):,}, used for each token {count(layer.router) + 2 * count(layer.experts[0]):,}")
print("tokens for each expert:", layer.load.tolist())
```

## Keep all experts busy

Left alone, the router soon prefers a few experts. They get better, so it prefers them more, and the rest never learn. Remedies: a small extra loss for uneven load, or a bias for each expert that is raised when it gets too little work.

## What do experts learn?

Not “chemistry” and “history”, as the name suggests. When people look, they mostly find patterns of words and symbols. The division of labour is real, but not a human one.

## For and against

| For | Against |
|---|---|
| Much more knowledge at the same computing time | All weights must be in memory |
| Cheaper training for the same quality | Harder to train and to run |
| | Less useful on a single graphics card, unless parts stay in ordinary memory |

Many of the strongest open models since 2024 are built this way: DeepSeek, Mixtral, Qwen, Kimi and Llama 4 among them.

?? A model has 400 billion weights in total and 17 billion active ones. What does that say about running it?
- It fits where a 17-billion model fits
+ It computes about as fast as a 17-billion model, but needs the memory of a 400-billion one
- It is slower than any dense model
>> Only a few experts compute, yet all must be ready.

@src Shazeer and others: Outrageously large neural networks | https://arxiv.org/abs/1701.06538
@src Jiang and others: Mixtral of experts | https://arxiv.org/abs/2401.04088
@src DeepSeek-V3 technical report | https://arxiv.org/abs/2412.19437
@src Hugging Face: Mixture of experts explained | https://huggingface.co/blog/moe

=== state-space | Beyond the transformer | 3 | efficient-attention, rnn

Attention keeps everything and compares everything. Recurrent networks keep one memory of fixed size. Is there something in between? Several teams think so.

## State space models

A state space model updates a memory step by step, like a recurrent network, but **without a bend** in that step:

$$\mathbf{h}_t = A\mathbf{h}_{t-1} + B\mathbf{x}_t \qquad \mathbf{y}_t = C\mathbf{h}_t$$

Because it’s linear, the whole sequence can be computed in parallel during training, and step by step when writing. The best of both worlds.

**Mamba** (2023) added the missing part: $B$, $C$ and the step size depend on the input. So the model can decide what to remember and what to ignore.

```py run The same result in a loop and all at once
import numpy as np
rng = np.random.default_rng(0)
a, b, c, x = 0.9, 0.5, 2.0, rng.normal(size=1000)
h, loop = 0.0, []
for value in x:                                             # like an RNN
    h = a * h + b * value; loop.append(c * h)
kernel = c * b * a ** np.arange(1000)                       # the same thing as one long filter
at_once = np.convolve(x, kernel)[:1000]
print("largest difference:", f"{np.abs(np.array(loop) - at_once).max():.1e}")
```

## Compare

| | Transformer | State space or linear attention |
|---|---|---|
| Work for $n$ tokens | $n^2$ | $n$ |
| Memory while writing | grows with the text | stays the same |
| Finds an exact detail from far back | very well | worse: the memory is full at some point |
| Learns from examples in the prompt | very well | often weaker |

A memory of fixed size can’t hold everything from an endless text. That’s arithmetic, not a question of better training.

## The mixture wins

Most practical models combine both: many cheap layers and, every few layers, one with full attention for exact lookups. Several strong open models use such **hybrids**. For very long signals such as sound, DNA or sensor data, the new layers can be a good choice on their own.

## Text by diffusion

Another direction: don’t write from left to right. Start with noise or empty places, and refine **all words at once** over a few rounds. **Diffusion language models** can be very fast. Whether they can match the best left-to-right models in quality is still open.

## How to read news about “transformer killers”

Ask: how large was the comparison? Was it measured on finding details in long texts? Was the transformer tuned with the same care? Many ideas shine when small and fade when large. So far, the transformer has absorbed the good ones.

?? A document has a phone number on page 2, and you ask for it on page 500. Which model is better suited?
+ One with full attention, at least in some layers
- A pure state space model
- Both the same
>> Attention can look directly at page 2. A fixed memory may have overwritten it long ago.

@src Gu and Dao: Mamba | https://arxiv.org/abs/2312.00752
@src Maarten Grootendorst: A visual guide to Mamba and state space models | https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state
@src Nie and others: Large language diffusion models | https://arxiv.org/abs/2502.09992
