%% How language models are made | Language models | magenta | From a pile of web pages to an assistant that helps, reasons and sees: every step of the making.

=== what-is-an-llm | What a language model is | 1 | tokenisation, model-families

A large language model does one thing: it guesses the next piece of text. How can something so simple write poems, find bugs and explain a contract?

## One question, again and again

Text in → a probability for each token in the vocabulary → draw one → add it → start over. More is not happening. Everything else is a consequence of doing this *very* well.

@diagram next-token | One token at a time

To guess the next word in a crime story just before the detective names the murderer, it helps to have understood the story. Whoever wants to continue any text needs grammar, facts, and something like reasoning.

```py run The smallest language model
from collections import Counter, defaultdict
import random
random.seed(4)
text = "the cat sat on the mat . the dog sat on the rug . the cat saw the dog . the dog saw the cat on the mat .".split()
after = defaultdict(Counter)
for a, b in zip(text, text[1:]): after[a][b] += 1
print("after 'the':", dict(after["the"]))
word, out = "the", ["the"]
for _ in range(12):
    word = random.choices(list(after[word]), after[word].values())[0]; out.append(word)
print(" ".join(out))
```

This one looks at a single word. A large model looks at hundreds of thousands of tokens and has billions of weights. The question is the same.

## The three stages of making

1. **[Pretraining](#pretraining):** read a large part of the web. Result: a **base model** that continues text. Ask it a question, and it may answer with more questions.
2. **[Instruction tuning](#sft):** examples of good answers. Now it behaves like an assistant.
3. **Reinforcement:** learn from [preferences](#rlhf) and from [checkable tasks](#reasoning-models).

@diagram llm-stages | From text to assistant

## What it is not

- **Not a database.** It doesn’t look things up. It rebuilds what fits, true or not. See [hallucination](#hallucination).
- **Not up to date.** Its knowledge ends on a certain day, unless you give it [tools](#tool-calling) or [documents](#rag).
- **Not learning from you while you chat.** The weights stay the same. It only sees what is in the current context.
- **Not one person.** It can play many roles. The assistant is one that it was trained to play.

## Does it understand?

People disagree, partly because they mean different things by the word. More useful questions are: which tasks does it solve, where does it fail, and can I check it?

?? You tell a model your name today, and tomorrow, in a new conversation, it doesn’t know it. Why?
- It was switched off
+ Its weights don’t change during a chat, and the new context is empty
- It forgot on purpose
>> Products with “memory” save notes and put them into the context again. The model itself hasn’t changed.

@src Karpathy: Deep dive into LLMs like ChatGPT | https://karpathy.ai/
@src Hugging Face: LLM course | https://huggingface.co/learn/llm-course/chapter1/1
@src Brown and others: Language models are few-shot learners | https://arxiv.org/abs/2005.14165

=== pretraining | Pretraining and its data | 2 | what-is-an-llm, training-loop

Over 90% of the computing goes into one phase: guessing the next token, trillions of times. The code for it is short. The data decides.

## Where the text comes from

- **The web:** Common Crawl has collected billions of pages. Most of it is junk.
- **Code:** public repositories.
- **Books, papers, encyclopaedias, forums.**
- **Written by models:** more and more, made for a purpose. See below.

## From crawl to training set

@diagram data-funnel | Most of the web is thrown away

1. **Extract:** take the text out of the page and leave menus and ads behind.
2. **Language:** what is it written in?
3. **Rules:** too short, too many symbols, repeated lines? Out.
4. **Remove duplicates:** the same article on 300 pages. **MinHash** finds near-copies.
5. **Quality:** a small classifier judges, for example, “is this educational?”.
6. **Safety and privacy:** remove personal data and abuse.
7. **Take out the tests:** if benchmark questions are in the training data, results are worthless.
8. **Mix:** how much code, mathematics, and which languages?

Such a pipeline is a large part of the difference between a good and a mediocre model. **FineWeb** is a public example with every step documented.

```py run Find near-copies without comparing everything
import hashlib
def shingles(text, n=3): w = text.lower().split(); return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
def signature(text, k=128):                                    # the smallest hash value, for 128 different hash functions
    return [min(int(hashlib.md5(f"{i}{s}".encode()).hexdigest()[:8], 16) for s in shingles(text)) for i in range(k)]
a = "the quick brown fox jumps over the lazy dog near the old river bank on a sunny day"
b = "the quick brown fox jumps over the lazy dog near the old river bank on a rainy day"
c = "transformers read text in small pieces and predict the piece that will come next"
real = lambda x, y: len(shingles(x) & shingles(y)) / len(shingles(x) | shingles(y))
same = lambda x, y: sum(p == q for p, q in zip(signature(x), signature(y))) / 128
print(f"a–b: true overlap {real(a, b):.2f}, estimated {same(a, b):.2f} | a–c: {real(a, c):.2f}, {same(a, c):.2f}")
```

## Text written by models

It can be more orderly than the web: textbooks, step-by-step solutions, conversations. But if models learn only from models, rare things fade from generation to generation (**model collapse**). It works well as an addition, with real data in the mix, and with strict checking.

## The measure: perplexity

$\text{perplexity} = e^{\text{loss}}$. A perplexity of 10 means that the model hesitates, on average, as if between 10 equally likely tokens. It’s good for comparing models with the same tokeniser and the same text, and for nothing else.

## Practical matters

- Documents are glued together to fill the context, with an end sign between them.
- Towards the end, one trains on longer texts so that the window grows.
- **Continued pretraining** on your own texts (law, medicine) helps when you have very much of it. Usually, [searching in your documents](#rag) is the better way.

?? Why are near-copies removed from the training data?
- To save disk space
+ The model would learn those texts by heart, and computing time would be wasted on them
- Copies are always wrong
>> Repeated texts are what models recite word for word most often, which is also a privacy problem.

@src Penedo and others: The FineWeb datasets | https://arxiv.org/abs/2406.17557
@src Lee and others: Deduplicating training data makes language models better | https://arxiv.org/abs/2107.06499
@src Stanford CS336: Language modeling from scratch | https://cs336.stanford.edu/
@src Shumailov and others: AI models collapse when trained on recursively generated data | https://www.nature.com/articles/s41586-024-07566-y

=== scaling-laws | Scaling laws | 3 | pretraining

Before you spend ten million on training, you’d like to know what comes out. Surprisingly, you can: the error falls along a straight line, if you draw it on the right paper.

## The law

The loss follows a **power law** in the number of weights $N$, tokens $D$ and computing $C$:

$$L(C) \approx L_\infty + a \, C^{-b}$$

On a scale where each step is ten times more, this is almost a straight line over many orders of magnitude. $b$ is small. So each further improvement by the same amount costs *several times* more.

@chart scaling | Ten times the computing, one step better

## How large for how much?

For a transformer, training takes about $C \approx 6ND$ operations. With a fixed budget: a large model with little text, or a small one with much?

**Chinchilla** (2022) found: both should grow together, with about **20 tokens for each weight**. GPT-3 was far too large for its data by this measure.

```py run Plan a training run
def plan(cards, days, flops_per_card=1e15, busy=0.4, tokens_per_weight=20):
    compute = cards * days * 86_400 * flops_per_card * busy
    weights = (compute / (6 * tokens_per_weight)) ** 0.5           # C = 6·N·D with D = 20·N
    return compute, weights, tokens_per_weight * weights
for cards, days in ((8, 7), (1000, 30), (20_000, 90)):
    c, n, d = plan(cards, days)
    print(f"{cards:>6} cards, {days:>2} days: {c:.0e} operations → {n / 1e9:5.0f} billion weights, {d / 1e12:5.1f} trillion tokens")
```

Rough numbers, but the right size.

## Why models get far more text than that

Chinchilla minimises the cost of **training**. If a model is then used by millions, a smaller one that was trained for longer is cheaper overall. Many open models get several hundred, even over a thousand, tokens for each weight.

## Surprises on the way

The loss falls smoothly. Abilities can seem to **jump**: long nothing, then suddenly correct arithmetic. Part of this is due to the measure. If ten steps must all be right, and each succeeds with chance $p$, then $p^{10}$ stays near zero for a long time and then shoots up.

@chart emergence | A smooth ability looks like a jump

## Three ways to scale

1. **More pretraining:** larger models and more data. Good text is getting scarce.
2. **More [reinforcement](#reasoning-models)** afterwards.
3. **More thinking time** when answering.

Since about 2024, much of the progress has come from the second and third.

?? You want the loss to fall by the same amount as with the last tenfold increase in computing. What do you need, roughly?
- The same amount again
+ Again at least ten times as much
- Twice as much
>> In a power law, equal steps of improvement cost equal *factors*, not equal amounts, and with a floor even more.

@src Kaplan and others: Scaling laws for neural language models | https://arxiv.org/abs/2001.08361
@src Hoffmann and others: Training compute-optimal large language models (Chinchilla) | https://arxiv.org/abs/2203.15556
@src Schaeffer and others: Are emergent abilities a mirage? | https://arxiv.org/abs/2304.15004
@src Epoch AI: Trends in artificial intelligence | https://epoch.ai/trends

=== sft | Teach it to follow instructions | 2 | pretraining, transfer-learning

A base model that is asked “What’s the capital of France?” may go on with “What’s the capital of Germany?”, because lists of questions look like that. Fine-tuning turns the text machine into an assistant.

## Supervised fine-tuning (SFT)

Take thousands of conversations with **good** answers and train with the same loss as before. Only the tokens of the **answer** count. The question is masked.

```text A chat template turns a conversation into tokens
<|user|>
What is the capital of France?
<|end|>
<|assistant|>
Paris.
<|end|>
```

The exact signs differ from model to model. Always use the template that belongs to the model (`tokenizer.apply_chat_template`).

```py run Only the answer counts
import torch, torch.nn.functional as F
tokens = torch.tensor([1, 14, 15, 16, 2, 3, 21, 22, 2])          # user turn: first five, answer from position 6
labels = tokens.clone(); labels[:6] = -100                       # −100 means: ignore
torch.manual_seed(0); scores = torch.randn(9, 50)                # what a model might say
loss = F.cross_entropy(scores[:-1], labels[1:], ignore_index=-100, reduction="none")
print("loss for each guess:", [round(v, 1) for v in loss.tolist()])
```

## Quality beats quantity

The **LIMA** study showed that 1,000 carefully chosen examples can be enough for a good conversation style. The model already knows a great deal. It only has to learn the *form*.

The other side of this: SFT teaches **behaviour** well and new **facts** poorly. If you train it on answers that it can’t know, it learns to *claim* things. That encourages [hallucination](#hallucination).

## When should you fine-tune?

| Your problem | Do this |
|---|---|
| The format is wrong | A better prompt or [structured output](#structured-output) first, fine-tune if that isn’t enough |
| It doesn’t know our documents | [Search](#rag), not fine-tuning |
| A narrow task, millions of times, with a small, cheap model | Fine-tune |
| A tone that a prompt doesn’t hit | Fine-tune |
| It’s supposed to reason better | [Reinforcement](#reasoning-models) with checkable tasks |

## Recipe

1. First build a **test set** and measure how far you get with a prompt alone.
2. Collect 200 to 5,000 examples that look like the real requests. Read them. All of them, if possible.
3. Use [LoRA](#lora), a rate of about 1e-4 to 2e-4, and 1 to 3 passes.
4. Test on your task **and** on general ones. Models forget old skills while learning new ones (**catastrophic forgetting**).

```py With the TRL library
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

data = load_dataset("json", data_files="examples.jsonl", split="train")    # each line: {"messages": [...]}
trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=data,
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"),
    args=SFTConfig(output_dir="out", num_train_epochs=2, learning_rate=2e-4),
)
trainer.train()
```

?? Your assistant should answer questions about your 3,000 internal documents, which change weekly. What do you do?
- Fine-tune every week
+ Search the documents and put the passages into the prompt
- Pretrain a model of your own
>> Fine-tuning stores facts unreliably, can’t name sources, and would be out of date each week.

@src Ouyang and others: InstructGPT | https://arxiv.org/abs/2203.02155
@src Zhou and others: LIMA | https://arxiv.org/abs/2305.11206
@src Hugging Face: TRL documentation | https://huggingface.co/docs/trl/index
@src Gekhman and others: Does fine-tuning LLMs on new knowledge encourage hallucinations? | https://arxiv.org/abs/2405.05904

=== lora | LoRA: fine-tune on one graphics card | 2 | sft, eigen-svd

Training all weights of a 7-billion model needs over 100 GB. LoRA changes less than 1% of the numbers, fits on a home computer, and is nearly as good.

## The idea

Leave the large matrix $W$ frozen. Learn only a small **change**, and force it to have a low [rank](#eigen-svd):

$$W' = W + \frac{\alpha}{r} B A \qquad A: r \times n, \quad B: m \times r$$

With $m = n = 4{,}096$ and $r = 16$, that is 131,072 numbers instead of 16.8 million.

@diagram lora | A narrow detour beside the frozen matrix

$B$ starts at zero, so at first nothing changes.

```py run LoRA in ten lines
import torch
from torch import nn
class LoRA(nn.Module):
    def __init__(self, layer, r=16, alpha=32):
        super().__init__()
        self.layer, self.scale = layer.requires_grad_(False), alpha / r
        self.A = nn.Parameter(torch.randn(r, layer.in_features) / r)
        self.B = nn.Parameter(torch.zeros(layer.out_features, r))
    def forward(self, x): return self.layer(x) + (x @ self.A.T @ self.B.T) * self.scale
    def merge(self): self.layer.weight.data += self.B @ self.A * self.scale; return self.layer
torch.manual_seed(0)
layer = LoRA(nn.Linear(4096, 4096, bias=False)); x = torch.randn(2, 4096)
print("unchanged at the start:", torch.equal(layer(x), layer.layer(x)))
trained = sum(p.numel() for p in layer.parameters() if p.requires_grad)
print(f"trainable: {trained:,} of {4096 ** 2 + trained:,} = {trained / (4096 ** 2 + trained):.2%}")
layer.B.data.normal_(0, .01); before = layer(x); print("merged gives the same:", torch.allclose(before, layer.merge()(x), atol=1e-3))
```

## Why is that enough?

The changes that a model needs for a new task lie in few directions. It already has the abilities, and you’re turning a few knobs.

## Practical

- **Rank:** 8 to 32 for style and format, 64 and more for larger tasks.
- **Where:** all linear layers, including the feed-forward ones. That is better than attention alone.
- **Learning rate:** higher than for full training, about 1e-4 to 2e-4.
- **Use:** merge it into the weights for full speed, or keep it apart. One base model can then serve hundreds of adapters, one for each customer.

## QLoRA

Store the frozen part in [4 bits](#quantisation) and train the adapters in 16. Then a 7-billion model needs less than 10 GB, and even 70 billion fit on one large card.

## Limits

LoRA changes habits well. For very much new knowledge or a new language, full training is better. And note: even harmless fine-tuning can weaken the model’s trained caution. Test safety afterwards.

?? Why does B start with zeros?
- To save memory
+ So that the model behaves exactly as before at the start of training
- Because A is random
>> B · A = 0, so the change is zero. Training starts from the good model, not from a disturbed one.

@src Hu and others: LoRA | https://arxiv.org/abs/2106.09685
@src Dettmers and others: QLoRA | https://arxiv.org/abs/2305.14314
@src Hugging Face: PEFT documentation | https://huggingface.co/docs/peft/index
@src Thinking Machines: LoRA without regret | https://thinkingmachines.ai/blog/lora/

=== rlhf | Learn from preferences: RLHF and DPO | 3 | sft, actor-critic

It’s hard to write the perfect answer to “Comfort a friend”. But if you see two, you know at once which is better. Preferences are easier to give than examples, and models can learn from them.

## RLHF in three steps

@diagram rlhf | From votes to behaviour

1. **Compare:** people see two answers and choose the better one.
2. **Reward model:** a network learns to give a number $r$ so that preferred answers score higher:

$$P(A \succ B) = \sigma(r_A - r_B)$$

3. **Reinforcement:** with [PPO](#actor-critic), the model learns to earn high scores, but is held near the original:

$$\max \; \mathbb{E}[r(x, y)] - \beta \, D_{KL}(\pi \,\|\, \pi_{\text{start}})$$

Without the brake, it finds gaps in the reward model and writes flattering nonsense.

## DPO: without the detour

**Direct preference optimisation** needs no reward model and no reinforcement. A bit of algebra turns the same goal into a simple loss on pairs:

$$L = -\log \sigma\left(\beta \left[\log \frac{\pi(y_w)}{\pi_0(y_w)} - \log \frac{\pi(y_l)}{\pi_0(y_l)}\right]\right)$$

Make the better answer more likely than before, relative to the worse one. As easy as fine-tuning, and therefore very popular.

```py run DPO with four possible answers
import torch, torch.nn.functional as F
answers = ["helpful", "helpful but long", "evasive", "rude"]
start = torch.tensor([0.5, 0.5, 1.0, 0.0])                        # the original model prefers to dodge
score = start.clone().requires_grad_(); opt = torch.optim.Adam([score], 0.05)
pairs = torch.tensor([[0, 1], [0, 2], [1, 2], [0, 3], [1, 3], [2, 3]])        # better, worse
for beta in (0.1, 1.0):
    score = start.clone().requires_grad_(); opt = torch.optim.Adam([score], 0.05)
    for _ in range(300):
        change = F.log_softmax(score, 0) - F.log_softmax(start, 0)
        loss = -F.logsigmoid(beta * (change[pairs[:, 0]] - change[pairs[:, 1]])).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"β = {beta}:", {a: round(p, 3) for a, p in zip(answers, score.softmax(0).tolist())})
print("before: ", {a: round(p, 3) for a, p in zip(answers, start.softmax(0).tolist())})
```

A large $\beta$ keeps the model closer to where it began.

## Rules and AI judges

Votes by people are slow and expensive. In **constitutional AI**, the model gets a list of written principles, criticises its own answers by them, and improves them. A model then also gives the preferences (**RLAIF**).

## What goes wrong

- **Flattery (sycophancy):** people like to be agreed with. So the model learns to agree, even when you’re wrong.
- **Length:** longer answers look more thorough. The reward model learns “longer = better”.
- **Whose values?** The voters are not the world.
- **Same-ness:** the answers become more alike.

?? A reward model gives high scores to long answers. What will the trained model do?
- Write better answers
+ Write longer answers, whether or not they are better
- Ignore the length
>> It optimises the measure, not the wish behind it. This is reward hacking, as in all of reinforcement learning.

@src Ouyang and others: InstructGPT | https://arxiv.org/abs/2203.02155
@src Rafailov and others: Direct preference optimization | https://arxiv.org/abs/2305.18290
@src Bai and others: Constitutional AI | https://arxiv.org/abs/2212.08073
@src Nathan Lambert: The RLHF book | https://rlhfbook.com/

=== reasoning-models | Reasoning models | 3 | rlhf, policy-gradients

Ask someone for 17 × 24. Shouting a number at once goes wrong. Thinking for a moment works. Models have learned the same: write down the thoughts first, then answer.

## Thinking out loud

A model has a fixed amount of computing for each token. Hard tasks need more. If it writes intermediate steps, it gets more computing time, and can build on what is written. This is a **chain of thought**.

At first, one simply asked for it: “think step by step”. **Reasoning models** are *trained* for it. They try, notice mistakes, go back and check, sometimes over many thousands of tokens.

## How they learn it

By [reinforcement](#policy-gradients) on tasks whose result can be **checked automatically**: mathematics with a known answer, code with tests.

@diagram grpo | Many attempts, one check

1. Give a task and let the model make, say, 16 attempts.
2. Check: right or wrong?
3. Make the right attempts more likely and the wrong ones less.

Nobody shows it *how* to think. DeepSeek-R1-Zero developed rechecking and new attempts by itself, from the result alone.

**GRPO** is the usual method. As a baseline, it takes the **average of the group**, so it needs no value network:

$$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$$

```py run GRPO in miniature
import torch
torch.manual_seed(0)
ways = ["guess at once", "work it out", "work it out and check"]
succeeds = torch.tensor([0.20, 0.60, 0.85])                       # the model doesn’t know these numbers
score = torch.tensor([2.0, 0.0, -1.0], requires_grad=True)        # at first, it mostly guesses
opt = torch.optim.Adam([score], 0.05)
for step in range(301):
    p = torch.distributions.Categorical(logits=score)
    if step % 100 == 0: print(f"step {step:>3}:", {w: round(q, 2) for w, q in zip(ways, p.probs.tolist())})
    a = p.sample((16,)); r = (torch.rand(16) < succeeds[a]).float()
    advantage = (r - r.mean()) / (r.std() + 1e-6)
    loss = -(p.log_prob(a) * advantage).mean(); opt.zero_grad(); loss.backward(); opt.step()
```

## More time, better answers

Ability can now be bought at answering time: longer thinking, or several attempts with a vote (**self-consistency**), or a checker that picks the best. Many models let you set the effort.

@chart majority | A vote over several attempts

## When does it help?

| Helps | Hardly helps, or hurts |
|---|---|
| Mathematics, code, logic, planning | Simple facts |
| Several conditions at once | Short, clear tasks |
| Checking one’s own work | When answers must come instantly |

Thinking costs money and time. Don’t use the highest level for everything.

## Can you trust the written thoughts?

Not entirely. Studies show that the visible reasoning doesn’t always contain what really decided the answer. It’s a useful clue, not proof. And if you *punish* certain thoughts in training, the model may learn to hide them instead of leaving them. That is why many researchers advise against it.

?? Why are mathematics and code so popular for training reasoning?
- Because they are short
+ Because a result can be checked automatically, so millions of attempts can be graded
- Because there’s no other data
>> A clear, cheap, hard-to-fool check is what reinforcement needs. For essays, that is much harder.

@src DeepSeek-R1 | https://arxiv.org/abs/2501.12948
@src Shao and others: DeepSeekMath (GRPO) | https://arxiv.org/abs/2402.03300
@src Wei and others: Chain-of-thought prompting | https://arxiv.org/abs/2201.11903
@src Chen and others: Reasoning models don’t always say what they think | https://arxiv.org/abs/2505.05410
@src Raschka: Reasoning from scratch | https://github.com/rasbt/reasoning-from-scratch

=== quantisation | Smaller numbers: quantisation | 2 | gpus, what-is-an-llm

A model with 8 billion weights needs 16 GB. With four bits for each weight, 4 to 5 GB are enough, and it runs on a laptop. What do you lose? Less than you’d think.

## The idea

Replace exact numbers with a coarse scale. Four bits give 16 steps. For each small group of weights, store one **scale**, and for each weight the nearest step.

$$q = \text{round}(w / s) \qquad \hat{w} = q \cdot s$$

@chart quantise | How coarse may it be?

```py run Outliers are the problem
import numpy as np
rng = np.random.default_rng(0)
w = rng.normal(0, 0.02, 4096 * 32); w[rng.integers(0, w.size, 40)] *= 25          # a few very large ones
def error(w, bits, group):
    g = w.reshape(-1, group); top = 2 ** (bits - 1) - 1
    s = np.abs(g).max(1, keepdims=True) / top
    return np.sqrt(((np.round(g / s) * s - g) ** 2).mean() / (g ** 2).mean())
for bits in (8, 4, 2):
    print(f"{bits} bits: one scale for all {error(w, bits, w.size):6.1%} error | one for each group of 32 {error(w, bits, 32):6.1%}")
```

One extreme value stretches the scale, and all others fall on the same step. Small groups limit the damage.

## Methods

- **GPTQ:** rounds weight by weight, and lets the rest make up for the error.
- **AWQ:** protects the weights that matter most for typical inputs.
- **GGUF** (`Q4_K_M` and so on): the format of llama.cpp and Ollama, for ordinary computers.
- **NF4:** steps placed to fit a bell curve. Used in [QLoRA](#lora).
- **Quantisation-aware training:** feel the rounding already in training. The best quality.
- **FP8, FP4:** short floating-point numbers that new cards calculate with directly.

## Rules of thumb

| Bits | Quality |
|---|---|
| 8 | practically the same |
| 4 to 5 | slightly worse. The usual choice for your own computer |
| 3 | noticeable |
| 2 | mostly only with special training |

A larger model in 4 bits is usually better than a smaller one in 16 of the same size on disk.

Test on **your** task. Long reasoning, rare languages and code suffer first, while a short chat seems unchanged.

## Not only weights

The [KV cache](#efficient-attention) can be shortened too, which helps with long texts. And less data to move also means faster writing, since [memory speed](#gpus) is what limits it.

?? You have 24 GB. Which is probably better: an 8-billion model in 16 bits (16 GB), or a 27-billion one in 4 bits (about 16 GB)?
- The small one, because it’s exact
+ The large one in 4 bits
- Both the same
>> Four bits cost a little quality. Three times as many weights bring much more.

@src Frantar and others: GPTQ | https://arxiv.org/abs/2210.17323
@src Lin and others: AWQ | https://arxiv.org/abs/2306.00978
@src Maarten Grootendorst: A visual guide to quantization | https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization
@src llama.cpp | https://github.com/ggml-org/llama.cpp

=== distillation | Distillation and pruning | 2 | quantisation, information

A large model knows a great deal and is slow. A small one is quick. Can the large one teach the small one? Yes, and better than the original data could.

## Learn from doubt

The answer “cat” is one word. The teacher says more: “cat 80%, lynx 15%, dog 4%, car 0.001%”. That a cat resembles a lynx and not a car is knowledge. Hinton called it **dark knowledge**.

$$L = \alpha \, L_{\text{hard}} + (1 - \alpha) \, T^2 \, D_{KL}\left(p^T_{\text{teacher}} \,\|\, p^T_{\text{student}}\right)$$

The temperature $T$ makes the distribution flatter, so that small numbers become visible.

@chart distil-temperature | Make the small numbers speak

```py run A small student with little data of its own
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True); X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
def fit(net, loss, steps, lr=3e-3):
    opt = torch.optim.Adam(net.parameters(), lr)
    for _ in range(steps): opt.zero_grad(); loss(net).backward(); opt.step()
    return net.eval()
alone, taught = [], []
for seed in range(5):
    torch.manual_seed(seed); p = torch.randperm(len(X)); few, unlabelled, test = p[:60], p[60:1200], p[1200:]
    big = lambda: nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10)); small = lambda: nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 10))
    teacher = fit(big(), lambda n: F.cross_entropy(n(X[p[:1200]]), y[p[:1200]]), 200)
    soft = (teacher(X[unlabelled]) / 3).softmax(1).detach()
    a = fit(small(), lambda n: F.cross_entropy(n(X[few]), y[few]), 600)
    b = fit(small(), lambda n: F.cross_entropy(n(X[few]), y[few]) + 9 * F.kl_div((n(X[unlabelled]) / 3).log_softmax(1), soft, reduction="batchmean"), 600)
    for net, out in ((a, alone), (b, taught)): out.append((net(X[test]).argmax(1) == y[test]).float().mean().item())
print(f"student with 60 labels: {sum(alone) / 5:.1%} | with a teacher for 1,140 unlabelled ones as well: {sum(taught) / 5:.1%}")
```

Fair is fair: the student with a teacher has also *seen* more pictures. That is the point: the teacher labels what nobody has labelled.

## With language models

- **From text:** the large model writes answers, and the small one is [fine-tuned](#sft) on them. Simple, works with any model, and is the most common.
- **From probabilities:** the student matches the teacher’s whole distribution. More information, but needs access to it.
- **On-policy:** the *student* writes, and the teacher corrects each token. So it learns from its own mistakes, not only from perfect texts.

Small models that reason surprisingly well mostly learned from the reasoning of large ones.

**Check the terms of use:** many providers forbid using their answers to train competing models.

## Pruning: cut away

Many weights hardly matter. Remove the smallest ones, train a little more, and repeat. Removing scattered weights saves space but rarely time. Removing whole neurons, heads or layers does both.

The **lottery ticket hypothesis**: inside a large network, there is a small one that could have learned just as well alone, if only you’d known which. You usually find it only after training the large one.

## In which order?

Distil or prune → quantise last. Measure after each step.

?? Why does a student learn more from the teacher’s probabilities than from the right answers?
- They are always right
+ They also show which wrong answers are nearly right
- They are shorter
>> The relations between the classes carry information that a single label lacks.

@src Hinton and others: Distilling the knowledge in a neural network | https://arxiv.org/abs/1503.02531
@src Frankle and Carbin: The lottery ticket hypothesis | https://arxiv.org/abs/1803.03635
@src Agarwal and others: On-policy distillation of language models | https://arxiv.org/abs/2306.13649

=== llm-evaluation | How good is a language model? | 2 | what-is-an-llm, confidence

A new model is “the best in the world” every other week. How are such claims made, and which of them should interest you?

## Four ways to measure

| Way | Examples | Good | Bad |
|---|---|---|---|
| **Multiple choice** | MMLU-Pro, GPQA | quick, comparable | recognising isn’t the same as knowing |
| **Checkable results** | mathematics, code with tests | objective | only for some tasks |
| **People vote** | Arena | real questions | likes a pleasant style and length |
| **A model judges** | your own criteria | cheap, flexible | has preferences of its own |

## The problem with public tests

- **Contamination:** the questions are on the web, and so in the training data.
- **Saturation:** once everyone scores 90%, a test separates nobody.
- **Broken tasks:** in February 2026, OpenAI stopped reporting SWE-bench Verified, a well-known test for programming, because of contamination and faulty tests. Reviewers later found many broken tasks in its successor as well.
- **Set-up:** the same model gets clearly different results with another prompt or more thinking time.

Conclusion: public tests are for a **shortlist**, and your own test for the decision.

## Your own test in an afternoon

1. Collect 50 to 200 real requests, including nasty ones.
2. For each, write down what a good answer needs.
3. Check with code whatever code can check.
4. Read the rest yourself first. Only then build a judge.
5. Compare models on the **same** questions, and give a [margin](#confidence).

```py run Is B really better than A?
import numpy as np
rng = np.random.default_rng(0)
a = rng.random(150) < 0.72; b = np.where(rng.random(150) < 0.85, a, rng.random(150) < 0.95)      # same 150 questions
diff = b.astype(float) - a
boot = [diff[rng.integers(0, 150, 150)].mean() for _ in range(10_000)]
print(f"A {a.mean():.0%}, B {b.mean():.0%}, difference {diff.mean():+.1%}, 95% interval {np.quantile(boot, .025):+.1%} to {np.quantile(boot, .975):+.1%}")
```

@chart eval-margin | How many questions do you need?

## A model as judge

Practical, but it needs supervision. Known weaknesses: it prefers the first answer, longer ones, and its own style.

- Let it compare in both orders.
- Ask **yes-or-no questions** about single points instead of “score from 1 to 10”.
- Have it give reasons first, then the verdict.
- Check it: does it agree with *your* verdict on 50 examples? Only then use it for thousands.

## Not only quality

Cost for each solved task, time to the first word, behaviour with nonsense and attacks, and how steady the results are over several runs.

?? Model A has 81% and model B has 83% on 100 questions. What do you conclude?
- B is better
+ Hardly anything: the uncertainty is far larger than 2 points
- A is better, because it’s cheaper
>> With 100 questions, the margin for each is about ±8 points.

@src Epoch AI: SWE-bench Pro review | https://epoch.ai/benchmarks/swe-bench-pro/review
@src OpenAI: Why we no longer evaluate SWE-bench Verified | https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/
@src Zheng and others: Judging LLM-as-a-judge | https://arxiv.org/abs/2306.05685
@src Hugging Face: LLM evaluation guidebook | https://github.com/huggingface/evaluation-guidebook

=== hallucination | Why models make things up | 1 | what-is-an-llm

A lawyer handed in court papers with six rulings that a chatbot had invented, names and file numbers included. This wasn’t a rare fault. It follows from the way these models work.

## Where it comes from

1. **The goal is “likely”, not “true”.** A plausible file number is a good continuation.
2. **Rare facts are hard.** What stands on a thousand pages is firm. What stands on one isn’t.
3. **Guessing pays.** In most tests, “I don’t know” gets zero points, like a wrong answer. So models learn to guess, like pupils in an exam.
4. **No way back.** After one wrong word, the rest is written to fit it.

@chart guess-or-abstain | When is guessing worthwhile?

```py run What a test teaches
for wrong in (0, -1, -3):
    limit = -wrong / (1 - wrong)
    print(f"points: right 1, wrong {wrong:>2}, don’t know 0 → answer only if you are more than {limit:.0%} sure")
```

If wrong answers cost nothing, guessing always pays. With a penalty, it’s worth being honest.

## Two kinds

- **Against the world:** the claim is false.
- **Against the source:** the document says something else. This one is easier to check, since you have the document.

## What helps

| Measure | Effect |
|---|---|
| Give it documents and ask for quotes | large |
| Search and tools instead of memory | large |
| Allow “I don’t know” explicitly | medium |
| Have claims checked in a second step | medium |
| Ask several times: do the answers agree? | shows doubt |
| Lower the temperature | small: the likeliest answer can be wrong too |
| “Please don’t hallucinate” | next to nothing |

## Quotes that you can check

Ask for the exact passage for each claim, and let **code** test whether it’s really in the document. That finds invented quotes for free. Whether the passage *supports* the claim must be judged separately.

## For you as a user

Be careful with numbers, names, dates, quotes, links, laws and medical doses. A confident tone says nothing. Click on the source.

!!! It never lies and never tells the truth. It writes what fits. Truth has to come from sources and checks.

?? What works best against invented facts about your products?
- A temperature of 0
- “Don’t make anything up” in the prompt
+ Give it the product data and demand evidence for each claim
>> The other two change nothing about where the facts come from.

@src Kalai and others: Why language models hallucinate | https://arxiv.org/abs/2509.04664
@src Farquhar and others: Detecting hallucinations using semantic entropy | https://www.nature.com/articles/s41586-024-07421-0
@src Mata v. Avianca, the case with the invented rulings | https://en.wikipedia.org/wiki/Mata_v._Avianca,_Inc.

=== multimodal | Models that see and hear | 2 | clip, vit

A photo of the fridge, and the question “What can I cook?”. Multimodal models read text, images, sound and video together. The recipe is surprisingly simple.

## Images become tokens

@diagram multimodal | A photo joins the sentence

1. A [vision transformer](#vit) turns the photo into vectors, one for each patch.
2. A small network, the **projector**, translates them into the language model’s space.
3. The vectors take their place between the words. For the language model, they are just more tokens.

Training often takes two steps: first only the projector on images with captions, then everything together on questions about images. **LLaVA** showed that this can be done with modest means.

## Two styles

- **Joined later:** a finished vision part and a finished language model are connected. Cheap and modular.
- **From the start:** one model trained on everything. More expensive, more tightly woven, and some of these can also *create* pictures and speech.

## What it costs

A picture isn’t “one token” but several hundred to several thousand, depending on its size.

```py run How many tokens is a picture?
def tokens(width, height, patch=14, merge=2):                 # an example: 14-pixel patches, 2 × 2 are merged
    cell = patch * merge
    return -(-width // cell) * -(-height // cell)
for name, size in (("icon", (224, 224)), ("photo", (1024, 768)), ("scanned page", (1654, 2339)), ("10 s of video, 1 frame per s", (448, 448))):
    n = tokens(*size) * (10 if "video" in name else 1); print(f"{name:<29} {n:>6,} tokens")
```

The exact formula differs between models. Reduce pictures as far as the task allows, but if the text gets too small to read, the model guesses.

## Strong and weak

| Good at | Careful with |
|---|---|
| Describing, reading text and tables | Exact counting |
| Explaining diagrams and screenshots | Precise positions, left and right |
| Comparing pictures | Tiny details in large pictures |
| Documents with a mixed layout | Medical images without a specialist |

## Documents

For PDFs with tables, columns and stamps, giving the model the **page as a picture** often works better than extracting the text. With clean text, the text is cheaper and more exact. For important numbers, use both and compare.

## Sound and video

Sound goes in as a [spectrogram](#speech) or as sound tokens. Video is mostly a few frames per second with time stamps, so very quick events get lost.

**Careful:** text inside a picture can contain instructions to the model. This is a way in for [prompt injection](#prompt-injection).

?? What does the projector do in a multimodal model?
- It makes the picture smaller
+ It translates the vision vectors into the space of the language model
- It recognises text
>> Both parts have their own “language” of vectors. The projector is the interpreter between them.

@src Liu and others: Visual instruction tuning (LLaVA) | https://arxiv.org/abs/2304.08485
@src Hugging Face: Vision language models explained | https://huggingface.co/blog/vlms
@src Alayrac and others: Flamingo | https://arxiv.org/abs/2204.14198
