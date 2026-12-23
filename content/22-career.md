%% Projects and career | Projects | amber | Build things, read papers, design systems, prepare for interviews, and keep up without drowning.

=== projects-first | Your first five projects | 1 | how-to-learn

You learn to swim in water. These five projects grow with you, and each leaves something you can show.

## How to choose

- It interests **you**. You’ll need the interest when it gets difficult.
- You can get the data **this week**.
- “Done” is clear in one sentence.
- A first version is possible in **a weekend**.

## The five

**1. A question to data** (after [Work with data](#eda)) 
Take open data from your town: weather, traffic, prices. Ask *one* question and answer it with three charts and 300 words.

**2. A prediction with a fair test** (after [Supervised learning](#validation)) 
House prices, bike rental, churn. Compulsory: a simple baseline, a clean split, and a paragraph on where it fails.

**3. See or hear something** (after [transfer learning](#transfer-learning)) 
Take 200 photos of your own: leaves, waste, board game pieces. Fine-tune, and put it on a small website.

**4. Ask your own documents** (after [RAG](#rag)) 
Instructions, laws, club minutes. With sources, and with 50 test questions, of which 10 can’t be answered.

**5. An agent with one job** (after [Agentic AI](#react-loop)) 
Sort invoices, prepare a weekly report. With a limit, a log, and approval before anything is sent.

@diagram project-path | From the question to something people use

## A plan for every project

1. Write the **question** and the **measure** down before touching the data.
2. Look at 50 examples with your own eyes.
3. The simplest baseline.
4. **End to end** as early as possible, even if every part is poor.
5. Then improve the weakest part.
6. Show it to someone, and watch without helping.
7. Write down what you learned, mistakes included.

## Common traps

- Titanic, Iris and MNIST: fine for practice, but nobody wants to see them in a portfolio.
- Three months of collecting data, with no result.
- 99% accuracy, and no suspicion that there’s a [leak](#validation).

?? What should come first in a project?
- The best possible model
+ A clear question with a measure, and a simple baseline
- A beautiful website
>> Without a measure, you can’t tell whether anything you do helps.

@src Kaggle: Datasets | https://www.kaggle.com/datasets
@src UCI Machine Learning Repository | https://archive.ics.uci.edu/
@src fast.ai: Practical Deep Learning for Coders | https://course.fast.ai/

=== capstones | Twelve larger projects | 2 | projects-first

For when you want to go further. Each combines several modules and is large enough to talk about for an hour.

## Data science

**1. Does it really work?** Look for a natural experiment (a new cycle path, a new law) and estimate its effect. *[Causality](#causality), [forecasting](#forecasting-ml)*

**2. Demand for tomorrow.** Predict sales for 50 products with intervals, tested on a rolling basis, against “same as last week”. *[Time series](#time-series), [boosting](#boosting)*

**3. Recommendations that aren’t boring.** Measure not only hits, but variety too. *[Recommenders](#recommenders), [ranking](#ranking)*

## Deep learning

**4. Build a GPT from nothing.** Own tokeniser, own training, with curves for three sizes. Do they follow a [scaling law](#scaling-laws)? *[Build a GPT](#build-a-gpt)*

**5. Diffusion on a small scale.** Train it on simple pictures, and compare the number of steps with quality. *[Diffusion](#diffusion)*

**6. Repeat a paper.** Choose one with a clear main claim and test it on a small scale. A failed attempt, well described, is worth a great deal. *[Read a paper](#read-a-paper)*

## Reinforcement learning

**7. An agent for a game of your own.** Write the environment, train with PPO, five seeds, and show the time when it cheated. *[PPO](#actor-critic), [rewards](#reward-design)*

## Language models

**8. A small model beats a large one.** Fine-tune for one narrow task, and compare quality, speed and cost honestly. *[LoRA](#lora), [distillation](#distillation)*

**9. Search that works.** Take 1,000 documents and improve recall step by step, with a table: which step brought how much? *[Finding](#rag-retrieval), [testing](#rag-evaluation)*

**10. Teach it to reason.** GRPO on a small model with a task that can be checked, such as number puzzles. *[Reasoning models](#reasoning-models)*

## Agents and operations

**11. An agent with a test bench.** 30 tasks, a clean environment, 5 runs each, a report on the first mistakes. *[Testing agents](#agent-evaluation), [safety](#agent-safety)*

**12. A model that takes care of itself.** Daily data, monitoring, automatic retraining with a gate, and a page with its state. Then change the data on purpose, and see whether it notices. *[Monitoring](#monitoring), [pipelines](#orchestration)*

## What makes a project good

@chart project-score | Where the effort pays off

- A **real question**, not only a method.
- An **honest comparison** with something simple.
- **Limits** are stated.
- Someone else can **repeat it with one command**.
- The README shows the **result first**, then the way there.

?? Your ambitious method turns out no better than the simple one. What do you do with the project?
- Hide it
+ Publish it, with the comparison and your explanation
- Search until a number looks better
>> An honest negative result shows more skill than an unexplained 99%.

@src Papers with Code archive, on Hugging Face | https://huggingface.co/papers/trending
@src Gymnasium: Create a custom environment | https://gymnasium.farama.org/introduction/create_custom_env/
@src Made With ML | https://madewithml.com/

=== read-a-paper | Read a research paper | 1 | how-to-learn

A paper looks like a wall. But nobody reads it from the first line to the last. With a method, you’ll know after ten minutes whether it’s worth your time.

## Three passes

@diagram three-passes | From ten minutes to a day

**First pass, 10 minutes.** Title, abstract, figures, conclusion. Then answer:

- What problem?
- What’s the main idea, in one sentence?
- How much better, compared with *what*?

Most papers end here. That’s fine.

**Second pass, 1 hour.** Read everything except the proofs. Look at the tables closely. Mark what you don’t understand.

**Third pass, several hours.** Rebuild it: derive the formulas, write the core in code. Only for the few that matter to you.

## Read critically

- **Compared with what?** Was the old method tuned with the same care?
- **How many seeds?** Is there a margin, or only one number in bold?
- **Ablation:** what happens if you remove the new part? Maybe the gain came from something else.
- **Cost:** 1% better for ten times the computing?
- **Data:** could the test have been in the training?
- What do the authors say about the **limits**?

```py run Is 0.4% better?
import numpy as np
from scipy import stats
old, new = np.array([84.1, 84.9, 83.8, 84.6, 84.4]), np.array([84.9, 84.3, 85.2, 84.5, 84.9])
gap = new.mean() - old.mean(); low, high = stats.ttest_ind(new, old, equal_var=False).confidence_interval()
print(f"difference {gap:+.2f} points, 95% interval {low:+.2f} to {high:+.2f}")
```

Five seeds each, and the interval contains zero. That bold number may be chance.

## Formulas

Read each symbol aloud: what is it, and what shape does it have? Put in tiny numbers. Often you understand it better from the authors’ code.

## Your notes

Five lines per paper: problem, idea, evidence, doubt, *what would I do with it?* After fifty papers, that’s a treasure.

## Twelve to start with

1. [Attention is all you need](https://arxiv.org/abs/1706.03762) (2017)
2. [Deep residual learning](https://arxiv.org/abs/1512.03385) (2015)
3. [Adam](https://arxiv.org/abs/1412.6980) (2014)
4. [BERT](https://arxiv.org/abs/1810.04805) (2018)
5. [GPT-3](https://arxiv.org/abs/2005.14165) (2020)
6. [Diffusion (DDPM)](https://arxiv.org/abs/2006.11239) (2020)
7. [CLIP](https://arxiv.org/abs/2103.00020) (2021)
8. [LoRA](https://arxiv.org/abs/2106.09685) (2021)
9. [Chinchilla](https://arxiv.org/abs/2203.15556) (2022)
10. [InstructGPT](https://arxiv.org/abs/2203.02155) (2022)
11. [ReAct](https://arxiv.org/abs/2210.03629) (2022)
12. [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025)

?? A paper reports 0.4% improvement with a single run. What do you think?
- It’s proven
+ It could be chance: several seeds and a margin are missing
- It’s wrong
>> Different random starts alone often change results by more than that.

@src Keshav: How to read a paper | https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf
@src Lipton and Steinhardt: Troubling trends in machine learning scholarship | https://arxiv.org/abs/1807.03341
@src arXiv: Machine learning | https://arxiv.org/list/cs.LG/recent

=== system-design | Design a machine learning system | 3 | mlops-intro, ranking

“Build a system that recommends videos.” This question comes up in interviews, and in real life too. There isn’t one right answer, but there is a good way to get there.

## Seven steps

@diagram design-steps | From the wish to the system

1. **Clarify.** Who uses it? How many? What does success mean? How fast? What must not happen?
2. **Translate it into a learning task.** Input, output, label. *“Will this person watch more than half?”*
3. **Measures.** Offline (NDCG), online (minutes watched), and **guard rails** (complaints, variety).
4. **Data.** Where do labels come from? What’s biased? People only click on what was shown.
5. **Model.** Baseline first, then more.
6. **Operation.** In advance or live? Time budget? What if it fails?
7. **After the start.** Monitoring, experiments, retraining.

## Example: video recommendations

100 million videos and 200 milliseconds. Not every video can be judged by a large model. So a funnel:

| Stage | Videos | Method |
|---|---|---|
| Find candidates | 100,000,000 → 1,000 | [vector search](#vector-search), several sources |
| Rank | 1,000 → 100 | boosting or a network with many features |
| Final touch | 100 → 10 | variety, rules, freshness |

```py run Estimate before you draw
users, requests = 50e6, 8
per_second = users * requests / 86_400
print(f"mean {per_second:,.0f} requests a second, at peak about {3 * per_second:,.0f}")
print(f"vectors for 100 million videos (256 numbers, 1 byte): {100e6 * 256 / 1e9:.0f} GB")
print(f"ranking: {3 * per_second * 1000 / 1e6:.0f} million videos scored a second at peak")
```

Such rough numbers decide a lot. Everything fits into the memory of one machine: good. The scoring needs many: so keep the ranking model small.

## Example: assistant for customer support

1. **Goal:** solve 40% of requests without a person, with no more complaints than now.
2. **Path:** [router](#workflow-patterns) → [RAG](#rag) for knowledge, [tools](#tool-calling) for orders, person for the rest.
3. **Risks:** wrong promises, foreign data, [injection](#prompt-injection).
4. **Test:** 200 real requests, a check on sources, and a weekly sample.
5. **Start:** first as a **suggestion for employees**. Later directly, beginning with one topic.

## What distinguishes good answers

- Ask before drawing.
- Start simple, and say *when* you’d make it more complex.
- Name trade-offs: “This is faster, but …”
- Think about mistakes, abuse and people.

?? You are to recommend 10 out of 100 million videos in 200 ms. What’s the basic structure?
- One large network that judges all of them
+ A funnel: quickly to a few hundred candidates, then rank exactly
- Choose at random
>> Cheap methods for many, expensive ones for few. This principle appears everywhere.

@src Chip Huyen: Designing Machine Learning Systems, summary | https://github.com/chiphuyen/dmls-book
@src Covington and others: Deep neural networks for YouTube recommendations | https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/
@src Evidently AI: 800 case studies of ML systems | https://www.evidentlyai.com/ml-system-design
@src Stanford CS329S: Machine learning systems design | https://stanford-cs329s.github.io/

=== interviews | Interview questions | 2 | system-design

Interviews test whether you can explain something simply, and whether you’ve really done it. Here are the questions that keep coming up, with the core of a good answer.

## Basics

**Why do we need a test set *and* a validation set?** Choosing the best of many models on the validation set makes its result too good. The test set is touched only once. → [Validation](#validation)

**Bias or variance? How do you tell?** High training error: bias. Large gap between training and validation: variance. → [Bias and variance](#bias-variance)

**Precision or recall?** Ask which mistake is more expensive. Cancer screening: recall. Spam filter: precision. → [Measures](#classification-metrics)

**L1 or L2?** L1 makes weights exactly zero and selects. L2 makes all of them small. → [Regularisation](#regularisation)

**Random forest or boosting?** Independent trees reduce variance. Trees in sequence reduce bias, and need more tuning. → [Boosting](#boosting)

**What’s a p-value?** The chance of data at least this extreme if there’s no effect. *Not* the chance that there’s no effect. → [Tests](#hypothesis-tests)

## Deep learning

**Why ReLU and not sigmoid?** No vanishing gradient in the positive part. → [Activations](#activations)

**What does a residual connection do?** The gradient has a free path, and “do nothing” is easy to learn. → [Architectures](#cnn-architectures)

**Batch norm or layer norm?** Over the batch or over the features. In transformers, layer norm, since it doesn’t depend on the batch or the length. → [Normalisation](#init-norm)

**Explain attention.** Each word asks (query), compares with all the others (key), and takes a weighted mixture (value). Divide by $\sqrt{d_k}$ so the softmax doesn’t saturate. → [Self-attention](#self-attention)

## Language models and agents

**RAG or fine-tuning?** Knowledge: RAG. Behaviour and form: fine-tuning. → [RAG](#rag)

**Your RAG gives wrong answers. What do you do?** First look whether the right passage was found. Then separate search and writing. → [Testing RAG](#rag-evaluation)

**What’s the KV cache?** Stored keys and values of earlier tokens, so that each new one costs only one row. It saves computing and costs memory. → [Faster attention](#efficient-attention)

**How do you protect an agent from prompt injection?** Not with a prompt. Limit rights, take away one of the lethal three, ask before serious actions. → [Attacks](#prompt-injection)

## Write by hand

Practise until it goes smoothly: k-means, logistic regression with gradient descent, a softmax that doesn’t overflow, precision and recall, self-attention, the training loop.

```py run A softmax that doesn’t overflow
import numpy as np
def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)                    # the largest becomes 0, so nothing explodes
    e = np.exp(z); return e / e.sum(axis=axis, keepdims=True)
print(softmax(np.array([[1000.0, 1001.0, 999.0], [0.0, 0.0, 0.0]])).round(3))
```

## Talk about your project

Problem → what you did yourself → a difficult decision and *why* → the result as a number → what you’d do differently today. Two minutes. Expect to be asked about every detail.

## “I don’t know”

…followed by “but I’d find out like this” is a good answer. Guessing with confidence is a poor one, from people as from [models](#hallucination).

?? How do you explain a p-value of 0.03 correctly?
- There’s a 3% chance that there is no effect
+ If there were no effect, data this extreme or more would appear in about 3% of cases
- The effect is 3% in size
>> The first answer is the most common mistake in interviews.

@src Chip Huyen: Machine learning interviews book | https://huyenchip.com/ml-interviews-book/
@src Deep-ML: practice problems | https://www.deep-ml.com/

=== portfolio | Show what you can do | 1 | projects-first, storytelling

Certificates say that you listened. A project says that you can do it. Two or three good ones are enough.

## What people look at

Someone gives your page two minutes. In that time, they must see:

1. **What it is,** in one sentence, for people outside the field.
2. **The result:** a picture, a number, something to try.
3. **Why it’s right:** compared with what, and how tested?
4. **What you did yourself.**

## A README that works

```text In this order
# Which bike station runs empty?
Predicts for 300 stations whether they will be empty in the next hour.
[a picture or a link to try it]

Result: finds 71% of empty stations at 60% precision. "Same as last week" finds 48%.
Try it: uv run app.py
How it works: … (a drawing)
Where it fails: at events and in the first week of a new station
Data and licence: …
```

The section “Where it fails” does more for your credibility than ten decimal places.

## Write about it

An article forces you to understand it. Choose a small, concrete question: “Why my model was brilliant with test data and useless in practice”. Others have the same problem.

## Take part

- **Open source:** begin with the documentation or a small bug. Read the guidelines first.
- **Kaggle:** good for the craft of features and validation. Read the winners’ solutions.
- **Meet people:** local groups, study circles, conferences. Many jobs are never advertised.

## Honest with AI

Of course you can use AI help. But you must be able to explain and change every line. An interviewer notices after two questions.

```py run Two minutes are short
text = "Predicts which of 300 bike stations will be empty in the next hour, so vans can refill them in time."
words = len(text.split()); print(f"{words} words, about {words / 230 * 60:.0f} seconds of reading:", "good" if words <= 30 else "shorten it")
```

?? Which sentence belongs at the top of the README?
- “This project uses PyTorch, FastAPI and Docker”
+ “Predicts which bike stations will be empty in the next hour”
- “My final project for course X”
>> First the use, then the technology.

@src GitHub: About READMEs | https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes
@src Kaggle: Competitions | https://www.kaggle.com/competitions
@src First Contributions | https://github.com/firstcontributions/first-contributions

=== keep-up | Keep up without drowning | 1 | read-a-paper

Hundreds of papers appear every day. Nobody reads them all, not even those who write them. You need a filter, not more hours.

## What stays, what goes

@chart half-life | What is still true in ten years?

| Lasts for decades | Lasts for years | Lasts for months |
|---|---|---|
| Linear algebra, probability, statistics | Transformers, PyTorch | “The best model” |
| Bias and variance, clean testing | Patterns for RAG and agents | Names of frameworks |
| Asking good questions, writing clearly | How to evaluate | Prompt tricks |

Put most of your learning time into the left column. It makes the right one easier to understand.

## A routine

- **Daily, 10 minutes:** one newsletter that someone puts together with care.
- **Weekly, 1 hour:** one paper or a good article, with five lines of notes.
- **Monthly, half a day:** build something small with something new.
- **Yearly:** what do I want to be able to do in a year?

Two or three sources are enough. If something is important, you’ll hear about it more than once.

## Check claims

1. Who says it, and what do they earn from it?
2. Is it a demo or a measurement?
3. Is there a place to try it yourself?
4. Would I still care in three months?

Waiting costs little. The breathless news of today is either forgotten in a month or well explained.

## Fear of missing out

“Everyone can do everything already” is what it looks like from outside. In truth, everyone knows a small part. Go deep in **one** thing and know roughly what the rest is about.

```py run The value of small steps
for minutes in (10, 30, 60): print(f"{minutes} minutes on 5 days a week: {minutes * 5 * 48 / 60:.0f} hours a year")
```

?? A post says: “This new method makes everything before it obsolete!” What do you do?
- Switch at once
+ Wait, look at the measurements, and try it on a small task of your own
- Ignore all news from now on
>> The few truly large changes are still there after a month, and better explained.

@src Promptuary Newsletter | https://news.promptuary.in
@src Hugging Face: Papers | https://huggingface.co/papers
@src Import AI | https://importai.substack.com/
