%% Practice and reference | Reference | violet | Test yourself, look words up, find the right formula, and see where to go next.

=== practice | Practice questions | 0
Questions from every lesson, mixed. At the end, you see which lessons are worth another look.

## Test yourself

Choose a topic and begin. Your answers stay on this device.

<practice-quiz></practice-quiz>

## Why it works

Trying to remember is harder than reading again, and it works far better. If it feels difficult, you’re doing it right. The reason is explained in [How to learn](#how-to-learn).

=== flashcards | Flash cards | 0
One word on the front, its meaning on the back. A few minutes a day are enough.

## Turn a card

Say the meaning aloud first, then turn the card over.

<flash-cards></flash-cards>

=== glossary | Glossary | 0
Every important word in one sentence, with a link to its lesson.

## Words from A to Z

@generate words

=== cheat-sheet | Cheat sheet | 0
The tables you’ll look for again and again, on one page. Print it if you like.

## Which method?

| You want to | Begin with | Then |
|---|---|---|
| Predict a number from a table | [linear regression](#linear-regression) | [boosting](#boosting) |
| Predict a class from a table | [logistic regression](#logistic-regression) | [boosting](#boosting) |
| Recognise images | [transfer learning](#transfer-learning) | a larger pretrained model |
| Sort texts | [TF-IDF](#text-as-numbers) | a small encoder, then an LLM |
| Find groups | [k-means](#kmeans) | [HDBSCAN](#clustering-more), [GMM](#gmm) |
| Reduce columns | [PCA](#pca) | [UMAP](#tsne-umap), only to look |
| Predict the future | “same as last week” | [ETS, ARIMA](#time-series), [boosting](#forecasting-ml) |
| Recommend | the most popular | [factorisation](#recommenders), two towers |
| Search in documents | [BM25](#rag-retrieval) | plus vectors and a reranker |
| Answer from documents | everything in the prompt | [RAG](#rag) |
| Automate a process | fixed code | [workflow](#workflow-patterns), then [agent](#what-is-an-agent) |
| Know whether something works | [A/B test](#ab-tests) | [causal methods](#causality) |

## Which measure?

| Task | Measure | Beware |
|---|---|---|
| Classes, balanced | accuracy | useless with rare classes |
| Rare class | precision, recall, PR curve | choose the threshold by cost |
| Probabilities | log loss, Brier | check [calibration](#calibration) |
| Numbers | MAE, RMSE | compare with a baseline |
| Ranking | NDCG, recall@k | position bias |
| Detection | mAP | which IoU? |
| Segmentation | Dice, IoU | not accuracy |
| Language models | your own test | contamination, judge’s taste |
| Agents | solved tasks, pass^k | several runs |

## Last layer and loss

| Output | Last layer | Loss |
|---|---|---|
| Number | none | MSE, Huber |
| Yes or no | sigmoid | binary cross-entropy |
| One of many | softmax | cross-entropy |
| Several labels | a sigmoid for each | binary cross-entropy for each |

## Starting values for deep learning

| Setting | Try |
|---|---|
| Optimiser | AdamW |
| Learning rate | 1e-3 small nets, 3e-4 transformers, 1e-5 to 5e-5 fine-tuning, 1e-4 to 2e-4 LoRA |
| Schedule | warm-up over 1 to 5%, then cosine |
| Weight decay | 0.01 to 0.1 |
| Dropout | 0.1 to 0.5 with little data, 0 for large pretraining |
| Gradient clipping | 1.0 |
| Batch | as large as fits |
| Precision | bfloat16 |

## Formulas

| Name | Formula |
|---|---|
| Bayes | $P(A \mid B) = \frac{P(B \mid A) \, P(A)}{P(B)}$ |
| Standard error of a mean | $s / \sqrt{n}$ |
| Gradient step | $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L$ |
| Softmax | $e^{z_i} / \sum_j e^{z_j}$ |
| Cross-entropy | $-\sum_i y_i \log p_i$ |
| Attention | $\text{softmax}(QK^\top / \sqrt{d_k}) \, V$ |
| F1 | $2PR / (P + R)$ |
| Bellman | $Q(s, a) = r + \gamma \max_{a'} Q(s', a')$ |
| LoRA | $W + \frac{\alpha}{r} BA$ |

## Rules of thumb

- 100 tokens ≈ 75 English words.
- Memory to run a model: weights × bytes, plus about 20%.
- First loss with $k$ classes: about $\ln k$. For 10 classes, 2.3.
- Margin for a share measured with $n$ cases: about $\pm 1 / \sqrt{n}$. For 100 cases, ±10 points.
- If it’s too good to be true, it’s a leak.

=== next-steps | Best courses and books | 0
This course owes much to these. If you want to go deeper in a field, begin with the first in each list. Nearly all are free.

## Mathematics and statistics

- [3Blue1Brown](https://www.3blue1brown.com/): linear algebra, calculus and neural networks as films. The best start for intuition.
- [Mathematics for Machine Learning](https://mml-book.github.io/): the book for everything you need.
- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/): Gilbert Strang’s famous lectures.
- [Seeing Theory](https://seeing-theory.brown.edu/): probability you can play with.
- [Causal Inference: The Mixtape](https://mixtape.scunning.com/) and [The Effect](https://theeffectbook.net/): cause and effect.

## Python and data

- [Python for Data Analysis](https://wesmckinney.com/book/): pandas by the person who created it.
- [Python Data Science Handbook](https://jakevdp.github.io/PythonDataScienceHandbook/): NumPy, pandas, Matplotlib, scikit-learn.
- [Kaggle Learn](https://www.kaggle.com/learn): short, practical exercises.

## Machine learning

- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course): a compact start.
- [An Introduction to Statistical Learning](https://www.statlearning.com/): the most readable textbook.
- [scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html): explains methods better than many books.
- [Stanford CS229](https://cs229.stanford.edu/): with all the mathematics.
- [Forecasting: Principles and Practice](https://otexts.com/fpp3/): time series.

## Deep learning

- [fast.ai](https://course.fast.ai/): build first, theory afterwards.
- [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): everything from scratch, up to a GPT.
- [Dive into Deep Learning](https://d2l.ai/): a book with code that runs.
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): modern and clearly drawn.
- [Stanford CS231n](https://cs231n.stanford.edu/): vision. [CS224n](https://web.stanford.edu/class/cs224n/): language. [CS224W](https://web.stanford.edu/class/cs224w/): graphs. [CS236](https://deepgenerativemodels.github.io/): generative models.

## Reinforcement learning

- [Sutton and Barto](http://incompleteideas.net/book/the-book-2nd.html): *the* book.
- [Hugging Face Deep RL course](https://huggingface.co/learn/deep-rl-course/unit0/introduction): practical.
- [Spinning Up](https://spinningup.openai.com/): from theory to working code.
- [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/): for advanced learners.

## Language models and agents

- [Hugging Face LLM course](https://huggingface.co/learn/llm-course/chapter1/1) and [Agents course](https://huggingface.co/learn/agents-course/unit0/introduction).
- [Stanford CS336](https://cs336.stanford.edu/): build a language model from scratch.
- [Build a Large Language Model from Scratch](https://github.com/rasbt/LLMs-from-scratch): code for the book by Sebastian Raschka.
- [The RLHF Book](https://rlhfbook.com/): training after pretraining.
- [Berkeley LLM Agents](https://llmagents-learning.org/): lectures by researchers.
- [AI Frameworks](https://ai-frameworks.promptuary.in): our own course on agent frameworks.

## Operations and responsibility

- [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) and [LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp).
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/): from the model to the product.
- [Fairness and Machine Learning](https://fairmlbook.org/): the standard book.
- [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/): explaining models.

## Choose one

Not five. Take *one* course, work through it to the end, and build something with it. Then choose the next.
