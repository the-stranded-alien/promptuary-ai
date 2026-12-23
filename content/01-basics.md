%% The big picture | Foundations | teal | What AI, machine learning and data science are, how they fit together, and how projects really go.

=== what-is-ai | What is AI? | 1

Artificial intelligence is software that does things we would call clever if a person did them: recognising a face, translating a sentence, planning a route. Most of it today works by learning from examples.

## Rules or examples

There are two ways to make a computer do something clever.

**Write the rules.** A person thinks about the problem and writes them down: *if the mail contains “lottery”, it is spam.* This works for chess openings and tax forms. It fails for spam, because spammers change their words, and for photos, because nobody can write down what a cat looks like in numbers.

**Show examples.** You collect ten thousand mails that people have marked as spam or not. A program looks for patterns that separate the two groups. Nobody writes the rules. This is **machine learning**.

@diagram rules-or-examples | Two ways to build a spam filter

What the program ends up with is called a **model**: a function with numbers inside. Training means changing those numbers until the answers are good.

## Words that get mixed up

| Word | What it means |
|---|---|
| **Artificial intelligence (AI)** | The whole field, with or without learning |
| **Machine learning (ML)** | The part of AI that learns from data |
| **Deep learning (DL)** | Machine learning with neural networks that have many layers |
| **Reinforcement learning (RL)** | Learning by trying things and getting rewards |
| **Generative AI** | Models that make new text, images, sound or code |
| **Large language model (LLM)** | A very large neural network trained to continue text |
| **Agent** | A program where a model decides which steps to take, and uses tools |
| **Data science** | Using data to answer questions, with statistics, programming and knowledge of the subject |

Each is roughly inside the one before: an LLM is a generative model, made with deep learning, which is a kind of machine learning. Data science sits beside them. It uses machine learning when that helps, and a simple bar chart when it doesn’t.

@diagram ai-map | How the fields fit inside each other

## What AI can’t do

It helps to know the limits early.

- **A model knows its data, nothing more.** Train it on photos taken by day and it fails at night.
- **It finds patterns, not reasons.** Ice cream sales and drownings rise together. A model may use one to predict the other. That doesn’t mean ice cream is dangerous.
- **It is never right all the time.** The question is always: how often is it wrong, for whom, and what does a mistake cost?
- **All systems today are narrow or uneven.** A model that writes good poetry may fail at counting. People can’t yet agree on how to define, or measure, a general intelligence.

## Where you already meet it

Your phone’s camera, the order of videos in an app, the arrival time on a map, the bank’s fraud check, the translation of a menu. In most of these, no chat window is involved. The quiet kind of AI is still the most common one.

!!! AI is the goal, machine learning is the most successful way to get there, and a model is a function whose numbers were found by looking at examples.

?? A thermostat turns on the heating below 19 degrees. A person set that rule. What is it?
+ A fixed rule. It doesn’t learn
- Machine learning, because it reacts to data
- Deep learning
>> It reacts to data, but nothing in it was learned from examples. If it worked out from your habits when to heat, that would be machine learning.

?? What does training change?
- The examples
+ The numbers inside the model
- The computer’s hardware
>> The examples stay as they are. Training adjusts the model’s numbers, called parameters, until its answers fit the examples.

@src Elements of AI, University of Helsinki | https://www.elementsofai.com/
@src Google: Introduction to Machine Learning | https://developers.google.com/machine-learning/intro-to-ml
@src Russell and Norvig, Artificial Intelligence: A Modern Approach | https://aima.cs.berkeley.edu/

=== history-of-ai | A short history of AI | 1

AI has been declared solved, and dead, several times. Knowing the story helps you judge today’s headlines.

## The timeline

| Year | What happened | Why it mattered |
|---|---|---|
| 1943 | McCulloch and Pitts describe a neuron as simple maths | The idea behind neural networks |
| 1950 | Alan Turing asks “Can machines think?” | The imitation game, later called the Turing test |
| 1956 | A summer workshop at Dartmouth College | The name “artificial intelligence” |
| 1958 | Frank Rosenblatt’s perceptron | A machine that learns from examples |
| 1969 | Minsky and Papert show what a single layer can’t do | Money for neural networks dries up |
| 1980s | Expert systems: thousands of hand-written rules | Useful, but costly to keep up to date |
| 1986 | Backpropagation becomes widely known | A way to train networks with several layers |
| 1997 | Deep Blue beats Garry Kasparov at chess | Search and computing power, not learning |
| 2012 | AlexNet wins the ImageNet contest by a wide margin | Deep learning takes over computer vision |
| 2016 | AlphaGo beats Lee Sedol at Go | Deep learning and reinforcement learning together |
| 2017 | “Attention Is All You Need” | The transformer, the base of today’s language models |
| 2020 | GPT-3 and AlphaFold 2 | Scale brings new abilities; AI solves a central problem in biology |
| 2022 | ChatGPT and Stable Diffusion | Generative AI reaches everybody |
| 2024 | Nobel Prizes in Physics and Chemistry for work on AI | Recognition from the older sciences |
| 2024 to today | Models trained to reason, and agents that use tools | From answering to doing |

## Two winters

Twice, big promises met small results. In the 1970s and again around 1990, investors left and the word “AI” became embarrassing. People called these times **AI winters**. The research went on quietly, often under other names.

The pattern is worth remembering: a real advance, then promises far beyond it, then disappointment, then steady use of what works.

## Why it worked in 2012 and not in 1990

The main ideas were old. Three things had changed:

1. **Data.** The internet produced millions of labelled pictures and trillions of words.
2. **Computing power.** Graphics cards, built for games, turned out to be ideal for the many small multiplications in a neural network.
3. **Better recipes.** New activation functions, better starting values, dropout, and later the transformer.

## The bitter lesson

In 2019, the researcher Rich Sutton looked back at 70 years and wrote a short essay. Again and again, he said, methods that build in human knowledge win at first. Then general methods that make use of more computing power overtake them: *search* and *learning*. It happened in chess, Go, speech and vision. Many people in the field disagree with parts of it, but nearly all have read it.

!!! The ideas behind AI are mostly older than you think. What changed is the amount of data and computing power, plus a handful of recipes that make training stable.

?? What was an “AI winter”?
- A time when computers were too slow for any program
+ A time when money and interest vanished after promises were not kept
- The years before the word AI existed
>> Both winters followed great expectations. Research continued, with less money and less noise.

@src Rich Sutton: The Bitter Lesson | http://www.incompleteideas.net/IncIdeas/BitterLesson.html
@src Turing (1950): Computing Machinery and Intelligence | https://doi.org/10.1093/mind/LIX.236.433
@src Krizhevsky and others (2012): AlexNet | https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks
@src Vaswani and others (2017): Attention Is All You Need | https://arxiv.org/abs/1706.03762

=== kinds-of-learning | The kinds of machine learning | 1 | what-is-ai

Which kind you need depends on one question: what do you have to learn from? Answers, no answers, or rewards.

## Supervised learning: examples with answers

You have inputs and the right answer for each. The model learns to go from one to the other.

- **Regression:** the answer is a number. *What will this flat cost?*
- **Classification:** the answer is a category. *Is this mail spam?*

Most machine learning in companies is supervised. Its price is the **labels**: somebody has to provide the right answers.

## Unsupervised learning: examples without answers

You only have inputs, and look for structure.

- **Clustering:** which customers are alike?
- **Dimensionality reduction:** can 200 columns be summed up in 3?
- **Anomaly detection:** which of these payments looks like none of the others?

There is no answer sheet, so judging the result is harder.

## Self-supervised learning: the data is its own answer

Hide a part of the data and let the model guess it. Cover a word in a sentence, or the next word. The answer is already there, so no person has to label anything. This is how large language models learn from trillions of words.

## Reinforcement learning: rewards

An **agent** acts, sees what happens, and receives a reward or a penalty. Nobody tells it the right move. It has to find out by trying. This suits games, robots and, more recently, teaching language models to reason.

@diagram kinds-of-learning | What each kind learns from

## In between

- **Semi-supervised:** few labels, many examples without. Common in medicine, where a label costs a doctor’s time.
- **Transfer learning:** take a model trained on one task and adapt it to another. This is why you rarely start from zero.
- **Online learning:** the model is updated with every new example, instead of once.

## A quick guide

| You have | You want | Kind |
|---|---|---|
| 5,000 flats with prices | the price of a new one | Supervised, regression |
| Photos labelled “healthy” or “ill” | a label for a new photo | Supervised, classification |
| Purchase histories, no labels | groups of similar customers | Unsupervised, clustering |
| All of Wikipedia | a model that knows language | Self-supervised |
| A simulator of a warehouse robot | a robot that finds its way | Reinforcement |

?? A shop has a list of customers who cancelled and customers who stayed. It wants to know who will cancel next. What is this?
+ Classification
- Clustering
- Regression
>> There are known answers (cancelled or stayed) and they are categories, so it is supervised classification.

?? A language model learns to guess the next word of a text. Where do the labels come from?
- People write them
- There are none, so it is reinforcement learning
+ From the text itself
>> The next word is already in the text. That is why this is called self-supervised, and why it can use so much data.

@src scikit-learn: Choosing the right estimator | https://scikit-learn.org/stable/machine_learning_map.html
@src Stanford CS229: Machine Learning | https://cs229.stanford.edu/
@src An Introduction to Statistical Learning, chapter 2 | https://www.statlearning.com/

=== ml-lifecycle | How an AI project goes | 1 | kinds-of-learning

In courses, projects start with a clean table and end with a score. In real life, both the beginning and the end are where most of the work is.

## The six steps

@diagram project-loop | A project is a circle, not a line

1. **Understand the problem.** What decision will change because of this model? Who uses the answer? What does each kind of mistake cost?
2. **Get the data.** Where is it? May you use it? Is it the same data you will have when the model is running?
3. **Explore and prepare.** Look at it. Fix, join, clean. This often takes more time than everything else together.
4. **Build models.** Start with the simplest thing that could work.
5. **Evaluate.** Compare with a baseline, on data the model has never seen. Look at the mistakes one by one.
6. **Put it to work and watch it.** The world changes, and the model doesn’t notice. Then the circle starts again.

An older, still popular description of the same circle is called **CRISP-DM**.

## Start with a baseline

A **baseline** is the simplest possible answer: always predict the average, or last week’s value, or the most common class. If 95% of customers stay, a “model” that always says “stays” is right 95% of the time and completely useless. Without the baseline you might have been proud of 94%.

```py run A baseline that looks good and is useless
import numpy as np

rng = np.random.default_rng(0)
cancelled = rng.random(1000) < 0.05          # 5% of customers cancel

always_stays = np.zeros(1000, dtype=bool)    # the laziest model of all
accuracy = (always_stays == cancelled).mean()
found = (always_stays & cancelled).sum()

print(f"Right for {accuracy:.0%} of customers")
print(f"Found {found} of {cancelled.sum()} customers who cancel")
```

## Do you need machine learning at all?

Ask these questions before you start:

- Would a simple rule do? “Flag orders over 5,000 euros” costs nothing to run and everybody understands it.
- Is there enough data, with answers?
- Can you live with some wrong answers?
- Will somebody act on the result? A perfect forecast that nobody uses is worth nothing.

## Why projects fail

It is rarely the algorithm. More often:

- Nobody agreed what success means.
- The data used in training is not available later, when the prediction is needed. This is a kind of **leakage**, and it has [its own lesson](#validation).
- The model works, but doesn’t fit into the way people work.
- Nobody watches it after launch, and it slowly gets worse.

!!! Decide how you will measure success, and build the baseline, before you train the first model.

?? You have a new project. What do you build first?
- The largest neural network you can afford
+ A simple baseline, and a way to measure success
- A dashboard
>> The baseline tells you whether anything you build later is worth its cost. The measure tells you when you are done.

@src Google: Rules of Machine Learning | https://developers.google.com/machine-learning/guides/rules-of-ml
@src Full Stack Deep Learning 2022: when to use ML | https://fullstackdeeplearning.com/course/2022/lecture-1-course-vision-and-when-to-use-ml/
@src Google: Problem framing | https://developers.google.com/machine-learning/problem-framing

=== jobs-in-ai | Who does what in AI | 1

Job titles mean different things in different companies. These descriptions tell you what the work feels like, and which part of the course matters most for it.

## The jobs

| Job | A normal week | Most important here |
|---|---|---|
| **Data analyst** | Questions from colleagues, SQL, dashboards, explaining numbers | [Python](#python-basics), [data](#sql), [statistics](#describe-data) |
| **Data scientist** | Experiments, models, statistics, and convincing people | [statistics](#hypothesis-tests), [machine learning](#linear-regression) |
| **Data engineer** | Pipelines that deliver clean data every morning | [data at scale](#big-data), [pipelines](#orchestration) |
| **Machine learning engineer** | Turning models into reliable services | [machine learning](#linear-regression), [running models](#serving-models) |
| **AI engineer** | Products built on language models: search, assistants, agents | [building with LLMs](#llm-api), [agents](#what-is-an-agent) |
| **Research scientist** | Reading papers, new methods, many failed experiments | [deep learning](#neurons), [transformers](#self-attention), [reading papers](#read-a-paper) |
| **Analytics or product manager for AI** | Deciding what is worth building, and what risk is acceptable | [the project](#ml-lifecycle), [responsible AI](#fairness) |

## What they share

- **Asking what the question really is.** “Predict churn” may mean “tell me whom to call on Monday”.
- **Doubt.** A result that looks too good usually is. Look for the mistake before you celebrate.
- **Writing and speaking clearly.** A result that nobody understands changes nothing.

## Do I need a degree?

Research jobs often ask for a doctorate. Most others don’t need one, though employers differ. What convinces people is work they can look at: two or three finished [projects](#projects-first) with a clear description of the problem, the data, the mistakes and the result.

?? A team wants a chat assistant that answers questions about its handbook, using an existing model. Which job fits best?
- Research scientist
+ AI engineer
- Data analyst
>> Building products on top of existing models, with search and evaluation around them, is what most companies call AI engineering.

@src Berkeley: What is data science? | https://ischoolonline.berkeley.edu/data-science/what-is-data-science/
@src Made With ML | https://madewithml.com/
