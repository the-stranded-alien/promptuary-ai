%% Start here | | amber | How the course works, and where to begin.

=== welcome | Learn AI from the beginning | 0

<div>
<p class="lead">A free course on AI and data science. It starts with what a model is and your first line of Python. It ends with agents, running models for real users, and doing it responsibly.</p>
<div class="actions"><a class="button main" id="continue" href="#what-is-ai">Start with lesson 1</a><a class="button" href="#paths">Choose a path</a><a class="button" href="#map">See every lesson</a></div>
</div>

## Pick a goal

The whole course takes months, and nobody needs all of it. A path is a short list that leads to one goal.

@generate pathcards

## What you will find

@generate parts

## How a lesson works

- **Plain words first.** Each lesson starts with the idea, then shows the formula or the code.
- **Things to move.** Step through drawings, and pull the sliders of charts.
- **Code that was run.** Every example marked “Output” printed exactly that when this course was built.
- **A question or two at the end,** so you notice what did not stick.
- **Sources.** Each lesson links to the course, book or paper to read next.

You need no account, and nothing you do here leaves your browser. Your progress is saved on this device only. You can back it up in Settings.

## Do I need maths?

For the first third of the course, school maths is enough. The module on maths explains vectors, derivatives and probability from the start, with pictures. Read it when a lesson says so, or skip it and come back.

## Do I need a strong computer?

No. Nearly every example runs in seconds on a normal laptop without a graphics card. For larger models, the lessons say what you need and where to rent it.

=== paths | Choose a path | 0

The whole course takes months. You don’t need all of it. Pick the goal that is closest to yours and follow the list from top to bottom.

A tick appears next to each lesson you have finished. The lists skip things on purpose: come back for them later.

@generate paths

=== map | Every lesson | 0

All modules in order, with the level of every lesson.

@generate map

=== set-up | Set up your computer | 0

You can read everything without installing anything. To run and change the examples, you need Python and a few libraries.

## The quickest way: a notebook in the browser

[Google Colab](https://colab.research.google.com/) and [Kaggle Notebooks](https://www.kaggle.com/code) give you Python in a web page, with most libraries of this course installed and some free time on a graphics card. You need an account with them, and your code runs on their computers. Paste an example into a cell and press Shift+Enter.

## On your own computer

Install [uv](https://docs.astral.sh/uv/), a tool that manages Python and libraries. Then make a folder for your experiments:

```sh macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
uv init ai-course && cd ai-course
uv add numpy pandas scipy scikit-learn matplotlib statsmodels duckdb jupyterlab
uv run jupyter lab
```

On Windows, install uv with `winget install astral-sh.uv` and use the same commands from the second line on.

The last command opens JupyterLab in your browser. Make a new notebook, paste an example, press Shift+Enter.

For the deep learning modules, add PyTorch and Gymnasium. The download is large.

```sh Add the deep learning libraries
uv add torch torchvision gymnasium transformers
```

## Check that it works

```py run Your first check
import sys, numpy, pandas, sklearn

print("Python", sys.version.split()[0])
for library in (numpy, pandas, sklearn):
    print(library.__name__, library.__version__)
```

These are the versions the examples of this course were run with. Newer ones are usually fine. Your numbers may differ slightly in the last digits, because computers add in different orders.

## Do I need a graphics card?

| You want to | What you need |
|---|---|
| Learn data science and classical machine learning | Any laptop |
| Train small neural networks | Any laptop, a little patience |
| Fine-tune an image or language model | A graphics card with 8 to 24 GB of memory, your own or rented by the hour |
| Run a small language model at home | 8 GB of memory or more, with a tool such as [Ollama](https://ollama.com/) |
| Train a large language model | Thousands of graphics cards. Nobody does this at home |

Apple computers with an M chip can use their built-in graphics part for PyTorch: the device is called `mps`.

## When something goes wrong

- **“No module named …”** The library is missing in this environment. Run `uv add` with its name.
- **The notebook gives strange results.** Cells were run out of order. Choose *Restart and run all*.
- **An error you don’t understand.** Read the *last* line first. It says what went wrong. The lines above say where.

=== how-to-learn | How to use this course | 0

Reading feels like learning, but doing is what sticks. A few habits make a big difference.

## Four habits

1. **Guess before you look.** Cover the output of an example and say what it will print. A wrong guess teaches you more than a right one.
2. **Change one thing.** Copy the code, change a number, and run it again. What broke? What didn’t?
3. **Explain it.** Write three sentences about the lesson as if for a friend. The place where you get stuck is the place to read again.
4. **Come back.** Look at a topic again after a day, a week and a month. The [practice quiz](#practice) and the [flashcards](#flashcards) are made for this.

## Build something early

After the module on machine learning you know enough for a small [project](#projects-first). Don’t wait until you “know everything”. A small finished project with real, messy data teaches things no course can.

## How to read formulas

Formulas are short sentences. These signs come up again and again:

| Sign | Read it as |
|---|---|
| $x$, $\mathbf{x}$, $X$ | one number, a list of numbers (vector), a table of numbers (matrix) |
| $x_i$ | item number $i$ of the list $\mathbf{x}$ |
| $\sum_{i=1}^{n} x_i$ | add up all $x_i$, from the first to number $n$ |
| $\hat{y}$ | “y hat”: the model’s guess for $y$ |
| $\theta$, $w$ | the numbers inside the model, which training changes |
| $L(\theta)$ | the loss: how wrong the model is with these numbers |
| $\nabla_\theta L$ | the direction in which the loss grows fastest |
| $P(A \mid B)$ | how likely A is, when you already know B |
| $\mathbb{E}[X]$ | the average you would get in the long run |
| $\arg\max_x f(x)$ | the $x$ that makes $f(x)$ largest |

## About AI helpers

A chat assistant is a patient tutor. Ask it to explain a line, to quiz you, or to find your mistake. Two warnings. If it writes all the code, you learn little. And it can be wrong with full confidence, so check facts against the sources of the lesson.
