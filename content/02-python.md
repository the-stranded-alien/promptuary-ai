%% Python for data | Foundations | teal | The language of AI, from variables to tables and charts. Enough to read and change every example of this course.

=== python-basics | Python in one lesson | 1

Python is the language of AI because it reads almost like English and has a library for everything. This lesson covers the parts you will meet in every example.

## Values and names

```py run Numbers, text, true and false
price = 12.5            # a number with a decimal point: float
copies = 3              # a whole number: int
title = "Dune"          # text: str
in_stock = copies > 0   # True or False: bool

total = price * copies
print(f"{copies} copies of {title} cost {total:.2f} euros. In stock: {in_stock}")
```

An `=` gives a name to a value. The `f` before the quote lets you put values into text, and `:.2f` means two decimals.

## Collections

```py run Lists, dictionaries, tuples and sets
prices = [12.5, 8.0, 15.0]                 # a list: in order, can change
prices.append(9.5)
print(prices[0], prices[-1], prices[1:3])  # first, last, a slice

book = {"title": "Dune", "year": 1965}     # a dictionary: look up by name
book["pages"] = 612
print(book["title"], book.get("author", "unknown"))

point = (3, 4)                             # a tuple: cannot change
x, y = point                               # take it apart
print(x + y, {"a", "b", "a"} == {"a", "b"})  # a set has no duplicates
```

Counting starts at **0**. A slice `[1:3]` includes position 1 and stops *before* 3.

## Decisions and loops

```py run If, for, while
stock = {"Dune": 3, "Emma": 0, "Ulysses": 1}

for title, copies in stock.items():
    if copies == 0:
        print(title, "is sold out")
    elif copies == 1:
        print(title, "has one copy left")
    else:
        print(title, "is available")

n, steps = 27, 0
while n != 1:                                  # repeat until something is true
    n = n // 2 if n % 2 == 0 else 3 * n + 1
    steps += 1
print("Reached 1 after", steps, "steps")
```

The **indentation** (four spaces) is part of the language. It says which lines belong together.

## Comprehensions

A short way to make a list from another one. You will see it everywhere.

```py run Lists in one line
words = ["model", "data", "loss", "gradient"]
print([w.upper() for w in words if len(w) > 4])
print({w: len(w) for w in words})
print(sum(len(w) for w in words))
```

## Common mistakes

- **`=` and `==`.** One gives a name, two compare.
- **Two names for one list.** After `b = a`, both names mean the *same* list. Use `b = a.copy()` for a second one.
- **Changing a list while looping over it.** Make a new list instead.

?? What is `[10, 20, 30, 40][1:3]`?
- `[10, 20, 30]`
+ `[20, 30]`
- `[20, 30, 40]`
>> Position 1 is the second item, and the slice stops before position 3.

@src The official Python tutorial | https://docs.python.org/3/tutorial/
@src Think Python, 3rd edition, free online | https://allendowney.github.io/ThinkPython/
@src Kaggle Learn: Python | https://www.kaggle.com/learn/python

=== python-functions | Functions, classes and files | 1 | python-basics

Functions give a piece of work a name. Classes keep data and the functions that use it together. Every library in this course is made of these two.

## Functions

```py run A function with a default value and type hints
def discount(price: float, percent: float = 10) -> float:
    """Return the price after a discount."""
    if not 0 <= percent <= 100:
        raise ValueError(f"percent must be between 0 and 100, not {percent}")
    return price * (1 - percent / 100)

print(discount(50), discount(50, percent=20))

try:
    discount(50, 120)
except ValueError as problem:
    print("Error:", problem)
```

The hints (`: float`) are for people and editors. Python itself doesn’t check them.

A function can also be a value. A `lambda` is a tiny function without a name:

```py run Functions as values
books = [("Dune", 612), ("Emma", 474), ("Ulysses", 730)]
print(sorted(books, key=lambda book: book[1])[0])
print(max(books, key=lambda book: book[1]))
```

## Classes

A class describes a kind of thing. In machine learning, a model is nearly always an object with a `fit` and a `predict` method. Here is the smallest one that makes sense:

```py run A model that always predicts the average
class MeanModel:
    def fit(self, y):
        self.mean_ = sum(y) / len(y)   # what it learned
        return self

    def predict(self, how_many):
        return [self.mean_] * how_many

model = MeanModel().fit([10, 12, 17])
print(model.mean_, model.predict(2))
```

`self` is the object itself. The final underscore in `mean_` is a habit of scikit-learn: it marks things that were learned from data.

When a class mostly holds data, a **dataclass** saves typing:

```py run A dataclass
from dataclasses import dataclass

@dataclass
class Settings:
    learning_rate: float = 0.01
    epochs: int = 10

print(Settings(epochs=3))
```

## Files and other formats

```py run Write and read JSON
import json
from pathlib import Path

Path("run.json").write_text(json.dumps({"loss": 0.31, "epochs": 3}))
saved = json.loads(Path("run.json").read_text())
print(saved["loss"], type(saved))
```

Use `with open(...) as file:` when you read line by line. It closes the file even if something fails.

## Generators, for data that doesn’t fit

A function with `yield` hands out one item at a time. Data loaders for training work like this, because a training set can be larger than your memory.

```py run One batch at a time
def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]

for batch in batches(list(range(7)), 3):
    print(batch)
```

?? In scikit-learn, what does the underscore at the end of `coef_` tell you?
- The value is private
+ It was learned from data by `fit`
- It is a constant
>> Settings you choose have no underscore. Learned values do.

@src Python: Defining functions | https://docs.python.org/3/tutorial/controlflow.html#defining-functions
@src Python: Classes | https://docs.python.org/3/tutorial/classes.html
@src scikit-learn: Developing estimators | https://scikit-learn.org/stable/developers/develop.html

=== numpy | NumPy: fast numbers | 1 | python-basics

NumPy stores numbers in tight blocks of memory and works on whole blocks at once. Almost everything else in this course, including PyTorch, copies its way of thinking.

## Arrays

```py run Making arrays
import numpy as np

a = np.array([[1, 2, 3], [4, 5, 6]])
print(a.shape, a.dtype)          # 2 rows, 3 columns
print(np.zeros((2, 2)))
print(np.arange(0, 1, 0.25), np.linspace(0, 1, 3))
```

The **shape** is the first thing to look at when something goes wrong. Many bugs in deep learning are shape bugs.

## No loops

Work on the whole array at once. This is shorter, and usually many times faster, because the loop runs in compiled code.

```py run A loop and an array say the same thing
import numpy as np

prices = np.array([12.5, 8.0, 15.0, 9.5])
copies = np.array([3, 0, 1, 2])

slow = sum(p * c for p, c in zip(prices, copies))
fast = prices @ copies            # @ multiplies and adds up
print(slow, fast)
print(prices * 1.07)              # every price plus 7%
print(prices[copies > 0])         # only what is in stock
```

`copies > 0` makes an array of true and false. Used as an index, it keeps the true ones.

## Axis

`axis` says which direction disappears. `axis=0` goes down the rows and leaves one result per column.

```py run Which way to add
import numpy as np

sales = np.array([[5, 1, 0],
                  [2, 4, 3]])      # 2 shops, 3 days
print("per day ", sales.sum(axis=0))
print("per shop", sales.sum(axis=1))
print("all     ", sales.sum())
```

## Broadcasting

When shapes differ, NumPy stretches dimensions of size 1 to fit. It compares shapes from the **right**: each pair must be equal, or one of them 1.

@diagram broadcasting | How (3, 1) and (4,) become (3, 4)

```py run Take the average away from each column
import numpy as np

x = np.array([[1.0, 200.0], [3.0, 400.0], [5.0, 600.0]])   # shape (3, 2)
centred = x - x.mean(axis=0)                               # minus shape (2,)
print(centred)
print((np.arange(3).reshape(3, 1) * np.arange(4)))         # (3, 1) and (4,)
```

It is powerful, and it hides mistakes. If `y` has shape `(100,)` and `prediction` has shape `(100, 1)`, their difference has shape `(100, 100)` and no error appears.

```py run The classic silent mistake
import numpy as np

y = np.array([1.0, 2.0, 3.0])
prediction = np.array([[1.0], [2.0], [3.0]])
print("wrong shape:", (y - prediction).shape, "error:", ((y - prediction) ** 2).mean())
print("right shape:", (y - prediction[:, 0]).shape, "error:", ((y - prediction[:, 0]) ** 2).mean())
```

## Random numbers you can repeat

Always make a generator with a **seed**. The same seed gives the same numbers, so others can repeat your work.

```py run A seed
import numpy as np
rng = np.random.default_rng(seed=42)
print(rng.normal(size=3).round(3), rng.integers(1, 7, size=5))
```

!!! Check `.shape` first. If two arrays don’t have the shape you expect, nothing after that line can be trusted.

?? Shapes `(5, 1)` and `(3,)` are added. What is the shape of the result?
- An error
- `(5,)`
+ `(5, 3)`
>> From the right: 1 and 3 give 3, then 5 and nothing gives 5. Both arrays are stretched.

?? `x` has the shape (100, 4): 100 flowers, 4 measurements. Which gives the average of each measurement?
+ `x.mean(axis=0)`
- `x.mean(axis=1)`
- `x.mean()`
>> `axis=0` removes the 100 rows, and one average for each of the 4 columns stays.

@src NumPy: the absolute basics for beginners | https://numpy.org/doc/stable/user/absolute_beginners.html
@src NumPy: Broadcasting | https://numpy.org/doc/stable/user/basics.broadcasting.html
@src Stanford CS231n: Python and NumPy tutorial | https://cs231n.github.io/python-numpy-tutorial/

=== pandas | pandas: tables | 1 | numpy

pandas gives you a table with named columns, called a DataFrame. It is where most data work begins.

## Make one, look at it

```py run First look at a table
import pandas as pd

orders = pd.DataFrame({
    "customer": ["Ana", "Ben", "Ana", "Cleo", "Ben"],
    "book": ["Dune", "Emma", "Ulysses", "Dune", "Dune"],
    "price": [12.5, 8.0, 15.0, 12.5, None],
    "day": pd.to_datetime(["2026-03-02", "2026-03-02", "2026-03-05", "2026-03-09", "2026-03-10"]),
})
print(orders.head(3))
print(orders.dtypes)
print("missing prices:", orders["price"].isna().sum())
```

Real data comes from files: `pd.read_csv("orders.csv")`, `pd.read_excel(...)`, `pd.read_parquet(...)`. Then always look at `head()`, `info()` and `describe()` before anything else.

## Choose rows and columns

```py run loc, iloc and conditions
import pandas as pd

books = pd.DataFrame({"title": ["Dune", "Emma", "Ulysses"], "pages": [612, 474, 730], "price": [12.5, 8.0, 15.0]})
print(books["pages"].tolist())                               # one column
print(books.loc[books["pages"] > 500, ["title", "price"]])   # rows by a condition, columns by name
print(books.iloc[0, 1])                                      # by position
print(books.query("price < 13 and pages > 500")["title"].tolist())
```

Join conditions with `&` and `|`, and put each in brackets: `(a > 1) & (b < 5)`.

## New columns

```py run Add columns without a loop
import pandas as pd

books = pd.DataFrame({"title": ["Dune", "Emma", "Ulysses"], "pages": [612, 474, 730], "price": [12.5, 8.0, 15.0]})
books = books.assign(
    cents_per_page=lambda t: (t["price"] / t["pages"] * 100).round(2),
    size=lambda t: pd.cut(t["pages"], [0, 500, 700, 9999], labels=["short", "medium", "long"]),
)
print(books.sort_values("cents_per_page"))
```

## Missing values

`NaN` means “no value here”. Most calculations skip it silently, which may or may not be what you want.

- `df.dropna(subset=["price"])` removes the rows without a price.
- `df["price"].fillna(df["price"].median())` fills the gaps.

Which one is right depends on *why* the value is missing. The lesson on [cleaning data](#cleaning) goes into that.

!!! Look before you compute. `head()`, `info()`, `describe()`, and the number of missing values take one minute and save hours.

?? Why does `df[df.price > 5 & df.pages < 300]` go wrong?
- `&` doesn’t exist in Python
+ `&` is worked out before `>`, so each condition needs brackets
- You have to write `and`
>> Write `df[(df.price > 5) & (df.pages < 300)]`. The word `and` works on single values, not on columns.

@src pandas: Getting started | https://pandas.pydata.org/docs/getting_started/index.html
@src Python for Data Analysis, free online edition | https://wesmckinney.com/book/
@src Kaggle Learn: Pandas | https://www.kaggle.com/learn/pandas

=== pandas-groups | Group, join and reshape | 1 | pandas

Most questions about data have the form “how much X for each Y?”. That is a group. The other half need two tables put together. That is a join.

## Split, apply, combine

@diagram group-by | What groupby does

```py run One line for each customer
import pandas as pd

orders = pd.DataFrame({
    "customer": ["Ana", "Ben", "Ana", "Cleo", "Ben"],
    "genre": ["scifi", "classic", "classic", "scifi", "scifi"],
    "price": [12.5, 8.0, 15.0, 12.5, 11.0],
})
print(orders.groupby("customer")["price"].agg(["count", "sum", "mean"]))
print(orders.groupby("genre", as_index=False).agg(orders=("price", "size"), income=("price", "sum")))
```

`transform` gives a result for every row instead of one for each group. That is handy for comparing a row with its group:

```py run Compare each order with the customer’s average
import pandas as pd

orders = pd.DataFrame({"customer": ["Ana", "Ben", "Ana", "Ben"], "price": [12.5, 8.0, 15.0, 11.0]})
orders["above_usual"] = orders["price"] - orders.groupby("customer")["price"].transform("mean")
print(orders)
```

## Join two tables

```py run Four kinds of join
import pandas as pd

orders = pd.DataFrame({"customer_id": [1, 2, 2, 9], "price": [12.5, 8.0, 11.0, 5.0]})
people = pd.DataFrame({"customer_id": [1, 2, 3], "city": ["Pune", "Delhi", "Oslo"]})

for how in ("inner", "left", "outer"):
    print(how, len(orders.merge(people, on="customer_id", how=how)))

checked = orders.merge(people, on="customer_id", how="left", validate="many_to_one", indicator=True)
print(checked)
```

| Join | Keeps |
|---|---|
| inner | only keys that are in both tables |
| left | every row of the left table |
| right | every row of the right table |
| outer | everything |

**Count your rows before and after a join.** If a key appears twice on the right, every matching row on the left is doubled, and all your sums are wrong. `validate=` makes pandas stop when that happens.

## Long and wide

```py run From wide to long and back
import pandas as pd

wide = pd.DataFrame({"shop": ["A", "B"], "jan": [10, 7], "feb": [12, 9]})
long = wide.melt(id_vars="shop", var_name="month", value_name="sales")
print(long)
print(long.pivot(index="shop", columns="month", values="sales"))
```

Charts and models usually want the **long** form: one row for each observation, one column for each variable. People like to read the wide form.

## Dates

With a date column, `df.set_index("day").resample("W")["price"].sum()` gives weekly sums, and `.rolling(7).mean()` gives a moving average. More in [time series](#time-series).

?? After a left join, the table has more rows than before. Why?
- That can’t happen with a left join
+ A key appears more than once in the right table
- There are missing values on the left
>> Each match makes a row. Two matches on the right turn one row into two. Check with `validate="many_to_one"`.

@src pandas: Group by | https://pandas.pydata.org/docs/user_guide/groupby.html
@src pandas: Merge, join and concatenate | https://pandas.pydata.org/docs/user_guide/merging.html
@src Hadley Wickham: Tidy data | https://vita.had.co.nz/papers/tidy-data.pdf

=== plotting | Charts with Python | 1 | pandas

A chart shows in a second what a table hides. This lesson is about making them. [Telling a story with them](#storytelling) comes later.

## The same numbers, four pictures

In 1973, Francis Anscombe made four small data sets with almost the same average, spread and correlation. Drawn, they look completely different.

```py run Four data sets that look the same in numbers
import numpy as np

x = np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5])
x4 = np.array([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8])
y = {
    "I": (x, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II": (x, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": (x, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV": (x4, [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
}
for name, (a, b) in y.items():
    print(f"{name:>3}  mean {np.mean(b):.2f}  spread {np.std(b, ddof=1):.2f}  correlation {np.corrcoef(a, b)[0, 1]:.2f}")
```

@chart anscombe | Anscombe’s four data sets

## Which chart?

| Question | Chart |
|---|---|
| How are values spread out? | Histogram, or box plot to compare groups |
| How do two numbers relate? | Scatter plot |
| How does it change over time? | Line |
| Which category is largest? | Bars, sorted |
| How do many pairs of columns relate? | Heatmap of correlations |
| What share of the whole? | Bars again. Pie charts are hard to compare |

## Matplotlib in ten lines

```py A chart ready for a report
import matplotlib.pyplot as plt

days, sales = [1, 2, 3, 4, 5], [12, 15, 11, 18, 21]

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(days, sales, marker="o")
ax.set(title="Sales rose after the new price", xlabel="Day", ylabel="Books sold", ylim=(0, None))
ax.spines[["top", "right"]].set_visible(False)
fig.savefig("sales.png", dpi=200, bbox_inches="tight")
```

A `fig` is the page, an `ax` is one chart on it. Use this form rather than the shorter `plt.plot(...)`: it keeps working when you add a second chart.

**Seaborn** sits on top of Matplotlib and draws statistical charts straight from a DataFrame: `sns.scatterplot(data=df, x="age", y="price", hue="city")`. **Plotly** and **Altair** make charts you can hover over.

## Rules that always help

- Give every axis a name and a unit.
- Start **bars** at zero. The length is the message. Lines may start elsewhere, if you say so.
- Use colour for one thing only, and don’t rely on red against green. About one man in twelve has trouble telling them apart.
- With many points, make them see-through (`alpha=0.2`) or use a two-dimensional histogram.

?? You want to compare the sales of eight shops. Which chart?
- A pie chart
+ Sorted bars, starting at zero
- A line
>> People compare lengths well and angles badly. A line would suggest an order between shops that doesn’t exist.

@src Matplotlib: Quick start guide | https://matplotlib.org/stable/users/explain/quick_start.html
@src Seaborn: An introduction | https://seaborn.pydata.org/tutorial/introduction.html
@src Claus Wilke: Fundamentals of Data Visualization | https://clauswilke.com/dataviz/

=== good-code | Notebooks, Git and code that lasts | 2 | python-functions

A notebook is perfect for trying things. It is a poor home for code that others depend on. This lesson is about moving from one to the other.

## Notebooks: good servants

They mix code, charts and notes, and keep results in memory while you explore. Their weak spot is **hidden state**: cells can be run in any order, so what you see may not be what the code does.

- *Restart and run all* before you share, or trust, a notebook.
- Move functions you use twice into a `.py` file and import them.
- One notebook, one question. Start it with a sentence that says which.

## A project folder

```text A simple, common layout
my-project/
├── README.md          what it is, how to run it
├── pyproject.toml     the libraries and their versions
├── data/              never in Git; say in the README where it comes from
├── notebooks/         experiments
├── src/my_project/    code that is imported
└── tests/
```

**Write down your versions.** With uv, `uv add pandas` records it and `uv.lock` pins every library exactly. A colleague runs `uv sync` and gets the same environment. “It worked on my computer” is nearly always a version problem.

## Git in six commands

```sh The daily routine
git switch -c try-new-features     # a branch for your experiment
git status                         # what has changed?
git diff                           # what exactly?
git add src/features.py
git commit -m "Add the number of days since the last order"
git push -u origin try-new-features
```

Don’t commit data, passwords or API keys. Put them in `.gitignore` **before** the first commit. A key that was committed once is in the history forever: replace it.

## Tests for data code

You can’t test that a model is right. You can test the code around it.

```py run Small tests catch big mistakes
import pandas as pd

def days_since_last_order(orders: pd.DataFrame, today: str) -> pd.Series:
    last = orders.groupby("customer")["day"].max()
    return (pd.Timestamp(today) - last).dt.days

def test_uses_the_latest_order():
    orders = pd.DataFrame({"customer": ["Ana", "Ana"], "day": pd.to_datetime(["2026-03-01", "2026-03-09"])})
    assert days_since_last_order(orders, "2026-03-10")["Ana"] == 1

def test_empty_table_gives_empty_result():
    empty = pd.DataFrame({"customer": pd.Series(dtype=str), "day": pd.Series(dtype="datetime64[ns]")})
    assert len(days_since_last_order(empty, "2026-03-10")) == 0

test_uses_the_latest_order(); test_empty_table_gives_empty_result()
print("2 passed")
```

In a project, `pytest` finds and runs all functions called `test_…`. Also test your data: no negative prices, no unknown countries, no dates in the future.

## Make results repeatable

1. Set the seed of every random generator.
2. Save the settings and the version of the data with each result.
3. Keep the steps in code, never in “then I changed the file by hand”.

?? A colleague’s notebook shows a great result, but you get an error when you run it from top to bottom. What probably happened?
- Your Python is broken
+ Cells were run in another order, or one was deleted after it ran
- The data is too large
>> The notebook showed a state that the code no longer produces. *Restart and run all* finds this in a minute.

@src The Good Research Code Handbook | https://goodresearch.dev/
@src Pro Git, free online | https://git-scm.com/book/en/v2
@src The Turing Way: reproducible research | https://book.the-turing-way.org/
@src uv documentation | https://docs.astral.sh/uv/
