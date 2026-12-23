%% Working with data | Data and machine learning | amber | SQL, cleaning, exploring, features, storytelling, and data too large for one computer.

=== data-sources | Where data comes from | 1

Before any model, somebody decided what to measure, how, and for whom. Those decisions limit everything that follows.

## Kinds of data

| Kind | Examples | Usual tools |
|---|---|---|
| **Tables** | orders, sensors, surveys | SQL, pandas |
| **Text** | mails, reviews, contracts | [language processing](#text-as-numbers) |
| **Images, video** | X-rays, traffic cameras | [vision](#convolution) |
| **Sound** | calls, machines | [speech](#speech) |
| **Time series** | prices, temperature | [time series](#time-series) |
| **Graphs** | friends, molecules, roads | [graph networks](#graphs) |

In a table, a column is a **number** (continuous or counted), a **category** without order (city), a category with order (small, medium, large), a date, or free text. The kind decides what you may do with it. An average postcode has no meaning.

## Where to get it

- **Your own systems:** databases, logs. Closest to the problem, and often the messiest.
- **APIs:** ask a service for data, politely and within its limits.
- **Open data:** [Kaggle](https://www.kaggle.com/datasets), [Hugging Face](https://huggingface.co/datasets), the [UCI repository](https://archive.ics.uci.edu/), [OpenML](https://www.openml.org/), and the open data sites of cities and countries.
- **Web pages:** allowed only sometimes. Read the terms and `robots.txt`, and think about the law and the people in the data.
- **Labels made by people:** see below.
- **Synthetic data:** made by a simulation or a model. Good for tests and rare cases. It repeats the mistakes of whatever made it.

## Labels are measurements too

If two people label the same photo, do they agree? Measure it. **Cohen’s kappa** compares their agreement with what luck alone would give: 0 means luck, 1 means perfect.

```py run Two people, 90% agreement, and yet
from sklearn.metrics import cohen_kappa_score
a = ["ok"] * 90 + ["bad"] * 5 + ["ok"] * 5
b = ["ok"] * 90 + ["ok"] * 5 + ["bad"] * 5
print("agree on", sum(x == y for x, y in zip(a, b)), "of 100, kappa", round(cohen_kappa_score(a, b), 2))
```

They agree on 90 of 100, but never on a single bad case. If people can’t agree, no model can learn it. Write clearer instructions first.

## Ask these questions of every data set

1. Who collected it, when, and what for?
2. Who or what is **missing**?
3. What does one row stand for?
4. May I use it for this? Are there people in it?
5. Will the same data exist when the model is running?

A one-page answer to these is called a **datasheet**, and it saves the next person weeks.

?? A hospital trains a model on patients who were given an X-ray. Later it is used for everybody at the entrance. What is the problem?
+ The training data doesn’t look like the people it is used on
- X-rays are images, not tables
- There are too many patients
>> Doctors ordered an X-ray for a reason. The people without one are missing from the data.

@src Gebru and others: Datasheets for Datasets | https://arxiv.org/abs/1803.09010
@src Google: Data Cards Playbook | https://sites.research.google/datacardsplaybook/
@src Dataset Search | https://datasetsearch.research.google.com/

=== sql | SQL | 1

Most of the world’s business data sits in databases, and SQL is how you ask for it. You describe the result you want, and the database works out how to get it.

## One question, in the order the database reads it

```py run A complete question
import duckdb
db = duckdb.connect()
db.sql("""CREATE TABLE orders AS SELECT * FROM (VALUES
  (1, 'Ana', 'scifi', 12.5), (2, 'Ben', 'classic', 8.0), (3, 'Ana', 'classic', 15.0),
  (4, 'Cleo', 'scifi', 12.5), (5, 'Ben', 'scifi', 11.0), (6, 'Ana', 'scifi', 9.0)
) t(id, customer, genre, price)""")

print(db.sql("""
  SELECT customer, COUNT(*) AS orders, SUM(price) AS total
  FROM orders
  WHERE price > 8.5
  GROUP BY customer
  HAVING COUNT(*) >= 2
  ORDER BY total DESC
  LIMIT 10
"""))
```

You write `SELECT` first, but it is worked out late:

`FROM` → `WHERE` → `GROUP BY` → `HAVING` → `SELECT` → `ORDER BY` → `LIMIT`

That explains two common errors. `WHERE` can’t use a sum, because groups don’t exist yet: use `HAVING`. And in many databases, `WHERE` can’t use a name you gave in `SELECT`.

The examples use [DuckDB](https://duckdb.org/), a database that runs inside Python with no server. It can also read files directly: `SELECT * FROM 'orders.parquet'`.

## Joins

```py run Who has never ordered?
import duckdb
db = duckdb.connect()
db.sql("CREATE TABLE people AS SELECT * FROM (VALUES (1, 'Ana'), (2, 'Ben'), (3, 'Cleo')) t(id, name)")
db.sql("CREATE TABLE orders AS SELECT * FROM (VALUES (1, 12.5), (1, 15.0), (2, 8.0)) t(person_id, price)")
print(db.sql("""
  SELECT p.name, COUNT(o.price) AS orders, COALESCE(SUM(o.price), 0) AS total
  FROM people p LEFT JOIN orders o ON o.person_id = p.id
  GROUP BY p.name ORDER BY p.name
"""))
```

`COUNT(o.price)` counts only real values. `COUNT(*)` would say 1 for Cleo, because the left join keeps an empty row for them.

## NULL

`NULL` means “unknown”. Comparing anything with it gives “unknown” too, which counts as not true. Write `IS NULL`, never `= NULL`. And beware: `WHERE city <> 'Oslo'` silently drops everybody without a city.

## Build it in steps

```sql Name each step with WITH
WITH monthly AS (
  SELECT customer, DATE_TRUNC('month', day) AS month, SUM(price) AS total
  FROM orders
  GROUP BY customer, month
)
SELECT month, AVG(total) AS average_per_customer
FROM monthly
GROUP BY month
ORDER BY month;
```

!!! Never glue user input into SQL text. Pass it as a parameter: `db.execute("SELECT * FROM orders WHERE customer = ?", [name])`. Otherwise someone can type a command that deletes your table.

?? You want only customers with more than 5 orders. Where does the condition go?
- `WHERE COUNT(*) > 5`
+ `HAVING COUNT(*) > 5`
- `ORDER BY COUNT(*) > 5`
>> `WHERE` looks at single rows before they are grouped. `HAVING` looks at groups.

@src SQLBolt: interactive lessons | https://sqlbolt.com/
@src Mode: SQL tutorial | https://mode.com/sql-tutorial
@src DuckDB documentation | https://duckdb.org/docs/stable/

=== sql-windows | SQL window functions | 2 | sql

A group turns many rows into one. A **window** looks at many rows and keeps them all. That lets you ask for rankings, running totals, and “compared with last time”.

## The shape

`function() OVER (PARTITION BY … ORDER BY …)`

`PARTITION BY` says which rows belong together. `ORDER BY` puts them in order.

```py run Rank, previous value, running total
import duckdb
db = duckdb.connect()
db.sql("""CREATE TABLE sales AS SELECT * FROM (VALUES
  ('Oslo', 1, 10), ('Oslo', 2, 14), ('Oslo', 3, 9), ('Pune', 1, 20), ('Pune', 2, 18), ('Pune', 3, 25)
) t(shop, month, sold)""")
print(db.sql("""
  SELECT shop, month, sold,
         sold - LAG(sold) OVER (PARTITION BY shop ORDER BY month) AS change,
         SUM(sold)  OVER (PARTITION BY shop ORDER BY month)       AS so_far,
         RANK()     OVER (PARTITION BY shop ORDER BY sold DESC)   AS place
  FROM sales ORDER BY shop, month
"""))
```

## The one you will use most: the latest row of each

```py run Each customer’s latest order
import duckdb
db = duckdb.connect()
db.sql("""CREATE TABLE orders AS SELECT * FROM (VALUES
  ('Ana', DATE '2026-03-01', 'Dune'), ('Ana', DATE '2026-03-09', 'Emma'), ('Ben', DATE '2026-03-04', 'Ulysses')
) t(customer, day, book)""")
print(db.sql("""
  SELECT customer, day, book FROM (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY customer ORDER BY day DESC) AS n FROM orders
  ) WHERE n = 1 ORDER BY customer
"""))
```

| Function | On equal values 10, 10, 8 |
|---|---|
| `ROW_NUMBER()` | 1, 2, 3 |
| `RANK()` | 1, 1, 3 |
| `DENSE_RANK()` | 1, 1, 2 |

## A moving average

`AVG(sold) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)` is the average of the last seven **rows**. If days are missing, that isn’t the last seven days. Fill the gaps first.

For machine learning, end the window at `1 PRECEDING`. If today’s value is inside the feature that predicts today, you have [leakage](#validation).

## Why a query is slow

Put `EXPLAIN` before it and look for the step that touches the most rows. The usual cures: read fewer columns, filter early, and add an index on the columns you search by.

?? Two shops sold the same amount and share second place. The next one should be third, not fourth. Which function?
- `RANK()`
+ `DENSE_RANK()`
- `ROW_NUMBER()`
>> `DENSE_RANK` leaves no gap after a tie.

@src DuckDB: Window functions | https://duckdb.org/docs/stable/sql/functions/window_functions
@src PostgreSQL: Window functions tutorial | https://www.postgresql.org/docs/current/tutorial-window.html
@src Use The Index, Luke | https://use-the-index-luke.com/

=== cleaning | Clean data | 1 | pandas

Real data has typing errors, gaps, duplicates and three spellings of the same city. Cleaning is not the boring part before the work. It *is* much of the work.

## A messy table

```py run Clean it step by step
import pandas as pd

raw = pd.DataFrame({
    "City": [" oslo", "Oslo ", "OSLO", "Pune", None, "Pune"],
    "Price": ["12,5", "8.0", "8.0", "-3", "15", "15"],
    "Day": ["2026-03-01", "2026-03-02", "2026-03-02", "2026-02-30", "2026-03-05", "2026-03-06"],
})
clean = (raw.rename(columns=str.lower)
    .assign(city=lambda t: t.city.str.strip().str.title(),
            price=lambda t: pd.to_numeric(t.price.str.replace(",", "."), errors="coerce"),
            day=lambda t: pd.to_datetime(t.day, errors="coerce"))
    .drop_duplicates())
clean.loc[clean.price < 0, "price"] = None
print(clean)
print("missing:", clean.isna().sum().to_dict())
```

`errors="coerce"` turns what can’t be read into a missing value instead of stopping. Then **count** how many there are. If half a column disappears, your reading rule is wrong, not the data.

## Why is a value missing?

| Reason | Example | What to do |
|---|---|---|
| Pure chance | A sensor lost a packet | Dropping or filling is fine |
| It depends on something you know | Young people skip the income question | Fill it using the other columns |
| It depends on the value itself | People with high incomes skip it | No easy cure. Add a column “was missing”, and say so |
| It doesn’t apply | “Date of cancellation” for active customers | Not missing at all: this is information |

## Filling gaps

```py run Fill, and remember that you filled
import numpy as np
from sklearn.impute import KNNImputer, SimpleImputer
X = np.array([[1.0, 10], [2, 20], [3, np.nan], [4, 40], [5, 50]])
print(SimpleImputer(strategy="median", add_indicator=True).fit_transform(X)[2])
print(KNNImputer(n_neighbors=2).fit_transform(X)[2])
```

The first one fills with the median and adds a column that says “this was missing”. The second looks at the most similar rows. Learn the filling values from the **training data only**, or information leaks from the test set. [Pipelines](#pipelines) do that for you.

## Extreme values

An outlier can be a mistake (an age of 999), or the most interesting row in the table (a fraud). Find out before you delete.

- A common rule marks values more than 1.5 interquartile ranges outside the middle half. It’s a reason to look, not a reason to delete.
- Use robust measures: the median instead of the mean.
- A logarithm tames long tails such as prices and incomes.

## Keep the original

Never change the raw file. Write every step as code, so that you can repeat it next month and explain it to others. Then test the result: no negative prices, no duplicate IDs, dates within the right years.

?? 30% of the values in “date of last purchase” are missing. What do you check first?
- Fill in the median date
+ Whether these people have ever bought anything
- Delete those rows
>> Here “missing” probably means “never bought”. That is information, and deleting or filling it would destroy it.

@src pandas: Working with missing data | https://pandas.pydata.org/docs/user_guide/missing_data.html
@src scikit-learn: Imputation of missing values | https://scikit-learn.org/stable/modules/impute.html
@src Kaggle Learn: Data Cleaning | https://www.kaggle.com/learn/data-cleaning

=== eda | Explore data | 1 | cleaning, plotting

Exploratory data analysis means getting to know your data before you ask it for answers. It is detective work: look, wonder, look closer.

## A route that works

1. **Shape.** How many rows and columns? What does one row stand for?
2. **One column at a time.** Histogram for numbers, counts for categories. Strange peaks? Impossible values?
3. **The target.** How is the thing you want to predict spread out? Is one class rare?
4. **Pairs.** Each column against the target. Then columns against each other.
5. **Time and groups.** Does it look the same each month, in each country?
6. **Write down** what surprised you.

```py run A first look at 178 wines
import pandas as pd
from sklearn.datasets import load_diabetes, load_wine

wine = load_wine(as_frame=True).frame
print(wine.shape, "| classes:", wine.target.value_counts().sort_index().tolist())
print(wine[["alcohol", "color_intensity", "proline"]].describe().loc[["min", "50%", "max"]].round(1))
print(wine.corr()["target"].drop("target").sort_values(key=abs, ascending=False).head(3).round(2))
print(wine.groupby("target")["proline"].agg(["mean", "std"]).round(0))
```

`proline` is large for the first class and small for the others, so it will help a model a lot.

## What to look out for

- **Spikes** at round numbers, 0, −1 or 999: often codes for “unknown”.
- **A column that explains the target almost perfectly.** Usually a leak: something that was filled in *after* the result was known.
- **A sudden change over time.** A new form, a new sensor, a new definition.
- **Two groups in one.** A histogram with two humps often means two kinds of things.
- **Columns that say the same.** Weight in kilograms and in pounds.

## Look at the test set?

Split off your test data **before** you explore deeply. Every pattern you see influences the choices you make, and the test set must stay a surprise.

## Reading a correlation table

It shows only straight-line relations, only between pairs, and it’s disturbed by extremes. A value near zero doesn’t mean “no relation”. Draw the chart.

?? In a table of loans, the column “number of reminders sent” predicts almost perfectly who won’t pay back. What do you do?
- Celebrate and use it
+ Remove it. It is only known after the problem has started
- Scale it
>> When you decide about a new loan, no reminder has been sent yet. It’s a leak from the future.

@src Roger Peng: Exploratory Data Analysis with R, free online | https://bookdown.org/rdpeng/exdata/
@src Google: Good data analysis | https://developers.google.com/machine-learning/guides/good-data-analysis
@src Kaggle Learn: Data Visualization | https://www.kaggle.com/learn/data-visualization

=== features | Make good features | 2 | eda

A feature is a column that a model reads. For tables, good features help more than a clever algorithm. This is where knowledge of the subject turns into better predictions.

## Numbers

- **Scale them** so that all have a similar size. Needed for anything that uses distances or gradients: nearest neighbours, SVM, linear models with a penalty, neural networks. **Trees don’t need it.**
- **Logarithm** for long tails, such as income.
- **Ratios and differences:** price per square metre says more than price and size alone.

| Scaler | Formula | Use it |
|---|---|---|
| Standard | $(x - \text{mean}) / \text{sd}$ | the usual choice |
| Min-max | $(x - \min) / (\max - \min)$ | when the range must be 0 to 1 |
| Robust | $(x - \text{median}) / \text{IQR}$ | with outliers |

## Categories

```py run Three ways to turn cities into numbers
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

city = pd.DataFrame({"city": ["Oslo", "Pune", "Oslo", "Lima", "Pune", "Oslo"] * 20})
bought = pd.Series([1, 0, 1, 0, 1, 1] * 20)
print(OneHotEncoder(sparse_output=False).fit_transform(city)[:3])      # one column for each city
encoder = TargetEncoder(random_state=0).fit(city, bought)
print(dict(zip(encoder.categories_[0], encoder.encodings_[0].round(2).tolist())))
```

- **One-hot:** one column for each value. Fine for up to a few dozen.
- **Ordinal:** 1, 2, 3, for things with an order, and for trees.
- **Target encoding:** replace a city by the average result in that city. Strong for many values, and dangerous: it uses the answer. scikit-learn’s version computes it on other rows than the one it encodes.

## Dates and circles

A date hides many features: weekday, month, holiday, days since the last order. Hours are a circle: 23 and 0 are neighbours. Tell the model with sine and cosine:

```py run 23 o’clock is close to midnight
import numpy as np
hour = np.array([0, 12, 23])
circle = np.c_[np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]
print("0 to 23:", np.linalg.norm(circle[0] - circle[2]).round(2), "| 0 to 12:", np.linalg.norm(circle[0] - circle[1]).round(2))
```

## Combinations

A linear model can’t see that a balcony is worth more in a quiet street, unless you add the product `balcony × quiet`. Trees and neural networks find such **interactions** themselves.

## Fewer can be better

Useless columns add noise, cost, and more ways to break. To choose:

- **Filter:** drop columns that never change, or that are copies of others.
- **Built-in:** the [lasso](#regularisation) sets useless weights to zero.
- **Try it:** remove a feature and measure. [Permutation importance](#explain-models) does that quickly.

For images, sound and text, deep networks learn the features themselves. For tables, your own ideas still count.

!!! Ask of every feature: will I know this value at the moment of the prediction?

?? You use a decision tree. Do you need to scale the features?
- Yes, always
+ No. A tree only asks whether a value is above or below a limit
- Only the categories
>> Scaling keeps the order of the values, so the tree finds the same splits.

@src scikit-learn: Preprocessing data | https://scikit-learn.org/stable/modules/preprocessing.html
@src Kaggle Learn: Feature Engineering | https://www.kaggle.com/learn/feature-engineering
@src Feature Engineering and Selection, free online | https://bookdown.org/max/FES/

=== storytelling | Tell a story with data | 1 | plotting

Your analysis changes something only if somebody understands it and acts. That is a skill of its own, and it can be learned.

## Begin with the end

Before you open a chart tool, finish this sentence: *“After this, I want … to do … because …”* If you can’t, you are still exploring.

Then put the answer **first**. “We should drop free delivery below 20 euros: it costs 40,000 a month and doesn’t bring new customers.” People who agree can stop there. People who doubt will read on.

## One chart, one message

- **The title says the message.** Not “Sales by month” but “Sales fell after the price change in May”.
- **Grey out the rest.** Use one strong colour for what matters.
- **Label directly** on the line, instead of a legend that sends the eyes back and forth.
- **Remove** 3D effects, heavy grids, and decimals that nobody needs.
- **Give a comparison.** “5,400 orders” means nothing. “5,400, up from 4,100 last year” does.

@chart story-chart | The same numbers, twice

## Don’t mislead

- Cutting the axis of a bar chart makes small differences look huge.
- Two different y axes on one chart can show any relation you like.
- Choosing the start date chooses the trend.
- An average without its spread hides the uncertainty.

Ask yourself: would I be embarrassed if the reader saw the raw data?

## Numbers people can feel

“0.3% error rate” says little. “3 of 1,000 patients get the wrong result, about one a day” says a lot. Natural frequencies (3 of 1,000) are easier to understand than percentages of percentages.

## Talking to people who decide

1. The recommendation, in one sentence.
2. The two or three facts behind it.
3. How sure you are, and what could prove you wrong.
4. What it costs, and what happens if you do nothing.
5. The method: in the appendix, unless they ask.

?? Which title is best for a chart?
- Monthly churn rate, 2024 to 2026
- Churn analysis
+ Customers who call support twice are three times as likely to leave
>> It tells the reader what to see. The other two only say what is drawn.

@src Storytelling with Data | https://www.storytellingwithdata.com/
@src Claus Wilke: Fundamentals of Data Visualization | https://clauswilke.com/dataviz/
@src Google: Technical writing courses | https://developers.google.com/tech-writing

=== big-data | Data that doesn’t fit | 2 | sql

At some point, a table is larger than your memory. Often the answer isn’t a cluster of computers, but a better file format and a better tool.

## Try this first

1. **Read fewer columns and rows.** You rarely need all of them.
2. **Use Parquet instead of CSV.** It stores column by column, compressed, and keeps the types. A query that needs 2 of 100 columns reads only those 2.
3. **Use a tool that streams.** [DuckDB](https://duckdb.org/) and [Polars](https://pola.rs/) work through files piece by piece, on all cores.
4. **Take a sample** while you develop.

```py run The same table, two formats
import os, duckdb, numpy as np, pandas as pd
rng = np.random.default_rng(0)
n = 300_000
pd.DataFrame({"shop": rng.choice(["Oslo", "Pune", "Lima"], n), "day": rng.integers(1, 366, n),
              "price": rng.gamma(2, 10, n).round(2)}).to_csv("s.csv", index=False)
duckdb.sql("COPY (FROM 's.csv') TO 's.parquet'")
print(f"CSV {os.path.getsize('s.csv') / 1e6:.1f} MB, Parquet {os.path.getsize('s.parquet') / 1e6:.1f} MB")
print(duckdb.sql("SELECT shop, COUNT(*) AS n, ROUND(AVG(price), 1) AS mean FROM 's.parquet' GROUP BY shop ORDER BY shop"))
```

One computer with a few hundred gigabytes of memory handles more than most companies ever have.

## When you do need many computers

The idea is called **MapReduce**: split the data, let each computer work on its part, then combine the partial results.

@diagram map-reduce | Count words on three computers

**Apache Spark** is the common tool. It looks a lot like pandas or SQL, but nothing happens until you ask for a result (**lazy evaluation**), so it can plan the whole job. The expensive step is the **shuffle**: moving rows between computers, for a join or a group. Most tuning is about avoiding it.

## Where data lives

| Place | What it is |
|---|---|
| **Database** (PostgreSQL) | Many small reads and writes: the shop itself |
| **Data warehouse** (BigQuery, Snowflake) | Large questions over cleaned tables |
| **Data lake** | Files of all kinds in cheap storage |
| **Lakehouse** (Iceberg, Delta Lake) | Files in a lake, with the guarantees of tables |

Data usually arrives by **ELT**: extract, load as it is, then transform with SQL inside the warehouse. Tools like dbt keep those steps in Git, with tests.

## Batch and stream

**Batch:** process yesterday’s data tonight. Simple, cheap, and enough for most things. **Stream:** process each event within seconds, with Kafka and Flink, for example. Needed for fraud, prices, and alarms. Ask what a delay of a day would really cost before you choose the harder way.

## Counting without storing

Clever algorithms answer roughly with very little memory. **HyperLogLog** counts different visitors within about 2% using a few kilobytes. A **Bloom filter** says “definitely not seen” or “probably seen”. **Reservoir sampling** keeps a fair sample of a stream whose length you don’t know.

?? A 40 GB CSV is too large for pandas. You need the average price for each country. What do you try first?
- A Spark cluster
+ DuckDB or Polars on your laptop, with only the two columns
- A computer with 128 GB of memory
>> The result is tiny and only two columns are needed. A streaming tool handles that in seconds to minutes.

@src Mining of Massive Datasets, free online | http://www.mmds.org/
@src Apache Spark: Quick start | https://spark.apache.org/docs/latest/quick-start.html
@src DuckDB: Why DuckDB | https://duckdb.org/why_duckdb
@src Data Engineering Zoomcamp | https://github.com/DataTalksClub/data-engineering-zoomcamp
