%% Machine learning at work | Data and machine learning | amber | The problems companies have most: forecasts, recommendations, search results, tables, and whom to treat.

=== time-series | Time series | 2 | linear-regression

Sales by day, temperature by hour, heartbeats by millisecond. The order matters, and yesterday tells you about today. That changes nearly everything.

## Take it apart

$$y_t = \text{trend}_t + \text{season}_t + \text{rest}_t$$

- **Trend:** the slow movement.
- **Season:** a pattern with a fixed period, such as the week.
- **Rest:** what is left. If you still see a pattern there, you missed something.

If the ups and downs grow with the level, the parts are multiplied. Take logarithms, and they add up again.

@chart time-parts | Trend, season and noise

## Words to know

- **Autocorrelation:** how strongly does a value relate to the one $k$ steps before? A peak at 7 means a weekly pattern.
- **Stationary:** the behaviour doesn’t change over time. Many methods need that. **Differencing** ($y_t - y_{t-1}$) removes a trend.
- **Random walk:** today is yesterday plus noise. Share prices look very much like that. The best forecast is today’s value.

## Baselines that are hard to beat

- **Naive:** the last value.
- **Seasonal naive:** the value a week, or a year, ago.

Many impressive models lose to the second one. Always compare.

## Classical models

| Model | Idea |
|---|---|
| **Exponential smoothing (ETS)** | A weighted average, where recent values count more. Trend and season as extras |
| **ARIMA** | AR: past values. I: differences. MA: past errors |
| **SARIMAX** | The same with season and outside influences such as holidays |

```py run Beat last week’s value
import numpy as np
import warnings; warnings.filterwarnings("ignore")
from statsmodels.tsa.holtwinters import ExponentialSmoothing
rng = np.random.default_rng(0)
t = np.arange(400)
sales = 100 + 0.1 * t + 20 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 5, 400)
past, future = sales[:372], sales[372:]
model = ExponentialSmoothing(past, trend="add", seasonal="add", seasonal_periods=7).fit()
mae = lambda guess: np.abs(guess - future).mean().round(1)
print("last value:   ", mae(np.full(28, past[-1])))
print("last week:    ", mae(np.tile(past[-7:], 4)))
print("smoothing:    ", mae(model.forecast(28)))
```

## Test in the direction of time

Never shuffle. Train up to March and test on April. Then train up to April and test on May. This **rolling origin** shows how the method would have done in real life.

@diagram rolling-origin | Move the border forward

?? You shuffle a time series before splitting it. Why is the score too good?
- It isn’t
+ The model has seen days right before and after each test day
- Shuffling removes the noise
>> It only has to fill small gaps, and never has to predict the future.

@src Forecasting: Principles and Practice, free online | https://otexts.com/fpp3/
@src statsmodels: Time series analysis | https://www.statsmodels.org/stable/tsa.html
@src Kaggle Learn: Time Series | https://www.kaggle.com/learn/time-series

=== forecasting-ml | Forecasts with machine learning | 2 | time-series, boosting

One shop with ten products: classical models are fine. A thousand shops with ten thousand products each: you want one model that learns from all of them.

## Turn time into a table

Make one row for each moment, with everything you know **at that moment**, and the future value as the answer.

```py run Features from the past
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(0)
day = pd.date_range("2024-01-01", periods=900)
promo = rng.random(900) < 0.1
level = 100 + 25 * np.isin(day.dayofweek, [5, 6]) + 15 * np.sin(2 * np.pi * day.dayofyear / 365) + 40 * promo
t = pd.DataFrame({"sold": rng.poisson(level), "promo": promo}, index=day)

H = 7                                                       # we predict 7 days ahead
t["week_ago"] = t.sold.shift(H)
t["average"] = t.sold.shift(H).rolling(28).mean()           # only values known 7 days before
t["weekday"], t["yearday"] = t.index.dayofweek, t.index.dayofyear
t = t.dropna()
train, test = t[:"2026-02-28"], t["2026-03-01":]
X = ["promo", "week_ago", "average", "weekday", "yearday"]
model = HistGradientBoostingRegressor(random_state=0, max_iter=150, learning_rate=0.05).fit(train[X], train.sold)
print("same day last week:", (test.week_ago - test.sold).abs().mean().round(1))
print("boosted trees:     ", (model.predict(test[X]) - test.sold).abs().mean().round(1))
```

The `shift(H)` is essential. Without it, the model uses values you won’t have when you need the forecast.

## Several steps ahead

- **Recursive:** predict tomorrow, use it as input for the day after. Errors pile up.
- **Direct:** one model for each distance.
- **All at once:** one model with several outputs, common with neural networks.

Trees can’t follow a trend beyond what they have seen. Predict the **change** instead of the level, or remove the trend first.

## Neural networks and foundation models

Networks such as **N-BEATS**, **TFT** and **PatchTST** learn across many series. Newer **foundation models** (Chronos, TimesFM, Moirai) are trained on huge collections of series, and forecast a new one without any training. They are worth a try as a strong baseline.

## Forecasts are ranges

“We’ll sell 120” is nearly always wrong. “Between 100 and 145, nine times out of ten” is useful: it tells you how much to keep in stock. Use [quantile loss](#regression-metrics) or conformal intervals.

Measure with **MASE**: your error divided by the error of the naive forecast. Below 1 means you beat it.

## Totals should add up

The forecasts of all shops should sum to the forecast for the country. Making them agree is called **reconciliation**, and it often improves all of them.

?? You predict 7 days ahead and use “sales of yesterday” as a feature. What’s wrong?
- Nothing, it’s the best feature
+ When you make the forecast, yesterday (seen from the target day) hasn’t happened yet
- Trees can’t use it
>> On the day of the forecast, the latest known value lies at least 7 days before the target. This leak makes tests look wonderful.

@src Nixtla: open source forecasting libraries | https://nixtlaverse.nixtla.io/
@src Forecasting: Principles and Practice, free online | https://otexts.com/fpp3/
@src Ansari and others: Chronos | https://arxiv.org/abs/2403.07815

=== recommenders | Recommendations | 2 | eigen-svd

“People who bought this also bought …” Recommendations decide much of what we watch, read and buy. The data is odd: nearly every cell of the table is empty.

## Two basic ideas

- **Content-based:** recommend things similar to those you liked. Works for new items. It never surprises you.
- **Collaborative filtering:** people who agreed with you before will agree again. It needs no knowledge about the items, only who liked what.

## Matrix factorisation

Give each user and each item a short vector of numbers. Their dot product should predict the rating:

$$\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$$

$b_u$ and $b_i$ catch that some people rate everything high, and that some films please everyone. The vectors are learned from the few cells that are filled.

@diagram factorisation | Two thin tables fill the large one

```py run Learn tastes from a third of the ratings
import numpy as np
rng = np.random.default_rng(0)
users, items, k = 200, 100, 3
truth = 3.5 + rng.normal(size=(users, k)) @ rng.normal(size=(items, k)).T * 0.5
ratings = truth + rng.normal(0, 0.5, truth.shape)          # moods and slips
seen = rng.random(truth.shape) < 0.35
P, Q, bu, bi = rng.normal(0, .1, (users, k)), rng.normal(0, .1, (items, k)), np.zeros(users), np.zeros(items)
mu = ratings[seen].mean()
for epoch in range(300):
    error = np.where(seen, ratings - (mu + bu[:, None] + bi + P @ Q.T), 0)
    P, Q = P + .01 * (error @ Q - .1 * P), Q + .01 * (error.T @ P - .1 * Q)
    bu, bi = bu + .01 * error.sum(1), bi + .01 * error.sum(0)
guess = mu + bu[:, None] + bi + P @ Q.T
rmse = lambda g: np.sqrt(((g - truth)[~seen] ** 2).mean()).round(2)
print("error on hidden ratings: always the mean", rmse(np.full_like(truth, mu)), "| factorisation", rmse(guess))
```

## Clicks aren’t ratings

Most systems have only clicks and purchases. A click means *some* interest. No click means… nothing: perhaps the person never saw it. One treats seen items as likely good, and samples others as probably less good (**negative sampling**).

## How large systems do it

@diagram recommender-stages | From millions to ten

1. **Retrieve:** from millions to a few hundred, fast. Often a **two-tower** network turns users and items into vectors, then [searches for the nearest](#vector-search).
2. **Rank:** a heavier model scores these few hundred with many features.
3. **Re-rank:** rules for variety, freshness, and what is in stock.

## Hard parts

- **Cold start:** new users and items have no history. Use content and popularity, and explore.
- **Feedback loop:** people can only click what they are shown, so popular things become more popular.
- **What do you optimise?** Clicks reward loud headlines. Watch time rewards endless scrolling. Choose what you’d be proud of.

Measure offline with recall@10 or NDCG ([next lesson](#ranking)), but trust only an [A/B test](#ab-tests).

?? A new film has no ratings. Which method can still recommend it?
- Collaborative filtering
+ Content-based, from its genre, actors and description
- Neither
>> Collaborative filtering needs somebody who has rated it. This is the cold start problem.

@src Google: Recommendation systems course | https://developers.google.com/machine-learning/recommendation
@src Koren, Bell and Volinsky: Matrix factorization techniques | https://doi.org/10.1109/MC.2009.263
@src Covington and others: Deep Neural Networks for YouTube Recommendations | https://doi.org/10.1145/2959100.2959190

=== ranking | Search and ranking | 2 | classification-metrics

In a list of results, the first place counts most. Hardly anyone reaches the second page. Ranking is about the order, not about the exact scores.

## Measure an order

| Measure | Asks |
|---|---|
| **Precision@k** | How many of the first $k$ are relevant? |
| **Recall@k** | How many of all relevant ones are in the first $k$? |
| **MRR** | How far down is the first good one? The average of $1/\text{position}$ |
| **NDCG@k** | Are the best at the top? Handles grades from “perfect” to “useless” |

$$\text{DCG@}k = \sum_{i=1}^{k} \frac{2^{\text{grade}_i} - 1}{\log_2(i + 1)}$$

Divide by the DCG of the perfect order, and you get **NDCG**, between 0 and 1.

```py run Three orders of the same results
import numpy as np
def dcg(grades): return sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(grades))
for name, order in {"perfect": [3, 2, 1, 0, 0], "best one second": [2, 3, 1, 0, 0], "best one last": [0, 0, 1, 2, 3]}.items():
    first = next(i for i, g in enumerate(order) if g > 0) + 1
    print(f"{name:<16} NDCG {dcg(order) / dcg(sorted(order, reverse=True)):.2f}   1/position of the first good one {1 / first:.2f}")
```

## Match words: BM25

The classical score for text search counts how often the search words appear in a document. Rare words count more, repeated words count less and less, and long documents get no advantage. Its age doesn’t show: **BM25** is still a strong baseline, and part of nearly every modern [search for language models](#rag-retrieval).

## Learning to rank

Collect features for each pair of query and document (BM25, freshness, clicks), and learn the order:

- **Pointwise:** predict a grade for each result alone.
- **Pairwise:** which of two should be higher?
- **Listwise:** optimise the whole list. **LambdaMART**, boosted trees with this goal, has been a favourite for years.

For text, a **cross-encoder** reads query and document together and gives a very exact score. It is too slow for millions, so it sorts only the best hundred.

## Clicks lie

People click the first result because it is first. If you learn from clicks, you learn your own old order. Correct for the position, or mix the results of two rankings and see which gets more clicks (**interleaving**).

?? Your search finds the right page in most cases, but often in place 8. Which measure shows the problem?
- Recall@10
+ MRR or NDCG
- Accuracy
>> Recall@10 is satisfied as long as it’s somewhere in the first ten. MRR and NDCG look at the position.

@src Manning and others: Introduction to Information Retrieval, free online | https://www.cambridge.org/highereducation/books/introduction-to-information-retrieval/669D108D20F556C5C30957D63B5AB65C
@src Burges: From RankNet to LambdaRank to LambdaMART | https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/

=== tabular | Tables today | 2 | boosting

Most business data is tables. While images and text moved to neural networks, tables stayed with trees. That is slowly getting more interesting.

## A recipe that works

1. **Baseline:** the mean, or the most common class. Then a linear model.
2. **Boosted trees** with early stopping and the default settings.
3. **Better features** and more data. This is where most of the gain is.
4. **Tune** for an hour, not a week.
5. **Average** boosted trees from two libraries, if half a point is worth it.
6. Look at the largest mistakes. Go back to 3.

## Why trees are so strong here

- Tables have steps and gaps: “under 18” or “over 5,000” is a sharp border. Trees make sharp borders; networks prefer smooth curves.
- Useless columns hardly disturb trees.
- Columns have no natural order. In a photo, neighbouring pixels belong together, and networks use that. In a table, there is nothing like it.

## Neural networks for tables

They make sense when:

- the table is very large,
- rows contain text or images as well,
- you want to train several goals at once, or reuse what was learned,
- the model has to be part of a larger network.

The key step is to turn each category into an [embedding](#word-embeddings), and to treat numbers with care. A simple network with good regularisation is a better start than an exotic one.

## Models trained on a million tables

**TabPFN** takes another way. A transformer is trained on millions of artificial tables. For a new table, you give it the training rows and the test rows together, and it answers at once, with no training of its own. For small tables (up to some ten thousand rows), it is often as good as tuned trees, or better.

## AutoML

Tools like [AutoGluon](https://auto.gluon.ai/) try many models and combine them. Great for finding out what is possible in an hour. They don’t find leaks for you, don’t know what a mistake costs, and don’t ask whether the question makes sense.

?? You have 8,000 rows with 40 mixed columns, and want a strong result this afternoon. What do you do?
- Train a transformer from zero
+ Boosted trees with early stopping, and TabPFN to compare
- Collect a million rows first
>> Both work well at this size with little tuning. A network from zero needs far more data.

@src Hollmann and others (2025): Accurate predictions on small data with a tabular foundation model | https://doi.org/10.1038/s41586-024-08328-6
@src Grinsztajn and others: Why do tree-based models still outperform deep learning on tabular data? | https://arxiv.org/abs/2207.08815
@src AutoGluon documentation | https://auto.gluon.ai/

=== uplift | Whom does it help? | 3 | causality, boosting

A churn model tells you who will leave. That isn’t the question. The question is: who will stay **because of** your call? Some would have stayed anyway. Some leave anyway. And some leave because you called.

## Four kinds of people

| | Buys with a coupon | Doesn’t buy with a coupon |
|---|---|---|
| **Buys without** | *Sure thing:* the coupon is wasted | *Sleeping dog:* leave them alone |
| **Doesn’t buy without** | ***Persuadable:*** this is whom you want | *Lost cause:* also wasted |

You never see both versions of the same person. So you compare similar people, some with and some without the treatment. That needs data from an [experiment](#ab-tests), or very careful assumptions.

## The effect for each kind of person

$$\tau(\mathbf{x}) = \mathbb{E}[Y(1) - Y(0) \mid X = \mathbf{x}]$$

- **T-learner:** one model for the treated and one for the others. Subtract.
- **S-learner:** one model with the treatment as a feature. Change it, and compare.
- **X-learner, R-learner, causal forest:** more careful versions that focus on the difference itself.

```py run Send 30% of the letters to the right people
import numpy as np
from sklearn.ensemble import RandomForestClassifier
rng = np.random.default_rng(0)
n = 40_000
x = rng.uniform(-1, 1, (n, 4))
base = 0.25 + 0.15 * x[:, 0]                                 # who buys anyway
effect = np.where(x[:, 1] > 0.2, 0.15, -0.02)                # whom the letter helps
letter = rng.random(n) < 0.5                                 # a real experiment
bought = rng.random(n) < base + effect * letter
fit = lambda rows: RandomForestClassifier(100, min_samples_leaf=100, n_jobs=1, random_state=0).fit(x[rows], bought[rows])
half = np.arange(n) < n // 2
with_, without = fit(half & letter), fit(half & ~letter)
p1, p0 = with_.predict_proba(x[~half])[:, 1], without.predict_proba(x[~half])[:, 1]
best = lambda score: effect[~half][np.argsort(-score)[: 6000]].mean()
print(f"extra purchases for each letter: at random {effect[~half].mean():.3f}, likely buyers {best(p0):.3f}, by uplift {best(p1 - p0):.3f}")
```

Sending letters to the most likely buyers is hardly better than sending them at random. Many of those would have bought anyway.

## How do you test it?

For a single person you never know the true effect. So sort people by predicted uplift, and compare treated and untreated **within** each tenth. Drawn as a curve, it is called the **Qini curve**.

## Time until something happens

A related family asks *when*: when will a customer leave, or a machine fail? Many cases haven’t happened yet. A customer who is still here after 8 months isn’t a “no”, only a “not yet”. **Survival analysis** (Kaplan–Meier curves, the Cox model) uses these unfinished cases correctly. Dropping them makes everything look shorter than it is.

?? You have budget for 1,000 calls. Whom do you call?
- Those most likely to leave
+ Those whose chance of staying rises most because of the call
- The best customers
>> People who leave anyway, or stay anyway, are wasted calls.

@src Künzel and others: Metalearners for estimating heterogeneous treatment effects | https://arxiv.org/abs/1706.03461
@src EconML documentation | https://econml.azurewebsites.net/
@src lifelines: Survival analysis in Python | https://lifelines.readthedocs.io/
