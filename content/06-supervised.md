%% Machine learning | Data and machine learning | amber | Learning from examples with answers: every important algorithm, and how to judge it honestly.

=== linear-regression | Linear regression | 1 | vectors

Draw a straight line through a cloud of points and use it to predict. It is the oldest model in this course, still one of the most used, and the best place to understand all the others.

## The model

$$\hat{y} = w_0 + w_1 x_1 + w_2 x_2 + \dots = \mathbf{w}^\top \mathbf{x}$$

Each feature gets a **weight**. $w_0$ is the starting value, called the **intercept** or bias.

The weights are easy to read: *with everything else the same, one more square metre adds $w_1$ euros.* The words “with everything else the same” matter. If size and number of rooms rise together, the model has to share the effect between them, and single weights can look strange.

## Which line is best?

For each point, the **residual** is the distance between the real and the predicted value. Least squares picks the line with the smallest sum of squared residuals:

$$L(\mathbf{w}) = \frac{1}{n} \sum_{i=1}^{n} (y_i - \mathbf{w}^\top \mathbf{x}_i)^2$$

@chart fit-line | Find the best line by hand

Why squares? They treat errors in both directions alike, they have a neat formula, and they are the [right choice](#estimation) if the noise is normal. The price: a point twice as far away counts four times. A single extreme value can turn the line.

```py run Fit, read, predict
import numpy as np
from sklearn.linear_model import LinearRegression
rng = np.random.default_rng(0)
size, age = rng.uniform(30, 130, 200), rng.uniform(0, 60, 200)
price = 40 + 3.2 * size - 0.8 * age + rng.normal(0, 25, 200)     # thousand euros

X = np.c_[size, age]
model = LinearRegression().fit(X, price)
print("base", model.intercept_.round(1), "| per square metre, per year:", model.coef_.round(2))
print("80 m², 10 years old:", model.predict([[80, 10]]).round(0))
print("R²:", round(model.score(X, price), 3))
```

$R^2$ is the share of the ups and downs that the model explains: 1 is perfect, 0 is no better than always guessing the mean.

## Curves with a straight-line model

“Linear” means linear in the **weights**. You may add $x^2$, $\log x$ or $x_1 x_2$ as new columns and get curves.

@chart polynomial | Add powers of x, and watch what happens

With many powers the curve touches every point and is useless in between. That is **overfitting**, the topic of [bias and variance](#bias-variance).

## Look at the residuals

Draw residuals against predictions. You want a shapeless cloud.

- **A curve:** something is missing, perhaps $x^2$.
- **A funnel:** the errors grow with the value. Try predicting $\log y$.
- **Groups:** a category is missing.

?? A model says: price = 50 + 3 × size. What does the 3 mean?
- A flat costs 3
+ Each extra unit of size adds 3 to the predicted price
- The model is right in 3 of 10 cases
>> A weight is the change in the prediction for one more unit of that feature.

@src An Introduction to Statistical Learning, chapter 3 | https://www.statlearning.com/
@src scikit-learn: Linear models | https://scikit-learn.org/stable/modules/linear_model.html
@src Google ML Crash Course: Linear regression | https://developers.google.com/machine-learning/crash-course/linear-regression
@src MLU-Explain: Linear regression | https://mlu-explain.github.io/linear-regression/

=== gradient-descent | Gradient descent | 1 | linear-regression, derivatives

Imagine standing on a hill in thick fog. You want to reach the valley. You feel which way the ground falls, and take a step. Then again. That’s how nearly every model is trained.

## The loop

1. Start with any weights.
2. Work out the **gradient**: how does the loss change if I change each weight a little?
3. Move every weight a small step the other way.
4. Repeat until it stops getting better.

$$\mathbf{w} \leftarrow \mathbf{w} - \eta \, \nabla L(\mathbf{w})$$

$\eta$ is the **learning rate**.

@chart descent | Walk down, one step at a time

```py run From scratch
import numpy as np
rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, 100)
y = 3 * x + 2 + rng.normal(0, 0.1, 100)

w, b, rate = 0.0, 0.0, 0.5
for step in range(41):
    error = w * x + b - y
    if step % 10 == 0:
        print(f"step {step:>2}: w={w:.2f} b={b:.2f} loss={np.mean(error ** 2):.4f}")
    w -= rate * 2 * np.mean(error * x)       # slope of the loss with respect to w
    b -= rate * 2 * np.mean(error)           # and with respect to b
```

It finds 3 and 2, which nobody told it.

## Batch, stochastic, mini-batch

| | Uses for one step | Character |
|---|---|---|
| Batch | all examples | exact and slow |
| Stochastic (SGD) | one example | fast and very shaky |
| **Mini-batch** | 32 to a few thousand | the standard: a good estimate, and it suits graphics cards |

One pass through all the data is an **epoch**. A little shaking is useful: it helps to leave flat places and poor valleys.

## Scale your features

If one feature goes from 0 to 1 and another from 0 to 100,000, the valley is a long, narrow canyon, and the path zigzags from wall to wall. Scaling makes it round.

```py run The same problem with and without scaling
import numpy as np
rng = np.random.default_rng(0)
X = np.c_[rng.uniform(0, 1, 500), rng.uniform(0, 50, 500)]
y = X @ [2.0, 0.1]

def steps_needed(X, y):
    X, y = X - X.mean(0), y - y.mean()
    curve = np.linalg.eigvalsh(2 * X.T @ X / len(X))
    w, rate = np.zeros(2), 1 / curve.max()            # the largest rate that is surely safe
    for step in range(200_000):
        g = 2 * X.T @ (X @ w - y) / len(X)
        if np.abs(X @ w - y).max() < 1e-3: return step
        w -= rate * g
print("raw:   ", steps_needed(X, y), "steps")
print("scaled:", steps_needed((X - X.mean(0)) / X.std(0), y), "steps")
```

## How do you know it works?

Draw the loss after every step. It should fall quickly, then slowly.

- **Goes up or becomes `nan`:** the learning rate is too large.
- **Falls in a straight, slow line:** too small.
- **Falls on the training data and rises on other data:** overfitting.

?? The loss jumps up and down and then becomes `nan`. What do you try first?
+ A smaller learning rate
- More epochs
- A larger model
>> The steps jump over the valley and land higher on the other side each time.

@src Google ML Crash Course: Gradient descent | https://developers.google.com/machine-learning/crash-course/linear-regression/gradient-descent
@src 3Blue1Brown: Gradient descent, how neural networks learn | https://www.3blue1brown.com/lessons/gradient-descent
@src Ruder: An overview of gradient descent algorithms | https://arxiv.org/abs/1609.04747

=== logistic-regression | Logistic regression | 1 | linear-regression

Will this customer cancel? The answer is yes or no, but a useful model says *how likely*. Logistic regression turns a straight line into a probability. In spite of its name, it is for classification.

## From a score to a probability

First a linear score, just as before: $z = \mathbf{w}^\top \mathbf{x} + b$. It can be any number. The **sigmoid** squeezes it between 0 and 1:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

@chart sigmoid | Weight and bias change the curve

A score of 0 means 50%. The line where the score is 0 is the **decision boundary**, and it is straight.

## Reading the weights

The score is the logarithm of the **odds**, $\ln \frac{p}{1-p}$. One more unit of a feature multiplies the odds by $e^{w}$. With $w = 0.7$, the odds double.

```py run What a weight of 0.7 does
import numpy as np
sigmoid = lambda z: 1 / (1 + np.exp(-z))
for z in (-3, 0, 3):
    print(f"probability {sigmoid(z):.0%} becomes {sigmoid(z + 0.7):.0%}")
print("odds are multiplied by", np.exp(0.7).round(2))
```

The same weight has a large effect in the middle and a small one at the ends.

## The loss

Squared error works badly here. We use the **log loss**, the same as [cross-entropy](#information):

$$L = -\frac{1}{n}\sum_i \big[ y_i \ln \hat{p}_i + (1 - y_i) \ln(1 - \hat{p}_i) \big]$$

Its gradient is beautifully simple, $(\hat{p} - y)\,\mathbf{x}$: the error times the input. The loss is convex, so there is one best answer.

```py run Predict breast cancer from cell measurements
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
print("accuracy on new patients:", round(model.score(X_test, y_test), 3))
print("three probabilities:", model.predict_proba(X_test[:3])[:, 1].round(3))
```

## More than two classes

Give each class its own score and turn the scores into probabilities with **softmax**:

$$P(k) = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

This is the last layer of almost every neural network that classifies, and of every language model: there the classes are the words.

## Where to draw the line

The model gives a probability, and you choose the **threshold**. For cancer, 10% may be enough to look again. For blocking a bank account, 99% may be too little. More in [the lesson on metrics](#classification-metrics).

?? A logistic regression gives a score of z = 0. What is the probability?
- 0%
+ 50%
- It depends on the weights
>> $\sigma(0) = 1/(1+1) = 0.5$. That’s where the decision boundary runs.

@src Stanford CS229: main notes, chapter 2 | https://cs229.stanford.edu/main_notes.pdf
@src Google ML Crash Course: Logistic regression | https://developers.google.com/machine-learning/crash-course/logistic-regression
@src MLU-Explain: Logistic regression | https://mlu-explain.github.io/logistic-regression/

=== bias-variance | Overfitting, bias and variance | 1 | linear-regression

A student who learns last year’s exam by heart gets every old question right and fails the new one. Models do the same. Avoiding it is the central problem of machine learning.

## Two ways to fail

- **Underfitting:** the model is too simple. It is bad even on the examples it has seen.
- **Overfitting:** the model is too flexible. It learns the noise too. It is perfect on seen examples and bad on new ones.

What counts is the error on **new** data, the **generalisation error**.

@chart overfit | Training error and test error

The training error always falls as the model grows. The test error falls first, then rises again. You want the bottom of that curve.

## Where the error comes from

Imagine training the same kind of model on many different samples:

$$\text{error} = \text{bias}^2 + \text{variance} + \text{noise}$$

- **Bias:** how far off are they *on average*? High for models that are too simple.
- **Variance:** how much do they differ *from each other*? High for models that are too flexible.
- **Noise:** what nobody can predict.

```py run Measure bias and variance
import numpy as np
rng = np.random.default_rng(0)
truth = lambda x: np.sin(2 * np.pi * x)
grid = np.linspace(0.05, 0.95, 50)
for degree in (1, 4, 12):
    guesses = []
    for _ in range(300):                                   # 300 samples: the same 25 places, new noise
        x = np.linspace(0, 1, 25)
        y = truth(x) + rng.normal(0, 0.3, 25)
        guesses.append(np.polynomial.Polynomial.fit(x, y, degree)(grid))
    guesses = np.array(guesses)
    bias2, variance = ((guesses.mean(0) - truth(grid)) ** 2).mean(), guesses.var(0).mean()
    print(f"degree {degree:>2}: bias² {bias2:.3f}  variance {variance:.3f}")
```

## What to do about it

| You see | Name | Try |
|---|---|---|
| Bad on training data, bad on new data | Underfitting | A larger model, better features, less regularisation, longer training |
| Good on training data, bad on new data | Overfitting | **More data**, a simpler model, [regularisation](#regularisation), stopping earlier |
| Good on both | Done | Check for leaks, then move on |

## A learning curve

Draw both errors against the **amount of data**. If the two curves have met and both are high, more data won’t help: you need a better model. If there is a wide gap, more data will help.

## The strange case of very large models

Make a network so large that it fits every training example exactly, and then make it even larger. The test error can fall **again**. This is called **double descent**. Among the many solutions that fit, training tends to find a smooth one. The classic picture is still a good guide for ordinary models, but it isn’t the whole story.

?? Training error 1%, test error 18%. What is this, and what helps?
- Underfitting. Use a larger model
+ Overfitting. More data or regularisation
- Noise. Nothing helps
>> The gap between the two errors is the sign of overfitting.

@src Belkin and others: Reconciling modern machine learning and the bias-variance trade-off | https://arxiv.org/abs/1812.11118
@src MLU-Explain: The bias-variance tradeoff | https://mlu-explain.github.io/bias-variance/
@src An Introduction to Statistical Learning, chapter 2 | https://www.statlearning.com/

=== validation | Split your data, avoid leaks | 1 | bias-variance

The score you get while building a model is worth nothing if the model has already seen the answers. This lesson is about being honest with yourself. Nothing else saves so many projects.

## Three parts

| Part | Usual share | What for |
|---|---|---|
| **Training** | 60 to 80% | Learn the weights |
| **Validation** | 10 to 20% | Compare models and settings |
| **Test** | 10 to 20% | One honest final check |

If you look at the test score and then change something, the test set has become a validation set. Every look uses it up a little.

## Cross-validation

With little data, one split is a matter of luck. **k-fold cross-validation** cuts the data into $k$ parts. Each part is the validation set once, and you average the results.

@diagram cross-validation | Five folds, five scores

```py run One split can mislead
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
single = []
for seed in range(6):
    a, b, c, d = train_test_split(X, y, random_state=seed, test_size=0.2)
    single.append(round(DecisionTreeClassifier(random_state=0).fit(a, c).score(b, d), 2))
print("six different splits:", single)
scores = cross_val_score(DecisionTreeClassifier(random_state=0), X, y, cv=10)
print(f"10 folds: {scores.mean():.2f} ± {scores.std():.2f}")
```

## Split the way you will use it

- **Rare classes:** keep the shares equal in all parts (`stratify`).
- **Several rows for one person:** all of them go into the same part (`GroupKFold`). Otherwise the model recognises the person instead of the illness.
- **Time:** train on the past, test on the future (`TimeSeriesSplit`). Never shuffle.

## Leakage

**Data leakage** means that the training data contains something you won’t have when it counts. The scores look wonderful, and the model fails in real life.

```py run Good results from pure noise
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(0)
X, y = rng.normal(size=(100, 5000)), rng.integers(0, 2, 100)       # nothing to learn here

chosen = SelectKBest(f_classif, k=20).fit_transform(X, y)          # looks at all answers: a leak
print("features chosen first: ", cross_val_score(LogisticRegression(), chosen, y).mean().round(2))
honest = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
print("chosen inside each fold:", cross_val_score(honest, X, y).mean().round(2))
```

Over 80% right on coin flips. Leaks like this one have ended up in published papers.

| Leak | Example |
|---|---|
| From the future | “Number of reminders” predicts who won’t pay |
| From the test set | Scaling or choosing features before the split |
| Copies | The same photo in training and test |
| Groups | The same patient on both sides |

!!! Split first. Then do everything else, and learn every step from the training part only. If a result looks too good, look for the leak.

?? You scale all the data, then split it. Is that a problem?
+ Yes. The scaler has seen the test data
- No. Scaling doesn’t use the labels
- Only with decision trees
>> The mean and spread now contain information from the test set. The effect is often small, but with other steps it can be huge. Use a pipeline.

@src scikit-learn: Cross-validation | https://scikit-learn.org/stable/modules/cross_validation.html
@src scikit-learn: Common pitfalls | https://scikit-learn.org/stable/common_pitfalls.html
@src Kapoor and Narayanan: Leakage and the reproducibility crisis | https://reproducible.cs.princeton.edu/

=== classification-metrics | Measure a classifier | 1 | logistic-regression

“95% accurate” can be excellent or worthless. It depends on what you count, and on what each mistake costs.

## The confusion matrix

| | Model says yes | Model says no |
|---|---|---|
| **Really yes** | True positive (TP) | False negative (FN): missed |
| **Really no** | False positive (FP): false alarm | True negative (TN) |

Everything else is made from these four numbers:

- **Accuracy** $= \frac{TP + TN}{\text{all}}$: how often is it right?
- **Precision** $= \frac{TP}{TP + FP}$: if it says yes, how often is that true?
- **Recall** $= \frac{TP}{TP + FN}$: how many of the real ones does it find?
- **F1** $= 2 \cdot \frac{P \cdot R}{P + R}$: one number for both. It is low if either of them is low.

For a spam filter, precision matters: losing a real mail is bad. For a cancer check, recall matters: missing a case is worse than one more examination.

## The threshold moves everything

@chart threshold | Move the threshold and watch the four numbers

Lower the threshold and you find more, with more false alarms. There’s no free lunch. The choice belongs to the people who carry the cost, not to a default of 0.5.

## Curves: all thresholds at once

- The **ROC curve** draws the share found (recall) against the share of false alarms. The area under it, **ROC AUC**, is the chance that a random positive gets a higher score than a random negative. 0.5 is a coin toss.
- The **precision-recall curve** is more honest when positives are rare.

```py run Rare cases make some numbers look good
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, precision_score, recall_score, roc_auc_score)
rng = np.random.default_rng(0)
real = rng.random(100_000) < 0.01                      # 1% are fraud
score = rng.normal(size=100_000) + 2.2 * real          # frauds score higher
guess = score > 2
for name, value in [("accuracy", accuracy_score(real, guess)), ("precision", precision_score(real, guess)),
                    ("recall", recall_score(real, guess)), ("ROC AUC", roc_auc_score(real, score)),
                    ("average precision", average_precision_score(real, score))]:
    print(f"{name:<18}{value:.2f}")
```

Accuracy 0.97 and AUC 0.94 sound great. Yet four of five alarms are false.

## Put a price on it

If a missed fraud costs 500 euros and a false alarm costs 10, calculate the cost of each threshold and take the cheapest. That beats any F-score, and everybody understands it.

## More than two classes

- **Macro average:** each class counts the same, however rare.
- **Weighted or micro average:** each example counts the same.
- Look at the confusion matrix itself. Which two classes get mixed up?

?? A test for a rare illness should miss as few ill people as possible. Which number do you watch most?
- Accuracy
- Precision
+ Recall
>> Recall is the share of ill people that are found. Accuracy would be high even for a test that always says “healthy”.

@src Google ML Crash Course: Classification | https://developers.google.com/machine-learning/crash-course/classification
@src scikit-learn: Metrics and scoring | https://scikit-learn.org/stable/modules/model_evaluation.html
@src scikit-learn: Tuning the decision threshold | https://scikit-learn.org/stable/modules/classification_threshold.html

=== regression-metrics | Measure a regression | 1 | linear-regression

When the answer is a number, the question is how far off you are, and which kind of miss hurts.

## The usual measures

| Measure | Formula | In words |
|---|---|---|
| **MAE** | $\frac{1}{n}\sum \lvert y - \hat{y} \rvert$ | On average, this far off. Same unit as $y$ |
| **RMSE** | $\sqrt{\frac{1}{n}\sum (y - \hat{y})^2}$ | Same unit, but large misses count more |
| **MAPE** | $\frac{1}{n}\sum \left\lvert \frac{y - \hat{y}}{y} \right\rvert$ | In percent. Breaks when $y$ is near zero, and rewards guessing low |
| **R²** | $1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}$ | Share explained. Can be negative: worse than the mean |

```py run Same average error, different danger
import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
real = np.array([100, 100, 100, 100, 100])
steady, wild = np.array([90, 110, 90, 110, 90]), np.array([100, 100, 100, 100, 150])
for name, guess in (("steady", steady), ("wild", wild)):
    print(f"{name:<7} MAE {mean_absolute_error(real, guess):.0f}   RMSE {root_mean_squared_error(real, guess):.1f}")
```

If one big miss is as bad as many small ones, use MAE. If big misses are dangerous, use RMSE.

## What you minimise is what you get

A model trained on squared error learns the **mean**. One trained on absolute error learns the **median**. For delivery times you may want neither: customers are angry when you are late, not when you are early. Train on the **quantile loss** for 90%, and the model tells you a time that is kept 9 times out of 10.

```py run Predict a time you can keep
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
rng = np.random.default_rng(0)
km = rng.uniform(1, 20, 3000)
minutes = 10 + 2 * km + rng.gamma(2, 1 + km / 5, 3000)           # sometimes much later
X, new = km[:2000, None], km[2000:, None]
for q in (0.5, 0.9):
    promise = GradientBoostingRegressor(loss="quantile", alpha=q, random_state=0).fit(X, minutes[:2000]).predict(new)
    print(f"promise the {q:.0%} time: kept in {(minutes[2000:] <= promise).mean():.0%} of cases")
```

## Say how sure you are

Instead of one number, give a range. **Conformal prediction** is a simple, general way. Keep some data aside, look at how large the errors are there, and make the interval wide enough to cover 90% of them. It works with any model, as long as new data looks like the old.

## Always compare with something

“An RMSE of 12.4” means nothing by itself. Is that better than guessing the average? Better than last week’s value? Better than today’s method?

?? R² is −0.2 on the test set. What does that mean?
- That is impossible
+ The model is worse than always predicting the mean
- 20% of the variance is explained
>> On new data, R² can drop below zero. The mean would have been the better model.

@src scikit-learn: Regression metrics | https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics
@src Angelopoulos and Bates: A gentle introduction to conformal prediction | https://arxiv.org/abs/2107.07511
@src Forecasting: Principles and Practice, accuracy | https://otexts.com/fpp3/accuracy.html

=== regularisation | Regularisation: ridge and lasso | 2 | bias-variance

A model that may use any weights will use large ones to chase the noise. Regularisation puts a price on large weights, so the model only uses them when they pay off.

## Add a penalty

$$L(\mathbf{w}) = \underbrace{\frac{1}{n} \sum_i (y_i - \mathbf{w}^\top \mathbf{x}_i)^2}_{\text{fit the data}} + \underbrace{\lambda \, \Omega(\mathbf{w})}_{\text{keep it simple}}$$

| Name | Penalty $\Omega$ | Effect |
|---|---|---|
| **Ridge** (L2) | $\sum w_j^2$ | Makes all weights smaller. Shares between similar features |
| **Lasso** (L1) | $\sum \lvert w_j \rvert$ | Sets many weights to exactly **zero**: it chooses features |
| **Elastic net** | a mix of both | Chooses, but keeps groups of similar features together |

$\lambda$ is the strength (`alpha` in scikit-learn). At 0, nothing changes. If it is very large, only the mean is left. Find it with [cross-validation](#validation).

@chart ridge-lasso | Weights as the penalty grows

## Why does the lasso reach zero?

Think of a budget for the weights. For ridge, the allowed region is a circle. For the lasso, it is a diamond with corners on the axes. The best solution on the edge often sits at a corner, where some weights are zero. Another way to see it: near zero, the L2 penalty has almost no slope, so it stops pushing. The L1 penalty pushes with the same strength all the way.

```py run 100 features, 5 of them matter
import numpy as np
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0)
X = rng.normal(size=(150, 100))
y = X[:, :5] @ [4, -3, 2, 2, -1] + rng.normal(0, 1, 150)
a, b, c, d = train_test_split(X, y, random_state=0)
for model in (LinearRegression(), RidgeCV(np.logspace(-2, 3, 30)), LassoCV(random_state=0)):
    model.fit(a, c)
    print(f"{type(model).__name__:<17} test R² {model.score(b, d):.2f}, weights that are not zero: {(np.abs(model.coef_) > 1e-6).sum()}")
```

## Scale first

The penalty compares sizes of weights. If one feature is in metres and another in kilometres, the comparison is unfair. Always scale before you regularise, and don’t penalise the intercept. (scikit-learn leaves it out by itself.)

## It’s everywhere

Regularisation is anything that stops a model from learning the noise:

- Limiting the depth of a [tree](#decision-trees)
- **Stopping early,** when the validation error starts to rise
- [Dropout, augmentation and weight decay](#dl-regularisation) in neural networks
- A prior in [Bayesian estimation](#estimation): ridge is a normal prior, the lasso a Laplace prior

?? You have 500 features and believe that only a few matter. You want a model you can explain. What do you use?
- Ridge
+ Lasso
- No regularisation
>> The lasso sets the weights of useless features to zero, so a short list remains.

@src An Introduction to Statistical Learning, chapter 6 | https://www.statlearning.com/
@src The Elements of Statistical Learning, chapter 3, free online | https://hastie.su.domains/ElemStatLearn/
@src scikit-learn: Ridge and lasso | https://scikit-learn.org/stable/modules/linear_model.html

=== knn | Nearest neighbours | 1 | vectors

To guess the price of a flat, look at the five most similar flats that were sold. That is the whole algorithm.

## How it works

1. Keep all training examples.
2. For a new one, find the $k$ closest.
3. Classification: they vote. Regression: take their average.

There is no training. All the work happens when you ask. That makes it easy to start and slow to use with many examples.

@chart knn | Change k and watch the border

## Choosing k

- $k = 1$: every point gets its own island. Overfitting.
- Very large $k$: everybody gets the most common answer. Underfitting.

```py run Find k with cross-validation
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
X, y = load_wine(return_X_y=True)
for k in (1, 5, 15, 75, 125):
    raw = cross_val_score(KNeighborsClassifier(k), X, y, cv=5).mean()
    scaled = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X, y, cv=5).mean()
    print(f"k={k:>3}  without scaling {raw:.2f}   scaled {scaled:.2f}")
```

**Scaling matters a lot.** Without it, the feature with the largest numbers decides alone.

## Weak spots

- **Many dimensions.** Everything becomes [equally far away](#vectors). Reduce the dimensions first.
- **Useless features** disturb the distance.
- **Speed.** A simple search looks at every example. Trees help in few dimensions. For millions of vectors, one uses approximate search such as **HNSW**.

## Old idea, new life

Search in documents for a chat assistant is nearest neighbours: turn the question into a vector, find the closest pieces of text. The [lesson on vector search](#vector-search) builds on this one.

?? What does a k-nearest-neighbours model learn during training?
- A weight for each feature
- The centre of each class
+ Nothing. It stores the examples
>> That is why it is called a lazy learner. The cost comes when you ask.

@src scikit-learn: Nearest neighbours | https://scikit-learn.org/stable/modules/neighbors.html
@src Stanford CS231n: Image classification and kNN | https://cs231n.github.io/classification/

=== naive-bayes | Naive Bayes and LDA | 2 | probability

Logistic regression learns the border between classes. This family does something else: it learns what each class *looks like*, and then asks which class would most likely produce this example.

## The idea

By [Bayes’ rule](#probability):

$$P(\text{spam} \mid \text{words}) \propto P(\text{spam}) \prod_i P(\text{word}_i \mid \text{spam})$$

The product assumes that words appear independently of each other. That is **naive** and clearly wrong: “New” and “York” like to appear together. But to choose the right class, the probabilities needn’t be exact, only in the right order.

```py run A spam filter in ten lines
import math
from collections import Counter
spam = ["win money now", "free money offer", "win a free prize"]
good = ["meeting at noon", "lunch money for the trip", "see you at the meeting"]
count = {"spam": Counter(" ".join(spam).split()), "good": Counter(" ".join(good).split())}
words = set(count["spam"]) | set(count["good"])

def score(text, kind):
    total = sum(count[kind].values())
    return math.log(0.5) + sum(math.log((count[kind][w] + 1) / (total + len(words))) for w in text.split())

for text in ("free money", "meeting at lunch"):
    print(text, "→", max(count, key=lambda kind: score(text, kind)))
```

Two details matter. **Add 1** to every count (**Laplace smoothing**), or one unknown word would make the whole product zero. And add **logarithms** instead of multiplying tiny numbers.

## Three versions

| Version | For |
|---|---|
| Multinomial | word counts |
| Bernoulli | word there, yes or no |
| Gaussian | measured numbers, each a normal distribution |

It trains in one pass, needs little data, and is hard to beat as a first baseline for text. Its probabilities, though, are far too confident.

## LDA and QDA

**Linear discriminant analysis** describes each class as a cloud with the shape of a normal distribution. If all clouds have the same shape, the border is a straight line. **Quadratic** discriminant analysis gives each class its own shape, and the border becomes a curve. LDA can also squeeze data into few dimensions so that the classes are as far apart as possible.

## Generative and discriminative

| | Discriminative | Generative |
|---|---|---|
| Learns | $P(y \mid x)$: the border | $P(x \mid y)$: what each class looks like |
| Examples | logistic regression, SVM, trees | naive Bayes, LDA, [Gaussian mixtures](#gmm) |
| Little data | weaker | often better |
| Much data | often better | limited by its assumptions |
| Can make new examples | no | yes |

?? Why do we add 1 to each word count?
- To make the model faster
+ So that a word never seen in a class doesn’t make its probability zero
- To balance the classes
>> One zero in a product makes everything zero, whatever the other words say.

@src Jurafsky and Martin: Speech and Language Processing, free online | https://web.stanford.edu/~jurafsky/slp3/
@src scikit-learn: Naive Bayes | https://scikit-learn.org/stable/modules/naive_bayes.html
@src scikit-learn: LDA and QDA | https://scikit-learn.org/stable/modules/lda_qda.html

=== svm | Support vector machines | 2 | logistic-regression, optimisation

Many lines can separate two groups. A support vector machine picks the one with the widest street between them.

## The widest street

The distance from the line to the nearest points is the **margin**. Only the points on the edge of the street matter. They are the **support vectors**. Remove any other point, and the line stays where it is.

$$\min_{\mathbf{w}, b} \; \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_i \max(0, \; 1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b))$$

The first part makes the street wide. The second, the **hinge loss**, charges for points on the wrong side or inside the street. $C$ sets the balance: large $C$, few mistakes and a narrow street; small $C$, a wide street and some mistakes.

@chart svm-margin | Wide street or few mistakes?

## The kernel trick

Some groups can’t be separated by a line: a ring around a dot, for example. Add a new feature, the distance from the centre, and suddenly a flat cut works.

Computing many new features is expensive. But an SVM only ever needs **dot products** between examples. A **kernel** gives you the dot product in the large space directly, without going there:

- **Polynomial:** $(\mathbf{x}^\top \mathbf{z} + 1)^d$
- **RBF (Gaussian):** $\exp(-\gamma \|\mathbf{x} - \mathbf{z}\|^2)$. This one stands for a space with infinitely many dimensions.

```py run A ring around a dot
from sklearn.datasets import make_circles
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
X, y = make_circles(400, noise=0.1, factor=0.4, random_state=0)
for kernel in ("linear", "rbf"):
    print(f"{kernel:<7} {cross_val_score(SVC(kernel=kernel), X, y).mean():.2f}")
for gamma in (0.01, 1, 1000):
    model = SVC(gamma=gamma).fit(X, y)
    print(f"gamma={gamma:<5} training {model.score(X, y):.2f}, cross-validated {cross_val_score(SVC(gamma=gamma), X, y).mean():.2f}, support vectors {model.n_support_.sum()}")
```

A very large $\gamma$ makes every point an island: perfect in training, poor on new data.

## When to use one

- Good with a few thousand examples, many features, and clear gaps.
- Slow for large data: training time grows faster than the square of the number of examples. `LinearSVC` and `SGDClassifier` go further.
- Scale the features. Tune $C$ and $\gamma$ together, on a logarithmic scale.
- It gives a score, not a probability. For that, [calibrate it](#calibration).

Before 2012, SVMs were the leading method in many fields. Today, boosted trees and neural networks have taken over most of their work, but the ideas of margin and kernel live on. **Gaussian processes** use kernels too, and add something precious: a measure of how unsure they are at each point.

?? You delete a training example far away from the street. What happens to the line?
- It moves away from the gap
+ Nothing
- The model must be trained from zero
>> Only the support vectors on the edge of the street, or inside it, hold the line.

@src Stanford CS229: main notes, kernels and SVMs | https://cs229.stanford.edu/main_notes.pdf
@src scikit-learn: Support vector machines | https://scikit-learn.org/stable/modules/svm.html
@src A visual exploration of Gaussian processes | https://distill.pub/2019/visual-exploration-gaussian-processes/

=== decision-trees | Decision trees | 1

Is it raining? No. Is it warmer than 20 degrees? Yes. Then go to the park. A decision tree asks simple questions, one after the other, and learns from data which questions to ask.

## Growing a tree

At each step, try every feature and every possible limit. Take the question that separates the classes best. Repeat in both halves.

@diagram tree-growing | Who will cancel?

“Best” means that the groups become as pure as possible. Two common measures:

- **Gini:** $1 - \sum_k p_k^2$. The chance of a mistake if you label at random. 0 is pure.
- **Entropy:** $-\sum_k p_k \log_2 p_k$. The [information](#information) still missing.

They nearly always choose the same splits. For regression, the tree lowers the squared error, and each leaf predicts its average.

```py run A tree you can read
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, export_text
iris = load_iris()
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(iris.data, iris.target)
print(export_text(tree, feature_names=iris.feature_names, class_names=list(iris.target_names)))
print("right:", round(tree.score(iris.data, iris.target), 2))
```

## Strong and weak points

**Good:** easy to explain, no scaling, handles numbers and categories, finds interactions by itself.

**Bad:** it learns by heart if you let it. A tree without limits makes a leaf for every example. And it is **unstable**: change a few examples and a very different tree grows.

```py run Without a limit, it learns by heart
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
X, y = load_breast_cancer(return_X_y=True)
a, b, c, d = train_test_split(X, y, random_state=1, stratify=y)
for depth in (1, 3, None):
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(a, c)
    print(f"max_depth={depth}: {t.get_n_leaves():>2} leaves, training {t.score(a, c):.2f}, test {t.score(b, d):.2f}")
```

## Keep it small

- `max_depth`, `min_samples_leaf`: stop early.
- **Pruning** (`ccp_alpha`): grow it fully, then cut branches that don’t pay for themselves.

A tree predicts steps, not smooth curves, and it can’t go beyond what it has seen: a tree trained on flats up to 200 square metres gives a 500 square metre villa the price of the largest flat.

Single trees are rarely the best model. Hundreds of them together often are: see [random forests](#random-forests) and [boosting](#boosting).

?? A node holds 50 yes and 50 no. Another holds 90 yes and 10 no. Which has the higher Gini?
+ The first: it is the most mixed
- The second
- Both the same
>> $1 - 0.5^2 - 0.5^2 = 0.5$ against $1 - 0.9^2 - 0.1^2 = 0.18$.

@src R2D3: A visual introduction to machine learning | https://r2d3.us/visual-intro-to-machine-learning-part-1/
@src MLU-Explain: Decision trees | https://mlu-explain.github.io/decision-tree/
@src scikit-learn: Decision trees | https://scikit-learn.org/stable/modules/tree.html

=== random-forests | Random forests | 1 | decision-trees

Ask one friend for the weight of an ox and you get a poor guess. Ask 500 people and take the average, and you get remarkably close. A random forest does this with trees.

## Why averaging helps

One deep tree has little bias and a lot of variance: it changes wildly with the data. Average many of them and the variance falls, **if they make different mistakes**. With a correlation $\rho$ between trees, the variance of the average is

$$\rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2$$

More trees ($B$) shrink only the second part. So the trick is to make the trees **different** from each other.

## Two sources of difference

1. **Bagging:** each tree gets its own sample, drawn with replacement. About 37% of the examples are left out each time.
2. **Random features:** at each split, a tree may choose only from a few random features. Otherwise all trees would begin with the same strong question.

@diagram forest-vote | Many trees, one vote

```py run One tree, and 300
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
X, y = load_breast_cancer(return_X_y=True)
print("one tree:", cross_val_score(DecisionTreeClassifier(random_state=0), X, y, cv=5).mean().round(3))
forest = RandomForestClassifier(300, oob_score=True, random_state=0)
print("forest:  ", cross_val_score(forest, X, y, cv=5).mean().round(3))
print("free estimate from left-out examples:", round(forest.fit(X, y).oob_score_, 3))
```

The examples a tree didn’t see test it for free. This is the **out-of-bag** score.

## Settings

| Setting | Meaning | Hint |
|---|---|---|
| `n_estimators` | number of trees | More never hurts the quality, only the time. 300 is a good start |
| `max_features` | features per split | `"sqrt"` for classes; try a third for numbers |
| `min_samples_leaf` | smallest leaf | 1 to 10. Larger is smoother |

A forest is hard to break: the defaults are nearly always decent. That makes it a very good second model, right after a linear one.

## Which features matter?

`feature_importances_` is quick, but it prefers features with many different values. **Permutation importance** on new data is more honest: shuffle one column and see how much worse the model gets. See [explaining models](#explain-models).

?? You go from 300 to 3,000 trees. What happens?
- The forest overfits
+ The result hardly changes, and it takes ten times as long
- The bias falls
>> The average has already settled. More trees reduce only the part of the variance that comes from chance.

@src Breiman (2001): Random Forests | https://doi.org/10.1023/A:1010933404324
@src MLU-Explain: Random forest | https://mlu-explain.github.io/random-forest/
@src scikit-learn: Ensembles | https://scikit-learn.org/stable/modules/ensemble.html

=== boosting | Gradient boosting | 2 | decision-trees, gradient-descent

In a forest, all trees work side by side. In boosting they work one after another, and each corrects the mistakes of those before it. For tables, this is still the method to beat.

## The recipe

1. Start with a simple guess, such as the mean.
2. Look at the mistakes that are left.
3. Train a **small** tree to predict these mistakes.
4. Add a small part of its answer to the model.
5. Go back to 2, a few hundred times.

@chart boosting-steps | Small steps add up

Formally it is [gradient descent](#gradient-descent), not on weights, but on the predictions. Each tree points in the direction of the negative gradient of the loss. That is why it works with any loss: squared error, log loss, quantiles, ranking.

$$F_m(x) = F_{m-1}(x) + \eta \, h_m(x)$$

```py run From scratch
import numpy as np
from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 6, 200))[:, None]
y = np.sin(x[:, 0]) + rng.normal(0, 0.1, 200)

prediction, rate = np.full(200, y.mean()), 0.1
for step in range(1, 101):
    mistakes = y - prediction
    prediction += rate * DecisionTreeRegressor(max_depth=2).fit(x, mistakes).predict(x)
    if step in (1, 10, 30, 100):
        print(f"after {step:>3} trees: error {np.sqrt(np.mean((y - prediction) ** 2)):.3f}")
```

## Three famous libraries

| Library | Known for |
|---|---|
| **XGBoost** | Uses second derivatives and a penalty on the trees. Made boosting popular |
| **LightGBM** | Very fast. Grows the leaf that helps most, and groups values into bins |
| **CatBoost** | Handles categories well, with good defaults |

scikit-learn has `HistGradientBoosting…`, which works like LightGBM and handles missing values without filling.

## Settings that matter

- **Learning rate** (0.01 to 0.1) and **number of trees** belong together: half the rate needs about twice the trees.
- **Stop early:** watch the validation error and stop when it hasn’t improved for 50 rounds. Unlike a forest, boosting **does** overfit with too many trees.
- **Small trees:** depth 3 to 8.
- **Chance:** use 80% of the rows and columns for each tree.

```py run Early stopping finds the number of trees
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
X, y = make_classification(6000, 20, n_informative=10, n_clusters_per_class=4, flip_y=0.03, random_state=0)
a, b, c, d = train_test_split(X, y, random_state=0)
boost = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=2000, early_stopping=True, random_state=0)
for model in (LogisticRegression(), RandomForestClassifier(200, random_state=0), boost):
    print(f"{type(model).__name__:<32}{model.fit(a, c).score(b, d):.3f}")
print("stopped after", boost.n_iter_, "trees")
```

## Trees or neural networks for tables?

In many comparisons, boosted trees win on tables of ordinary size, with less work. Neural networks catch up with very large tables, or when text and images are part of the row. Newer **foundation models for tables**, such as TabPFN, do well on small ones without any training. See [tables today](#tabular).

?? Why does boosting use small trees, when a random forest uses deep ones?
- Small trees are more exact
+ Each tree only corrects a little, and the bias falls step by step
- Deep trees don’t fit into memory
>> A forest needs trees with low bias and averages away the variance. Boosting starts with high bias and removes it step by step.

@src Chen and Guestrin: XGBoost | https://arxiv.org/abs/1603.02754
@src How to explain gradient boosting | https://explained.ai/gradient-boosting/
@src LightGBM: Parameters tuning | https://lightgbm.readthedocs.io/en/latest/Parameters-Tuning.html
@src Grinsztajn and others: Why do tree-based models still outperform deep learning on tabular data? | https://arxiv.org/abs/2207.08815

=== ensembles | Combine models | 2 | random-forests, boosting

Two good models that make different mistakes are better together. Forests and boosting combine trees. You can also combine whole models of different kinds.

## Three ways

- **Voting or averaging.** Average the probabilities. Simple, and surprisingly hard to beat.
- **Weighted averaging.** Better models count more. Choose the weights on validation data.
- **Stacking.** A small second model learns how to combine the first ones.

@diagram stacking | A model that listens to other models

## Do stacking without a leak

The second model must learn from predictions on data the first models had **not** seen. Otherwise it trusts the one that learned by heart. So use cross-validation: each example is predicted by models trained on the other folds. scikit-learn does this inside `StackingClassifier`.

```py run Three models, alone and together
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
X, y = make_classification(1200, 20, n_informative=8, n_redundant=4, flip_y=0.05, random_state=3)
parts = [("forest", RandomForestClassifier(150, random_state=0)),
         ("svm", make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))),
         ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(15)))]
together = [("average", VotingClassifier(parts, voting="soft")), ("stacking", StackingClassifier(parts, LogisticRegression()))]
for name, model in parts + together:
    print(f"{name:<9}{cross_val_score(model, X, y, cv=4).mean():.3f}")
```

Here the gain over the best single model is tiny. That is quite normal.

## Is it worth it?

In competitions, nearly always. In a product, often not: three models mean three times the cost, the delay and the things that can break, for perhaps half a point. One middle way is to let the large ensemble teach a small model. That is [distillation](#distillation).

?? When does averaging two models help the most?
- When they are nearly the same
+ When both are good and make different mistakes
- When one is much worse than the other
>> Mistakes only cancel out when they differ. Two copies of the same model bring nothing.

@src scikit-learn: Voting and stacking | https://scikit-learn.org/stable/modules/ensemble.html#voting-classifier
@src scikit-learn: Ensembles | https://scikit-learn.org/stable/modules/ensemble.html

=== imbalance | When one class is rare | 2 | classification-metrics

Fraud, illness, broken machines: the interesting cases are rare. A model that ignores them has high accuracy and no use.

## First, measure properly

Forget accuracy. Use precision, recall, and the average precision. Split with `stratify`, so that each part has some rare cases.

## Then try the simple things

1. **Move the threshold.** Often this is all you need. With 1% positives, few probabilities are above 0.5, even if the model ranks them perfectly.
2. **Class weights.** Make a mistake on a rare case cost more: `class_weight="balanced"`.
3. **Collect more rare cases.** Worth more than any trick.

```py run Threshold or weights?
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
X, y = make_classification(40_000, 12, n_informative=5, weights=[0.98], flip_y=0.002, class_sep=0.9, random_state=2)
a, b, c, d = train_test_split(X, y, stratify=y, random_state=0)
plain = LogisticRegression(max_iter=1000).fit(a, c).predict_proba(b)[:, 1]
weighted = LogisticRegression(max_iter=1000, class_weight="balanced").fit(a, c).predict_proba(b)[:, 1]
for name, p, limit in (("plain, limit 0.5", plain, 0.5), ("plain, limit 0.05", plain, 0.05), ("weighted, limit 0.5", weighted, 0.5)):
    print(f"{name:<21} precision {precision_score(d, p > limit):.2f}  recall {recall_score(d, p > limit):.2f}  average precision {average_precision_score(d, p):.2f}")
```

Look at the last column: the weights did not make the model **rank** any better, here even a little worse. Mostly, they do the same as moving the threshold.

## Changing the data

- **Undersampling:** throw away some of the common cases. Good when you have millions.
- **Oversampling:** repeat rare cases.
- **SMOTE:** invent new rare cases between existing ones. Popular in courses. In careful comparisons it rarely beats a strong model with a good threshold.

Do this only to the **training** part, inside each fold. Never to the test set.

After any of these, the probabilities no longer match reality: the model believes the rare thing is common. If you need real probabilities, correct them or [calibrate](#calibration).

## Extremely rare

With only a handful of examples, don’t classify. Describe what is normal, and look for what doesn’t fit: [anomaly detection](#anomalies).

?? A model ranks frauds well, but finds almost none at the threshold 0.5. What do you do first?
- SMOTE
+ Lower the threshold, based on the cost of each mistake
- A larger model
>> The ranking is already good. Only the cut is in the wrong place.

@src imbalanced-learn: Common pitfalls | https://imbalanced-learn.org/stable/common_pitfalls.html
@src van den Goorbergh and others: The harm of class imbalance corrections | https://arxiv.org/abs/2202.09101
@src Google ML Crash Course: Imbalanced datasets | https://developers.google.com/machine-learning/crash-course/overfitting/imbalanced-datasets

=== calibration | Probabilities you can trust | 2 | classification-metrics

If a forecast says “70% rain” on a hundred days, it should rain on about seventy. A model whose probabilities work like that is **calibrated**. Many good classifiers aren’t.

## See it

Sort the predictions into groups: all around 10%, all around 20%, and so on. In each group, compare the promise with what happened. Draw it, and you have a **reliability diagram**. On the diagonal, promise and reality agree.

@chart reliability | Promise against reality

```py run Who can be trusted?
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
X, y = make_classification(20_000, 20, n_informative=3, n_redundant=10, random_state=0)
a, b, c, d = train_test_split(X, y, train_size=5000, random_state=0)

def gap(p):          # expected calibration error: average distance between promise and reality
    bins = np.clip((p * 10).astype(int), 0, 9)
    return sum(abs(p[bins == i].mean() - d[bins == i].mean()) * (bins == i).mean() for i in range(10) if (bins == i).any())

for name, m in (("logistic", LogisticRegression()), ("naive Bayes", GaussianNB()), ("naive Bayes, calibrated", CalibratedClassifierCV(GaussianNB(), method="isotonic"))):
    p = m.fit(a, c).predict_proba(b)[:, 1]
    print(f"{name:<25} gap {gap(p):.3f}  Brier {brier_score_loss(d, p):.3f}  AUC {roc_auc_score(d, p):.3f}")
```

Naive Bayes counts related features several times and becomes much too sure. Calibration repairs that, and the ranking (AUC) stays about the same.

## Repair it

Train a small extra step on data the model hasn’t seen:

- **Platt scaling:** a sigmoid. Works with little data.
- **Isotonic regression:** any curve that only goes up. Needs over a thousand examples.
- **Temperature scaling:** divide the scores of a neural network by one number $T$. Large networks are often too sure, and this simple fix works well.

## When does it matter?

When the number itself is used. “Expected loss = probability × amount” needs real probabilities. So does passing doubtful cases to a person, or combining several models. If you only need a ranking, it doesn’t matter.

The **Brier score** is the mean squared difference between probability and result. It rewards both good ranking and honest numbers.

?? A model says 90% for a thousand customers. 700 of them cancel. What is it?
+ Too confident
- Too careful
- Calibrated
>> It promised 900 and got 700. It may still rank customers well.

@src Guo and others: On Calibration of Modern Neural Networks | https://arxiv.org/abs/1706.04599
@src scikit-learn: Probability calibration | https://scikit-learn.org/stable/modules/calibration.html

=== tuning | Tune the settings | 2 | validation

Weights are learned from data. **Hyperparameters** are the settings you choose before: the depth of a tree, the learning rate, the strength of a penalty. Finding good ones is a search.

## Three ways to search

| Method | How | When |
|---|---|---|
| **Grid** | Every combination of a list | 1 or 2 settings |
| **Random** | Random combinations | The sensible default |
| **Bayesian** | A model guesses what to try next | Each try is expensive |

Why is random better than a grid? Usually only one or two settings matter, and you don’t know which. A 3 × 3 grid tries only three values of the important one. Nine random points try nine.

@chart grid-random | Nine tries, two ways

```py run Random search on a logarithmic scale
from scipy.stats import loguniform, randint
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.svm import SVC
X, y = load_digits(return_X_y=True)
a, b, c, d = train_test_split(X, y, random_state=0)
search = RandomizedSearchCV(SVC(), {"C": loguniform(1e-2, 1e3), "gamma": loguniform(1e-5, 1e-1)}, n_iter=25, cv=3, random_state=0).fit(a, c)
print("a first guess (C=1, gamma=1/64):", round(SVC(gamma="auto").fit(a, c).score(b, d), 3))
print("best found:", round(search.score(b, d), 3), {k: float(f"{v:.2g}") for k, v in search.best_params_.items()})
```

Use a **logarithmic** scale for learning rates and penalties: 0.001, 0.01, 0.1. The step from 0.001 to 0.002 matters as much as from 0.1 to 0.2.

## Stop bad tries early

Most settings show quickly that they are poor. **Successive halving** and **Hyperband** give every try a small budget, drop the worse half, and double the budget for the rest. [Optuna](https://optuna.org/) combines this with a clever search.

## The best score is too good

Try 500 settings and take the best validation score: part of it is luck. The more you try, the larger that part. So keep a test set aside. If you must also estimate the quality with cross-validation, put one inside the other (**nested cross-validation**).

## What to tune first

1. For boosting: learning rate with early stopping, then the size of the trees, then the shares of rows and columns.
2. For neural networks: the learning rate. Then the learning rate again.
3. Before any of it: better data and features. They usually bring more.

?? You have a budget of 50 runs and six settings. What do you choose?
- A grid with two values for each
+ Random or Bayesian search
- Tune one after the other, each alone
>> A grid would need 64 runs for only two values each. Tuning one by one misses combinations.

@src Bergstra and Bengio: Random Search for Hyper-Parameter Optimization | https://www.jmlr.org/papers/v13/bergstra12a.html
@src Google: Deep Learning Tuning Playbook | https://github.com/google-research/tuning_playbook
@src scikit-learn: Tuning the hyper-parameters | https://scikit-learn.org/stable/modules/grid_search.html

=== pipelines | Pipelines in scikit-learn | 2 | validation, features

A pipeline ties the preparation and the model together into one object. You fit it once, and it can’t leak.

## Why bother?

Without one, you must remember to fill, scale and encode the test data with values learned from the training data, in every fold, and again in production. Someone will forget.

```py run Numbers and categories, each with its own treatment
import numpy as np, pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(0)
n = 1000
people = pd.DataFrame({"age": rng.integers(18, 80, n).astype(float), "visits": rng.poisson(4, n).astype(float),
                       "plan": rng.choice(["free", "basic", "pro"], n)})
stays = rng.random(n) < 1 / (1 + np.exp(-(0.5 * people.visits - 2 + (people.plan == "pro"))))
people.loc[rng.random(n) < 0.1, "age"] = np.nan

prepare = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), make_column_selector(dtype_include="number")),
    (OneHotEncoder(handle_unknown="ignore"), ["plan"]))
model = make_pipeline(prepare, LogisticRegression())
print("cross-validated AUC:", cross_val_score(model, people, stays, scoring="roc_auc").mean().round(3))

model.fit(people, stays)
new = pd.DataFrame({"age": [None], "visits": [9.0], "plan": ["student"]})    # a gap, and a plan it has never seen
print("chance to stay:", model.predict_proba(new)[0, 1].round(2))
```

`handle_unknown="ignore"` matters. New categories *will* appear.

## The pattern behind scikit-learn

Everything follows three verbs:

- `fit(X, y)` learns from data.
- `transform(X)` changes data, for scalers and encoders.
- `predict(X)` answers, for models.

Because all parts speak the same language, you can put them together freely, and tune the whole: `{"logisticregression__C": [0.1, 1, 10]}`.

## Your own step

Wrap a function in `FunctionTransformer`, or write a class with `fit` and `transform`. Whatever `fit` learns, store in a name that ends with an underscore.

## Save it

`joblib.dump(model, "model.joblib")` stores the whole pipeline. Two warnings. Load it with the **same version** of scikit-learn. And never load such a file from someone you don’t trust: opening it can run any code. [skops](https://skops.readthedocs.io/) is a safer format.

!!! Put every step that learns from data inside the pipeline. Then cross-validation, the final test and production all do the same thing.

?? During cross-validation, when does the scaler in a pipeline learn its mean?
- Once, on all the data
+ In each fold, on the training part only
- On the validation part
>> That’s the point of a pipeline: nothing from the validation part reaches the training.

@src scikit-learn: Pipelines and composite estimators | https://scikit-learn.org/stable/modules/compose.html
@src scikit-learn: Model persistence | https://scikit-learn.org/stable/model_persistence.html
@src Inria: scikit-learn MOOC | https://inria.github.io/scikit-learn-mooc/

=== explain-models | Explain a model | 2 | random-forests

“The computer says no” isn’t an answer. Explanations help you find mistakes, win trust, and, for some decisions, obey the law.

## Two questions

- **Global:** which features matter to the model overall?
- **Local:** why did *this* person get *this* result?

The best explanation is a model that needs none: a short list of weights, a small tree. Try one first. The loss in quality is often tiny.

## Permutation importance

Shuffle one column in the test data. How much worse does the model get? If nothing happens, the model doesn’t need it.

```py run Find the useless column
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0)
size, rooms, noise = rng.uniform(30, 150, 800), rng.integers(1, 6, 800), rng.normal(size=800)
price = 3 * size + 20 * rooms + rng.normal(0, 20, 800)
X = np.c_[size, rooms, noise]
a, b, c, d = train_test_split(X, price, random_state=0)
forest = RandomForestRegressor(200, random_state=0).fit(a, c)
for name, value in zip(["size", "rooms", "noise"], permutation_importance(forest, b, d, random_state=0).importances_mean):
    print(f"{name:<6} {value:.3f}")
```

**Careful:** if two columns say almost the same, shuffling one does little, because the other steps in. Both then look unimportant.

## Shapley values

This idea comes from game theory. Three friends share a taxi: how do you split the bill fairly? Work out how much each adds, in every possible order, and take the average.

For a model: how much does each feature move this prediction away from the average prediction? **SHAP** computes this, and it is fast for trees. The parts add up exactly:

$$f(x) = \mathbb{E}[f] + \phi_1 + \phi_2 + \dots + \phi_n$$

```py run Shapley values by hand for a tiny model
from itertools import permutations
average = {"size": 80, "rooms": 3}
flat = {"size": 120, "rooms": 2}
price = lambda v: 3 * v["size"] + 20 * v["rooms"] + 0.2 * v["size"] * v["rooms"]

share = dict.fromkeys(flat, 0.0)
orders = list(permutations(flat))
for order in orders:
    v = dict(average)
    for feature in order:
        before = price(v); v[feature] = flat[feature]
        share[feature] += (price(v) - before) / len(orders)
print("average flat", price(average), "| this flat", price(flat))
print({k: round(s, 1) for k, s in share.items()}, "| sum", round(sum(share.values()), 1))
```

## Other tools

- **Partial dependence** and **ICE plots:** how does the prediction change as one feature moves?
- **LIME:** fits a simple model around one example. Quick, but it can give another answer each time.
- **Counterfactuals:** “With 300 euros more income, you would have got the loan.” Often the most useful answer for the person concerned.

## What an explanation isn’t

It explains the **model**, not the world. If the model learned that people with umbrellas live longer, SHAP will say so faithfully. For causes, you need [causal methods](#causality).

?? Two features are nearly identical. Permutation importance is low for both. What does that mean?
- Neither is useful
+ Maybe both are: each can replace the other
- The model is broken
>> When one is shuffled, the model still has the other. Shuffle them together to see their joint value.

@src Molnar: Interpretable Machine Learning, free online | https://christophm.github.io/interpretable-ml-book/
@src Lundberg and Lee: SHAP | https://arxiv.org/abs/1705.07874
@src Rudin: Stop explaining black box models for high stakes decisions | https://arxiv.org/abs/1811.10154

=== compare-models | Compare models fairly | 3 | validation, hypothesis-tests

Model B scores 84.1 and model A 83.6. Is B better, or lucky? This lesson is about not fooling yourself with small differences.

## Use the pairing

Both models answered the **same** questions, so look at the cases where they disagree. If B fixes 60 of A’s mistakes and adds 30 new ones, that is strong evidence. If it fixes 60 and adds 55, it isn’t. This is **McNemar’s test**.

```py run The same difference, two different stories
from scipy.stats import binomtest
for only_a_right, only_b_right in ((55, 60), (5, 10), (30, 60)):
    p = binomtest(only_b_right, only_a_right + only_b_right).pvalue
    print(f"only A right: {only_a_right}, only B right: {only_b_right} → p = {p:.3f}")
```

## Bootstrap the difference

For any measure (F1, AUC, a rating), draw test cases with replacement, and compute the **difference** on the same draw for both.

```py run An interval for the difference
import numpy as np
rng = np.random.default_rng(0)
hard = rng.random(1000)                                    # some questions are hard for both
a, b = hard + rng.normal(0, .2, 1000) < .82, hard + rng.normal(0, .2, 1000) < .85
pick = rng.integers(0, 1000, size=(10_000, 1000))
paired = b[pick].mean(1) - a[pick].mean(1)
alone = b[pick].mean(1) - a[rng.permuted(pick, axis=0)].mean(1)
print(f"A {a.mean():.3f}  B {b.mean():.3f}")
print("paired interval:  ", np.percentile(paired, [2.5, 97.5]).round(3))
print("ignoring the pairs:", np.percentile(alone, [2.5, 97.5]).round(3))
```

Using the pairs makes the interval narrower with the same data.

## Beware of the folds

Scores from 10-fold cross-validation aren’t independent: the training sets overlap. An ordinary t-test on them is far too optimistic. Use the corrected version by Nadeau and Bengio, or a paired test on one large test set.

## Seeds are not data

Neural networks give a different result with each starting seed. Compare several seeds for **both** models, and report the mean and spread. A paper that compares its best run with someone else’s average proves nothing. And give the old model the same amount of tuning as your own.

## The benchmark wears out

When thousands of people work on the same test set for years, they fit their ideas to it. New models look better than they are. Refresh test sets, and keep a private one.

## Statistically better is not enough

Is the difference worth it? Ask what half a point means in euros, time or patients. Then add what the new model costs to run and to maintain.

?? On 1,000 questions, A and B disagree on 20. B is right on 12 of these. Is B better?
- Yes, clearly
+ You can’t tell. 12 of 20 is easily luck
- No, A is better
>> A fair coin gives 12 or more heads in 20 tosses about a quarter of the time.

@src Dietterich (1998): Approximate statistical tests for comparing classifiers | https://doi.org/10.1162/089976698300017197
@src Raschka: Model evaluation, model selection, and algorithm selection | https://arxiv.org/abs/1811.12808
@src Miller: Adding error bars to evals | https://arxiv.org/abs/2411.00640
