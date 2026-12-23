%% Statistics | Foundations | teal | From a few numbers to a careful conclusion: estimates, tests, experiments, Bayesian thinking, and cause and effect.

=== describe-data | Describe data with a few numbers | 1

A thousand numbers are too many to look at. Descriptive statistics boils them down to a few. Which few you choose can change the story.

## The middle

- **Mean:** add up and divide. Every value counts, so one extreme value can move it a lot.
- **Median:** the one in the middle when sorted. It doesn’t care how extreme the extremes are.
- **Mode:** the most common value. The only choice for categories.

```py run One rich guest
import numpy as np
incomes = np.array([28, 31, 33, 35, 38, 41, 44]) * 1000
print("before:", incomes.mean().round(), np.median(incomes))
with_guest = np.append(incomes, 5_000_000)
print("after: ", with_guest.mean().round(), np.median(with_guest))
```

If mean and median are far apart, the data has a long tail. Report the median, or both.

## The spread

- **Standard deviation** $s = \sqrt{\frac{1}{n-1}\sum (x_i - \bar{x})^2}$: the typical distance from the mean.
- **Interquartile range:** the width of the middle half. It is safe against extremes.
- **Percentiles:** “95% of requests are answered within 200 ms” says far more than an average.

Why $n - 1$ and not $n$? The mean was worked out from the same data, so the values lie a little closer to it than to the true mean. Dividing by $n - 1$ corrects that. NumPy divides by $n$ unless you write `ddof=1`. pandas divides by $n - 1$.

## Two variables

**Correlation** goes from −1 to 1 and measures how well a *straight line* describes the relation.

- **Pearson:** the usual one, for straight lines. Extremes disturb it.
- **Spearman:** works on ranks. It sees any relation that keeps going up, or down.

Always draw the scatter plot too. [Anscombe’s quartet](#plotting) shows why.

## Simpson’s paradox

A trend can reverse when you put groups together. This is a real study of two treatments for kidney stones:

```py run Which treatment is better?
import pandas as pd
d = pd.DataFrame({"treatment": ["A", "A", "B", "B"], "stones": ["small", "large"] * 2,
                  "cured": [81, 192, 234, 55], "patients": [87, 263, 270, 80]})
d["rate"] = (d.cured / d.patients).round(2)
print(d.pivot(index="stones", columns="treatment", values="rate"))
total = d.groupby("treatment")[["cured", "patients"]].sum()
print((total.cured / total.patients).round(2))
```

A is better for small stones **and** for large ones, yet B looks better overall. The reason: doctors gave A to the harder cases. Before you compare two groups, ask how things got into them.

?? Response times of a website: mean 900 ms, median 120 ms. What is going on?
+ A few requests are extremely slow
- Most requests take about 900 ms
- The measurement is broken
>> Half of all requests need less than 120 ms. A small number of very slow ones pulls the mean up. Look at the 95th and 99th percentiles.

@src Charig and others (1986): the kidney stone study | https://doi.org/10.1136/bmj.292.6524.879
@src OpenIntro Statistics, free online | https://www.openintro.org/book/os/
@src Khan Academy: Statistics and probability | https://www.khanacademy.org/math/statistics-probability

=== sampling | Samples and the central limit theorem | 1 | distributions

You want to know something about all customers, but can only ask 500. Statistics exists because of this gap.

## Population and sample

The **population** is everything you care about. The **sample** is what you have. A number from the sample (a **statistic**) is a guess for the number in the population (a **parameter**).

A good sample is **random**: everyone has the same chance to be in it. A large sample can’t repair a bad way of choosing. In 1936, a magazine asked over two million people about the US election and got it wrong, because its lists came from phone books and car owners, and because mostly angry people replied.

Common traps:

- **Selection bias:** those you can reach differ from the others.
- **Survivorship bias:** you only see the ones that made it. Advice from successful founders ignores those who did the same and failed.
- **Non-response:** those who answer differ from those who don’t.

## The average of a sample also varies

Take another sample and you get another average. How much do these averages differ from each other? That spread is the **standard error**:

$$SE = \frac{s}{\sqrt{n}}$$

The square root is bad news: to halve the uncertainty, you need **four times** as much data.

## The central limit theorem

Take many samples and draw all their averages. The picture is a bell, even if the data itself looks nothing like one.

@chart clt | Averages turn into a bell

```py run Very skewed data, well-behaved averages
import numpy as np
from scipy.stats import skew
rng = np.random.default_rng(0)
for n in (1, 5, 30, 200):
    means = rng.exponential(10, size=(50_000, n)).mean(axis=1)
    print(f"n={n:>3}  spread of the averages {means.std():5.2f}  expected {10 / np.sqrt(n):5.2f}  skew {skew(means):.2f}")
```

This is why so many formulas use the normal distribution. It needs a finite variance, though. With very heavy tails, it takes far longer or doesn’t work at all.

## The bootstrap

No formula for your statistic? Pretend that your sample is the population. Draw from it again and again, **with replacement**, and see how much the result varies.

```py run How sure are we about a median?
import numpy as np
rng = np.random.default_rng(1)
prices = rng.lognormal(3, 0.6, 80)
medians = [np.median(rng.choice(prices, len(prices))) for _ in range(5000)]
print(f"median {np.median(prices):.1f}, 95% interval {np.percentile(medians, 2.5):.1f} to {np.percentile(medians, 97.5):.1f}")
```

It works for almost anything: a median, a ratio, the accuracy of a model.

?? A survey of 400 people has a margin of error of 5 points. How many people do you need for 2.5 points?
- 800
+ 1,600
- 160,000
>> The error shrinks with the square root of the number. Half the error needs four times the people.

@src Seeing Theory: Central limit theorem | https://seeing-theory.brown.edu/probability-distributions/index.html
@src OpenIntro Statistics, chapter 5 | https://www.openintro.org/book/os/
@src Efron and Hastie: Computer Age Statistical Inference, free online | https://hastie.su.domains/CASI/

=== estimation | Estimating: likelihood and MAP | 2 | sampling, derivatives

You toss a coin 10 times and get 7 heads. What is your best guess for the chance of heads? The way you answer is the same way most models are trained.

## Maximum likelihood

Ask of every possible value: *if this were true, how likely is the data I saw?* Take the value with the highest answer.

$$\hat\theta = \arg\max_\theta \; p(\text{data} \mid \theta) = \arg\max_\theta \sum_i \log p(x_i \mid \theta)$$

We use the logarithm because a product of thousands of small numbers becomes zero in a computer. A sum of logs doesn’t, and its maximum is in the same place.

For the coin: $\hat p = 7/10$. As expected, but now we have a method that works for any model.

@chart likelihood | Which coin explains the data best?

## Where the loss functions come from

Suppose the errors of your model are normally distributed. Then maximum likelihood **is** the same as minimising the squared error. For yes-or-no data, it is the same as minimising [cross-entropy](#information). The well-known losses are not a matter of taste. Each contains an assumption about the noise.

| Assumption about the noise | Loss |
|---|---|
| Normal | Squared error |
| Laplace (more extremes) | Absolute error |
| Bernoulli or categorical | Cross-entropy |
| Poisson | Poisson loss, for counts |

## MAP: add what you knew before

Three tosses, three heads. Maximum likelihood says: the coin *always* lands on heads. That is silly, because you know something about coins.

**Maximum a posteriori** includes this knowledge as a **prior**:

$$\hat\theta = \arg\max_\theta \; \log p(\text{data} \mid \theta) + \log p(\theta)$$

The extra term is exactly what machine learning calls [regularisation](#regularisation). A normal prior on the weights gives ridge regression, and a Laplace prior gives the lasso.

```py run Three heads in a row
heads, tosses = 3, 3
# A prior worth ten earlier tosses: 5 heads, 5 tails
print("likelihood only:", heads / tosses)
print("with the prior: ", (heads + 5) / (tosses + 10))
heads, tosses = 3000, 3000
print("with much data: ", round((heads + 5) / (tosses + 10), 3))
```

With much data, the prior hardly matters. With little, it saves you.

## Good estimates

- **Bias:** is it right on average?
- **Variance:** how much does it change from sample to sample?
- **Consistent:** does it get closer to the truth with more data?

A small bias is often worth it if the variance falls a lot. That trade is the topic of [bias and variance](#bias-variance).

?? Why do we maximise the *log* of the likelihood?
- It gives a better answer
+ Sums are easier and safer to compute than products, and the maximum stays in the same place
- Probabilities can’t be multiplied
>> The logarithm always rises, so it moves no maximum. It only makes the numbers manageable.

@src Stanford CS229: main notes, chapters 1 and 2 | https://cs229.stanford.edu/main_notes.pdf
@src Murphy: Probabilistic Machine Learning, free online | https://probml.github.io/pml-book/book1.html
@src Dive into Deep Learning: Maximum likelihood | https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/maximum-likelihood.html

=== confidence | Confidence intervals | 1 | sampling

“Conversion rose by 2%” is half a sentence. The other half is how sure you are: “between 0.5% and 3.5%”.

## What it is

A 95% confidence interval for a mean is roughly

$$\bar{x} \pm 1.96 \cdot \frac{s}{\sqrt{n}}$$

For small samples, a slightly wider number from the $t$ distribution replaces 1.96.

## What it means, exactly

If you repeated the whole study many times and made an interval each time, about 95% of the intervals would contain the true value.

@chart intervals | Fifty studies, fifty intervals

It does **not** say “there is a 95% chance that the true value is in *this* interval”. The true value is fixed, and your interval either has it or not. If you want to say the other sentence, you need [Bayesian statistics](#bayesian).

```py run Check the promise
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
hit = 0
for _ in range(10_000):
    sample = rng.normal(50, 12, size=25)
    low, high = stats.t.interval(0.95, df=24, loc=sample.mean(), scale=stats.sem(sample))
    hit += low < 50 < high
print(f"The interval contained the true mean in {hit / 10_000:.1%} of studies")
```

## For a share

For a share $\hat p$ (clicks, defects, right answers), the simple formula $\hat p \pm 1.96\sqrt{\hat p (1 - \hat p)/n}$ fails when $n$ is small or $\hat p$ is near 0 or 1. Use the **Wilson** interval.

```py run Zero mistakes in 30 tests
from statsmodels.stats.proportion import proportion_confint
for method in ("normal", "wilson"):
    low, high = proportion_confint(0, 30, method=method)
    print(f"{method:>6}: {low:.1%} to {high:.1%}")
```

The simple formula claims that an error rate of zero is certain. Wilson says it could well be over 10%. Remember this when somebody shows you a perfect score on 30 examples.

!!! Put an interval on every number you report, including the accuracy of a model.

?? Model A is right in 82 of 100 cases and model B in 85 of 100. What can you say?
- B is better
- A and B are equally good
+ The difference is too small for this amount of data
>> With 100 cases, each accuracy is uncertain by about 7 points in both directions. You need more cases, or a [paired test](#compare-models).

@src Statistics Done Wrong, free online | https://www.statisticsdonewrong.com/
@src statsmodels: Proportions | https://www.statsmodels.org/stable/stats.html
@src OpenIntro Statistics, chapter 5 | https://www.openintro.org/book/os/

=== hypothesis-tests | Hypothesis tests | 2 | confidence

You see a difference. Is it real, or luck? A test asks how surprising your data would be if there were no difference at all.

## The logic

1. Assume that nothing is going on. This is the **null hypothesis**.
2. Work out how likely a result at least this extreme would be. This is the **p-value**.
3. If it is very unlikely (often: below 0.05), you reject the null hypothesis.

It works like a court: innocent until the evidence is too strong. And “not guilty” is not “proven innocent”. A large p-value means *not enough evidence*, not *no effect*.

## The easiest test to understand

Shuffle the labels. If the groups don’t matter, shuffling changes nothing.

```py run A permutation test
import numpy as np
rng = np.random.default_rng(0)
old = np.array([12.1, 14.3, 11.8, 13.0, 12.5, 13.9, 12.8, 13.3])   # minutes on the site
new = np.array([14.0, 15.1, 13.2, 14.8, 13.7, 15.5, 13.1, 14.4])
seen = new.mean() - old.mean()

everyone, larger = np.concatenate([old, new]), 0
for _ in range(20_000):
    rng.shuffle(everyone)
    larger += abs(everyone[:8].mean() - everyone[8:].mean()) >= abs(seen)
print(f"difference {seen:.2f} minutes, p = {larger / 20_000:.4f}")
```

Only few shuffles gave a difference this large. Luck alone is a poor explanation.

## Which classical test?

| You compare | Test |
|---|---|
| Two averages | Welch’s t-test |
| The same people before and after | Paired t-test |
| Three or more averages | ANOVA, then pairs |
| Counts in categories | Chi-squared |
| Two groups, strange distribution | Mann–Whitney, or a permutation test |

## Two ways to be wrong

| | No real effect | Real effect |
|---|---|---|
| **You say “effect”** | False alarm (type I), rate $\alpha$ | Right. The chance of this is the **power** |
| **You say “nothing found”** | Right | Missed (type II), rate $\beta$ |

## What a p-value is not

- **Not** the probability that the null hypothesis is true.
- **Not** the size of the effect. With a million users, a useless difference of 0.01% is “significant”. Always report the effect and its interval.
- **Not** a magic border. 0.049 and 0.051 say nearly the same.

## Testing many things

Test 20 things that do nothing, and on average one looks “significant” at 0.05. Trying things until one works is called **p-hacking**.

@chart many-tests | The chance of at least one false alarm

Say in advance what you will test. If you must test many things, correct for it: divide $\alpha$ by the number of tests (**Bonferroni**, strict), or limit the share of false discoveries (**Benjamini–Hochberg**, milder).

?? A test gives p = 0.30. What do you conclude?
- There is no effect
+ The data doesn’t show an effect. There may still be one
- There is a 30% chance of an effect
>> Absence of evidence is not evidence of absence. Perhaps the sample was too small.

@src The ASA Statement on p-Values | https://doi.org/10.1080/00031305.2016.1154108
@src Statistics Done Wrong, free online | https://www.statisticsdonewrong.com/
@src SciPy: Statistical tests | https://docs.scipy.org/doc/scipy/tutorial/stats.html

=== ab-tests | A/B tests | 2 | hypothesis-tests

An A/B test shows two versions to two random groups and compares them. It is the most reliable way to find out whether a change *causes* an improvement.

## Why random groups?

If users choose the version themselves, the groups differ in many ways: the curious click on the new button. Random assignment makes the groups alike in everything, including things you never thought of. The only difference left is your change.

## Plan before you start

1. **One main measure.** Decide it now. Also choose a few **guardrails** that must not get worse, such as loading time or refunds.
2. **The smallest effect you care about.**
3. **How many users you need** for that:

$$n \approx \frac{16 \, \sigma^2}{\delta^2} \text{ in each group}$$

This rule of thumb gives 80% power at $\alpha = 0.05$. $\delta$ is the difference you want to see. For a share, $\sigma^2 = p(1-p)$. Half the effect needs four times the users.

@chart sample-size | How many users do you need?

```py run Plan it, then read the result
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep, proportion_effectsize
from statsmodels.stats.power import NormalIndPower

effect = proportion_effectsize(0.055, 0.050)
n = NormalIndPower().solve_power(effect, power=0.8, alpha=0.05)
print(f"To see 5.0% become 5.5%, you need {n:,.0f} users in each group")

bought, users = [1734, 1562], [31_000, 31_000]
z, p = proportions_ztest(bought, users)
low, high = confint_proportions_2indep(*[v for pair in zip(bought, users) for v in pair])
print(f"new {bought[0]/users[0]:.2%}, old {bought[1]/users[1]:.2%}, p = {p:.4f}, difference {low:.2%} to {high:.2%}")
```

## The most common mistake: peeking

You look every day and stop as soon as p < 0.05. That feels sensible, and it wrecks the test. Every look is another chance for a false alarm.

```py run What daily peeking does
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
once = peek = 0
for _ in range(1000):
    a, b = rng.normal(size=(2, 2000))             # no difference at all
    ps = [stats.ttest_ind(a[:n], b[:n]).pvalue for n in range(100, 2001, 100)]
    once += ps[-1] < 0.05
    peek += min(ps) < 0.05
print(f"False alarms: look once {once / 1000:.0%}, look 20 times {peek / 1000:.0%}")
```

Fix the number of users in advance, or use a method made for looking often (**sequential testing**).

## Other traps

- **Broken groups.** You planned 50:50 and got 50.8:49.2 among a million users. Something is wrong with the assignment. This is called a sample ratio mismatch. Don’t trust the result.
- **Novelty.** People click on anything new. Let the test run for whole weeks.
- **Groups that touch.** If two friends chat and only one has the new feature, the groups influence each other. Assign whole cities or teams instead.
- **Segments afterwards.** “It works for women over 40 in Oslo” is p-hacking unless you planned it.

When you’d rather earn while you learn, look at [bandits](#bandits).

?? Your test should run for 14 days. On day 5, p is 0.03. What do you do?
- Stop and launch
+ Keep going until the planned end
- Stop and declare it a failure
>> p-values wander. Stopping at the first good moment multiplies the false alarms.

@src Kohavi, Tang, Xu: Trustworthy Online Controlled Experiments | https://experimentguide.com/
@src Evan Miller: How not to run an A/B test | https://www.evanmiller.org/how-not-to-run-an-ab-test.html
@src statsmodels: Power and sample size | https://www.statsmodels.org/stable/stats.html

=== bayesian | Bayesian statistics | 2 | estimation

Bayesian statistics treats what you don’t know as a distribution. You start with a belief, see data, and update it. The answer is not one number, but a whole range with probabilities.

## Prior, likelihood, posterior

$$\underbrace{p(\theta \mid \text{data})}_{\text{posterior}} \propto \underbrace{p(\text{data} \mid \theta)}_{\text{likelihood}} \; \underbrace{p(\theta)}_{\text{prior}}$$

What you believe afterwards = what the data says × what you believed before. Today’s posterior is tomorrow’s prior.

@chart beta-update | A belief about a coin, updated with every toss

## The Beta distribution does it with addition

For yes-or-no data, start with a $\text{Beta}(a, b)$ belief. After $s$ successes and $f$ failures, it is $\text{Beta}(a + s, b + f)$. No integral needed.

```py run An A/B test that answers the question you have
import numpy as np
rng = np.random.default_rng(0)
# 40 of 800 bought with A, 58 of 810 with B. Prior: Beta(1, 1), everything is possible
a = rng.beta(1 + 40, 1 + 760, 200_000)
b = rng.beta(1 + 58, 1 + 752, 200_000)
print(f"Chance that B is better: {(b > a).mean():.1%}")
print(f"Improvement, 95% interval: {np.percentile(b - a, 2.5):+.2%} to {np.percentile(b - a, 97.5):+.2%}")
print(f"Expected loss if we choose B and are wrong: {np.maximum(a - b, 0).mean():.4%}")
```

“B is better with this probability” is what people *think* a p-value says. Here it is really what you get, provided the prior is reasonable.

## When there is no neat formula

Most real models have none. Then you draw samples from the posterior with **Markov chain Monte Carlo (MCMC)**: a walk that visits likely places more often. Tools such as PyMC and Stan do this. You describe the model, and they do the sampling. A faster but rougher way is **variational inference**, which you will meet in the [VAE](#vae).

## Borrowing strength

You compare 50 schools, some with 8 pupils. The best and the worst are always small schools, because small groups vary more. A **hierarchical model** assumes that the schools have something in common and pulls extreme small groups towards the average. It is one of the most useful ideas in applied statistics.

## Bayesian or classical?

| | Classical | Bayesian |
|---|---|---|
| Unknown value | fixed | has a distribution |
| Answer | p-value, confidence interval | probability, credible interval |
| Earlier knowledge | left out | in the prior, for all to see |
| Little data | weak | stronger, but the prior matters |
| Effort | low | higher |

With much data, both usually agree.

?? You start with Beta(1, 1), and see 3 successes and 1 failure. What is your new belief?
- Beta(3, 1)
+ Beta(4, 2)
- Beta(0.75, 0.25)
>> Add the successes to the first number and the failures to the second.

@src Statistical Rethinking, lectures free online | https://github.com/rmcelreath/stat_rethinking_2024
@src Bayesian Methods for Hackers, free online | https://github.com/CamDavidsonPilon/Probabilistic-Programming-and-Bayesian-Methods-for-Hackers
@src PyMC documentation | https://www.pymc.io/welcome.html

=== causality | Cause and effect | 3 | ab-tests

“People who take vitamins live longer.” Because of the vitamins? Or because people who care about their health do both? A model that predicts well can’t tell you. For decisions, you need causes.

## Seeing and doing

$P(Y \mid X)$ is what you expect when you *see* $X$. $P(Y \mid do(X))$ is what you expect when you *make* $X$ happen. Umbrellas predict rain perfectly. Handing out umbrellas doesn’t make it rain.

## Draw your assumptions

A **causal graph** has an arrow from each cause to its effect. Three shapes explain most puzzles:

@diagram causal-shapes | Fork, chain and collider

| Shape | Example | Hold the middle constant? |
|---|---|---|
| **Fork** $X \leftarrow Z \rightarrow Y$ | Heat causes ice cream sales and drownings | **Yes.** $Z$ is a confounder |
| **Chain** $X \rightarrow Z \rightarrow Y$ | Training → fitness → health | **No**, or you remove the effect you want to measure |
| **Collider** $X \rightarrow Z \leftarrow Y$ | Talent → fame ← looks | **No.** It creates a relation that isn’t there |

“Control for everything you have” is therefore wrong advice.

```py run Controlling can help or harm
import numpy as np
import statsmodels.api as sm
rng = np.random.default_rng(0)
n = 20_000
fit = lambda y, *x: sm.OLS(y, sm.add_constant(np.column_stack(x))).fit().params[1].round(2)

health = rng.normal(size=n)                                   # a fork
vitamins = health + rng.normal(size=n)
life = 2 * health + 0 * vitamins + rng.normal(size=n)         # vitamins do nothing
print("Effect of vitamins, plain:             ", fit(life, vitamins))
print("Effect of vitamins, health constant:   ", fit(life, vitamins, health))

talent, looks = rng.normal(size=(2, n))                       # a collider
fame = talent + looks + rng.normal(size=n)
print("Talent and looks, plain:               ", fit(looks, talent))
print("Talent and looks, fame constant:       ", fit(looks, talent, fame))
```

## When you can’t run an experiment

| Method | Idea | You must believe |
|---|---|---|
| **Adjusting, matching** | Compare people who are alike in $Z$ | You measured all confounders |
| **Propensity scores** | Compare people who were equally likely to be treated | The same |
| **Difference in differences** | Compare the *change* in two regions | Both would have moved in parallel |
| **Regression discontinuity** | Compare those just above and just below a limit | Nobody can steer exactly around the limit |
| **Instrumental variables** | Use something that moves $X$ but not $Y$ directly | That “not directly” |

Each rests on an assumption that the data can’t prove. Say it openly, and test how much would have to be wrong to change your result.

## Causes and machine learning

Often you want to know *for whom* something works: a coupon is wasted on people who would have bought anyway. **Uplift models** estimate the effect for each person. Libraries such as DoWhy and EconML help. More in [the lesson on uplift](#uplift).

?? You study whether a course raises salaries. People with the course also have more ambition. What is ambition?
+ A confounder
- A collider
- An effect of the course
>> Ambition leads to both taking the course and earning more. If you ignore it, the course gets credit for it.

@src Causal Inference for the Brave and True, free online | https://matheusfacure.github.io/python-causality-handbook/landing-page.html
@src Hernán and Robins: Causal Inference: What If, free online | https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/
@src The Effect, free online | https://theeffectbook.net/
