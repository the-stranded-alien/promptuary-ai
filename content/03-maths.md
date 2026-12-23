%% Maths you will use | Foundations | teal | Vectors, matrices, derivatives, probability and information, each explained through what it does in a model.

=== vectors | Vectors | 1

A vector is a list of numbers. A flat with 70 square metres, 3 rooms and 12 years of age is the vector $(70, 3, 12)$. Once things are lists of numbers, “similar” becomes “close together”.

## Two ways to see it

As a **list**, a vector is a row of a table. As an **arrow**, it is a point in space, with one direction for each number. With 2 or 3 numbers you can draw it. With 768, you can’t, but the rules stay the same.

## The dot product

Multiply number by number and add up:

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i = \|\mathbf{a}\| \, \|\mathbf{b}\| \cos\theta$$

The right-hand side says what it means. It is large when the two arrows point the same way, zero when they are at a right angle, and negative when they point apart. $\theta$ is the angle between them.

This one operation is everywhere. A linear model is a dot product of features and weights. A neuron is a dot product and a bend. Attention in a transformer compares words with dot products.

@chart dot-product | Turn one arrow and watch the dot product

## Length and distance

The **length** (norm) of a vector is $\|\mathbf{a}\|_2 = \sqrt{\sum a_i^2}$. The distance between two points is the length of their difference.

| Measure | Formula | Good for |
|---|---|---|
| Euclidean (L2) | $\sqrt{\sum (a_i - b_i)^2}$ | Ordinary distance |
| Manhattan (L1) | $\sum \lvert a_i - b_i \rvert$ | Less upset by one large difference |
| Cosine similarity | $\dfrac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \, \|\mathbf{b}\|}$ | Direction only, not length. The usual choice for text |

```py run Which book is most like Dune?
import numpy as np

#                    space  romance  politics
books = {"Dune":       [9,     2,       8],
         "Emma":       [0,     9,       2],
         "Foundation": [5,     1,       4]}
dune = np.array(books["Dune"])
for title, numbers in books.items():
    v = np.array(numbers)
    cosine = v @ dune / (np.linalg.norm(v) * np.linalg.norm(dune))
    print(f"{title:<11} distance {np.linalg.norm(v - dune):5.2f}   cosine {cosine:.2f}")
```

Foundation has smaller numbers, but almost the same *proportions* as Dune. Cosine sees that; distance sees the smaller numbers.

## Many dimensions are strange

In a space with hundreds of dimensions, our picture of space misleads us. Random vectors are almost at right angles, and all points are about equally far from each other. People call this the **curse of dimensionality**.

```py run Distances become alike
import numpy as np
rng = np.random.default_rng(0)
for d in (2, 10, 100, 1000):
    points = rng.normal(size=(200, d))
    distance = np.linalg.norm(points[1:] - points[0], axis=1)
    print(f"{d:>5} dimensions: nearest / farthest = {distance.min() / distance.max():.2f}")
```

?? Two text vectors point in exactly the same direction, but one is twice as long. What is their cosine similarity?
- 2
- 0.5
+ 1
>> Cosine looks only at the angle. The same direction gives 1, whatever the lengths.

@src 3Blue1Brown: Essence of linear algebra | https://www.3blue1brown.com/topics/linear-algebra
@src Mathematics for Machine Learning, free online | https://mml-book.github.io/
@src Dive into Deep Learning: Linear algebra | https://d2l.ai/chapter_preliminaries/linear-algebra.html

=== matrices | Matrices | 1 | vectors

A matrix is a table of numbers. It is also a machine: put a vector in, get another vector out. A neural network is mostly a row of such machines.

## Multiplication

To multiply matrix $A$ by vector $\mathbf{x}$, take the dot product of each **row** of $A$ with $\mathbf{x}$. For two matrices, do that with every column of the second one.

$$(AB)_{ij} = \sum_{k} A_{ik} B_{kj}$$

The inner sizes must match and disappear: $(m \times n)(n \times p) = (m \times p)$. The order matters: $AB$ is usually not $BA$.

@diagram matrix-multiply | One number of the result at a time

```py run A whole table of predictions in one step
import numpy as np

flats = np.array([[70, 3], [45, 1], [120, 5]])      # 3 flats: square metres, rooms
weights = np.array([[2.0], [10.0]])                 # euros a month for each
base = 150
print((flats @ weights + base).ravel())             # (3, 2) @ (2, 1) = (3, 1)
```

## What a matrix does to space

A matrix moves every point, and keeps straight lines straight. It can stretch, turn, mirror or squash. The columns tell you where the two basic arrows $(1, 0)$ and $(0, 1)$ land. Everything else follows from that.

@chart matrix-moves | What a 2 × 2 matrix does to a square

The **determinant** says how much areas grow. If it is 0, the matrix squashes space flat. That can’t be undone, so there is no **inverse**.

## Words you will meet

| Word | Meaning |
|---|---|
| **Transpose** $A^\top$ | Rows and columns swapped |
| **Identity** $I$ | Changes nothing, like multiplying by 1 |
| **Inverse** $A^{-1}$ | Undoes $A$: $A^{-1}A = I$ |
| **Rank** | How many directions are left after the machine has worked. A matrix with low rank can be stored in much less space. [LoRA](#lora) uses that |
| **Symmetric** | $A = A^\top$, like a table of distances |

## Solving equations

In linear regression, we look for the weights $\mathbf{w}$ that make $X\mathbf{w}$ as close as possible to $\mathbf{y}$. The answer has a formula, the **normal equation**:

$$\mathbf{w} = (X^\top X)^{-1} X^\top \mathbf{y}$$

```py run The formula, and the better way
import numpy as np
rng = np.random.default_rng(1)
X = np.c_[np.ones(50), rng.uniform(20, 120, 50)]      # a column of ones for the base price
y = X @ np.array([150, 9]) + rng.normal(0, 20, 50)
print(np.linalg.inv(X.T @ X) @ X.T @ y)               # the formula
print(np.linalg.lstsq(X, y, rcond=None)[0])           # safer with rounding errors
```

In code, avoid `inv`. `np.linalg.solve` and `lstsq` are faster and more exact.

?? A has the shape (32, 10) and B the shape (10, 4). What is the shape of `A @ B`?
+ (32, 4)
- (10, 10)
- (4, 32)
>> The two inner tens must match, and they disappear.

@src 3Blue1Brown: Linear transformations and matrices | https://www.3blue1brown.com/lessons/linear-transformations
@src MIT 18.06: Linear Algebra, Gilbert Strang | https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/
@src Immersive Linear Algebra | https://immersivemath.com/ila/

=== eigen-svd | Eigenvectors and the SVD | 2 | matrices

Most arrows turn when a matrix moves them. A few keep their direction and only become longer or shorter. Those special directions tell you what a matrix really does.

## Eigenvectors

$$A\mathbf{v} = \lambda \mathbf{v}$$

$\mathbf{v}$ is an **eigenvector**: its direction stays. $\lambda$ is its **eigenvalue**: how much it is stretched.

Where you meet them:

- **PCA:** the eigenvectors of the covariance matrix are the directions in which the data varies most. See [PCA](#pca).
- **PageRank:** the importance of web pages is an eigenvector of the matrix of links.
- **Training:** the eigenvalues of the matrix of second derivatives (the Hessian) say how steep the valley is in each direction. If they are very different, training zigzags.
- **Recurrent networks:** multiply by the same matrix 100 times, and an eigenvalue of 1.1 becomes 13,781 while 0.9 becomes 0.00003. That is the [exploding and vanishing gradient](#rnn).

## The singular value decomposition

Eigenvectors need a square matrix. The **SVD** works for every matrix:

$$A = U \Sigma V^\top$$

Read it as three moves: turn ($V^\top$), stretch along the axes ($\Sigma$), turn again ($U$). The stretch factors $\sigma_1 \ge \sigma_2 \ge \dots$ are the **singular values**. They are sorted by importance.

## Keep only what matters

Throw away the small singular values and you get the best possible approximation with that rank. That is the idea behind compression, noise removal and many recommendation systems.

```py run Eight people, six films, two tastes
import numpy as np

# Rows are people, columns are films. The first three films are action, the others romance.
R = np.array([[5,5,4,1,1,1],[4,5,5,1,2,1],[5,4,4,2,1,1],[4,4,5,1,1,2],
              [1,1,2,5,4,5],[2,1,1,4,5,5],[1,2,1,5,5,4],[3,3,3,3,3,3]], dtype=float)
U, s, Vt = np.linalg.svd(R, full_matrices=False)
print("singular values:", s.round(1))

k = 2
approx = U[:, :k] * s[:k] @ Vt[:k]
print("numbers kept:", U[:, :k].size + k + Vt[:k].size, "of", R.size)
print("average error of a rating:", np.abs(R - approx).mean().round(2))
print("second direction:", Vt[1].round(2))
```

Two numbers for each person and film are enough to rebuild each rating to within about a third of a star, on average. The second direction has one sign for the action films and the other for romance. Nobody told it about genres.

@chart svd-rank | How much stays when you keep k directions

!!! The SVD splits any table into directions, sorted by importance. Keep the first few and you keep most of the information.

?? The singular values of a matrix are 50, 30, 0.2, 0.1. What does that tell you?
- The matrix can’t be inverted
+ It can be stored as a rank 2 matrix with very little loss
- It has four important directions
>> The last two directions contribute almost nothing. The matrix is nearly of rank 2.

@src 3Blue1Brown: Eigenvectors and eigenvalues | https://www.3blue1brown.com/lessons/eigenvalues
@src Mathematics for Machine Learning, chapter 4 | https://mml-book.github.io/
@src Steve Brunton: Singular value decomposition | https://www.databookuw.com/

=== derivatives | Derivatives | 1

A derivative answers: if I change this a little, how much does that change? Training a model is asking this question millions of times.

## The slope

For a function $f(x)$, the derivative $f'(x)$ is the slope at the point $x$:

$$f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$$

- Positive slope: the function rises. To make it smaller, go left.
- Negative slope: it falls. To make it smaller, go right.
- Slope zero: flat. Perhaps a minimum, a maximum, or neither.

So the derivative tells you which way to go to make something smaller. If that something is the error of a model, you have the main idea of training.

@chart slope | The slope at a point

## The rules worth knowing

| Function | Derivative |
|---|---|
| $x^n$ | $n x^{n-1}$ |
| $e^x$ | $e^x$ |
| $\ln x$ | $1/x$ |
| $f(x) + g(x)$ | $f'(x) + g'(x)$ |
| $f(x)\,g(x)$ | $f'(x)\,g(x) + f(x)\,g'(x)$ |
| $f(g(x))$ | $f'(g(x)) \cdot g'(x)$, the **chain rule** |

## Check with a tiny step

You can always test a derivative with numbers. This trick is how people find mistakes in hand-written training code.

```py run A formula against a small step
import math

f  = lambda x: x**2 * math.exp(-x)
df = lambda x: (2 * x - x**2) * math.exp(-x)     # by the product rule
h = 1e-5
for x in (0.5, 2.0, 3.0):
    print(f"x={x}: formula {df(x):+.6f}, small step {(f(x + h) - f(x - h)) / (2 * h):+.6f}")
```

Stepping to both sides, $\frac{f(x+h) - f(x-h)}{2h}$, is much more exact than stepping to one.

## Second derivatives

The derivative of the derivative says how the slope changes: whether the curve bends up (a valley) or down (a hill). At a flat point, a positive second derivative means you are at a minimum.

?? The loss has slope −3 with respect to a weight. How should the weight change to reduce the loss?
+ Increase it
- Decrease it
- Leave it
>> A negative slope means the loss falls as the weight grows.

@src 3Blue1Brown: Essence of calculus | https://www.3blue1brown.com/topics/calculus
@src Khan Academy: Differential calculus | https://www.khanacademy.org/math/differential-calculus
@src Dive into Deep Learning: Calculus | https://d2l.ai/chapter_preliminaries/calculus.html

=== gradients | Gradients and the chain rule | 2 | derivatives, vectors

A model has many numbers, not one. The gradient collects the slope for each of them. The chain rule tells you how to get it through many steps.

## Partial derivatives and the gradient

A partial derivative $\frac{\partial f}{\partial x}$ is the slope when only $x$ moves and everything else stands still. Put all of them in one vector and you have the **gradient**:

$$\nabla f = \left( \frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n} \right)$$

It points in the direction in which $f$ grows **fastest**. Go the opposite way and $f$ shrinks fastest. Picture a hiker in fog: the gradient is the direction in which the ground under your feet rises most steeply.

## The chain rule

If $y$ depends on $u$, and $u$ depends on $x$, the effects multiply:

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$

Three gears: if the first turns the second twice as fast, and the second turns the third three times as fast, the first turns the third six times as fast.

A neural network is a long chain of simple steps. **Backpropagation** is the chain rule, worked out from the end to the beginning. If something is used twice, its effects from both paths are **added**.

@diagram chain-rule | Work backwards through a small calculation

```py run By hand, and by PyTorch
import torch

w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x, target = 3.0, 10.0

guess = w * x + b                  # 7
loss = (guess - target) ** 2       # 9
loss.backward()                    # the chain rule, for every number at once

print("PyTorch:", w.grad.item(), b.grad.item())
print("By hand:", 2 * (7 - 10) * 3, 2 * (7 - 10) * 1)
```

## Jacobian and Hessian

- If a function has many inputs **and** many outputs, its derivatives form a matrix, the **Jacobian**. The chain rule becomes a product of matrices.
- The second derivatives of a function with one output form the **Hessian**. It describes how the ground curves. For a model with a million parameters it would have $10^{12}$ numbers, so deep learning works around it.

## Rules for vectors

| Function | Gradient by $\mathbf{x}$ |
|---|---|
| $\mathbf{a}^\top \mathbf{x}$ | $\mathbf{a}$ |
| $\mathbf{x}^\top \mathbf{x}$ | $2\mathbf{x}$ |
| $\|A\mathbf{x} - \mathbf{b}\|^2$ | $2A^\top(A\mathbf{x} - \mathbf{b})$ |

A gradient always has the shape of the thing you take it by. That check finds most mistakes.

?? A weight influences the loss through two different paths. What is its gradient?
- The larger of the two
- The product of both
+ The sum of both
>> Along one path you multiply. Different paths you add.

@src The Matrix Calculus You Need For Deep Learning | https://explained.ai/matrix-calculus/
@src Stanford CS231n: Backpropagation, intuitions | https://cs231n.github.io/optimization-2/
@src Dive into Deep Learning: Automatic differentiation | https://d2l.ai/chapter_preliminaries/autograd.html

=== optimisation | Optimisation | 2 | gradients

To optimise is to find the numbers that make something as small, or as large, as possible. Training is optimisation, and so is planning a delivery route.

## Valleys: convex and not

A function is **convex** if a straight line between any two points of its graph never goes below the graph. A bowl is convex. It has a single lowest value, so walking downhill always gets you there.

Linear regression, logistic regression and support vector machines have convex losses. Neural networks don’t: theirs have many valleys, flat plains and **saddle points**, which go up in one direction and down in another. In practice, large networks still train well. With millions of directions, there is nearly always one that goes down.

## Gradient descent

$$\theta \leftarrow \theta - \eta \, \nabla_\theta L(\theta)$$

Take a step against the gradient, again and again. The **learning rate** $\eta$ is the size of the step.

@chart learning-rate | The learning rate decides everything

Three things can happen. Too small: it takes forever. Too large: it jumps over the valley and climbs out. In between: it arrives. The [lesson on gradient descent](#gradient-descent) uses this for a real model.

## With conditions

Sometimes the answer must obey rules: *weights may not be larger than 1*, *probabilities add up to 1*. A **Lagrange multiplier** builds the condition into the function. To make $f(x)$ small while $g(x) = 0$, look for a flat point of

$$\mathcal{L}(x, \lambda) = f(x) + \lambda \, g(x)$$

You will meet this in [support vector machines](#svm), in [PCA](#pca), and as the penalty in [regularisation](#regularisation).

```py run A budget, solved by a library
import numpy as np
from scipy.optimize import minimize

# Split 100 euros between two adverts. Returns shrink as you spend more.
income = lambda s: 30 * np.log1p(s[0]) + 20 * np.log1p(s[1])
result = minimize(lambda s: -income(s), x0=[50, 50],
                  constraints={"type": "eq", "fun": lambda s: s.sum() - 100}, bounds=[(0, 100)] * 2)
print("spend", result.x.round(1), "income", round(income(result.x), 1), "| half and half:", round(income(np.array([50, 50])), 1))
```

At the best point, the last euro brings the same income in both places. That is what the multiplier says.

## Other ways to search

| Method | Idea | When |
|---|---|---|
| Newton’s method | Uses the curvature as well, so it needs few steps | Few parameters |
| L-BFGS | Estimates the curvature from past steps | Medium-sized, smooth problems |
| Random search | Try points at random | [Hyperparameters](#tuning) |
| Bayesian optimisation | A model guesses where to try next | Each try is expensive |
| Evolution | Mutate the best, repeat | No gradient available |

?? Why does logistic regression always reach the same answer, wherever it starts?
- It has few parameters
+ Its loss is convex, so there is only one valley
- The learning rate is small
>> In a bowl, every way down ends at the same lowest value.

@src Boyd and Vandenberghe: Convex Optimization, free online | https://web.stanford.edu/~boyd/cvxbook/
@src Why Momentum Really Works | https://distill.pub/2017/momentum/
@src Dive into Deep Learning: Optimization | https://d2l.ai/chapter_optimization/index.html

=== probability | Probability | 1

Models are rarely sure, and neither should you be. Probability is the language for saying how sure.

## The rules

A probability is a number from 0 (never) to 1 (always).

- **Not A:** $P(\text{not } A) = 1 - P(A)$
- **A or B:** $P(A \cup B) =$ $P(A) + P(B) - P(A \cap B)$
- **A and B:** $P(A \cap B) = P(A) \, P(B \mid A)$
- **Independent:** knowing one tells you nothing about the other. Then $P(A \cap B) = P(A)\,P(B)$

$P(B \mid A)$ reads “the probability of B, given A”. It is the most important idea here: a prediction is a conditional probability. *How likely is spam, given these words?*

## Turning it around: Bayes’ rule

$P(\text{ill} \mid \text{positive test})$ and $P(\text{positive test} \mid \text{ill})$ are different numbers. Bayes’ rule connects them:

$$P(A \mid B) = \frac{P(B \mid A) \, P(A)}{P(B)}$$

An illness affects 1 in 1,000 people. A test finds 99% of the ill, and is wrong for 2% of the healthy. You test positive. How worried should you be?

```py run Count people instead of juggling percentages
people = 100_000
ill = people * 0.001
found = ill * 0.99
false_alarms = (people - ill) * 0.02
print(f"{ill:.0f} people are ill, {found:.0f} of them test positive")
print(f"{false_alarms:.0f} healthy people test positive too")
print(f"Chance that a positive person is ill: {found / (found + false_alarms):.1%}")
```

Less than 5%. The healthy are so many that even a few false alarms among them outnumber the ill. Pull the sliders and see when a test becomes convincing.

@chart bayes | How much does a positive test tell you?

## Random variables

A random variable is a number that depends on chance: the result of a die, tomorrow’s temperature.

- The **expected value** $\mathbb{E}[X] = \sum_x x \, P(x)$ is the average in the long run.
- The **variance** $\text{Var}(X)$, the mean of $(X - \mathbb{E}[X])^2$, is how far values spread around it. Its square root is the **standard deviation**, in the same unit as $X$.

Expected values add up, always: $\mathbb{E}[X + Y]$ is $\mathbb{E}[X] + \mathbb{E}[Y]$. Variances add up only if $X$ and $Y$ are uncorrelated.

## Simulate when you can’t calculate

If a formula is hard, let the computer play the game many times. This is the **Monte Carlo** method.

```py run How many people until two share a birthday?
import numpy as np
rng = np.random.default_rng(0)

def shared(n, tries=20_000):
    days = np.sort(rng.integers(0, 365, size=(tries, n)), axis=1)
    return (np.diff(days, axis=1) == 0).any(axis=1).mean()

for n in (10, 23, 40):
    print(f"{n} people: {shared(n):.0%}")
```

?? A fraud model finds 95% of frauds and flags 1% of honest payments. One payment in 10,000 is a fraud. What are most of the flagged payments?
- Fraud
+ Honest payments
- Half and half
>> Among 10,000 payments there is 1 fraud, but about 100 honest payments are flagged. Rare things need a very exact test.

@src Harvard Stat 110: Probability | https://projects.iq.harvard.edu/stat110
@src 3Blue1Brown: Bayes’ theorem | https://www.3blue1brown.com/lessons/bayes-theorem
@src Seeing Theory: a visual introduction | https://seeing-theory.brown.edu/

=== distributions | Distributions | 1 | probability

A distribution says which values are possible and how likely each is. A handful of them describe a surprising amount of the world.

## The ones you will meet

| Distribution | Describes | Example |
|---|---|---|
| **Bernoulli** | one yes or no | a click |
| **Binomial** | how many yes in $n$ tries | clicks among 100 visitors |
| **Categorical** | one of several options | the next word |
| **Poisson** | how many events in a period | calls in an hour |
| **Uniform** | everything equally likely | a fair die |
| **Normal (Gaussian)** | many small effects added up | measurement errors, heights |
| **Log-normal** | many small effects multiplied | incomes, file sizes |
| **Exponential** | waiting time until the next event | time between calls |
| **Beta** | an unknown probability | how good a new advert may be |
| **Heavy-tailed (Pareto, Student’s t)** | extremes are not so rare | wealth, stock prices |

@chart distributions | Change the parameters

## The normal distribution

$$p(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

$\mu$ is the centre and $\sigma$ the spread. About 68% of values lie within one $\sigma$, 95% within two, and 99.7% within three.

It is so common because of the **central limit theorem**: add up many independent things, whatever their own shape, and the sum looks more and more normal. The [lesson on sampling](#sampling) shows it.

**Careful:** many real numbers are *not* normal. Incomes, city sizes and the length of phone calls have a long tail. With those, the average is misleading, and “five sigma events” happen every year.

## Density is not probability

For numbers with decimals, the curve $p(x)$ is a **density**. It can be larger than 1. Probability is the *area* under the curve between two points.

## Several variables

- The **joint** distribution $p(x, y)$ describes both together.
- The **marginal** $p(x)$ forgets about $y$.
- The **conditional** $p(y \mid x)$ is what a model learns.
- **Covariance** and **correlation** say whether two variables rise together. Correlation only sees straight lines: for $y = x^2$ around 0, it is zero, though $y$ is completely determined by $x$.

```py run Normal, or a heavy tail?
import numpy as np
rng = np.random.default_rng(0)
heights = rng.normal(170, 10, 100_000)
incomes = rng.lognormal(10, 1, 100_000)
for name, v in (("heights", heights), ("incomes", incomes)):
    print(f"{name}: mean {v.mean():>9,.0f}  median {np.median(v):>9,.0f}  share of the top 1%: {np.sort(v)[-1000:].sum() / v.sum():.1%}")
```

?? You record how many customers enter a shop in each hour. Which distribution do you try first?
- Normal
+ Poisson
- Bernoulli
>> Poisson describes the number of independent events in a fixed time.

@src Seeing Theory: Probability distributions | https://seeing-theory.brown.edu/probability-distributions/index.html
@src SciPy: Statistical functions | https://docs.scipy.org/doc/scipy/reference/stats.html
@src Probability Course, free online | https://www.probabilitycourse.com/

=== information | Entropy and information | 2 | distributions

“The sun rose this morning” tells you nothing. “It snowed in the desert” does. Information is surprise, and it can be measured. The most used loss function in AI comes straight from this.

## Surprise

The surprise of an event with probability $p$ is $-\log p$. Certain events have surprise 0. Rare ones have a lot. With $\log_2$, the unit is the **bit**.

## Entropy: the average surprise

$$H(p) = -\sum_x p(x) \log p(x)$$

A fair coin has 1 bit. A coin that lands on heads 99% of the time has 0.08 bits: you mostly know what will happen. Entropy is also the smallest average number of bits you need to store the results.

@chart entropy | The entropy of a coin

## Cross-entropy: surprise with the wrong beliefs

The world follows $p$, but your model believes $q$. Your average surprise is

$$H(p, q) = -\sum_x p(x) \log q(x)$$

It is smallest when $q = p$. In classification, $p$ is the right answer: 1 for the true class and 0 for the others. All that remains is

$$L = -\log q(\text{right class})$$

This is the **cross-entropy loss** that trains nearly every classifier and every language model. It punishes confident mistakes hardest.

```py run What a confident mistake costs
import numpy as np
for q in (0.99, 0.7, 0.5, 0.1, 0.01):
    print(f"gives the right class {q:.0%}: loss {-np.log(q):.2f}")
```

## KL divergence: the extra surprise

$$D_{KL}(p \,\|\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = H(p, q) - H(p)$$

How much worse is it to believe $q$ when the truth is $p$? It is never negative, and zero only if they are the same. It is **not** a distance: $D_{KL}(p \| q) \ne D_{KL}(q \| p)$. You meet it in [variational autoencoders](#vae), in [distillation](#distillation), and in [training language models with feedback](#rlhf).

## Perplexity

For a language model, $e^{\text{loss}}$ is called **perplexity**. A perplexity of 20 means: on average, the model is as unsure as if it had to choose between 20 equally likely words.

## Mutual information

How much does knowing $X$ reduce the surprise about $Y$? Unlike correlation, mutual information sees any kind of relation, not only straight lines. Decision trees use the same idea to choose their questions, under the name **information gain**.

!!! Minimising cross-entropy means: make the right answers as unsurprising as possible.

?? A model gives the right class a probability of 1% instead of 50%. What happens to its loss?
- It doubles
+ It becomes more than six times as large
- It stays, because both are wrong
>> $-\ln 0.5 = 0.69$ and $-\ln 0.01 = 4.61$. Confident mistakes are expensive.

@src Christopher Olah: Visual Information Theory | https://colah.github.io/posts/2015-09-Visual-Information/
@src MacKay: Information Theory, Inference, and Learning Algorithms, free online | https://www.inference.org.uk/mackay/itila/
@src Dive into Deep Learning: Information theory | https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/information-theory.html
