%% Finding structure | Data and machine learning | amber | Learning without answers: groups, hidden dimensions, maps of data, and things that don’t fit.

=== kmeans | k-means clustering | 1 | vectors

You have thousands of customers and no labels. Are there groups among them? k-means is the first thing to try.

## The algorithm

1. Choose how many groups you want: $k$.
2. Place $k$ centres at random.
3. Give each point to its nearest centre.
4. Move each centre to the middle of its points.
5. Repeat 3 and 4 until nothing changes.

@chart kmeans | Watch the centres find their places

It makes the sum of squared distances to the centres (the **inertia**) smaller at every step, so it always stops. But it may stop at a poor solution, depending on the start. The usual start, **k-means++**, spreads the first centres out. Run it several times and keep the best (`n_init=10`).

## How many groups?

There’s rarely a true answer. Some help:

- **Elbow:** draw the inertia against $k$ and look for the bend. Often there isn’t one.
- **Silhouette:** for each point, is it closer to its own group than to the next one? From −1 (wrong group) to 1 (perfect).
- **Use:** if marketing can handle four kinds of letters, you need four groups.

```py run Which k fits best?
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
X, _ = make_blobs(600, centers=4, cluster_std=1.1, random_state=2)
for k in range(2, 8):
    model = KMeans(k, n_init=10, random_state=0).fit(X)
    print(f"k={k}: inertia {model.inertia_:6.0f}, silhouette {silhouette_score(X, model.labels_):.2f}")
```

The silhouette is highest for 3. The data was made with **4** groups, but two of them touch. No measure can settle this for you. Look at the groups, and ask what they are for.

## What it assumes

Round groups of similar size. Long, bent or very different groups are cut in strange ways. Look at [other methods](#clustering-more) then. **Scale the features first:** the one with the largest numbers wins otherwise.

And one warning: k-means finds groups in **anything**, even in pure noise. Check that the groups are still there with another sample, and that they mean something to people who know the subject.

## Uses

Customer groups, colours of an image (compression), a first look at text vectors, and speeding up vector search by looking only in the nearest groups.

?? You run k-means twice and get different groups. Why?
- The data has changed
+ It starts at random and can stop at different solutions
- k is too large
>> Run it several times and keep the solution with the lowest inertia. Fix the seed to repeat it.

@src scikit-learn: Clustering | https://scikit-learn.org/stable/modules/clustering.html
@src Google: Clustering course | https://developers.google.com/machine-learning/clustering
@src Naftali Harris: Visualizing k-means | https://www.naftaliharris.com/blog/visualizing-k-means-clustering/

=== clustering-more | Hierarchical and density clustering | 2 | kmeans

Groups come in all shapes: families inside families, or a crescent around a dot. These methods don’t assume round groups, and some don’t ask for their number.

## Hierarchical: build a family tree

Start with every point alone. Join the two closest groups. Repeat until one is left. The result is a tree, a **dendrogram**, and you can cut it at any height.

“Closest” can mean different things:

| Linkage | Distance between groups | Tends to give |
|---|---|---|
| Single | their two nearest points | long chains |
| Complete | their two farthest points | compact groups |
| Average | the average of all pairs | something in between |
| Ward | the growth in spread | even, round groups. The usual choice |

It is easy to explain but slow: fine for a few thousand points.

## DBSCAN: groups are crowded places

A point with at least `min_samples` neighbours within the distance `eps` is a **core point**. Core points that touch form a group. Points near none are **noise**.

```py run Two crescents
import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
X, real = make_moons(500, noise=0.06, random_state=0)
X = np.r_[X, [[3, 3], [-2, 2]]]                    # two strangers
real = np.r_[real, [-1, -1]]
for name, model in (("k-means", KMeans(2, n_init=10, random_state=0)), ("DBSCAN", DBSCAN(eps=0.2)), ("HDBSCAN", HDBSCAN(min_cluster_size=20))):
    found = model.fit_predict(X)
    print(f"{name:<8} groups {len(set(found) - {-1})}, noise {np.sum(found == -1)}, agreement with the truth {adjusted_rand_score(real, found):.2f}")
```

It finds any shape and points out strangers. Its weak spot: one `eps` for everything fails when some groups are dense and others thin. **HDBSCAN** tries all distances and keeps the groups that last. It is a very good default.

## Which one?

| Your data | Try |
|---|---|
| Round groups, many points | k-means |
| Overlapping groups, you want probabilities | [Gaussian mixtures](#gmm) |
| Odd shapes, noise, unknown number | HDBSCAN |
| You want to see groups inside groups | Hierarchical |
| A network of connections | [Community detection](#graphs), spectral clustering |

## How good is it?

Without labels: silhouette, and above all whether the groups help someone. With some labels: the **adjusted Rand index** compares two groupings. 1 means the same, and 0 is what chance gives.

?? You want groups of any shape, and you expect some points that belong to none. What do you use?
- k-means
+ HDBSCAN
- Ward
>> It finds dense regions of any shape and marks the rest as noise. k-means puts every point into a group.

@src scikit-learn: Comparing clustering algorithms | https://scikit-learn.org/stable/modules/clustering.html
@src HDBSCAN: How it works | https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html

=== gmm | Gaussian mixtures and EM | 3 | kmeans, distributions

k-means says: this point belongs to group 2. A Gaussian mixture says: 80% group 2, 20% group 3. It also teaches an idea you’ll meet again and again: how to learn when a part of the data is hidden.

## The model

Suppose the data was made like this: first pick a group $k$ with probability $\pi_k$, then draw a point from that group’s normal distribution.

$$p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(\mathbf{x} \mid \boldsymbol\mu_k, \Sigma_k)$$

The group is hidden: we only see the points. $\Sigma_k$ lets each group be long, thin or tilted.

## The hen and the egg

If we knew the groups, the means and shapes would be easy. If we knew the means and shapes, the groups would be easy. **Expectation–maximisation (EM)** starts with a guess and alternates:

- **E step:** given the current shapes, how likely does each point belong to each group? These are its *responsibilities*.
- **M step:** given these shares, compute new means, shapes and sizes, as weighted averages.

```py run EM in one dimension, from scratch
import numpy as np
rng = np.random.default_rng(0)
x = np.r_[rng.normal(160, 6, 300), rng.normal(176, 7, 700)]       # two hidden groups
mean, sd, share = np.array([150.0, 190.0]), np.array([10.0, 10.0]), np.array([0.5, 0.5])
for step in range(200):
    density = share * np.exp(-((x[:, None] - mean) / sd) ** 2 / 2) / sd
    r = density / density.sum(1, keepdims=True)                   # E: whose point is it?
    n = r.sum(0)                                                  # M: weighted averages
    mean = (r * x[:, None]).sum(0) / n
    sd = np.sqrt((r * (x[:, None] - mean) ** 2).sum(0) / n)
    share = n / len(x)
print("means", mean.round(1), "sd", sd.round(1), "shares", share.round(2))
```

Every round makes the data more likely, or leaves it the same. Like k-means, it can stop at a poor solution, so start several times. In fact, k-means is a special case: round groups of equal size and hard decisions.

## How many groups?

More groups always fit better, so add a price for each parameter. The **BIC** does that: $\text{BIC} = p \ln n - 2 \ln \hat{L}$. Take the lowest.

## Beyond clusters

- **Density estimation:** the model tells how likely any point is, so rare points are [anomalies](#anomalies).
- **New examples:** draw from it.
- **EM everywhere:** missing values, hidden Markov models, topic models. The [variational autoencoder](#vae) uses the same idea with neural networks.

?? What does the E step compute?
- New means for all groups
+ How strongly each point belongs to each group
- The number of groups
>> E: shares for the points, with the shapes fixed. M: new shapes, with the shares fixed.

@src Stanford CS229: main notes, EM algorithms | https://cs229.stanford.edu/main_notes.pdf
@src scikit-learn: Gaussian mixture models | https://scikit-learn.org/stable/modules/mixture.html

=== pca | Principal component analysis | 2 | eigen-svd

A shadow on the wall shows a hand in two dimensions. Turn the hand well, and you can tell what it is. PCA finds the direction of light that keeps the most.

## The idea

Look for the direction in which the data varies the most. That’s the first **principal component**. The second is at a right angle to it and takes most of what is left, and so on. Keep the first few and drop the rest.

@chart pca | Turn the line and watch how much it keeps

These directions are the [eigenvectors](#eigen-svd) of the covariance matrix. Their eigenvalues say how much variance each one holds. In practice, one computes them with the SVD.

```py run 64 pixels, how many do you need?
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
X, y = load_digits(return_X_y=True)                          # small pictures of handwritten digits
kept = PCA().fit(X).explained_variance_ratio_.cumsum()
for n in (2, 10, 20, 40):
    score = cross_val_score(make_pipeline(PCA(n), LogisticRegression(max_iter=3000)), X, y, cv=3).mean()
    print(f"{n:>2} components keep {kept[n - 1]:.0%} of the variance, and give {score:.0%} right answers")
```

## Before you use it

- **Centre** the data (PCA does it), and **scale** it if the units differ. Without scaling, the feature with the largest numbers becomes the first component.
- **How many?** Enough for 90 or 95% of the variance, or as many as work best in cross-validation.

## What it is good for

Fewer columns for a slower model. Removing noise. Drawing data in two dimensions. Removing correlation between features.

## What it can’t do

- It sees only straight directions. A rolled-up sheet stays rolled up. See [t-SNE and UMAP](#tsne-umap).
- **Large variance isn’t the same as important.** The thing you want to predict may hide in a small direction.
- Components are mixtures of all features, so they can be hard to name.

## Relatives

| Method | Difference |
|---|---|
| **Truncated SVD** | Works on huge tables with many zeros, such as word counts |
| **NMF** | Only positive parts, which are easier to interpret |
| **ICA** | Looks for independent sources: separate two voices in a recording |
| **Autoencoder** | A neural network does the same with curves: see [autoencoders](#vae) |

?? The first component keeps 95% of the variance, but the model gets much worse with it alone. How can that be?
- PCA was computed wrongly
+ What predicts the target lies in the other 5%
- The data wasn’t shuffled
>> PCA never looks at the target. The direction with the most variance need not be the useful one.

@src Setosa: Principal component analysis explained visually | https://setosa.io/ev/principal-component-analysis/
@src scikit-learn: Decomposing signals in components | https://scikit-learn.org/stable/modules/decomposition.html
@src An Introduction to Statistical Learning, chapter 12 | https://www.statlearning.com/

=== tsne-umap | Maps of data: t-SNE and UMAP | 2 | pca

How do you look at 10,000 pictures with 784 dimensions each? You draw a map in which similar things lie close together. These two methods draw the maps you see in so many articles.

## How they work

Both follow the same plan:

1. In the original space, work out who is a neighbour of whom.
2. Scatter the points over a flat map.
3. Pull neighbours together and push the others apart until the map fits.

**t-SNE** is older and gives beautiful, separate islands. **UMAP** is faster, can place new points, and keeps a little more of the large picture.

```py run Do neighbours stay neighbours?
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
X, y = load_digits(return_X_y=True)
X, y = X[:900], y[:900]
for name, flat in (("PCA", PCA(2).fit_transform(X)), ("t-SNE", TSNE(random_state=0, init="pca").fit_transform(X))):
    digit = cross_val_score(KNeighborsClassifier(5), flat, y).mean()
    print(f"{name:<6} neighbours kept {trustworthiness(X, flat):.3f}, digit guessed from its place on the map {digit:.0%}")
```

## How to read such a map

This is where people go wrong.

- **Sizes mean nothing.** Dense groups are stretched and thin ones pressed together.
- **Distances between groups mean little.** Two islands far apart aren’t more different than two close ones.
- **Groups may not be real.** With a small `perplexity`, even noise forms clumps.
- **Axes mean nothing.** Turn the map as you like.

Try several values for `perplexity` (5 to 50) or `n_neighbors`. Believe only what stays.

## Rules

- Use the maps for **looking**, not as features for a model, and don’t run clustering on them. Cluster in the original space, or after PCA, and colour the map.
- With many dimensions, reduce to about 50 with PCA first.
- Always say which settings you used.

?? In a t-SNE map, group A is twice as wide as group B. What follows?
- A is more varied than B
- A has more points
+ Nothing. The method doesn’t keep sizes
>> t-SNE evens out densities. The width of a group on the map tells you nothing about its real spread.

@src How to use t-SNE effectively | https://distill.pub/2016/misread-tsne/
@src Understanding UMAP | https://pair-code.github.io/understanding-umap/
@src UMAP documentation | https://umap-learn.readthedocs.io/

=== anomalies | Find what doesn’t fit | 2 | clustering-more

A payment at 3 in the morning from a new country. A machine that hums a little differently. You can’t collect examples of every possible problem, but you can learn what normal looks like.

## Three situations

- **Outlier detection:** the strangers are somewhere in the data you have.
- **Novelty detection:** you have clean, normal data, and check new things against it.
- **With labels:** you know enough past cases. Then use a [classifier for rare classes](#imbalance). It’s nearly always better.

## Methods

| Method | Idea |
|---|---|
| **Z-score, IQR** | Far from the middle of one column. Simple, and a good start |
| **Isolation forest** | Cut the data at random. Strangers are cut off after a few cuts |
| **Local outlier factor** | Is it lonelier than its neighbours are? |
| **Gaussian or mixture** | How likely is this point under the model? |
| **Autoencoder** | Learn to copy normal data. What is copied badly is strange |

```py run Two columns that look normal one by one
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
rng = np.random.default_rng(0)
height = rng.normal(170, 10, 1000)
weight = 0.9 * height - 88 + rng.normal(0, 5, 1000)
X = np.r_[np.c_[height, weight], [[155, 85]]]                     # short and heavy: each alone is fine
print("z-scores of the stranger:", ((X[-1] - X.mean(0)) / X.std(0)).round(1))
centre, inverse = X.mean(0), np.linalg.inv(np.cov(X.T))
distance = np.einsum("ij,jk,ik->i", X - centre, inverse, X - centre)   # Mahalanobis: distance that knows the correlation
print("its rank by Mahalanobis distance:", (distance > distance[-1]).sum() + 1)
print("its rank by isolation forest:    ", (IsolationForest(random_state=0).fit(X).score_samples(X) < IsolationForest(random_state=0).fit(X).score_samples(X)[-1]).sum() + 1)
print("its rank by local outlier factor:", (lambda s: (s < s[-1]).sum() + 1)(LocalOutlierFactor(20).fit(X).negative_outlier_factor_))
```

Neither column alone is extreme. The *combination* is.

## In practice

- You must choose how many alarms people can check a day. That sets the threshold.
- **Strange isn’t bad.** The best customer is an outlier too. Someone has to look.
- Collect the results of those checks. After some months you have labels, and can train a real classifier.
- Normal changes. December isn’t like March.

## In time series

Predict the next value, and raise an alarm when reality is far outside the expected range. That handles weekdays and seasons, which a fixed limit can’t.

?? You have 5,000 labelled frauds. What do you use?
+ A classifier that handles rare classes
- An isolation forest
- k-means
>> When you have labels, use them. Methods without labels find what is unusual, which isn’t the same as fraud.

@src scikit-learn: Novelty and outlier detection | https://scikit-learn.org/stable/modules/outlier_detection.html
@src PyOD: a library for anomaly detection | https://pyod.readthedocs.io/

=== semi-supervised | Few labels, much data | 2 | kinds-of-learning

Ten thousand X-rays, but only two hundred have a doctor’s opinion. Labels are expensive and data is cheap. How do you use both?

## Label the right ones: active learning

Instead of labelling at random, let the model ask about the examples it is **least sure** of. Train, ask, label, repeat.

```py run Ask about the doubtful ones
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
X, y = load_digits(return_X_y=True); X = X / 16
def learn(choose, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X)); pool, test = list(order[:1200]), order[1200:]
    have = [pool.pop() for _ in range(20)]
    while len(have) < 140:
        model = LogisticRegression(max_iter=300).fit(X[have], y[have])
        if choose == "doubtful":
            p = np.sort(model.predict_proba(X[pool]), axis=1)
            best = np.argsort(p[:, -1] - p[:, -2])[:20]             # smallest lead of the first guess
        else: best = rng.choice(len(pool), 20, replace=False)
        for i in sorted(best, reverse=True): have.append(pool.pop(i))
    return LogisticRegression(max_iter=300).fit(X[have], y[have]).score(X[test], y[test])
for choose in ("random", "doubtful"):
    print(f"140 labels, {choose:<9}{np.mean([learn(choose, s) for s in range(8)]):.3f}")
```

## Use the unlabelled ones: semi-supervised learning

- **Self-training:** the model labels what it is very sure about, and learns from that. Simple, but it can talk itself into its own mistakes.
- **Label spreading:** labels flow along a graph of similar examples.
- **Consistency:** a photo and its slightly changed copy must get the same answer. This is the idea behind methods such as FixMatch.

These only help if similar things tend to have the same label.

## Learn first, label later: self-supervised learning

Train a large model on a task that needs no labels: fill in hidden words, or tell whether two crops come from the same photo. Then adapt it with your few labels. Today this usually wins, and somebody has often done the expensive part for you. See [transfer learning](#transfer-learning) and [contrastive learning](#self-supervised-vision).

## Labels from rules and models: weak supervision

Write several rough rules (“contains *refund*: complaint”), and combine their votes into noisy labels. Or let a large language model label the examples, and check a sample by hand. Much cheaper than people, but you have to measure how often it’s wrong.

!!! Before you pay for thousands of labels, try a pretrained model with a few hundred. Then label the examples it is unsure about.

?? You can afford 200 labels out of 10,000 photos. What is a good plan?
- Label the first 200
+ Start from a pretrained model, label some at random, then those it’s unsure about
- Train a large network from zero on 200 photos
>> The pretrained model already knows what images look like, and doubtful examples teach it the most. Keep a random part as an honest test set.

@src Lilian Weng: Learning with not enough data | https://lilianweng.github.io/posts/2021-12-05-semi-supervised/
@src Burr Settles: Active learning literature survey | https://burrsettles.com/pub/settles.activelearning.pdf
@src scikit-learn: Semi-supervised learning | https://scikit-learn.org/stable/modules/semi_supervised.html
