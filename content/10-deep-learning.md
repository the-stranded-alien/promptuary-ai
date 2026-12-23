%% Deep learning foundations | Deep learning | violet | From one neuron to training large networks: how they work, how they learn, and what to do when they don’t.

=== neurons | From a neuron to a network | 1 | logistic-regression

A neuron adds up its inputs, each with its own weight, and then bends the result. That is all. Put thousands of them together and they recognise faces.

## One neuron

$$a = \phi(w_1 x_1 + w_2 x_2 + \dots + b)$$

First a weighted sum, then a function $\phi$ that isn’t a straight line, the **activation function**. If $\phi$ is the sigmoid, one neuron *is* [logistic regression](#logistic-regression).

The name comes from the brain, but the likeness is thin. Think of it as a small adjustable function.

## Why one isn’t enough

One neuron draws one straight line. The famous example is **XOR**: “one or the other, but not both”. No line separates it. Two lines do.

@diagram xor-network | Three neurons solve what one can’t

```py run XOR with weights set by hand
import numpy as np
step = lambda z: (z > 0).astype(int)
x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
either = step(x @ [1, 1] - 0.5)        # first hidden neuron: at least one
both = step(x @ [1, 1] - 1.5)          # second: both
print(step(either - 2 * both - 0.5))   # one, but not both
```

## Layers

Neurons that work side by side form a **layer**. The output of one layer is the input of the next. In matrix form, a layer is short:

$$\mathbf{h} = \phi(W\mathbf{x} + \mathbf{b})$$

A network of such layers is called a **multilayer perceptron (MLP)**, or a fully connected network. The layers between input and output are **hidden**. “Deep” just means several of them.

## Why the bend matters

Without the bend, a stack of layers collapses: $W_2(W_1 \mathbf{x}) = (W_2 W_1)\mathbf{x}$ is again one straight-line layer. The bend is what gives depth its power.

## What can it learn?

With enough hidden neurons, one layer can come as close as you like to any continuous function. This is the **universal approximation theorem**. It promises that good weights *exist*. It says nothing about finding them, or how many neurons you need. In practice, several layers do more with fewer neurons: early layers find simple patterns, and later ones combine them.

@chart relu-sum | Build a curve from bent lines

?? You remove all activation functions from a network with ten layers. What is left?
- A slower network with the same power
+ A linear model
- Nothing
>> A product of matrices is one matrix. Without bends, depth adds nothing.

@src 3Blue1Brown: But what is a neural network? | https://www.3blue1brown.com/lessons/neural-networks
@src Nielsen: Neural Networks and Deep Learning, free online | http://neuralnetworksanddeeplearning.com/
@src TensorFlow Playground | https://playground.tensorflow.org/
@src Goodfellow, Bengio, Courville: Deep Learning, chapter 6 | https://www.deeplearningbook.org/

=== activations | Activation functions | 1 | neurons

The small bend after each layer looks like a detail. A bad choice stopped deep networks for twenty years.

## The common ones

@chart activations | Functions and their slopes

| Function | Formula | Notes |
|---|---|---|
| **Sigmoid** | $1/(1 + e^{-z})$ | 0 to 1. Only for the output of a yes-or-no question, and for gates |
| **Tanh** | $\tanh z$ | −1 to 1. Found in recurrent networks |
| **ReLU** | $\max(0, z)$ | Simple, fast, the classic for vision |
| **Leaky ReLU** | $\max(0.01z, z)$ | Never completely flat |
| **GELU** | $z \, \Phi(z)$ | A smooth ReLU. BERT, GPT-2, vision transformers |
| **SiLU (Swish)** | $z \, \sigma(z)$ | Much like GELU |
| **SwiGLU** | $(W_1 x) \odot \text{SiLU}(W_2 x)$ | One half opens and closes the other. Most current language models |

## The vanishing gradient

During training, the slopes of all layers are multiplied. The steepest slope of the sigmoid is 0.25. After ten layers, at most $0.25^{10} \approx 0.000001$ of the signal is left, and the first layers learn nothing.

```py run What reaches the first layer?
import torch
torch.manual_seed(0)
for name, act in (("sigmoid", torch.nn.Sigmoid()), ("tanh", torch.nn.Tanh()), ("ReLU", torch.nn.ReLU())):
    layers = [m for _ in range(12) for m in (torch.nn.Linear(100, 100), act)]
    for m in layers[::2]:
        torch.nn.init.kaiming_normal_(m.weight) if name == "ReLU" else torch.nn.init.xavier_normal_(m.weight)
    net = torch.nn.Sequential(*layers, torch.nn.Linear(100, 1))
    net(torch.randn(64, 100)).pow(2).mean().backward()
    print(f"{name:<8} gradient in the first layer / in the last: {layers[0].weight.grad.norm() / layers[-2].weight.grad.norm():.1e}")
```

ReLU has slope 1 wherever it is active, so the signal survives. That was one of the reasons why [AlexNet](#cnn-architectures) worked in 2012.

## Dead neurons

If the input of a ReLU is always negative, its output and its slope are always 0. It never learns again. This often happens after a step that was too large. A smaller learning rate, or a leaky version, helps.

## The last layer is different

It must fit the question:

| You predict | Last layer | Loss |
|---|---|---|
| Any number | nothing | squared or absolute error |
| Yes or no | sigmoid | binary cross-entropy |
| One of many | softmax | cross-entropy |
| Several labels at once | one sigmoid for each | binary cross-entropy for each |

In PyTorch, `CrossEntropyLoss` contains the softmax. Give it the raw scores (**logits**). Adding your own softmax before it is a common, silent mistake.

?? Which activation do you choose for the hidden layers of a new network?
+ ReLU or GELU
- Sigmoid
- Softmax
>> Sigmoid lets gradients vanish. Softmax is for the last layer, when classes compete.

@src Stanford CS231n: Commonly used activation functions | https://cs231n.github.io/neural-networks-1/
@src Shazeer: GLU variants improve transformer | https://arxiv.org/abs/2002.05202
@src PyTorch: Non-linear activations | https://docs.pytorch.org/docs/stable/nn.html

=== loss-functions | Loss functions | 2 | information, estimation

The loss is the only thing a network cares about. It doesn’t know what you want, only what you measure. Choosing it is choosing the goal.

## For numbers

- **Squared error (MSE):** the default. Sensitive to extremes.
- **Absolute error (MAE):** steady, but its slope doesn’t shrink near the goal.
- **Huber:** squared near zero, absolute further out. The best of both.

@chart losses | How each loss counts a mistake

## For classes

**Cross-entropy:** $L = -\log p_{\text{right}}$. With **label smoothing**, the target is 90% for the right class rather than 100%, which stops the network from becoming too sure.

**Focal loss** adds a factor $(1 - p)^\gamma$ that makes easy examples count less. It was invented for object detection, where the background gives thousands of easy examples.

```py run Give the loss raw scores, not probabilities
import torch
import torch.nn.functional as F
scores = torch.tensor([[4.0, 1.0, -2.0]]); right = torch.tensor([0])
print("correct:         ", F.cross_entropy(scores, right).item())
print("softmax twice:   ", F.cross_entropy(scores.softmax(-1), right).item())
print("smoothed targets:", F.cross_entropy(scores, right, label_smoothing=0.1).item())
```

With softmax twice, the loss can never get near zero, and training is slow and dull. No error message will tell you.

## For similarity

Sometimes there is no class, only “these two belong together”.

- **Contrastive loss:** pull pairs together and push others apart.
- **Triplet loss:** the anchor must be closer to the positive than to the negative, by a margin.
- **InfoNCE:** find the right partner among many. It’s cross-entropy, where the classes are the other examples in the batch. [CLIP](#clip) and text embeddings are trained with it.

## For structures

- **Dice, IoU:** overlap of areas, for [segmentation](#segmentation).
- **CTC:** when you know the text but not when each letter was spoken.
- **KL divergence:** match one distribution with another, for [distillation](#distillation).

## Several goals at once

$L = L_1 + \lambda L_2$. If one is a thousand times larger, it wins alone. Bring them to a similar size, then adjust $\lambda$, and draw each part separately.

## The loss is not the goal

You care about accuracy, profit, or happy users. Those have no useful slope: accuracy jumps or stays. The loss is a smooth stand-in. So watch both. The validation loss can rise while the accuracy still improves, because the network is getting surer of its few mistakes.

!!! Watch the real goal during training, and keep the version that is best at it, not the last one.

?? Your classifier trains very slowly. The last layer is softmax, and you use PyTorch’s `CrossEntropyLoss`. What is wrong?
- The learning rate
+ Softmax is applied twice
- The number of classes
>> `CrossEntropyLoss` expects raw scores and applies log-softmax itself.

@src PyTorch: CrossEntropyLoss | https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
@src Lin and others: Focal loss | https://arxiv.org/abs/1708.02002
@src Lilian Weng: Contrastive representation learning | https://lilianweng.github.io/posts/2021-05-31-contrastive/

=== backprop | Backpropagation | 2 | gradients, neurons

A network has a million weights, and the answer was wrong. Which weight is to blame, and by how much? Backpropagation finds out for all of them in one sweep.

## Forward, then backward

**Forward:** put the input in, compute layer by layer, keep the values in between, get the loss.

**Backward:** start at the loss with the number 1. Walk back. At each step, multiply by the local slope. That is the [chain rule](#gradients), and nothing more.

@diagram backprop | Follow the blame through a small network

The clever part is the direction. Going backwards, all the gradients together cost only about two to three times as much as one forward pass. Testing each weight on its own would need a million passes.

## Local rules

Each operation only needs to know its own slope:

| Operation | What it does with the incoming gradient |
|---|---|
| $a + b$ | passes it on unchanged to both |
| $a \times b$ | gives $a$ the gradient times $b$, and $b$ the gradient times $a$ |
| $\max(0, a)$ | passes it on if $a > 0$, else nothing |
| used twice | adds up what comes back |

## An autograd engine in 25 lines

PyTorch does the same, for tensors. This toy version does it for single numbers. It follows Andrej Karpathy’s *micrograd*.

```py run Backpropagation from scratch
class Value:
    def __init__(self, data, parents=(), back=lambda: None):
        self.data, self.grad, self.parents, self.back = data, 0.0, parents, back
    def __add__(self, other):
        out = Value(self.data + other.data, (self, other))
        def back(): self.grad += out.grad; other.grad += out.grad
        out.back = back; return out
    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other))
        def back(): self.grad += other.data * out.grad; other.grad += self.data * out.grad
        out.back = back; return out
    def relu(self):
        out = Value(max(0, self.data), (self,))
        def back(): self.grad += (out.data > 0) * out.grad
        out.back = back; return out
    def backward(self):
        order, seen = [], set()
        def visit(v):
            if v not in seen:
                seen.add(v); [visit(p) for p in v.parents]; order.append(v)
        visit(self); self.grad = 1.0
        for v in reversed(order): v.back()

w, x, b, v = Value(2.0), Value(3.0), Value(-1.0), Value(0.5)
out = (w * x + b).relu() * v
out.backward()
print("result", out.data, "| gradients: w", w.grad, " b", b.grad, " v", v.grad)

import torch
W, B, V = (torch.tensor(n, requires_grad=True) for n in (2.0, -1.0, 0.5))
(torch.relu(W * 3.0 + B) * V).backward()
print("PyTorch agrees:", W.grad.item(), B.grad.item(), V.grad.item())
```

Note the `+=`. Forgetting it is the classic mistake: a value that is used twice would lose half of its gradient.

## What it costs

The values in between must stay in memory until the backward pass. That’s why training needs far more memory than using a model. **Gradient checkpointing** saves memory: it throws some of them away and computes them again when needed.

?? Why does backpropagation go from the end to the beginning?
- Because the loss is at the end by tradition
+ There is one loss and many weights, so going backwards computes all gradients in one sweep
- It could go forwards at the same cost
>> Forward mode needs one sweep for each weight. Backward mode needs one for each output, and there is only one.

@src Karpathy: The spelled-out intro to neural networks and backpropagation | https://karpathy.ai/zero-to-hero.html
@src Karpathy: micrograd | https://github.com/karpathy/micrograd
@src Christopher Olah: Calculus on computational graphs | https://colah.github.io/posts/2015-08-Backprop/
@src 3Blue1Brown: Backpropagation | https://www.3blue1brown.com/lessons/backpropagation

=== pytorch | PyTorch | 1 | numpy, neurons

PyTorch is NumPy with two extras: it runs on graphics cards, and it works out gradients by itself. Most research and much of industry uses it.

## Tensors

```py run Like NumPy, with a memory of what happened
import torch
x = torch.tensor([[1., 2.], [3., 4.]])
print(x.shape, x.dtype, x.device)
print(x @ x.T)
print(x.view(4), x.unsqueeze(0).shape, x.mean(dim=0))
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
w = torch.ones(2, requires_grad=True)
((x @ w) ** 2).sum().backward()
print(w.grad)
```

`dim` is what NumPy calls `axis`. Move a model and its data to the same device with `.to(device)`. Mixing devices is the most common error for beginners.

## A model

```py run A small network
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))
    def forward(self, x):
        return self.layers(x)

net = Net(64, 32, 10)
print(net(torch.randn(5, 64)).shape)
print("weights:", sum(p.numel() for p in net.parameters()), "=", (64 + 1) * 32 + (32 + 1) * 10)
```

In `__init__` you say what the model has. In `forward` you say what happens to the data. PyTorch does the backward part.

## Data

A `Dataset` gives one example by number. A `DataLoader` makes shuffled batches of them, with several workers.

```py run Batches
import torch
from torch.utils.data import DataLoader, TensorDataset
data = TensorDataset(torch.randn(100, 3), torch.randint(0, 2, (100,)))
for x, y in DataLoader(data, batch_size=32, shuffle=True):
    print(tuple(x.shape), tuple(y.shape), end="  ")
```

## Two modes

- `model.train()`: dropout is on, batch norm uses the batch.
- `model.eval()` **and** `with torch.inference_mode():` for testing: dropout off, no memory for gradients.

Forgetting `eval()` makes test results worse and random.

## Save

Save the weights, not the object: `torch.save(net.state_dict(), "net.pt")`, then `net.load_state_dict(torch.load("net.pt", weights_only=True))`. For sharing, use the [safetensors](https://huggingface.co/docs/safetensors) format, which can’t contain hidden code.

## And the others?

**JAX** (Google) is built from pure functions and is strong on many machines. **TensorFlow** with **Keras** is older and still common in products. The ideas are the same. Once you know one, the others take days, not months.

?? Your test accuracy changes each time you run it on the same data. What did you forget?
+ `model.eval()`
- `loss.backward()`
- `shuffle=True`
>> In training mode, dropout switches off random neurons, so each run is different.

@src PyTorch: Learn the basics | https://docs.pytorch.org/tutorials/beginner/basics/intro.html
@src Learn PyTorch for Deep Learning | https://www.learnpytorch.io/
@src Dive into Deep Learning | https://d2l.ai/

=== training-loop | The training loop | 1 | pytorch, backprop

Every neural network in the world, from ten weights to a trillion, is trained with the same five lines. Learn them once.

## Five steps

@diagram training-loop | One round of training

```py run Read handwritten digits
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
a, b, c, d = train_test_split(torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y), random_state=0)

model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
optimiser = torch.optim.AdamW(model.parameters(), lr=3e-3)
loss_of = nn.CrossEntropyLoss()

for epoch in range(1, 31):
    model.train()
    for batch in torch.randperm(len(a)).split(64):
        guess = model(a[batch])                 # 1 forward
        loss = loss_of(guess, c[batch])         # 2 how wrong?
        optimiser.zero_grad()                   # 3 forget the old gradients
        loss.backward()                         # 4 backward
        optimiser.step()                        # 5 change the weights
    if epoch in (1, 5, 30):
        model.eval()
        with torch.inference_mode():
            right = (model(b).argmax(1) == d).float().mean()
        print(f"epoch {epoch:>2}: loss {loss.item():.3f}, right on new digits {right:.1%}")
```

## The step people forget

PyTorch **adds** new gradients to the old ones. Without `zero_grad()`, each step uses the sum of all past gradients, and training goes wild. Sometimes that adding is useful: **gradient accumulation** runs four small batches before one step, and behaves like a batch four times as large.

## Words

- **Batch:** the examples for one step.
- **Step (iteration):** one change of the weights.
- **Epoch:** once through all the data. 1,000 examples in batches of 100 make 10 steps an epoch.

## What to write down

For each run: the settings, the seed, the loss for training and validation, the real measure, the time. A tool for [tracking experiments](#experiments) does it for you. Save the best version so far, not just the last.

## Less typing

**Lightning**, **Accelerate** and the Hugging Face **Trainer** write this loop for you, including several graphics cards. Write it yourself a few times first, so you know what they hide.

?? What happens if you leave out `optimiser.zero_grad()`?
- Nothing
+ Gradients of all earlier batches are added up, and the steps become wrong
- An error message
>> PyTorch adds to `.grad` on purpose, so it won’t complain.

@src PyTorch: Optimizing model parameters | https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
@src fast.ai: Practical Deep Learning for Coders | https://course.fast.ai/
@src MIT: Introduction to Deep Learning | https://introtodeeplearning.com/

=== optimisers | Optimisers: from SGD to Adam | 2 | gradient-descent, training-loop

The gradient says which way is down. The optimiser decides how to walk: how far, with how much swing, and whether each weight gets its own step size.

## Momentum

A ball that rolls downhill picks up speed. In a narrow valley, the zigzags cancel out, and the way along the valley adds up.

$$\mathbf{v} \leftarrow \beta \mathbf{v} + \mathbf{g} \qquad \mathbf{w} \leftarrow \mathbf{w} - \eta \mathbf{v}$$

## Adam

Some weights get large gradients, others tiny ones. Adam keeps two running averages for each weight: of the gradient, $m$, and of its square, $v$.

$$m \leftarrow \beta_1 m + (1 - \beta_1) g \qquad v \leftarrow \beta_2 v + (1 - \beta_2) g^2 \qquad w \leftarrow w - \eta \, \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}$$

The division gives each weight its own step size. The hats correct for the start, when both averages are still near zero.

@chart optimisers | Four ways through the same valley

## AdamW

**Weight decay** pulls all weights a little towards zero at each step. In the original Adam it was mixed into the gradient, and then divided by $\sqrt{v}$, which spoils it. **AdamW** applies it separately. It’s the default for transformers, and a good default for nearly everything.

```py run Adam in eight lines
import torch
torch.manual_seed(0)
def adam(w, grad, state, lr=0.1, b1=0.9, b2=0.999, eps=1e-8):
    state["t"] += 1
    state["m"] = b1 * state["m"] + (1 - b1) * grad
    state["v"] = b2 * state["v"] + (1 - b2) * grad ** 2
    m = state["m"] / (1 - b1 ** state["t"])
    v = state["v"] / (1 - b2 ** state["t"])
    return w - lr * m / (v.sqrt() + eps)

loss = lambda w: w[0] ** 2 + 100 * w[1] ** 2                 # a narrow valley
mine, state = torch.tensor([3.0, 2.0]), {"t": 0, "m": 0, "v": 0}
theirs = torch.tensor([3.0, 2.0], requires_grad=True)
optimiser = torch.optim.Adam([theirs], lr=0.1)
for _ in range(100):
    w = mine.clone().requires_grad_(); loss(w).backward(); mine = adam(mine, w.grad, state)
    optimiser.zero_grad(); loss(theirs).backward(); optimiser.step()
print("mine ", mine.numpy().round(4), "\ntorch", theirs.detach().numpy().round(4))
```

## Which one?

| Situation | Choose |
|---|---|
| You don’t know | AdamW, learning rate 3e-4 for large models, 1e-3 for small |
| Image classifiers with time to tune | SGD with momentum 0.9 can be a little better |
| Memory is short | 8-bit Adam, Adafactor |
| Very large language models | AdamW. Newer ones such as **Muon** are in use as well |

Adam keeps two extra numbers for each weight. A model with 7 billion weights needs 56 GB for them, at 32 bits. That’s why memory is a topic.

## Clip the gradient

Sometimes one odd batch gives an enormous gradient and throws the model out of its valley. **Gradient clipping** shortens any gradient that is too long: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`. It is standard for transformers and recurrent networks.

?? What does Adam add to momentum?
- A smaller batch
+ A step size of its own for each weight, from the size of its past gradients
- Second derivatives
>> Weights with large gradients take shorter steps, and those with small ones take longer steps.

@src Kingma and Ba: Adam | https://arxiv.org/abs/1412.6980
@src Loshchilov and Hutter: Decoupled weight decay (AdamW) | https://arxiv.org/abs/1711.05101
@src Why Momentum Really Works | https://distill.pub/2017/momentum/
@src Keller Jordan: Muon | https://kellerjordan.github.io/posts/muon/

=== lr-schedules | Learning rate schedules | 2 | optimisers

If you can tune only one thing, tune the learning rate. And it shouldn’t stay the same from start to end.

## Large steps first, small steps later

Early on, you want to cross the landscape quickly. At the end, you want to settle at the bottom, and large steps would bounce around it.

@chart schedules | Warm-up and decay

- **Step decay:** divide by 10 at certain epochs. The classic for image models.
- **Cosine decay:** falls gently to nearly zero. The usual choice today.
- **Linear decay:** much the same, and just as good for fine-tuning.
- **One cycle:** up, then down. Fast training for small models.

## Warm-up

Start with a tiny rate and raise it over the first few hundred or thousand steps. At the beginning, the weights are random, gradients are large, and Adam’s averages know nothing yet. One huge early step can ruin the run. Transformers nearly always need it.

```py run Warm-up, then cosine
import math
def rate(step, total=1000, warmup=100, top=3e-4, lowest=3e-5):
    if step < warmup:
        return top * (step + 1) / warmup
    done = (step - warmup) / (total - warmup)
    return lowest + (top - lowest) * (1 + math.cos(math.pi * done)) / 2
print([f"{rate(s):.1e}" for s in (0, 50, 100, 400, 700, 999)])
```

## Find a good rate in two minutes

The **range test**: begin with 1e-7, multiply a little after each batch, and draw the loss. It is flat, then falls, then explodes. Choose about a tenth of the value where it explodes.

## Batch size and learning rate belong together

A larger batch gives a more exact gradient, so you may take larger steps. Rules of thumb: twice the batch, twice the rate with SGD, and about 1.4 times ($\sqrt{2}$) with Adam. They hold only up to a point.

## Averages at the end

The path near the end still trembles. An average of the last weights often lies closer to the middle of the valley. An **exponential moving average (EMA)** of the weights is standard for image generators.

?? Training a transformer, the loss jumps to `nan` within the first 50 steps. What do you try?
- Longer training
+ A warm-up and gradient clipping, or a lower top rate
- A larger batch only
>> The first steps are the most fragile. A gentle start and a limit on the gradient usually fix it.

@src Smith: Cyclical learning rates and the range test | https://arxiv.org/abs/1506.01186
@src Goyal and others: Accurate, large minibatch SGD | https://arxiv.org/abs/1706.02677
@src PyTorch: How to adjust the learning rate | https://docs.pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate

=== init-norm | Starting values and normalisation | 2 | activations

In a deep network, small effects multiply. If each layer makes the numbers 10% larger, a hundred layers make them 13,781 times larger. Two tools keep the signal at a healthy size.

## Good starting weights

- **All zero** fails: every neuron in a layer computes the same thing and gets the same gradient. They stay twins forever.
- **Too large** explodes, **too small** vanishes.

The right size depends on the number of inputs $n$. With random weights of variance $\sigma^2$, a sum of $n$ terms has a variance $n\sigma^2$ times as large. So choose

- **Xavier (Glorot):** $\sigma^2 = \frac{2}{n_{in} + n_{out}}$, for tanh
- **He (Kaiming):** $\sigma^2 = \frac{2}{n_{in}}$, for ReLU, which throws away half

```py run Fifty layers deep
import torch
torch.manual_seed(0)
for name, scale in (("too small", 0.05), ("He", (2 / 512) ** 0.5), ("too large", 0.1)):
    x = torch.randn(64, 512)
    for _ in range(50):
        x = torch.relu(x @ (torch.randn(512, 512) * scale))
    print(f"{name:<10} size of the signal after 50 layers: {x.std():.1e}")
```

## Normalise inside the network

Why rely on a good start only? Bring the numbers back to mean 0 and spread 1 after each layer, and let the network learn a scale and a shift.

@diagram norms | Batch norm and layer norm average in different directions

| Method | Averages over | Used in |
|---|---|---|
| **Batch norm** | the examples of the batch, for each channel | CNNs |
| **Layer norm** | all numbers of one example | transformers, RNNs |
| **RMSNorm** | the same, without subtracting the mean | most current language models |
| **Group norm** | groups of channels | vision with small batches |

It allows higher learning rates and deeper networks. Nobody fully agrees why. The first explanation, that it stops the inputs of the layers from shifting, turned out to be doubtful. It seems to make the landscape smoother.

**Batch norm has traps.** It behaves differently in training and testing, so call `eval()`. It becomes noisy with small batches. And examples in one batch influence each other.

## Shortcuts

A **residual connection** adds the input of a block to its output: $\mathbf{x} + f(\mathbf{x})$. The gradient always has a free path back. With it, networks with hundreds of layers can be trained. It is part of [ResNet](#cnn-architectures) and of every transformer.

?? Why may you not start with all weights at zero?
- The loss would be zero
+ All neurons of a layer would get the same gradient and stay identical
- PyTorch forbids it
>> Random values break the symmetry, so each neuron can learn something of its own.

@src He and others: Delving deep into rectifiers | https://arxiv.org/abs/1502.01852
@src Ioffe and Szegedy: Batch normalization | https://arxiv.org/abs/1502.03167
@src Santurkar and others: How does batch normalization help optimization? | https://arxiv.org/abs/1805.11604
@src deeplearning.ai: Initializing neural networks | https://www.deeplearning.ai/ai-notes/initialization/

=== dl-regularisation | Stop a network from learning by heart | 2 | training-loop, regularisation

A network with a million weights can learn random labels by heart. So what makes it learn something general?

## More data is best

If you can’t get more, make more. **Data augmentation** changes examples without changing their meaning:

- **Images:** crop, flip, turn, change the colours, cover a part.
- **Mixed examples:** **Mixup** blends two photos and their labels. **CutMix** pastes a piece of one into the other.
- **Text:** translate to another language and back.
- **Sound:** add noise, hide a few frequencies.

Ask each time whether the label survives. Flip a 6 and it’s nothing. Turn it, and it’s a 9.

## Dropout

During training, switch off each neuron with probability $p$, at random, for each batch.

@diagram dropout | Every batch trains another network

No neuron can rely on a particular partner, so knowledge is spread out. It is as if you trained many networks and averaged them. PyTorch divides the remaining values by $1 - p$ so that the total stays the same. At test time, everything is on.

```py run A network that only gets 100 examples
import torch
from torch import nn
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
def train(dropout, decay):
    results = []
    for seed in range(5):
        torch.manual_seed(seed); pick = torch.randperm(len(X)); a, b = pick[:100], pick[100:]
        net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 10))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=decay)
        for _ in range(300):
            opt.zero_grad(); nn.functional.cross_entropy(net(X[a]), y[a]).backward(); opt.step()
        net.eval(); results.append((net(X[b]).argmax(1) == y[b]).float().mean().item())
    return sum(results) / 5
print(f"nothing {train(0, 0):.3f} | dropout {train(0.5, 0):.3f} | weight decay {train(0, 1.0):.3f}")
```

Here none of them changes much, although the network has far more weights than examples. That is a useful lesson: these tools are worth a point or two at best, and sometimes nothing. More data would do far more.

## Other tools

- **Weight decay:** keep the weights small. Typical values are 0.01 to 0.1 with AdamW.
- **Early stopping:** stop when the validation loss hasn’t improved for some epochs, and go back to the best version.
- **Label smoothing:** don’t ask for 100% certainty.
- **Stochastic depth:** skip whole layers at random.
- **A pretrained model:** the strongest regulariser of all. See [transfer learning](#transfer-learning).

## What large models use

Language models see each text only about once, so they hardly overfit during pretraining. They use weight decay and almost no dropout. When you fine-tune them on a small data set, overfitting comes back at once.

?? When should you **not** flip images left to right as augmentation?
- Photos of cats
+ Traffic signs with arrows, or text
- Landscapes
>> A mirrored “turn left” sign means “turn right”. The label would be wrong.

@src Srivastava and others: Dropout | https://jmlr.org/papers/v15/srivastava14a.html
@src Zhang and others: Understanding deep learning requires rethinking generalization | https://arxiv.org/abs/1611.03530
@src Zhang and others: mixup | https://arxiv.org/abs/1710.09412

=== debug-training | When training doesn’t work | 2 | training-loop

Neural networks fail silently. The code runs, the loss falls a little, and the result is poor. You need a method, not luck.

## Start small, and grow

1. **Look at the data.** Exactly what enters the network, after all preparation. Print the shapes, draw the images, read the text, check that the labels match.
2. **Check the first loss.** With 10 classes and random weights, it should be near $\ln 10 = 2.30$. If not, something’s wrong already.
3. **Learn one batch by heart.** Take 10 examples, switch off dropout, and train. The loss **must** go to almost zero. If it doesn’t, you have a bug. Don’t go on.
4. **Then the full data,** with a simple, well-known network and Adam at 3e-4.
5. **Change one thing at a time.**

```py run Two checks that find most bugs
import math, torch
from torch import nn
torch.manual_seed(0)
x, y = torch.randn(10, 20), torch.randint(0, 5, (10,))
net = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 5))
loss = lambda: nn.functional.cross_entropy(net(x), y)
print(f"first loss {loss().item():.2f}, expected about {math.log(5):.2f}")
opt = torch.optim.Adam(net.parameters(), 1e-2)
for _ in range(200):
    opt.zero_grad(); l = loss(); l.backward(); opt.step()
print(f"after 200 steps on one batch: {l.item():.4f}")
```

## Read the curves

@chart loss-curves | What is this curve telling you?

| You see | Probably | Try |
|---|---|---|
| Loss is `nan` | rate too high, log of zero, bad data | lower rate, clipping, search the data |
| Doesn’t move at all | weights not in the optimiser, gradients cut off, rate far too low | print the gradient of each layer |
| Training falls, validation rises | overfitting | [regularise](#dl-regularisation) |
| Both flat and high | too small a model, a bug, or wrong features | the one-batch test |
| Validation better than training | dropout, or a leak | check the split |
| Jumps now and then | odd batches | clipping, a larger batch |

## Silent bugs, a collection

- Shapes `(n,)` and `(n, 1)` [broadcast](#numpy) to `(n, n)`.
- Softmax twice.
- `zero_grad`, `train()` or `eval()` forgotten.
- Images prepared differently in training and testing. Red and blue swapped.
- Shuffled inputs, but not the labels.
- `view` where you needed `permute`: right shape, wrong content.

## Tools

`torch.autograd.set_detect_anomaly(True)` finds the operation that made the first `nan`. A profiler shows where the time goes. Very often the graphics card is waiting for the data loader.

!!! If the network can’t learn ten examples by heart, don’t give it ten million.

?? A new classifier with 100 classes starts with a loss of 12. What do you expect instead, and what does it suggest?
- 1.0. The learning rate is wrong
+ About 4.6, which is ln 100. The starting weights or the inputs are too large
- 100. All is fine
>> At the start, every class should get about 1%. A higher loss means the network begins confident and wrong.

@src Karpathy: A recipe for training neural networks | https://karpathy.github.io/2019/04/25/recipe/
@src Full Stack Deep Learning: Troubleshooting and testing | https://fullstackdeeplearning.com/course/2022/lecture-3-troubleshooting-and-testing/
@src Google: Deep Learning Tuning Playbook | https://github.com/google-research/tuning_playbook

=== gpus | GPUs and mixed precision | 2 | training-loop

A processor has a few fast, clever cores. A graphics card has thousands of simple ones. Matrix multiplication is a mountain of simple work, and so graphics cards made deep learning possible.

## Two limits

- **Computing speed:** operations per second (FLOP/s).
- **Memory speed:** how fast numbers travel from the card’s memory to its cores.

Today, cores often **wait for data**. Training with large batches is mostly limited by computing. Writing text word by word is mostly limited by memory.

And then there is the **size** of the memory: does the model fit at all?

## How much memory?

@chart memory | Memory to run and to train a model

| Format | Bytes per number |
|---|---|
| float32 | 4 |
| bfloat16, float16 | 2 |
| int8 | 1 |
| 4-bit | 0.5 |

**To run** a model: weights × bytes, plus room for the conversation. 7 billion weights at 2 bytes are 14 GB.

**To train** it fully with Adam, count roughly 16 bytes for each weight: weights, gradients, two averages and a precise copy. 7 billion weights need over 100 GB. That’s why [LoRA](#lora) is so popular.

## Mixed precision

Do the large multiplications in 16 bits, and keep sensitive parts, such as sums and the weights themselves, in 32. It is about twice as fast, with half the memory for the values in between.

```py Four words change in the loop
for x, y in loader:
    optimiser.zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16):   # new
        loss = loss_of(model(x), y)
    loss.backward()
    optimiser.step()
```

**bfloat16** has the same range as float32 with fewer digits. **float16** has a small range, so tiny gradients become zero, and you need a `GradScaler`. Use bfloat16 where you can.

## Make it faster, in this order

1. Is the card busy? `nvidia-smi` shows it. If it isn’t, fix the data loading: more workers, `pin_memory=True`, prepared data.
2. Mixed precision.
3. `torch.compile(model)`.
4. A larger batch, up to the limit of memory.
5. Fused optimisers, and [faster attention](#efficient-attention).

Don’t call `loss.item()` in every step. It makes the card stop and wait.

## Other chips

**TPUs** (Google) are built for large matrices. **NPUs** in phones and laptops save energy. Apple’s M chips share memory between processor and graphics, so they can run surprisingly large models, slowly.

?? A model has 3 billion weights. How much memory do the weights need in bfloat16?
- 3 GB
+ 6 GB
- 12 GB
>> 3 billion × 2 bytes. Add room for the inputs and the values in between.

@src Horace He: Making deep learning go brrrr from first principles | https://horace.io/brrr_intro.html
@src PyTorch: Automatic mixed precision | https://docs.pytorch.org/docs/stable/amp.html
@src Hugging Face: Model training anatomy | https://huggingface.co/docs/transformers/model_memory_anatomy

=== distributed | Training on many GPUs | 3 | gpus

The largest models are trained on tens of thousands of cards for months. The ideas behind that are few, and you can use the first of them with two cards.

## Data parallel

Each card holds a full copy of the model and works on its own part of the batch. Then all cards average their gradients (**all-reduce**) and take the same step.

@diagram data-parallel | Same model, different data

In PyTorch: `DistributedDataParallel`, started with `torchrun --nproc_per_node=4 train.py`. Simple, and nearly 4 times as fast. The condition: the model fits on one card.

## When the model is too large

| Method | What is split | Costs |
|---|---|---|
| **Sharded data parallel (FSDP, ZeRO)** | weights, gradients and optimiser state. Each card holds a piece and fetches the rest when needed | communication |
| **Tensor parallel** | each large matrix | needs very fast links, so inside one machine |
| **Pipeline parallel** | the layers: card 1 has layers 1 to 10, card 2 has 11 to 20 | cards wait for each other |
| **Expert parallel** | the experts of a [mixture of experts](#moe) | uneven load |

Large runs combine them, for example: tensor parallel inside a machine, pipeline between machines, data parallel over groups of machines.

## The network is the brake

Inside a machine, cards exchange hundreds of gigabytes a second (NVLink). Between machines it’s much slower. So the art is to compute and send at the same time, and to send less.

A quick estimate: a 70-billion model has 140 GB of gradients in 16 bits. Over a link with 50 GB/s, that is nearly 3 seconds, for **each** step. This is why splitting and overlapping matter.

## Saving memory without more cards

- **Gradient checkpointing:** compute some values twice instead of keeping them. About 30% slower, with much less memory.
- **Gradient accumulation:** several small batches for one step.
- **Offloading:** park the optimiser state in ordinary memory. Slow, but it fits.

## Things break

With 10,000 cards, one fails every few hours. Save the state often, and be able to continue. Look out for cards that quietly compute wrong numbers.

## Scaling honestly

Double the cards, and you never get double the speed. **Efficiency** is the real speed-up divided by the number of cards. Below about 70%, look at the communication first.

?? Your model fits on one card, and you have four cards in one computer. What do you use?
- Tensor parallel
+ Data parallel
- Pipeline parallel
>> It is the simplest and most efficient as long as the model fits.

@src Hugging Face: The Ultra-Scale Playbook | https://huggingface.co/spaces/nanotron/ultrascale-playbook
@src PyTorch: Distributed overview | https://docs.pytorch.org/tutorials/beginner/dist_overview.html
@src Rajbhandari and others: ZeRO | https://arxiv.org/abs/1910.02054
@src How to scale your model | https://jax-ml.github.io/scaling-book/

=== interpret-networks | Look inside a network | 3 | explain-models, neurons

We can print every weight of a network and still not know how it decides. Interpretability tries to change that: partly to find mistakes, partly to know what we’re trusting.

## Which part of the input mattered?

- **Saliency:** the gradient of the output with respect to the input. Which pixels would change the answer?
- **Integrated gradients:** add up the gradients on the way from an empty image to the real one. The parts sum up to the output.
- **Grad-CAM:** a heat map of the regions that a CNN used.
- **Occlusion:** cover a part and see what happens. Slow, simple, and honest.

Such maps can mislead. Some look convincing even when the network has random weights. Test them: change what the map calls important, and check that the answer changes.

## What is stored where? Probing

Freeze the network, take the values of one layer, and train a small linear model to predict something, such as the part of speech. If it works, the information is **there**. That doesn’t prove that the network **uses** it.

```py run What does the hidden layer know?
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
torch.manual_seed(0)
x = torch.rand(3000, 2) * 2 - 1
inside = ((x ** 2).sum(1) < 0.6).float()                     # the task: inside the circle?
net = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 1))
opt = torch.optim.Adam(net.parameters(), 1e-2)
probe = lambda h: LogisticRegression(max_iter=2000).fit(h[:2000], inside[:2000]).score(h[2000:], inside[2000:])
print(f"from the raw input, a line gets {probe(x.numpy()):.0%}")
print(f"before training, from the hidden layer: {probe(torch.relu(net[0](x)).detach().numpy()):.0%}")
for _ in range(600):
    opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(net(x)[:, 0], inside).backward(); opt.step()
print(f"after training, from the hidden layer:  {probe(torch.relu(net[0](x)).detach().numpy()):.0%}")
```

Look at the middle line. Even a layer with **random** weights makes the task much easier for the probe. So always compare with a random layer before you claim that training put something there.

## How does it work? Mechanistic interpretability

The most ambitious branch wants to read the network like a program.

- **Features** are directions in the space of activations: “this is about the Golden Gate Bridge”.
- **Superposition:** a network stores far more features than it has neurons, by letting them overlap. So a single neuron often reacts to several unrelated things.
- **Sparse autoencoders** pull the features apart again. In large language models, they have found millions of understandable ones.
- **Circuits:** small groups of parts that do one job. A well-known one is the **induction head**: “the last time A came, B followed. Now A is here again, so B.”
- **Activation patching:** copy a value from one run to another and see whether the answer follows. This tests *causes*.

## How far are we?

We can explain some behaviours in detail, and most of what a large model does not at all. Treat every neat story about a network as a hypothesis, and test it.

?? A probe finds the grammar of a sentence in layer 5. What does this prove?
- The network uses grammar to answer
+ The information is there, but not that it is used
- Layer 5 is the grammar layer
>> To show use, change the information and see whether the output changes.

@src Distill: Zoom in, an introduction to circuits | https://distill.pub/2020/circuits/zoom-in/
@src Transformer Circuits Thread | https://transformer-circuits.pub/
@src Adebayo and others: Sanity checks for saliency maps | https://arxiv.org/abs/1810.03292
@src ARENA: Alignment Research Engineer Accelerator | https://www.arena.education/
