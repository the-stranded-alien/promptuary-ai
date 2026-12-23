%% Generative models | Deep learning | violet | Models that make images, sound and video: autoencoders, GANs, flows and diffusion.

=== generative-overview | Models that create | 1 | distributions, neurons

A classifier learns the border between cats and dogs. A generative model learns what cats look like, well enough to draw a new one. That is a much harder question.

## Learning a distribution

Think of all possible images of 256 × 256 pixels. Nearly all are noise. The photos of cats form a tiny, thin region. A generative model learns where this region is, $p(\mathbf{x})$, and how to draw a point from it. Often you also want to steer it with a wish: $p(\mathbf{x} \mid \text{“a cat on a sofa”})$.

## The families

@chart generative-families | Quality, speed and variety

| Family | The idea | Strong | Weak |
|---|---|---|---|
| **Autoregressive** | one piece after another | exact probabilities, text | slow for images |
| **[VAE](#vae)** | squeeze through a bottleneck of random numbers | fast, orderly space | blurry |
| **[GAN](#gans)** | a forger against a detective | sharp, fast | unstable, forgets variety |
| **[Flow](#flows)** | reversible steps | exact probabilities | restricted networks |
| **[Diffusion](#diffusion)** | remove noise step by step | best quality, steerable | many steps |

People speak of a triangle: quality, speed, variety. Each family is good at two. Newer methods narrow the gap.

## Maximum likelihood again

Most of them do the same as in [estimation](#estimation): choose the weights that make the training data as probable as possible. They differ in how they get around the part that can’t be computed.

```py run The smallest generative model
import numpy as np
rng = np.random.default_rng(0)
heights = np.concatenate([rng.normal(165, 6, 500), rng.normal(178, 7, 500)])
mean, spread = heights.mean(), heights.std()                      # learn
new = rng.normal(mean, spread, 5)                                 # create
print("learned:", mean.round(1), spread.round(1), "| new people:", new.round(0))
```

It learned *one* hill where there are two. A model can only create what its form allows. The next lessons are all about richer forms.

## What are they good for?

Pictures, music and video, of course. But also: new molecules and proteins, filling in missing parts, cleaning noise, compressing, making training data, forecasting many possible futures, and spotting the unusual.

?? What must a generative model learn that a classifier needn’t?
- The names of the classes
+ What the data itself looks like, not just what separates the classes
- How to use a graphics card
>> To tell cats from dogs, the ears may be enough. To draw a cat, you need everything.

@src Stanford CS236: Deep generative models, notes | https://deepgenerativemodels.github.io/notes/index.html
@src Tomczak: Introduction to deep generative modeling | https://github.com/jmtomczak/intro_dgm
@src Lilian Weng: From GAN to WGAN | https://lilianweng.github.io/posts/2017-08-20-gan/

=== vae | Autoencoders and VAEs | 2 | generative-overview, pca, information

Squeeze an image through a narrow door, and rebuild it on the other side. What gets through the door must be the essence.

## The autoencoder

An **encoder** turns $\mathbf{x}$ into a short code $\mathbf{z}$. A **decoder** rebuilds $\mathbf{x}$ from it. The loss is the difference between the two. No labels needed.

With straight layers, this is [PCA](#pca). With bends, it can do more: clean noise, find odd cases (they are rebuilt badly), compress.

But you can’t *create* with it. Pick a random code, and the result is mostly nonsense, because nobody made sure that the space between the codes means anything.

## The variational autoencoder

A **VAE** fixes this with two changes.

1. The encoder doesn’t give a point but a small cloud: a mean $\boldsymbol\mu$ and a spread $\boldsymbol\sigma$. The decoder gets a random point from this cloud.
2. All clouds are pulled gently towards the standard bell curve, so they overlap and leave no holes.

@diagram vae | Through the bottleneck and back

$$L = \underbrace{\|\mathbf{x} - \hat{\mathbf{x}}\|^2}_{\text{rebuild well}} + \beta \underbrace{D_{KL}\left(q(\mathbf{z} \mid \mathbf{x}) \,\|\, \mathcal{N}(0, I)\right)}_{\text{stay orderly}}$$

This is (up to constants) the negative of the **ELBO**, a lower bound of the likelihood.

## The trick

You can’t send a gradient through “draw at random”. So move the randomness outside:

$$\mathbf{z} = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon \qquad \boldsymbol\epsilon \sim \mathcal{N}(0, I)$$

Now $\mathbf{z}$ is an ordinary calculation, with a random number as input. This is the **reparameterisation trick**.

```py run A VAE for digits
import torch
from torch import nn
from sklearn.datasets import load_digits
torch.manual_seed(0)
X = torch.tensor(load_digits().data / 16, dtype=torch.float32)
enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 2 * 8))
dec = nn.Sequential(nn.Linear(8, 128), nn.ReLU(), nn.Linear(128, 64), nn.Sigmoid())
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], 2e-3)
for step in range(1501):
    x = X[torch.randint(0, len(X), (128,))]
    mean, log_var = enc(x).chunk(2, dim=1)
    z = mean + (log_var / 2).exp() * torch.randn_like(mean)
    rebuild = ((dec(z) - x) ** 2).sum(1).mean()
    orderly = (-0.5 * (1 + log_var - mean ** 2 - log_var.exp())).sum(1).mean()
    opt.zero_grad(); (rebuild + 0.1 * orderly).backward(); opt.step()
    if step % 750 == 0: print(f"step {step}: rebuild {rebuild.item():.2f}, orderly {orderly.item():.2f}")
picture = dec(torch.randn(1, 8)).detach().view(8, 8)
print("\n".join("".join(" .:oO@"[int(v * 5.99)] * 2 for v in row) for row in picture))
```

A digit from pure chance, not from the data. It may look like something between two digits: that is typical for a VAE.

## Why are they blurry?

If the code leaves open whether an edge is here or one pixel to the right, the squared error is smallest for the average of both: a blur.

## Where they live on

- **Latent diffusion** uses an autoencoder to work in a small space. Nearly every image generator does this.
- **VQ-VAE** uses a fixed list of codes. An image becomes a row of tokens, which a transformer can write.
- In biology and chemistry, to walk through a space of cells or molecules.

?? Why does a VAE add randomness to the code?
- To make training faster
+ So that neighbouring points in the space give sensible results as well
- To hide the input
>> The decoder must cope with a whole cloud around each code. That fills the gaps.

@src Kingma and Welling: An introduction to variational autoencoders | https://arxiv.org/abs/1906.02691
@src Lilian Weng: From autoencoder to beta-VAE | https://lilianweng.github.io/posts/2018-08-12-vae/
@src van den Oord and others: VQ-VAE | https://arxiv.org/abs/1711.00937

=== gans | GANs | 2 | generative-overview

A forger paints, and a detective checks. Both get better. In the end, the detective can only guess. That is a generative adversarial network, and for years it made the sharpest pictures.

## The game

- The **generator** $G$ turns random numbers into an image.
- The **discriminator** $D$ says how likely it is that an image is real.

$$\min_G \max_D \; \mathbb{E}[\log D(\mathbf{x})] + \mathbb{E}[\log(1 - D(G(\mathbf{z})))]$$

@diagram gan | Forger and detective

The forger never sees a real picture. It learns only from what the detective says.

```py run A forger for a simple distribution
import torch
from torch import nn
torch.manual_seed(3)
real = lambda n: torch.randn(n, 1) * 0.5 + 3                             # the truth: around 3, spread 0.5
G = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 1))
D = nn.Sequential(nn.Linear(1, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))
opt_g, opt_d = torch.optim.Adam(G.parameters(), 1e-3, (0.5, 0.9)), torch.optim.Adam(D.parameters(), 1e-3, (0.5, 0.9))
bce, ones, zeros = nn.functional.binary_cross_entropy_with_logits, torch.ones(128, 1), torch.zeros(128, 1)
for step in range(3001):
    fake = G(torch.randn(128, 4))
    opt_d.zero_grad(); (bce(D(real(128)), ones) + bce(D(fake.detach()), zeros)).backward(); opt_d.step()
    opt_g.zero_grad(); bce(D(fake), ones).backward(); opt_g.step()
    if step % 1000 == 0: print(f"step {step}: mean {fake.mean().item():.2f}, spread {fake.std().item():.2f}")
```

The numbers circle around the goal instead of settling. That is the nature of a game with two players.

## What goes wrong

- **Mode collapse:** the forger finds one picture that works and paints it again and again.
- **The detective wins:** if it’s always right, its gradient tells the forger nothing.
- **Endless circles:** no loss that simply falls. You can’t see from the numbers whether it gets better. You have to look.

## What helped

- **Wasserstein GAN:** measure a *distance* between the two distributions, instead of yes or no. With a gradient penalty, much more stable.
- **Spectral normalisation:** keeps the detective’s slopes in check.
- **StyleGAN:** steers coarse and fine features separately. Faces of people who don’t exist.
- **CycleGAN:** horses into zebras, without matching pairs.

## And now?

For general images, diffusion took over: easier to train and with more variety. But the idea is alive. A detective is used to make diffusion models fast (one step instead of fifty), to sharpen autoencoders, and in audio.

?? What is mode collapse?
- The training stops
+ The generator makes only a few kinds of examples
- The discriminator forgets everything
>> Each picture can be perfect, and yet the variety is gone.

@src Goodfellow and others: Generative adversarial networks | https://arxiv.org/abs/1406.2661
@src Arjovsky and others: Wasserstein GAN | https://arxiv.org/abs/1701.07875
@src GAN Lab | https://poloclub.github.io/ganlab/
@src Google: GAN course | https://developers.google.com/machine-learning/gan

=== flows | Normalising flows and energy models | 3 | vae, distributions

Two more families. You’ll meet them less often, but their ideas are inside today’s best image generators.

## Normalising flows: knead the dough

Start with a bell curve. Push it through a chain of **reversible** functions until it has the shape of the data. Because every step can be undone, you can compute the exact probability of any point.

When you stretch space, the density gets thinner. The formula for the **change of variables** keeps count:

$$\log p(\mathbf{x}) = \log p(\mathbf{z}) + \log \left| \det \frac{\partial \mathbf{z}}{\partial \mathbf{x}} \right|$$

```py run Stretch space, and the density adapts
import numpy as np
from scipy import stats
a, b = 2.0, 1.0                                             # x = a·z + b, with z from the bell curve
x = 2.5
by_formula = stats.norm.logpdf((x - b) / a) + np.log(1 / a)
print(by_formula, stats.norm.logpdf(x, loc=b, scale=a))
```

The determinant of a large matrix is expensive. **Coupling layers** (RealNVP, Glow) avoid it: one half of the numbers stays as it is and decides how the other half is scaled and shifted. That can always be reversed, and the determinant is a simple product.

Good for: exact probabilities, physics, finding the unusual. The price is that reversible networks are less free, and the code must be as large as the data.

## Energy models: a landscape

Give each $\mathbf{x}$ a number, the **energy**: low for likely things, high for unlikely ones.

$$p(\mathbf{x}) = \frac{e^{-E(\mathbf{x})}}{Z}$$

Any network can be $E$. The catch is $Z$, the sum over *all* possible $\mathbf{x}$. It can’t be computed.

## The way out: the score

The slope of $\log p(\mathbf{x})$ with respect to $\mathbf{x}$ doesn’t contain $Z$ any more, since $Z$ is a constant:

$$\nabla_\mathbf{x} \log p(\mathbf{x}) = -\nabla_\mathbf{x} E(\mathbf{x})$$

This **score** is an arrow at every point: *data lies in this direction*. Follow the arrows with a little random shaking (**Langevin dynamics**), and you arrive at a typical example.

```py run Follow the arrows
import numpy as np
rng = np.random.default_rng(0)
def score(x):                                               # two hills, at −2 and +2
    a, b = np.exp(-(x + 2) ** 2 / 2), np.exp(-(x - 2) ** 2 / 2)
    return (a * (-2 - x) + b * (2 - x)) / (a + b)
x = rng.uniform(-6, 6, 5000)
for _ in range(500): x = x + 0.05 * score(x) + np.sqrt(0.1) * rng.normal(size=x.size)
print("near −2:", np.mean(x < 0).round(2), "| near +2:", np.mean(x > 0).round(2), "| spread of the right hill:", x[x > 0].std().round(2))
```

And how do you learn the arrows? By adding noise to data and learning to remove it. That is the bridge to [diffusion](#diffusion).

?? Why is the score easier to learn than the probability itself?
- It is a smaller number
+ The unknown constant Z disappears when you take the slope
- It doesn’t need data
>> The logarithm turns the division by Z into “minus log Z”, and the slope of a constant is zero.

@src Papamakarios and others: Normalizing flows | https://arxiv.org/abs/1912.02762
@src Yang Song: Generative modeling by estimating gradients of the data distribution | https://yang-song.net/blog/2021/score/
@src Lilian Weng: Flow-based deep generative models | https://lilianweng.github.io/posts/2018-10-13-flow-models/

=== diffusion | Diffusion models | 2 | generative-overview, distributions

Destroying a picture is easy: add noise until nothing is left. Learn to undo one small step of it, and you can make pictures from pure noise.

## Forward: add noise

Mix the picture with random noise, a bit more each time. Nicely, you can jump straight to any step $t$:

$$\mathbf{x}_t = \sqrt{\bar\alpha_t} \, \mathbf{x}_0 + \sqrt{1 - \bar\alpha_t} \, \boldsymbol\epsilon$$

$\bar\alpha_t$ falls from 1 (all picture) to nearly 0 (all noise). The noise schedule decides how fast.

@chart noise-schedule | How much picture is left?

## Backward: remove it

A network gets the noisy picture and the step $t$, and guesses the noise that was added. The loss could hardly be simpler:

$$L = \|\boldsymbol\epsilon - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t)\|^2$$

@diagram diffusion | From noise to a picture

To create: start with pure noise, guess the noise, remove a little of it, add a pinch of new noise, repeat.

```py run A complete diffusion model for points on a ring
import torch
from torch import nn
torch.manual_seed(0)
T = 60
beta = torch.linspace(1e-3, 0.15, T); alpha = 1 - beta; left = alpha.cumprod(0)
def ring(n): a = torch.rand(n) * 2 * torch.pi; return torch.stack([a.cos(), a.sin()], 1) * 2
net = nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))
opt = torch.optim.Adam(net.parameters(), 2e-3)
for step in range(3000):
    x, t, noise = ring(256), torch.randint(0, T, (256,)), torch.randn(256, 2)
    noisy = left[t, None].sqrt() * x + (1 - left[t, None]).sqrt() * noise
    loss = ((net(torch.cat([noisy, t[:, None] / T], 1)) - noise) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
x = torch.randn(2000, 2)                                                   # pure noise
print(f"before: distance from the centre {x.norm(dim=1).mean():.2f} ± {x.norm(dim=1).std():.2f}")
with torch.inference_mode():
    for t in reversed(range(T)):
        guess = net(torch.cat([x, torch.full((2000, 1), t / T)], 1))
        x = (x - beta[t] / (1 - left[t]).sqrt() * guess) / alpha[t].sqrt()
        if t: x += beta[t].sqrt() * torch.randn_like(x)
print(f"after:  distance from the centre {x.norm(dim=1).mean():.2f} ± {x.norm(dim=1).std():.2f}  (the ring is at 2)")
```

## Why does it work so well?

- **Many easy steps** instead of one impossible one.
- **A stable loss.** No opponent as in a GAN.
- **Coarse to fine.** Early steps decide the layout, late ones the details.

Guessing the noise, guessing the clean picture, and estimating the [score](#flows) are the same thing in different clothes.

## Faster

A thousand steps were normal at first. **DDIM** removes the randomness and skips steps. Better solvers (DPM-Solver) need about 20. **Distillation** trains a student that does it in one to four.

The network used to be a [U-Net](#segmentation). Today, it’s mostly a transformer (**DiT**).

?? What exactly does the network of a diffusion model learn?
- To add noise
+ To guess the noise in a noisy picture
- To say whether a picture is real
>> If you know the noise, you can remove it. The rest is repetition.

@src Ho and others: Denoising diffusion probabilistic models | https://arxiv.org/abs/2006.11239
@src Lilian Weng: What are diffusion models? | https://lilianweng.github.io/posts/2021-07-11-diffusion-models/
@src Hugging Face: Diffusion models course | https://huggingface.co/learn/diffusion-course/unit0/1
@src Diffusion Explainer | https://poloclub.github.io/diffusion-explainer/

=== text-to-image | From words to pictures | 2 | diffusion, clip

“A fox in a raincoat, watercolour.” How does a sentence steer a machine that removes noise? With three additions to diffusion.

## 1. Listen to the text

A text encoder turns the sentence into vectors. In each step, the network looks at them through [cross-attention](#multi-head): each patch of the picture asks which words concern it. Newer models put text and picture tokens into one common transformer.

## 2. Follow it more strongly: guidance

Left alone, the model follows the text only loosely. **Classifier-free guidance** computes each step twice, with and without text, and exaggerates the difference:

$$\hat{\boldsymbol\epsilon} = \boldsymbol\epsilon_{\text{without}} + w \, (\boldsymbol\epsilon_{\text{with}} - \boldsymbol\epsilon_{\text{without}})$$

@chart guidance | How much to exaggerate

Small $w$: varied, vague. Large $w$: obedient, garish, all alike. During training, the text is left out in about 10% of cases so that the model learns both.

## 3. Work small: latent diffusion

A picture of 1024 × 1024 has 3 million numbers. An [autoencoder](#vae) shrinks it to, say, 128 × 128 with a few channels. All the diffusion happens there. In the end, the decoder makes it large. That’s the idea behind **Stable Diffusion**, and it made image generation affordable.

@diagram text-to-image | The three parts work together

## More control

- **Image to image:** don’t start with pure noise, but with a half-noisy version of your picture.
- **Inpainting:** renew only a marked area.
- **ControlNet:** prescribe a pose, edges or depth.
- **[LoRA](#lora):** teach a style or an object with 10 to 30 pictures.
- **Edit with words:** newer models take a picture and a sentence, and change only what you say.

```py A picture with the diffusers library
import torch
from diffusers import AutoPipelineForText2Image

pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float16).to("cuda")
image = pipe("a fox in a raincoat, watercolour", num_inference_steps=2, guidance_scale=0.0,
             generator=torch.Generator().manual_seed(7)).images[0]      # the seed makes it repeatable
image.save("fox.png")
```

## What is still hard

Exact numbers of things, who does what to whom, long text in the picture, the same person in many pictures. All of this has improved greatly.

## With care

Such models can copy training pictures, imitate living artists, and fake photos of real people. Label what is made by AI. **C2PA** stores the origin in the file, and invisible **watermarks** can mark it. Neither is safe from someone who wants to remove it. More in [copyright and content](#copyright).

?? You turn guidance up to 20. What do you expect?
- More variety
+ Pictures that follow the text strictly but look overdone and alike
- Faster results
>> Exaggerating the difference pushes the picture out of the region of natural images.

@src Rombach and others: Latent diffusion | https://arxiv.org/abs/2112.10752
@src Ho and Salimans: Classifier-free diffusion guidance | https://arxiv.org/abs/2207.12598
@src Hugging Face: Diffusers documentation | https://huggingface.co/docs/diffusers/index
@src Zhang and others: ControlNet | https://arxiv.org/abs/2302.05543

=== flow-matching | Flow matching | 3 | diffusion, flows

Diffusion takes a winding path from noise to picture. Why not go straight? That question led to the method behind many of the newest generators.

## The idea

Take a random noise point $\mathbf{x}_0$ and a data point $\mathbf{x}_1$. Connect them with a straight line:

$$\mathbf{x}_t = (1 - t) \, \mathbf{x}_0 + t \, \mathbf{x}_1$$

(Careful: here $t = 0$ is noise and $t = 1$ is data, the other way round from before.) The speed along this line is constant: $\mathbf{x}_1 - \mathbf{x}_0$. Train a network to predict it:

$$L = \|\mathbf{v}_\theta(\mathbf{x}_t, t) - (\mathbf{x}_1 - \mathbf{x}_0)\|^2$$

At one place, many lines cross. The network learns their **average** direction, and this is exactly what carries the noise distribution into the data distribution.

```py run Swim with the current, in 20 steps
import torch
from torch import nn
torch.manual_seed(0)
def moons(n): a = torch.rand(n) * torch.pi; up = torch.rand(n) < .5; return torch.stack([torch.where(up, a.cos(), 1 - a.cos()), torch.where(up, a.sin(), .5 - a.sin())], 1) * 2
net = nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))
opt = torch.optim.Adam(net.parameters(), 2e-3)
for _ in range(3000):
    data, noise, t = moons(256), torch.randn(256, 2), torch.rand(256, 1)
    x = (1 - t) * noise + t * data
    loss = ((net(torch.cat([x, t], 1)) - (data - noise)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
target = moons(4000)
def far(x): return torch.cdist(x, target).min(1).values.mean().item()     # how far from the nearest real point?
start = torch.randn(1000, 2); print(f"noise: {far(start):.3f}")
with torch.inference_mode():
    for steps in (1, 5, 20):
        x = start.clone()
        for i in range(steps): x = x + net(torch.cat([x, torch.full((1000, 1), i / steps)], 1)) / steps
        print(f"{steps:>2} steps: {far(x):.3f}")
```

One step is poor, because the average paths are bent. A few are enough.

## Straighter still

**Rectified flow** trains a second time, with pairs that the first model has connected. The paths cross less, get straighter, and need fewer steps. **Consistency models** and **MeanFlow** go for one step directly.

## How it relates to diffusion

With bell-shaped noise, both are the same family with a different timetable and another quantity to predict. Flow matching is easier to write down and to train. Stable Diffusion 3, FLUX and many video, sound and robot models use it.

## Not only pictures

Robots learn movements this way, biologists the shapes of proteins, and meteorologists possible weather for the coming days.

?? Why can flow matching manage with fewer steps?
+ Its paths are straighter, so large steps make a smaller error
- Its network is smaller
- It uses no noise
>> On a straight path, one large step would land in the right place. The less bent the path, the fewer steps are needed.

@src Lipman and others: Flow matching for generative modeling | https://arxiv.org/abs/2210.02747
@src Lipman and others: Flow matching guide and code | https://arxiv.org/abs/2412.06264
@src MIT 6.S184: Flow matching and diffusion models | https://diffusion.csail.mit.edu/
@src Liu and others: Rectified flow | https://arxiv.org/abs/2209.03003

=== generative-eval | Judge what was generated | 2 | generative-overview, estimation

There’s no right answer to “draw a dog”. So how do you say that one model is better than another?

## Three questions

1. **Quality:** does each picture look real?
2. **Variety:** are they all different, and does the whole range of the data appear?
3. **Obedience:** does it show what I asked for?

A model can shine at one and fail at the others.

## FID

The **Fréchet inception distance** describes real and generated pictures with a pretrained network, fits a bell-shaped cloud to each, and measures the distance between the clouds:

$$\text{FID} = \|\mu_r - \mu_g\|^2 + \text{Tr}\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right)$$

Lower is better.

```py run FID depends on the number of samples
import numpy as np
from scipy.linalg import sqrtm
rng = np.random.default_rng(0)
def fid(a, b):
    ca, cb = np.cov(a.T), np.cov(b.T)
    return ((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * sqrtm(ca @ cb).real)
for n in (200, 1000, 10_000):
    print(f"{n:>6} samples from the SAME distribution: {fid(rng.normal(size=(n, 64)), rng.normal(size=(n, 64))):.2f}")
```

The same distribution should give 0, but small samples give much more. So compare FID values only for the same number of pictures and the same preparation.

## Others

- **Precision and recall for generators:** separate quality from variety.
- **CLIP score:** does the picture match the text?
- **Question answering:** a model that sees checks a list: “Is there a fox? Is it wearing a raincoat? Is it blue?”
- **Likelihood:** only for models that can compute it. High likelihood does not mean beautiful.

## People

In the end, people decide. Show two pictures side by side, without names and in random order: *which one is better?* From many such votes, a rating is calculated as in chess (**Elo**, or Bradley–Terry). Ask about quality and obedience separately.

## Copied?

Search for the nearest training picture of each generated one. If they’re almost the same, the model has learned by heart. FID would *reward* that.

?? A model that outputs the training pictures unchanged gets which FID?
+ An excellent one
- A very poor one
- None at all
>> FID compares only the two clouds. That’s why you also have to check for copies.

@src Heusel and others: FID | https://arxiv.org/abs/1706.08500
@src Kynkäänniemi and others: Improved precision and recall for generative models | https://arxiv.org/abs/1904.06991
@src Theis and others: A note on the evaluation of generative models | https://arxiv.org/abs/1511.01844
