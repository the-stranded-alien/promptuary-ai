%% Computer vision | Deep learning | violet | How computers see: convolutions, famous networks, finding and outlining objects, learning without labels, video and 3D.

=== convolution | Images and convolution | 1 | neurons

To a computer, a photo is a table of numbers: height × width × 3 colours. A convolution slides a small window over it and looks for the same pattern everywhere.

## Why not an ordinary network?

A photo with 224 × 224 pixels has 150,528 numbers. A fully connected layer with 1,000 neurons would need 150 million weights, and it would have to learn a cat in the left corner and a cat in the right corner separately.

Convolution builds in two facts about images:

- **Neighbours belong together.** So look at small patches.
- **A cat is a cat anywhere.** So use the same weights at every place.

## The operation

Put a small table of weights, a **kernel**, on a patch. Multiply number by number, add up, write down the result. Move one step. The table of results is a **feature map**: it shows where the pattern was found.

@diagram convolution | A kernel slides over an image

```py run An edge detector
import numpy as np
image = np.zeros((5, 6), int); image[:, 3:] = 9                 # dark on the left, bright on the right
kernel = np.array([[-1, 0, 1]] * 3)                             # right minus left
out = np.array([[(image[r:r + 3, c:c + 3] * kernel).sum() for c in range(4)] for r in range(3)])
print(image, "\n", out, sep="")
```

In the old days, people designed such kernels. A **convolutional network (CNN)** learns them. In the first layers it finds edges and colours, then corners and textures, then eyes and wheels.

## The settings

- **Channels:** how many different kernels. Each makes one feature map. A kernel always covers all input channels.
- **Padding:** a frame of zeros, so that the output isn’t smaller.
- **Stride:** how many pixels it moves at a time. A stride of 2 halves the size.

$$\text{out} = \left\lfloor \frac{\text{in} + 2 \cdot \text{padding} - \text{kernel}}{\text{stride}} \right\rfloor + 1$$

```py run Sizes and weights
import torch
from torch import nn
x = torch.randn(1, 3, 224, 224)                                 # batch, channels, height, width
layer = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
print(tuple(layer(x).shape), "weights:", sum(p.numel() for p in layer.parameters()), "= 3·7·7·64 + 64")
```

Under 10,000 weights instead of 150 million.

## Pooling and the field of view

**Max pooling** keeps the largest value of each 2 × 2 patch: smaller, and less sensitive to small shifts.

Each number in a deep layer depends on a growing patch of the original photo, its **receptive field**. Two 3 × 3 layers see 5 × 5, and three see 7 × 7, with fewer weights than one 7 × 7 layer and more bends in between. That’s why small kernels won.

?? A 32 × 32 image goes through a 5 × 5 kernel with stride 1 and no padding. How large is the output?
- 32 × 32
+ 28 × 28
- 27 × 27
>> (32 − 5) / 1 + 1 = 28.

@src Stanford CS231n: Convolutional networks | https://cs231n.github.io/convolutional-networks/
@src CNN Explainer | https://poloclub.github.io/cnn-explainer/
@src Dumoulin and Visin: A guide to convolution arithmetic | https://arxiv.org/abs/1603.07285

=== cnn-architectures | Famous vision networks | 2 | convolution, init-norm

Each of these networks solved one problem that had stopped the ones before it. Read them as a chain of ideas, not a list of names.

## The chain

| Year | Network | The idea |
|---|---|---|
| 1998 | **LeNet** | Convolution, pooling, repeat. Read numbers on bank cheques |
| 2012 | **AlexNet** | Deeper, with ReLU, dropout, and graphics cards |
| 2014 | **VGG** | Only 3 × 3 kernels, up to 19 layers. Simple and heavy |
| 2014 | **GoogLeNet** | Several kernel sizes side by side. 1 × 1 convolutions save work |
| 2015 | **ResNet** | Shortcuts. Over 100 layers |
| 2017 | **MobileNet** | Split convolutions, for phones |
| 2019 | **EfficientNet** | Grow depth, width and image size together |
| 2020 | **Vision transformer** | No convolution at all: see [the next step](#vit) |
| 2022 | **ConvNeXt** | A CNN with everything learned from transformers. Just as good |

## The puzzle that ResNet solved

A 56-layer network was worse than a 20-layer one, **even on the training data**. So it wasn’t overfitting. The deeper one could simply copy its input in the extra layers, but training didn’t find that.

The solution: let each block learn only the **change**.

$$\mathbf{y} = \mathbf{x} + f(\mathbf{x})$$

@diagram residual | The shortcut around a block

Doing nothing is now easy: $f(\mathbf{x}) = 0$. And the gradient has a free path to the first layer. This idea is in every deep network today.

```py run A residual block
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))
    def forward(self, x):
        return torch.relu(x + self.f(x))

print(tuple(nn.Sequential(*[Block(64) for _ in range(20)])(torch.randn(2, 64, 16, 16)).shape))
```

## Two cheap tricks

- **1 × 1 convolution:** mixes channels at each pixel. Use it to go from 256 to 64 channels before an expensive layer.
- **Depthwise separable convolution:** first each channel alone, then a 1 × 1 to mix. For 3 × 3 kernels, it takes eight to nine times less work.

## What do I use today?

Don’t design your own. Take a pretrained ResNet-50, ConvNeXt or a vision transformer, and [adapt it](#transfer-learning). On a phone: MobileNet or EfficientNet. The choice of network matters less than the pretraining and the data.

?? Why was the plain 56-layer network worse than the 20-layer one?
- It overfitted
+ It was harder to train: even its training error was higher
- It had too few weights
>> High training error means a problem with optimisation. Shortcuts fixed it.

@src He and others: Deep Residual Learning | https://arxiv.org/abs/1512.03385
@src Liu and others: A ConvNet for the 2020s | https://arxiv.org/abs/2201.03545
@src Howard and others: MobileNets | https://arxiv.org/abs/1704.04861
@src Dive into Deep Learning: Modern CNNs | https://d2l.ai/chapter_convolutional-modern/index.html

=== transfer-learning | Transfer learning | 1 | convolution

Somebody has already spent a fortune teaching a network what edges, fur and wheels look like. You don’t have to do it again. With 200 photos, you can build a good classifier in ten minutes.

## Why it works

The first layers learn things that are useful for every image. Only the last ones are special to the original task. So keep the body and replace the head.

@diagram transfer | Keep the body, change the head

## Two steps

1. **Train only the head.** Freeze everything else. Fast, and safe with little data.
2. **Fine-tune.** Unfreeze some or all layers and train a little longer with a **small** learning rate, ten to a hundred times smaller, so you don’t destroy what is there.

| Your data | Similar to the original | Do this |
|---|---|---|
| Little | yes | Only the head |
| Little | no | Head on earlier layers, strong augmentation |
| Much | yes | Fine-tune everything |
| Much | no | Fine-tune everything. It’s still a better start than random |

```py Your own classifier with torchvision
import torch
from torchvision import models

weights = models.ResNet50_Weights.DEFAULT
net = models.resnet50(weights=weights)
prepare = weights.transforms()                  # exactly the preparation it was trained with

for p in net.parameters():
    p.requires_grad = False                     # freeze the body
net.fc = torch.nn.Linear(net.fc.in_features, 5) # a new head for your 5 classes

optimiser = torch.optim.AdamW(net.fc.parameters(), lr=1e-3)
# … the usual training loop. Then unfreeze and continue with a small rate:
for p in net.parameters():
    p.requires_grad = True
optimiser = torch.optim.AdamW([{"params": net.fc.parameters(), "lr": 1e-4},
                               {"params": [p for n, p in net.named_parameters() if not n.startswith("fc.")], "lr": 1e-5}])
```

The preparation must be **exactly** the one from pretraining: size, order of colours, mean and spread. Wrong preparation is the most common reason for poor results.

```py run What pretraining is worth
import torch
from torch import nn
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True); X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
def fit(net, params, x, t, steps, lr):
    opt = torch.optim.Adam(params, lr)
    for _ in range(steps): opt.zero_grad(); nn.functional.cross_entropy(net(x), t).backward(); opt.step()
old, new = y < 5, y >= 5                                     # learned on digits 0–4, needed for 5–9
scratch, transfer = [], []
for seed in range(8):
    torch.manual_seed(seed)
    make = lambda: nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 5))
    pick = torch.randperm(int(new.sum())); few, rest = pick[:15], pick[15:]
    xn, yn = X[new], y[new] - 5
    body = make(); fit(body, body.parameters(), X[old], y[old], 300, 1e-3)
    body[2] = nn.Linear(128, 5); fit(body, body[2].parameters(), xn[few], yn[few], 300, 1e-2)
    zero = make(); fit(zero, zero.parameters(), xn[few], yn[few], 300, 1e-3)
    for net, out in ((body, transfer), (zero, scratch)): out.append((net(xn[rest]).argmax(1) == yn[rest]).float().mean().item())
print(f"15 examples of new digits: from zero {sum(scratch) / 8:.0%}, with the body from other digits {sum(transfer) / 8:.0%}")
```

Surprise: here the borrowed body is **worse**. It saw only five digits and learned just enough to tell those apart, and that isn’t what the other five need. This is called **negative transfer**. The gain comes from *large* pretraining on *rich* data, not from the trick itself. Always compare with a network trained from zero.

## Not only for images

The same idea carries language models, speech and proteins. Today, “take a pretrained model and adapt it” is the normal way to start any project with images, text or sound. For text, see [fine-tuning](#sft) and [LoRA](#lora).

?? You have 150 photos of 3 kinds of leaves. How do you begin?
- Train a ResNet from random weights
+ Freeze a pretrained network, train a new head, use augmentation
- Collect a million photos first
>> 150 photos are far too few to learn to see, but enough to learn to tell three things apart.

@src PyTorch: Transfer learning tutorial | https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
@src fast.ai: Practical Deep Learning for Coders, lesson 1 | https://course.fast.ai/Lessons/lesson1.html
@src Yosinski and others: How transferable are features in deep neural networks? | https://arxiv.org/abs/1411.1792

=== object-detection | Find objects in images | 2 | transfer-learning

“There’s a dog in this photo” is classification. “There are two dogs, here and here” is detection: a box and a name for each object.

## Measure a box: IoU

**Intersection over union:** the shared area divided by the total area. 1 is a perfect match, and 0 means they don’t touch. Often 0.5 counts as found.

@chart iou | Move the box

## Two families

**Two stages (Faster R-CNN):** first propose places where something might be, then look at each closely. Exact, slower.

**One stage (YOLO, SSD, RetinaNet):** put a grid over the image. Every cell says at once: is there something, what is it, and what’s the exact box? Fast enough for live video.

**DETR** and its successors use a transformer: 100 or more “questions” look at the image, and each returns one object or nothing. Fewer hand-made parts.

## Many boxes for one object

One dog triggers several cells. **Non-maximum suppression** cleans up: keep the box with the highest score, delete all that overlap it strongly, and repeat.

```py run Non-maximum suppression
import numpy as np
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return both / (area(a) + area(b) - both)

boxes = [(10, 10, 60, 60, .9), (12, 8, 62, 58, .8), (100, 20, 150, 70, .75), (11, 14, 58, 63, .6)]  # corners, score
left, kept = sorted(boxes, key=lambda b: -b[4]), []
while left:
    best = left.pop(0); kept.append(best)
    left = [b for b in left if iou(best, b) < 0.5]
print("overlap of the first two:", round(iou(boxes[0], boxes[1]), 2)); print("kept:", kept)
```

It fails in crowds: two people close together look like one box too many. DETR and newer YOLO versions get along without it.

## The measure: mAP

For each class, sort the found boxes by score, draw precision against recall, and take the area: the **average precision**. The mean over all classes is **mAP**. COCO also averages over IoU limits from 0.5 to 0.95, so exact boxes count.

## In practice

1. Start with a pretrained model and 100 to 500 labelled images for each class.
2. Look at the mistakes: small objects? Wrong names? Missing labels in the training data?
3. For small objects, use larger images or cut them into tiles.
4. Check the **licence**. Some popular YOLO versions demand that you publish your own code (AGPL), unless you pay.

**Open-vocabulary** detectors such as Grounding DINO and OWL-ViT find things you describe in words, with no training. They are great for getting first labels.

?? Two boxes have an IoU of 0.8 and the same class. What does non-maximum suppression do?
- Keeps both
+ Keeps the one with the higher score
- Takes their average
>> So much overlap most likely means one object found twice.

@src Redmon and others: You only look once | https://arxiv.org/abs/1506.02640
@src Ren and others: Faster R-CNN | https://arxiv.org/abs/1506.01497
@src Carion and others: DETR | https://arxiv.org/abs/2005.12872
@src Hugging Face: Object detection | https://huggingface.co/docs/transformers/tasks/object_detection

=== segmentation | Outline objects | 2 | object-detection

A box around a tumour is not enough for a surgeon. Segmentation gives every single pixel a label.

## Three kinds

- **Semantic:** every pixel gets a class. All sheep are “sheep”.
- **Instance:** each sheep has its own outline.
- **Panoptic:** both. Countable things get instances, and sky and grass get a class.

## U-Net: down, up, and across

A classifier shrinks the image to see the whole. But for exact borders you need the details. **U-Net** shrinks, then grows again, with bridges that bring the details from the way down to the way up.

@diagram unet | The U with its bridges

It was made for microscope images with few examples and is still the standard in medicine. You will meet it again in [image generators](#diffusion).

**Mask R-CNN** is the classic for instances: a detector that also draws a mask inside each box.

## The loss

If a tumour covers 1% of the pixels, a network that says “nothing” is 99% right. So combine cross-entropy with the **Dice** loss, which measures overlap:

$$\text{Dice} = \frac{2 \, |A \cap B|}{|A| + |B|}$$

```py run Why accuracy misleads here
import numpy as np
real = np.zeros((100, 100), bool); real[40:50, 40:50] = True
lazy, shifted = np.zeros_like(real), np.roll(real, 3, axis=1)
dice = lambda a, b: 2 * (a & b).sum() / (a.sum() + b.sum())
for name, guess in (("finds nothing", lazy), ("3 pixels off", shifted)):
    print(f"{name:<14} accuracy {(guess == real).mean():.1%}   Dice {dice(guess, real):.2f}")
```

## Segment anything

**SAM** (Meta, 2023) was trained on over a billion masks. Click on something, and it returns the outline, for objects it was never taught. SAM 2 follows them through a video, and SAM 3 finds everything that matches a short description. The masks have no names at first, so it’s often used to label data quickly, or combined with a detector.

## In practice

- Labelling pixels is slow and expensive. Let a model propose and people correct.
- Do people agree on the border? Measure it. That is the best your model can reach.
- Split by **patient**, not by image.

?? What do the bridges in a U-Net do?
- They make training parallel
+ They bring exact positions from the early layers to the output
- They reduce the number of classes
>> Shrinking loses the details. The bridges carry them around the narrow middle.

@src Ronneberger and others: U-Net | https://arxiv.org/abs/1505.04597
@src Kirillov and others: Segment Anything | https://arxiv.org/abs/2304.02643
@src He and others: Mask R-CNN | https://arxiv.org/abs/1703.06870

=== vit | Vision transformers | 2 | self-attention, cnn-architectures

Cut a photo into squares, treat each as a word, and give them to a transformer. It sounds too simple. With enough data, it beats convolutions.

## How it works

@diagram vit | A photo becomes a sentence

1. Cut the image into patches, say 16 × 16 pixels. 224 × 224 gives 196 patches.
2. Flatten each patch and multiply it with a matrix. Now it is a vector, a “visual word”.
3. Add a position, or the transformer won’t know where each patch was.
4. Run an ordinary [transformer](#transformer-block).
5. Take the average, or a special extra token, and classify.

```py run Patches in three lines
import torch
from torch import nn
image = torch.randn(1, 3, 224, 224)
to_patches = nn.Conv2d(3, 768, kernel_size=16, stride=16)       # cut and multiply in one step
words = to_patches(image).flatten(2).transpose(1, 2)
print(tuple(words.shape), "→ batch, patches, size of a vector")
```

## Convolution or attention?

| | CNN | Vision transformer |
|---|---|---|
| Built-in knowledge | neighbours matter, position doesn’t | almost none |
| Little data | better | worse, unless pretrained |
| Very much data | good | better |
| Looks at the whole image | only in deep layers | from the first layer |
| Cost of larger images | grows with the pixels | grows with the square of the patches |

A CNN knows from birth how images work. A transformer has to learn it, but isn’t limited by it either.

## Better versions

- **DeiT:** trains with ImageNet alone, thanks to strong augmentation and a teacher.
- **Swin:** attention only inside small windows that shift from layer to layer. Good for large images and detection.
- **Hybrids:** convolution at the start, attention later.

Since transformers now read images, text and sound in the same way, they can be mixed in one model. That is the way to [multimodal models](#multimodal).

?? An image of 384 × 384 is cut into 16 × 16 patches. How many are there?
- 196
+ 576
- 1,024
>> 384 / 16 = 24, and 24 × 24 = 576. Attention then compares 576 × 576 pairs.

@src Dosovitskiy and others: An image is worth 16x16 words | https://arxiv.org/abs/2010.11929
@src Liu and others: Swin transformer | https://arxiv.org/abs/2103.14030
@src Hugging Face: Community computer vision course | https://huggingface.co/learn/computer-vision-course

=== self-supervised-vision | Seeing without labels | 3 | vit, semi-supervised

Children learn to see long before anyone tells them the names of things. Networks can too: billions of images need no labels if the task is chosen well.

## Contrastive: two views of the same photo

Crop a photo twice, and change the colours. These two views should get **similar** vectors, and views of other photos different ones. This is **SimCLR**. The augmentations decide what the network learns to ignore.

$$L = -\log \frac{\exp(\text{sim}(z_i, z_j)/\tau)}{\sum_{k \neq i} \exp(\text{sim}(z_i, z_k)/\tau)}$$

It’s cross-entropy: *which of all these pictures is my partner?* The more others there are, the harder the question and the better the vectors. $\tau$ is the temperature: small values focus on the hardest cases.

```py run InfoNCE in five lines
import torch, torch.nn.functional as F
torch.manual_seed(0)
def info_nce(a, b, tau=0.1):
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    return F.cross_entropy(a @ b.T / tau, torch.arange(len(a)))     # partner i of picture i is on the diagonal
photo = torch.randn(256, 64)
print("partners alike:  ", round(info_nce(photo, photo + 0.3 * torch.randn(256, 64)).item(), 3))
print("partners random: ", round(info_nce(photo, torch.randn(256, 64)).item(), 3))
```

## Without negatives

**BYOL** and **DINO** use only pairs: a student predicts what a slowly moving copy of itself (the teacher) says about another view. Why doesn’t everything collapse into the same vector? Small asymmetries prevent it: the teacher gets no gradient, and its output is centred and sharpened.

**DINO** showed something surprising: the attention of such a network outlines objects, though nobody ever told it what an object is. **DINOv2** and **v3** are among the best general features for images today.

## Hide and fill in

**Masked autoencoders (MAE)** hide 75% of the patches and reconstruct them. The encoder sees only the visible quarter, so training is fast. **JEPA** predicts the *meaning* of the hidden part instead of its pixels.

## Learning from words

**CLIP** uses pairs of image and text from the web, instead of two views. It gets [its own lesson](#clip).

## When do you use this?

Hardly ever train it yourself. Take a pretrained DINOv2 or CLIP model, compute the vectors, and put a linear layer on top, or search for neighbours. Train your own only if you have millions of images of a kind that isn’t on the web, such as microscope slides or satellite data.

?? In contrastive learning, all augmented views change the colour. What does the network learn about colour?
- To pay special attention to it
+ To ignore it
- Nothing changes
>> Views with different colours must get the same vector, so colour can’t matter. That’s bad if you want to sort flowers by colour.

@src Chen and others: SimCLR | https://arxiv.org/abs/2002.05709
@src Oquab and others: DINOv2 | https://arxiv.org/abs/2304.07193
@src He and others: Masked autoencoders | https://arxiv.org/abs/2111.06377
@src Lilian Weng: Self-supervised representation learning | https://lilianweng.github.io/posts/2019-11-10-self-supervised/

=== clip | CLIP: images and words together | 2 | self-supervised-vision

What if a network learned from 400 million images and the text next to them? It would know what things look like *and* what they are called. That is CLIP, and it changed computer vision.

## The training

Two networks: one turns an image into a vector, the other turns text into a vector **in the same space**. In a batch of image–text pairs, each image must find its own text among all the others, and each text its image.

@diagram clip | Match each picture with its sentence

## A classifier without training

You want to tell cats from dogs. Write “a photo of a cat” and “a photo of a dog”, and compute their vectors. Whichever is closer to the image wins. This is **zero-shot** classification: not a single training example.

```py Zero-shot classification with Hugging Face
from transformers import pipeline

classify = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")
print(classify("leaf.jpg", candidate_labels=["a healthy leaf", "a leaf with brown spots"]))
```

The wording matters: “a photo of a crane, a type of bird” works better than “crane”. The average over several phrasings is better still.

## What else it can do

- **Search images with words,** with [vector search](#vector-search).
- **Filter data:** keep only images whose text fits.
- **Steer image generators:** the text encoder of many of them comes from CLIP.
- **Give language models eyes:** see [multimodal models](#multimodal).

## Weak points

- It sees words more than structure. “A horse on a man” and “a man on a horse” look almost the same to it.
- Counting, exact positions and small text are hard.
- It learned the prejudices of the web along with its images.
- **It can be fooled with text:** a paper with “iPod” on an apple made the first CLIP see an iPod.

**SigLIP** replaces the softmax over the batch with a simple yes or no for each pair. That works better with small batches, and it’s a common choice today.

?? How does CLIP recognise a class it was never trained on as a class?
- It searches the web
+ It compares the image’s vector with the vectors of the class names written as text
- It fine-tunes itself
>> Images and words live in the same space, so any text can be a class.

@src Radford and others: CLIP | https://arxiv.org/abs/2103.00020
@src Zhai and others: SigLIP | https://arxiv.org/abs/2303.15343
@src OpenAI: Multimodal neurons | https://distill.pub/2021/multimodal-neurons/

=== video-3d | Video and 3D | 3 | vit

A video adds time. A 3D scene adds depth. Both add a great deal of data, and both need new ideas.

## Video

One minute has 1,800 frames. Neighbouring frames are nearly the same, and the meaning often lies in the motion.

- **Frame by frame:** use an image network, then average. A surprisingly strong baseline for “what’s going on here?”.
- **Two streams:** one for the pictures, one for **optical flow**, the movement of each pixel.
- **3D convolution:** the kernel also covers time.
- **Video transformers:** cut the video into small blocks of space and time. To save work, attend first in space, then in time.

Order matters more than you’d think: “opening a door” and “closing a door” have the same frames, reversed.

**Tracking** follows objects through time: detect in each frame, then match by position and looks.

## Depth from flat pictures

- **Two cameras (stereo):** near things shift more between the two pictures.
- **Many photos (structure from motion):** find the same points in many photos, and compute the camera positions and the points together. COLMAP is the classic tool.
- **One photo:** a network can guess the depth from experience, as you do with one eye closed.

## Ways to store a scene

| Form | Idea |
|---|---|
| **Point cloud** | a list of points, as from a laser scanner |
| **Mesh** | triangles, as in games |
| **Voxels** | 3D pixels. Simple and hungry for memory |
| **Neural field (NeRF)** | a small network answers: which colour and density at this place, seen from this direction? |
| **Gaussian splatting** | millions of small, soft, coloured blobs. Fast enough for real time |

**NeRF** (2020) learned a scene from a few dozen photos and showed it from new positions with stunning realism, but slowly. **Gaussian splatting** (2023) reaches similar quality and draws over 100 pictures a second.

## Worlds

Predict how a scene goes on, and you have learned something about how the world works. **World models** are trained on video, and can be used to train robots in imagination. This is a young and fast-moving field, with ties to [model-based reinforcement learning](#model-based-rl).

?? Why isn’t frame-by-frame classification enough to tell “sitting down” from “standing up”?
- The frames are too small
+ The same frames appear in both, only in another order
- It would be too slow
>> The difference is in the direction of time, which an average over frames throws away.

@src Mildenhall and others: NeRF | https://arxiv.org/abs/2003.08934
@src Kerbl and others: 3D Gaussian splatting | https://arxiv.org/abs/2308.04079
@src Bertasius and others: Is space-time attention all you need for video understanding? | https://arxiv.org/abs/2102.05095
