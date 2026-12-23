%% Language and speech | Deep learning | violet | Text and sound before the age of large language models. Still useful, and the roots of everything that came after.

=== text-as-numbers | Turn text into numbers | 1 | features

Computers calculate; words don’t. The first step of every language system is to turn text into numbers. The simplest ways are old, fast, and still very good for many jobs.

## Clean up first?

The classic steps: lower case, remove punctuation, cut into words, drop very common ones (“the”, “and”), and reduce words to their base form (**lemma**: “ran” → “run”).

Don’t do it out of habit. “Not good” without “not” is “good”. Modern models want the text as it is.

## Bag of words

Count how often each word occurs. A document becomes a long row of counts, mostly zeros. The order is lost: “dog bites man” equals “man bites dog”. Pairs of words (**n-grams**) bring a little of it back.

## TF-IDF

Common words say little, rare ones say much:

$$\text{tf-idf}(w, d) = \text{count}(w, d) \cdot \log \frac{\text{documents}}{\text{documents with } w}$$

```py run A complaint sorter in six lines
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
texts = ["my parcel is late", "where is my order", "package never arrived", "tracking shows no parcel",
         "I was charged twice", "refund my money please", "wrong amount on the invoice", "card was charged again"]
kind = ["delivery"] * 4 + ["payment"] * 4
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10)).fit(texts, kind)
print(model.predict(["the parcel has not arrived", "you charged the wrong amount", "my cash is gone"]))
```

The last answer is a guess: the model has never seen “cash” and doesn’t know that it’s related to “money”. That is the great weakness of counting. [Word vectors](#word-embeddings) repair it.

## When is this still the right tool?

- Sorting mails or tickets into fixed groups, with some hundred examples or more
- Thousands of documents a second, on a normal computer
- When you must explain which words led to the decision
- As a baseline. A great deal of money has been spent on large models that hardly beat it

## Search patterns

For things with a fixed form (dates, order numbers), use a **regular expression**. It’s exact, free and instant.

```py run Some jobs don’t need a model
import re
print(re.findall(r"\b[A-Z]{2}-\d{4}\b", "Orders AB-1234 and XY-9876 are late, but not A-12."))
```

?? Two texts use completely different words for the same thing. What does TF-IDF say about their similarity?
- They are very similar
+ They have nothing in common
- It depends on their length
>> TF-IDF only sees equal words. For meaning, you need embeddings.

@src scikit-learn: Text feature extraction | https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction
@src Jurafsky and Martin: Speech and Language Processing, free online | https://web.stanford.edu/~jurafsky/slp3/
@src spaCy: 101 | https://spacy.io/usage/spacy-101

=== word-embeddings | Word embeddings | 1 | text-as-numbers, vectors

“You shall know a word by the company it keeps.” Words that appear in similar places have similar meanings. From this idea come vectors in which “cash” lies next to “money”.

## From one-hot to dense

With one column for each word, all words are equally different. An **embedding** gives each word a few hundred numbers, learned so that similar words get similar vectors.

## Word2vec: learn by guessing neighbours

Take a word and predict the words around it (**skip-gram**). To do this well, words with similar neighbours need similar vectors. Comparing with the whole vocabulary would be too slow, so one compares each true neighbour with a few random words: **negative sampling**.

```py run Word vectors from counts
import numpy as np
text = """the king rules the land . the queen rules the land . the king wears a crown . the queen wears a crown .
the dog chases the cat . the cat chases the mouse . a dog eats meat . a cat eats fish . the dog sleeps . the cat sleeps""".split()
words = sorted(set(text)); at = {w: i for i, w in enumerate(words)}
count = np.zeros((len(words),) * 2)
for i, w in enumerate(text):
    for j in range(max(0, i - 2), min(len(text), i + 3)):
        if i != j: count[at[w], at[text[j]]] += 1
expected = count.sum(1, keepdims=True) * count.sum(0) / count.sum()
pmi = np.log(np.maximum(count, 1e-9) / expected).clip(0)            # more often together than by chance?
U, s, _ = np.linalg.svd(pmi); vectors = U[:, :5] * s[:5]
sim = lambda a, b: vectors[at[a]] @ vectors[at[b]] / np.linalg.norm(vectors[at[a]]) / np.linalg.norm(vectors[at[b]])
print(f"king–queen {sim('king', 'queen'):.2f} | dog–cat {sim('dog', 'cat'):.2f} | king–cat {sim('king', 'cat'):.2f}")
```

Counting and squeezing with an SVD gives nearly the same as word2vec. **GloVe** is built on this insight.

## Directions have meaning

In good vectors, *king − man + woman* lands near *queen*. The direction from “man” to “woman” is roughly the same for many pairs, and so is the one from country to capital.

@chart word-map | Meaning as a direction

It’s a nice picture and not magic: such tests usually forbid the input words as answers. And the vectors learn prejudice as well: *doctor − man + woman* has been *nurse*.

## One vector for each word isn’t enough

The “bank” of a river and the “bank” with money share one vector. The next step was to let the vector depend on the sentence. First with recurrent networks (**ELMo**), then with [transformers](#model-families) (**BERT**). Today, one uses **sentence embeddings** that turn whole passages into one vector. They are the base of [search by meaning](#embeddings-search).

The idea itself is everywhere: products, users, cities, molecules. Whenever you have categories, a network can learn vectors for them.

?? Why do “cash” and “money” get similar vectors?
- They have similar letters
+ They appear in similar surroundings
- A dictionary says so
>> The training sees only neighbours. Similar neighbours lead to similar vectors.

@src Mikolov and others: Efficient estimation of word representations | https://arxiv.org/abs/1301.3781
@src Jay Alammar: The illustrated word2vec | https://jalammar.github.io/illustrated-word2vec/
@src Bolukbasi and others: Man is to computer programmer as woman is to homemaker? | https://arxiv.org/abs/1607.06520

=== rnn | Recurrent networks | 2 | word-embeddings, backprop

A sentence has an order and any length. A recurrent network reads it word by word and keeps a memory, as you do.

## A loop with a memory

$$\mathbf{h}_t = \tanh(W_h \mathbf{h}_{t-1} + W_x \mathbf{x}_t + \mathbf{b})$$

The new memory $\mathbf{h}_t$ is made from the old memory and the new word. The same weights are used at each step, so the network can read texts of any length.

@diagram rnn | One word after another

## What you can build

- **One output at the end:** is this review positive?
- **One output for each word:** is it a name, a place, a verb?
- **Text in, text out:** translation, with two networks ([next lesson](#seq2seq)).
- **Predict the next word:** a language model.

```py run A network that learns to count brackets
import torch
from torch import nn
torch.manual_seed(0)
def batch(n, length):                                    # +1 opens, −1 closes; does it end balanced or above?
    x = torch.randint(0, 2, (n, length)) * 2.0 - 1
    return x[..., None], (x.sum(1) >= 0).float()
class Reader(nn.Module):
    def __init__(self):
        super().__init__(); self.rnn = nn.GRU(1, 16, batch_first=True); self.out = nn.Linear(16, 1)
    def forward(self, x): return self.out(self.rnn(x)[0][:, -1])[:, 0]
net = Reader(); opt = torch.optim.Adam(net.parameters(), 1e-2)
for _ in range(400):
    x, y = batch(128, 15); opt.zero_grad()
    nn.functional.binary_cross_entropy_with_logits(net(x), y).backward(); opt.step()
for length in (15, 40):
    x, y = batch(4000, length); print(f"length {length}: {((net(x) > 0) == y).float().mean():.1%} right")
```

It was trained on length 15 only. On length 40 it still gets most cases right, but it counts less exactly: the memory drifts.

## The problem: forgetting

Backpropagation goes back through **every step**. It multiplies by nearly the same matrix again and again. After 50 words the gradient has vanished, or exploded. Exploding is easy to fix: [clip it](#optimisers). Vanishing means that the network can’t learn that a word at the start matters at the end.

## LSTM and GRU: a memory with gates

The **LSTM** (1997) has a second memory, the cell, on which information can travel unchanged. Three gates decide, with values between 0 and 1:

- **Forget:** what do we delete?
- **Input:** what do we add?
- **Output:** what do we show now?

$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$

The plus sign is the point. Adding, instead of multiplying, lets the gradient pass. It’s the same trick as the [residual connection](#cnn-architectures), 18 years earlier. The **GRU** is simpler, with two gates, and often just as good.

## Where are they now?

For text, transformers took over: they see all words at once and use graphics cards much better. Recurrent networks live on in small devices, in live signals, and in a new form: [state space models](#state-space).

?? What do the gates of an LSTM solve?
- They make the network faster
+ They let information and gradients survive over many steps
- They reduce the number of words
>> The cell passes values on by adding, so a gradient needn’t shrink at each step.

@src Christopher Olah: Understanding LSTM networks | https://colah.github.io/posts/2015-08-Understanding-LSTMs/
@src Karpathy: The unreasonable effectiveness of recurrent neural networks | https://karpathy.github.io/2015/05/21/rnn-effectiveness/
@src Hochreiter and Schmidhuber: Long short-term memory | https://doi.org/10.1162/neco.1997.9.8.1735

=== seq2seq | Translation and the birth of attention | 2 | rnn

One network reads a German sentence, another writes it in English. Between them there was a bottleneck, and the way out of it became the most important idea of the decade.

## Encoder and decoder

The **encoder** reads the input and squeezes it into one vector. The **decoder** starts from it and writes, word by word. Each word it writes is its next input.

The bottleneck: a sentence of 50 words must fit into one vector of fixed size. Long sentences went wrong.

## Attention: look back

Why remember everything, if you can look it up? Keep **all** states of the encoder. For each word it writes, the decoder asks: which input words matter now?

@diagram attention-translation | Which word matters right now?

1. Compare the decoder’s state with each input state: a **score**.
2. Softmax turns the scores into shares that add up to 1.
3. The weighted average of the input states is the **context**.

$$\alpha_i = \text{softmax}(\text{score}(\mathbf{s}, \mathbf{h}_i)) \qquad \mathbf{c} = \sum_i \alpha_i \mathbf{h}_i$$

The network learns by itself which words belong together. Three years later, someone asked: if attention works so well, do we need the recurrent part at all? The answer was the [transformer](#self-attention).

## How to train it

During training, the decoder gets the **correct** previous word, not its own guess. This is called **teacher forcing**. It’s fast, but the network never practises recovering from its own mistakes.

## How to write: decoding

- **Greedy:** always take the most likely next word. Quick, but one early mistake can’t be undone.
- **Beam search:** keep the best $k$ beginnings at each step. Good for translation, where there’s a right answer.
- **Sampling:** draw at random. Good for free text. See [sampling](#sampling-text).

```py run Greedy misses the best sentence
import math
next_word = {"": {"the": .5, "a": .4, "one": .1}, "the": {"cat": .4, "dog": .35, "end": .25}, "a": {"dog": .9, "cat": .1}, "one": {"cat": 1}}
def beam(width):
    beams = [((), 0.0)]
    for _ in range(2):
        grown = [(w + (n,), s + math.log(p)) for w, s in beams for n, p in next_word[w[-1] if w else ""].items()]
        beams = sorted(grown, key=lambda b: -b[1])[:width]
    return f"{' '.join(beams[0][0])} ({math.exp(beams[0][1]):.2f})"
print("greedy:", beam(1), "| beam of 2:", beam(2))
```

## Measure it

**BLEU** counts how many short word groups match a human translation. **ROUGE** does the same for summaries. They are cheap and crude: a perfect translation with other words scores badly. Learned measures such as **COMET** agree better with people.

?? What was the bottleneck of the first encoder–decoder networks?
- Too few layers
+ The whole input had to fit into one vector of fixed size
- Beam search was slow
>> Attention removed it: the decoder can look at every input word again.

@src Bahdanau and others: Neural machine translation by jointly learning to align and translate | https://arxiv.org/abs/1409.0473
@src Sutskever and others: Sequence to sequence learning | https://arxiv.org/abs/1409.3215
@src Jay Alammar: Visualizing a neural machine translation model | https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/

=== nlp-tasks | The classic language tasks | 1 | text-as-numbers

Before you ask a large language model to do everything, know the names of the jobs. Each has its own data, measures, and small models that are quick and cheap.

## The list

| Task | Example | Measure |
|---|---|---|
| **Text classification** | complaint or praise? | F1 |
| **Named entity recognition (NER)** | find people, places, amounts | F1 for whole entities |
| **Part-of-speech tagging, parsing** | noun, verb, who does what | accuracy |
| **Question answering** | find the answer in a text | exact match, F1 |
| **Summarisation** | five lines from five pages | ROUGE, people |
| **Translation** | Hindi to English | COMET, BLEU |
| **Similarity, search** | the same meaning? | recall@k, NDCG |
| **Coreference** | who is “she”? | CoNLL score |
| **Natural language inference** | does A follow from B? | accuracy |
| **Topic modelling** | what are these texts about? | people |

## Marking words: the BIO scheme

An entity can have several words. **B** begins one, **I** is inside, **O** is outside:

```text Labels for each word
Marie  Curie  moved  to  Paris  in  1891
B-PER  I-PER  O      O   B-LOC  O   B-DATE
```

A model labels each word, and simple code collects the entities. If you count single words, results look better than they are. Count whole entities.

## Topics

**LDA** (latent Dirichlet allocation, not the classifier with the same letters) describes each document as a mixture of topics, and each topic as a mixture of words. Newer tools such as **BERTopic** cluster embeddings and then look for typical words. Both give *suggestions* that a person has to name.

## Which tool today?

| Situation | Choose |
|---|---|
| Fixed classes, many texts, fast and cheap | TF-IDF, or a small fine-tuned encoder such as ModernBERT |
| No training data, or the task changes weekly | A large language model with a good prompt |
| Later cheap, but no data now | Let the large model label, check a sample, train a small one |
| Personal data that mustn’t leave | A small model on your own computer |

```py Ready-made models in one line each
from transformers import pipeline
find = pipeline("ner", aggregation_strategy="simple")
print(find("Marie Curie moved to Paris in 1891."))
```

?? You sort 2 million short messages a day into 8 fixed groups, and have 20,000 labelled ones. What do you use?
- A large language model for each message
+ A small fine-tuned encoder, or TF-IDF with a linear model
- Topic modelling
>> You have labels and a fixed task. A small model is a hundred times cheaper and often just as good.

@src Hugging Face: LLM Course, main NLP tasks | https://huggingface.co/learn/llm-course/chapter7/1
@src Stanford CS224N | https://web.stanford.edu/class/cs224n/
@src BERTopic documentation | https://maartengr.github.io/BERTopic/

=== speech | Speech and sound | 2 | convolution, seq2seq

Sound is air pressure, measured 16,000 times a second or more. For a computer, that is a very long row of numbers. The trick is to turn it into a picture.

## The spectrogram

Cut the sound into windows of about 25 milliseconds. In each, measure how strong every frequency is (**Fourier transform**). Put the columns next to each other: time runs to the right, pitch goes up, and brightness shows strength.

The **mel scale** arranges the pitches as our ears hear them: fine steps low down, coarse ones high up. A mel spectrogram is an image, so [vision networks](#convolution) and transformers can read it.

```py run Find the note
import numpy as np
rate = 16_000
t = np.arange(rate) / rate
sound = np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 880 * t) + np.random.default_rng(0).normal(0, 0.5, rate)
strength = np.abs(np.fft.rfft(sound)); pitch = np.fft.rfftfreq(rate, 1 / rate)
print("strongest frequencies:", sorted(pitch[np.argsort(strength)[-2:]].tolist()), "Hz")
```

440 Hz is the note A, found even under strong noise.

## Speech to text

- **CTC:** the network says a letter, or “nothing”, for each short window. Then repeated letters and blanks are removed: `hh-e-ll-lo` → `hello`.
- **Encoder–decoder:** one part listens, the other writes. **Whisper** works like this. It was trained on 680,000 hours of sound from the web, in many languages.
- **Self-supervised:** **wav2vec 2.0** learns from sound without text, by filling in hidden parts, and then needs only minutes of labelled speech.

The measure is the **word error rate**: (wrong + missing + extra words) / words spoken. It can be over 100%.

```py Text from a recording
from transformers import pipeline
listen = pipeline("automatic-speech-recognition", model="openai/whisper-small")
print(listen("meeting.mp3", return_timestamps=True)["text"])
```

**Careful:** in silence or music, such models sometimes invent whole sentences. Cut out silence first, with voice activity detection.

## Text to speech

Text → spectrogram or sound tokens → sound. The last step is done by a **vocoder**. Newer systems treat sound as tokens, like words, and write them with a language model. A few seconds of a voice are enough to copy it. That is helpful for people who lose their voice, and dangerous in the hands of fraudsters. Copy a voice only with the person’s consent.

## Talking in real time

People expect an answer within about half a second. A chain of *speech to text → language model → text to speech* adds up delays, so one streams all parts at once. **Speech-to-speech** models skip the text, and also hear tone and hesitation. The hardest part is often: has the person finished, or are they just thinking?

## Other sounds

Machines that are about to fail, birds, coughs, glass breaking. The recipe stays the same: spectrogram, pretrained network, a few hundred examples.

?? Someone says “the cat sat”. The system writes “a cat sat down”. What is the word error rate?
- 33%
+ 67%
- 50%
>> One wrong word (a) and one extra word (down), for three words spoken: 2 / 3.

@src Radford and others: Whisper | https://arxiv.org/abs/2212.04356
@src Hugging Face: Audio course | https://huggingface.co/learn/audio-course/chapter0/introduction
@src Baevski and others: wav2vec 2.0 | https://arxiv.org/abs/2006.11477
@src Sequence modeling with CTC | https://distill.pub/2017/ctc/
