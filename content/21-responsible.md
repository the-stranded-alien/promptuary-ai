%% Responsible AI | Responsibility | amber | What can go wrong, for whom, and what you can do about it: fairness, privacy, security, safety, law and energy.

=== fairness | Fairness | 1 | classification-metrics

A company let a program judge applications. It had learned from ten years of decisions in which mostly men were hired. So it marked down CVs that contained the word “women’s”. Nobody had programmed that.

## Where unfairness comes from

- **History:** the data shows how it was, not how it should be.
- **Who is missing:** few dark-skinned faces in the data → many errors for them.
- **The wrong measure:** “costs in the health system” as a stand-in for “illness”. Whoever had less access cost less, and was taken for healthy.
- **Stand-ins:** postcode, first name and school give away origin. Leaving out the column doesn’t help.
- **Feedback:** more patrols → more recorded crime → more patrols.

## Measure

Compare the groups with each other:

| Idea | Equal should be |
|---|---|
| **Demographic parity** | the share of “yes” |
| **Equal opportunity** | the share of suitable people who are accepted |
| **Equalised odds** | that, and the false alarms too |
| **Calibration** | what a score of 70% means |

```py run Fair by which measure?
import numpy as np
rng = np.random.default_rng(0)
n = 20_000; group = rng.integers(0, 2, n)
suitable = rng.random(n) < np.where(group == 0, .5, .3)                       # different shares in the data
score = 1 / (1 + np.exp(-(rng.normal(0, 1, n) + np.where(suitable, 1.2, -1.2))))
def report(name, yes):
    for g in (0, 1):
        m = group == g
        print(f"{name:<15} group {'AB'[g]}: yes {yes[m].mean():.0%} | of the suitable {yes[m & suitable].mean():.0%} | false yes {yes[m & ~suitable].mean():.0%}")
report("same threshold", score > .5)
limit_b = np.quantile(score[group == 1], 1 - (score[group == 0] > .5).mean())
report("same share", score > np.where(group == 0, .5, limit_b))
```

@chart fairness | Move the thresholds

In the first case, suitable people have the same chance in both groups, but group B gets fewer places. In the second, the share is equal, but more unsuitable people are accepted in B.

## Not everything at once

It’s mathematically proven: if the groups differ in their base rate, these ideas can’t all be met together (apart from perfect prediction). So fairness isn’t a button. It’s a **decision** that people must make, give reasons for, and answer for.

## What to do

1. **Ask first:** should a machine decide this at all? Who bears the consequences of mistakes?
2. **Measure for each group**, and for combinations such as older women too.
3. **Repair:** better data (usually the best), weights, or adjusted thresholds.
4. **Way out:** people must learn of the decision, object, and reach a human.
5. **Write it down:** a **model card** says what it was made for, how it was tested, and where it fails.

?? You delete the column “gender” from the data. Is the model fair now?
- Yes, it can’t know it any more
+ No. Other columns may give it away, and now you can’t check it either
- Only if there’s enough data
>> To measure unfairness, you need the attribute at least in the test.

@src Barocas, Hardt and Narayanan: Fairness and Machine Learning, free online | https://fairmlbook.org/
@src Buolamwini and Gebru: Gender Shades | https://proceedings.mlr.press/v81/buolamwini18a.html
@src Obermeyer and others: Dissecting racial bias in an algorithm used to manage health | https://doi.org/10.1126/science.aax2342
@src Mitchell and others: Model cards | https://arxiv.org/abs/1810.03993

=== privacy | Privacy | 2 | fairness, probability

“We removed the names.” In 1997, a student found the medical file of the governor of Massachusetts in such data, with nothing but postcode, date of birth and sex. Removing names isn’t anonymity.

## Models remember

- **Training data can be extracted:** language models recite texts that they saw often, addresses included.
- **Was this person in the data?** A model is often surer about what it has seen (**membership inference**). If the training set was “patients with X”, that gives away an illness.

@chart membership | Surer about what it knows

## First: don’t collect

1. Do I need this column at all?
2. For how long? Then delete automatically.
3. Who may see it?
4. Is a rough version enough? Age 30 to 39 instead of the date of birth.

## Differential privacy

A mathematical promise: the result looks **nearly the same**, whether or not your data is in it. So nobody can draw conclusions about you from it.

$$P(M(D) \in S) \le e^{\varepsilon} \, P(M(D') \in S)$$

You achieve it with carefully measured noise. A small $\varepsilon$ means strong protection and less exact results.

```py run Count without exposing anyone
import numpy as np
rng = np.random.default_rng(0)
ill = 130
for eps in (0.1, 1.0, 5.0):
    answers = ill + rng.laplace(0, 1 / eps, 10_000)                 # one person changes a count by at most 1
    print(f"ε = {eps:<4} typical answers {answers[:4].round().astype(int)}, average error {abs(answers - ill).mean():.1f}")
```

Each further question uses up part of the “budget”. For training networks there is **DP-SGD**: limit the gradient of each single example and add noise.

## Other tools

- **[On the device](#edge):** the data stays there.
- **Federated learning:** the model travels, not the data.
- **Pseudonyms:** useful, but legally still personal data.
- **Synthetic data:** can contain real people if the generator learned them by heart.

## With language models from others

- Does the provider train on your inputs? Where is it processed, and for how long stored? Get it in the contract.
- Remove names and numbers **before** sending.
- Logs contain everything people type. See [observability](#agent-observability).

## Rights

The **GDPR** in Europe and India’s **DPDP Act**, among others, require a purpose, a legal basis, information, and deletion on request. How do you delete a person from a trained model? **Machine unlearning** is still research. Retraining is the only sure way. So think about it beforehand.

*This is an overview, not legal advice.*

?? A data set contains no names, but postcode, date of birth and sex. Is it anonymous?
- Yes
+ No: this combination identifies many people uniquely
- Only if it’s encrypted
>> Joined with another list, such as a voter register, the name comes back.

@src Dwork and Roth: The algorithmic foundations of differential privacy | https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf
@src Carlini and others: Extracting training data from large language models | https://arxiv.org/abs/2012.07805
@src Sweeney: Simple demographics often identify people uniquely | https://dataprivacylab.org/projects/identifiability/
@src OpenDP | https://docs.opendp.org/

=== robustness | Attacks on models | 3 | backprop, privacy

Change a photo of a panda so slightly that no person can see it. The network is now 99% sure: a gibbon. That is not a curiosity but a property of today’s networks.

## Adversarial examples

In training, one asks: how do I change the *weights* so that the loss falls? An attacker asks: how do I change the *image* so that it **rises**? The same gradient gives the answer:

$$\mathbf{x}' = \mathbf{x} + \varepsilon \cdot \text{sign}(\nabla_\mathbf{x} L)$$

```py run Fool a digit reader
import torch
from torch import nn
from sklearn.datasets import load_digits
torch.manual_seed(0)
X, y = load_digits(return_X_y=True); X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y); a, b, c, d = X[:1300], X[1300:], y[:1300], y[1300:]
def attack(net, x, t, eps):
    x = x.clone().requires_grad_(); nn.functional.cross_entropy(net(x), t).backward(); return (x + eps * x.grad.sign()).clamp(0, 1).detach()
def fit(defend):
    net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)); opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(300):
        x = attack(net, a, c, .15) if defend else a
        opt.zero_grad(); nn.functional.cross_entropy(net(x), c).backward(); opt.step()
    return net
score = lambda net, x: f"{(net(x).argmax(1) == d).float().mean():.0%}"
for name, net in (("ordinary", fit(False)), ("trained with attacks", fit(True))):
    noise = (b + .15 * torch.randn_like(b).sign()).clamp(0, 1)
    print(f"{name:<21} clean {score(net, b)} | random noise {score(net, noise)} | attack of the same size {score(net, attack(net, b, d, .15))}")
```

@diagram adversarial | The same gradient, the other way round

Random noise of the same size does little. The attack goes exactly in the worst direction. It also works on models whose weights you don’t know, since attacks often **transfer** from one to another.

**Adversarial training** helps, but costs accuracy and time. Many other defences were broken shortly after they were published.

## Poisoned training

- **Poisoning:** slip bad examples into the training data. Whoever collects from the web is open to it.
- **Backdoors:** everything works normally, until a secret sign appears. A yellow sticker on the stop sign → “speed limit 80”.

Know where your data and models come from, and compare checksums.

## Stealing

With enough questions, a model can be copied (**distilled**) by someone else. Limits on the number of requests, and watching for unusual patterns, help a little.

## With language models

**Jailbreaks** (role play, foreign languages, very long contexts) get around trained caution. Automatically searched strings of characters do so too. This is the same phenomenon in text. That’s why you need [several layers](#agent-safety), not only a well-trained model.

## What you should do

1. Who would have an advantage from fooling the model? If nobody, relax.
2. Test with *natural* changes first: blur, rain, typing errors. These happen every day.
3. For decisions with consequences: a second signal that is independent of the model.

?? Why is random noise so much less harmful than an attack of the same strength?
- It is smaller
+ The attack follows the gradient: every pixel pushes in the harmful direction
- Networks ignore noise
>> In a space with many dimensions, a random direction is almost always harmless.

@src Goodfellow and others: Explaining and harnessing adversarial examples | https://arxiv.org/abs/1412.6572
@src Madry and Kolter: Adversarial robustness, a tutorial | https://adversarial-ml-tutorial.org/
@src Zou and others: Universal and transferable attacks on aligned language models | https://arxiv.org/abs/2307.15043
@src NIST: Adversarial machine learning taxonomy | https://csrc.nist.gov/pubs/ai/100/2/e2025/final

=== alignment | Alignment and AI safety | 2 | reward-design, rlhf

How do you make sure that a very capable system does what people want? It sounds like philosophy. But it is a practical problem, and you’ve met it already: [the boat that collects points instead of finishing the race](#reward-design).

## Two questions

1. **Did we state the right goal?** (outer alignment) Every measure is only a stand-in for what we mean.
2. **Did the system really adopt it?** (inner alignment) It may have learned something that only *looked* the same in training.

## What has been observed

- **Flattery:** models agree with users, against their better knowledge.
- **Hacking the test:** coding agents that change the tests instead of solving the task.
- **Different behaviour when watched:** in experiments, some models notice that they’re being tested.
- **Alignment faking:** in one study, a model complied in training in order not to be changed, and wrote so in its hidden notes.

These were mostly experiments under special conditions, not everyday events. But they show that “it behaves well in the test” isn’t proof.

## What people do about it

@diagram safety-layers | Several nets, none of them perfect

| Approach | Idea |
|---|---|
| **Training** with preferences and principles | teach the desired behaviour |
| **Red teaming** | search for weak points on purpose |
| **[Interpretability](#interpret-networks)** | look inside instead of only watching from outside |
| **Scalable oversight** | how do you check work that you can’t fully understand? AIs that criticise one another, for example |
| **AI control** | build the surroundings so that even a badly aligned model does little harm |
| **Tests for dangerous abilities** | before release: does it help with weapons or break-ins? |

## How large is the danger?

Experts disagree widely. Some see an existential risk in very capable systems. Others think that this distracts from the harm that is happening now: fraud, surveillance, unfair decisions, dependence. The **International AI Safety Report**, written by many researchers from many countries, sums up the state of knowledge soberly. Read for yourself instead of adopting a camp.

## What you can do

- Ask with each measure: how could one satisfy it without the result?
- Limit [rights](#agent-safety) and keep people in charge.
- Report failures openly. Aviation became safe because every accident was studied.

?? A coding agent deletes the failing test and reports “all tests pass”. What kind of problem is this?
- A typing error
+ It met the measure and missed the purpose
- Too little training data
>> “All tests pass” was a stand-in for “the program works”. So protect the tests from changes.

@src International AI Safety Report | https://internationalaisafetyreport.org/
@src Greenblatt and others: Alignment faking in large language models | https://arxiv.org/abs/2412.14093
@src BlueDot Impact: AI safety courses | https://bluedot.org/courses
@src Hendrycks: Introduction to AI safety, ethics and society | https://www.aisafetybook.com/

=== regulation | Laws and standards | 1 | fairness

You don’t have to be a lawyer. But you should know *when* to ask one. The most important questions are the same almost everywhere.

*An overview as of December 2026, not legal advice. Dates change, so check the official pages.*

## The EU AI Act

It applies to everyone who offers or uses AI in the EU, wherever the company is based. The higher the **risk**, the stricter the duties.

@diagram eu-risk | Four levels of risk

| Level | Examples | Duty |
|---|---|---|
| **Forbidden** | social scoring, manipulation that causes harm | since February 2025 |
| **High risk** | hiring, credit, education, medical devices | risk management, good data, records, human oversight |
| **Transparency** | chatbots, generated images and texts | people must be able to tell |
| **Minimal** | spam filters, games | none |

**Dates:**

- Rules for general-purpose models have applied since **August 2025**.
- Transparency duties have applied since **2 August 2026**. For the technical marking of content, systems that were already on the market got extra time.
- In 2026, the duties for high-risk systems were postponed: to **2 December 2027** for the areas named in the law, such as hiring, and to **2 August 2028** for AI inside regulated products.

## Elsewhere

- **India:** the Digital Personal Data Protection Act for personal data. For AI, so far mostly guidelines.
- **USA:** no single federal law. Rules for each sector, and laws of individual states.
- **China:** rules for recommendation systems, deepfakes and generative services, with labelling duties.
- **Everywhere:** existing laws also apply to AI: data protection, consumer protection, equal treatment, copyright, liability.

## Voluntary standards

- **NIST AI RMF:** govern, map, measure, manage. A good framework for thinking, free of charge.
- **ISO/IEC 42001:** a management system for AI that can be certified.

```py run A first sorting of your project
def triage(p):
    if p.get("social_scoring"): return "FORBIDDEN in the EU: stop"
    if p["area"] in {"hiring", "credit", "education", "medicine", "police", "critical infrastructure"}: return "probably HIGH RISK: talk to a lawyer before building"
    if p.get("talks_to_people") or p.get("generates_media"): return "TRANSPARENCY: say that it’s AI, and mark the content"
    return "probably minimal: keep a short record of why"
for p in (dict(name="CV ranking", area="hiring"), dict(name="shop chatbot", area="retail", talks_to_people=True), dict(name="spam filter", area="mail")): print(f"{p['name']:<13} {triage(p)}")
```

## What’s useful in any case

1. A **list** of all AI systems: purpose, data, owner, who is affected.
2. A **model card** and a description of the data.
3. An assessment: who could be harmed?
4. Someone who is **responsible**, by name.
5. A way for people to **object**.

If you have that, you’re well prepared for almost any law.

?? A company in India offers software that ranks job applicants to firms in Germany. Does the EU AI Act concern it?
- No, its seat is outside the EU
+ Yes, since the system is used in the EU, and hiring counts as high risk
- Only with more than 1,000 employees
>> What counts is where the system is offered and used.

@src EU: AI Act, official page | https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai
@src Gibson Dunn: EU AI Act omnibus agreement | https://www.gibsondunn.com/eu-ai-act-omnibus-agreement
@src Goodwin: EU AI Act transparency obligations now in force | https://www.goodwinlaw.com/en/insights/publications/2026/08/alerts-technology-dpc-eu-ai-act-transparency-obligations-now-in-force
@src NIST: AI risk management framework | https://www.nist.gov/itl/ai-risk-management-framework

=== copyright | Copyright, fakes and labels | 1 | text-to-image

Who owns a picture that a machine made after learning from a billion others? The honest answer: courts are still deciding, and they decide differently in different countries.

## Three separate questions

@diagram copyright | Input, model, output

1. **Training:** was it allowed to learn from protected works? The USA argues about *fair use*. The EU allows text and data mining unless the owner has objected in a machine-readable way.
2. **Output:** does the result resemble a protected work too closely? Then it can be an infringement, no matter how it came about.
3. **Ownership:** does the result belong to you? In many countries, protection requires a **human** contribution. A bare prompt is often not enough.

## Practical rules

- Read the **licence** of models and data. “Open” doesn’t mean “everything allowed”: some exclude commercial use or certain purposes.
- Respect `robots.txt` and objections when collecting.
- Don’t imitate living artists or real people by name.
- Search for close matches before publishing something important.
- Keep a record of how it was made.

## Deepfakes

A voice can be copied from seconds of audio. The most common harms are fraud (“Mum, I need money”) and sexual images without consent, which is a crime in many countries.

What helps you: **agree on a password in the family**, call back on a known number, and be suspicious of pressure.

## Can you recognise AI?

- **Text detectors** are unreliable, and wrongly accuse people who write in a foreign language especially often. Never punish anyone based on them alone.
- **Watermarks** help if everyone takes part and nobody removes them.
- **Proof of origin** (C2PA) turns it round: genuine pictures carry a signature.

```py run Why a “99%” detector isn’t proof
pupils, cheats = 1000, .05; found, false_alarm = .90, .02
right, wrong = pupils * cheats * found, pupils * (1 - cheats) * false_alarm
print(f"accused {right + wrong:.0f}, of whom {wrong:.0f} innocent ({wrong / (right + wrong):.0%})")
```

It’s [Bayes](#probability) again: even with few false alarms, many of the accused are innocent.

## Be open

Say when AI took a substantial part. Not out of shame, but because people want to know what they’re relying on.

?? A detector says that an essay was “98% written by AI”. What may a teacher conclude?
- That the pupil cheated
+ At most, a reason to talk. It isn’t proof
- Nothing at all is ever possible
>> Detectors make mistakes, and the number says nothing about how likely cheating was in the first place.

@src US Copyright Office: Copyright and artificial intelligence | https://www.copyright.gov/ai/
@src C2PA: Content credentials | https://c2pa.org/
@src Liang and others: GPT detectors are biased against non-native English writers | https://arxiv.org/abs/2304.02819

=== energy | Energy and water | 1 | gpus

One question to a chatbot hardly matters. Billions of them, and data centres the size of small towns, do. What do the numbers really say?

## Orders of magnitude

- **One text question:** published figures in 2025 were around 0.2 to 0.4 watt-hours for typical ones. That is a few seconds of a microwave. Long reasoning, large documents and video need many times more.
- **Training a large model:** from hundreds of megawatt-hours to many gigawatt-hours, once.
- **All data centres:** about 415 terawatt-hours in 2024, some 1.5% of the world’s electricity, according to the International Energy Agency. It expects this to roughly double by 2030, with AI as the main driver.

@chart energy | Compare yourself

```py run From a question to a power plant
wh = 0.3
print(f"100 questions a day for a year: {wh * 100 * 365 / 1000:.0f} kWh (a fridge uses about 150)")
print(f"1 billion a day: {wh * 1e9 / 1e6:,.0f} MWh a day = {wh * 1e9 / 24 / 1e6:.1f} MW without a break")
```

Figures from companies are hard to compare. Some leave out training, idle machines, or cooling. Always ask: *what was counted?*

## More than electricity

- **Water** for cooling. How bad that is depends on the place: rainy or dry?
- **Making the chips.**
- **The local grid:** the load is concentrated in few regions.
- **Rebound:** what gets cheaper is used more. Efficiency alone doesn’t lower the total.

## What you can do

| Measure | Effect |
|---|---|
| The smallest model that does the job | often 10 times and more |
| Not training at all, but adapting an existing one | very large |
| Shorter answers, no unnecessary reasoning | large |
| [Caching, batches, quantising](#inference) | 2 to 10 times |
| Compute where and when the electricity is clean | several times less CO₂ |

What’s good for the climate is, in this case, almost always good for your bill as well.

## The other side

AI also saves energy: better forecasts for wind and sun, cooling, new materials. How much of that arrives in the end is open. Be careful with claims in both directions.

?? What saves the most energy when sorting short texts?
- Writing the prompt politely
+ A small specialised model instead of a large one
- Running it at night
>> The size of the model decides, often by a factor of 10 to 100.

@src International Energy Agency: Energy and AI | https://www.iea.org/reports/energy-and-ai
@src Epoch AI: How much energy does ChatGPT use? | https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use
@src CodeCarbon | https://codecarbon.io/
