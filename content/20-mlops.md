%% Running models in the real world | Operations | teal | From a notebook to a service that people rely on: tracking, packaging, serving, monitoring, retraining and costs.

=== mlops-intro | From notebook to product | 1 | ml-lifecycle

A model in a notebook helps nobody. Only when it answers on time every day, and someone notices when it goes wrong, is it worth anything. That is the subject of MLOps.

## The model is the small part

Around a model stand data pipelines, checks, storage, a service, monitoring and people. In a well-known drawing by Google engineers, the actual model code is a tiny box in the middle.

@diagram mlops-loop | The loop never ends

## What’s different from ordinary software?

| Ordinary software | Machine learning |
|---|---|
| Behaviour comes from code | from code **+ data + weights** |
| Fails loudly, with an error | fails **silently**, with poor answers |
| Stays right until someone changes it | gets worse by itself, because the world changes |
| Tests: right or wrong | tests: good enough? |

So three things need versions: code, data and model.

## Three stages of maturity

1. **By hand:** train in a notebook, copy the file over. Fine for the first try.
2. **Automatic training:** a pipeline that trains, tests and stores when it’s told to.
3. **Automatic delivery:** changes are tested, released gradually, and withdrawn if necessary.

You don’t need stage 3 for a model that is renewed once a year.

## Start with the simplest

Often a **nightly job** is enough: compute predictions for all customers, and store them in a table. No service, no waiting time, no alarm at night. Build a live service only if the answer depends on something that has only just happened.

```py run Before you begin: the sums
def yearly(cases, gain_each, better_by, build, run_monthly): return cases * better_by * gain_each - build - 12 * run_monthly
print(f"fraud check:  {yearly(200_000, 80, 0.004, 30_000, 1_500):>9,.0f} a year")
print(f"nicer colour: {yearly(200_000, 80, 0.0004, 30_000, 1_500):>9,.0f} a year")
```

?? A model decides once a month which customers get a letter. How do you run it?
- As a live service with several servers
+ As a monthly job that writes a table
- In the browser of the customer
>> Nobody is waiting for an answer. The simplest form is the most reliable.

@src Sculley and others: Hidden technical debt in machine learning systems | https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems
@src Google: Rules of machine learning | https://developers.google.com/machine-learning/guides/rules-of-ml
@src DataTalks.Club: MLOps Zoomcamp | https://github.com/DataTalksClub/mlops-zoomcamp
@src Made With ML | https://madewithml.com/

=== experiments | Track experiments and versions | 1 | mlops-intro, good-code

“Which settings gave the 91%?” If you’ve ever searched for `model_final_v3_really.pkl`, you know why experiments need a record.

## What to store for each run

- Settings and seed
- Version of the **code** (commit)
- Version of the **data**
- Measures, curves, examples of mistakes
- The model itself, and its environment

```py run A logbook in 15 lines
import hashlib, json, pathlib, tempfile
log = pathlib.Path(tempfile.mkdtemp()) / "runs.jsonl"
def fingerprint(data): return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:8]
def track(settings, data, **measures):
    with log.open("a") as f: f.write(json.dumps(dict(settings=settings, data=fingerprint(data), **measures)) + "\n")
data = [[1, 2], [3, 4]]
track(dict(depth=4, seed=0), data, f1=.81); track(dict(depth=8, seed=0), data, f1=.86)
data[0][0] = 9                                                # somebody changes the data
track(dict(depth=8, seed=0), data, f1=.79)
for run in map(json.loads, log.read_text().splitlines()): print(run)
```

The third run has the same settings but a different fingerprint. So it wasn’t the model.

Tools: **MLflow** (open source, runs on your own computer), **Weights & Biases**, or simply such a file.

## Versions of data

Git isn’t made for gigabytes. **DVC** keeps a small file with a fingerprint in Git, and the data somewhere else. Table formats such as **Iceberg** and **Delta** can “travel back in time”. The simplest form: never overwrite, but write a new folder with a date.

## Model registry

A list of all models with version, origin and status: *test → production → retired*. The service asks for “the current production version”. To go back, you only change the pointer.

## Repeat exactly?

Fix the seed, the libraries (lock file) and the data. On graphics cards, tiny differences may remain. The aim: **the same conclusion**, not the same last digit.

## Notebooks

Good for looking around, poor for production: cells run in any order, and old values stay in memory. Move finished parts into ordinary files with tests. And run a notebook from top to bottom once before you trust it.

?? Two runs with the same settings and seed give different results. What do you compare first?
- The names of the runs
+ The version of the data and the libraries
- The time of day
>> With a fingerprint of the data, that takes a second.

@src MLflow documentation | https://mlflow.org/docs/latest/
@src DVC documentation | https://dvc.org/doc
@src Full Stack Deep Learning: Development infrastructure and tooling | https://fullstackdeeplearning.com/course/2022/lecture-2-development-infrastructure-and-tooling/

=== feature-stores | Features without surprises | 2 | features, mlops-intro

In training, “purchases in the last 30 days” was computed by a nice SQL query. In the live service, someone wrote it again in another language. The two differ slightly, and the model quietly fails.

## Training–serving skew

This is one of the most common silent errors: the same feature, computed differently. Remedies:

1. **One** piece of code for both.
2. Store the features that the live service used, and train with **those**.
3. Compare the distributions regularly.

## Right at the time

For each training example, you may use only what was known **at that moment**.

@diagram point-in-time | What was known at that moment?

```py run Join tables without looking into the future
import pandas as pd
orders = pd.DataFrame({"customer": [1, 1, 2], "time": pd.to_datetime(["2026-03-05", "2026-03-20", "2026-03-10"]), "fraud": [0, 1, 0]})
score = pd.DataFrame({"customer": [1, 1, 2], "time": pd.to_datetime(["2026-03-01", "2026-03-21", "2026-03-12"]), "score": [700, 320, 650]})
right = pd.merge_asof(orders.sort_values("time"), score.sort_values("time"), on="time", by="customer")
wrong = orders.merge(score.groupby("customer").score.last().reset_index(), on="customer")
print("known at the time:\n", right.to_string(index=False)); print("the latest value (a leak!):", wrong.score.tolist())
```

The score fell to 320 *because* of the fraud, one day later. A model that sees it looks brilliant in the test and is useless in real life.

## What a feature store does

- **Offline:** the history, for training, joined correctly in time.
- **Online:** the current values, within milliseconds.
- **One definition** for both, with a description and an owner.

**Feast** is an open-source example. It pays off with several teams and live predictions. For one model and a nightly job, a well-maintained table does it.

## Check data automatically

Before each training and each prediction: are all columns there? Are the values in the allowed range? How many are missing? Are there suddenly new categories? **Pandera** and **Great Expectations** help with this. Stop the pipeline rather than training on rubbish.

?? Your model has 98% in the test and 70% in operation. What’s the most likely cause?
- The model is too small
+ A leak from the future in training, or features computed differently
- Bad luck
>> Such a large gap almost always comes from the data, not from the method.

@src Feast documentation | https://docs.feast.dev/
@src Google: Rules of machine learning, training-serving skew | https://developers.google.com/machine-learning/guides/rules-of-ml#training-serving_skew
@src Pandera documentation | https://pandera.readthedocs.io/

=== serving-models | Put a model into service | 2 | mlops-intro, good-code

Your model should answer when someone asks. There are four ways, and the simplest that will do is the right one.

## Four ways

| Way | When | Example |
|---|---|---|
| **In advance (batch)** | an answer from last night is fine | recommendations by mail |
| **On request (online)** | depends on what’s happening now | fraud when paying |
| **On a stream** | reacts to events | sensor alarms |
| **On the device** | must work offline, stays private | keyboard, camera |

## A small service

```py A service with FastAPI
from contextlib import asynccontextmanager
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

class House(BaseModel):
    area: float = Field(gt=0, lt=2000)
    rooms: int = Field(ge=1, le=50)

@asynccontextmanager
async def start(app):
    app.state.model = joblib.load("model.joblib")       # load once, not for each request
    yield

app = FastAPI(lifespan=start)

@app.get("/health")
def health(): return {"ok": True}

@app.post("/predict")
def predict(house: House):
    price = app.state.model.predict([[house.area, house.rooms]])[0]
    return {"price": round(float(price)), "model": "2026-11-03"}
```

Three habits: check the input, load the model once at the start, and send the **version** of the model with the answer.

**Warning:** `joblib` and `pickle` files can run foreign code when loaded. Only open files you made yourself. **ONNX** and **safetensors** are safer.

## Pack it: containers

A **container** holds the program with everything it needs, so that it runs the same everywhere.

```text Dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock
COPY . .
USER nobody
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
```

First the libraries, then the code: that way, a change in the code doesn’t install everything again.

## Fast enough?

Look at the **slowest 1%** (p99), not only the mean. If a page asks ten services, one of them is often slow.

```py run Rare becomes common
for n in (1, 10, 50): print(f"{n:>2} services, each slow in 1% of cases: the page is slow in {1 - .99 ** n:.0%}")
```

What helps: smaller models, [quantising](#quantisation), ONNX Runtime, collecting requests into small groups, storing frequent answers, and computing expensive features in advance.

## Plan for failure

What happens if the model doesn’t answer within 200 ms? Have a plain substitute ready: the most popular items, yesterday’s value, a fixed rule. The page must not break because a recommendation is missing.

?? Why should the service return the version of the model as well?
- For advertising
+ So that you can later trace every answer to the model that made it
- Because the law always demands it
>> When something goes wrong, it’s the first question: which version was that?

@src FastAPI documentation | https://fastapi.tiangolo.com/
@src ONNX Runtime | https://onnxruntime.ai/docs/
@src DataTalks.Club: MLOps Zoomcamp, deployment | https://github.com/DataTalksClub/mlops-zoomcamp/tree/main/04-deployment

=== release-models | Test and release safely | 2 | serving-models, experiments

A new model is better in the test. Now switch everyone over? Better not. Let it show in small steps that it’s better in real life too.

## Tests before release

1. **Code:** ordinary tests for preparation and service.
2. **Data:** schema, ranges, missing values.
3. **Model against the old one:** on the same data, overall **and for important groups**.
4. **Behaviour:** fixed cases that must always be right.

```py run Tests for behaviour
import re
def sentiment(text):                                                  # a simple model to be tested
    words = re.findall(r"\w+", text.lower()); score = sum(w in {"good", "great", "love"} for w in words) - sum(w in {"bad", "awful", "hate"} for w in words)
    return "good" if score > 0 else "bad" if score < 0 else "neutral"
checks = {"must be right": [("I love it", "good"), ("Awful service", "bad")],
          "a name changes nothing": [("Priya was great", "good"), ("John was great", "good")],
          "‘not’ turns it round": [("This is not good", "bad")]}
for group, cases in checks.items():
    wrong = [(t, sentiment(t)) for t, want in cases if sentiment(t) != want]
    print(f"{'✔' if not wrong else '✘'} {group}", wrong or "")
```

The model may have 90% accuracy, and yet it doesn’t understand “not”. The number alone wouldn’t have told you.

## Release in steps

@diagram release | From shadow to everyone

1. **Shadow:** the new one gets a copy of all requests, and nobody sees its answers. Does it crash? How do the answers differ?
2. **Canary:** 1 to 5% of the users get the new one. Watch errors, time and complaints.
3. **[A/B test](#ab-tests):** is it better for what really matters?
4. **Everyone.** Keep the old one ready.

**Back in one minute:** practise it before you need it.

## CI/CD

**Continuous integration** runs all tests at every change. **Continuous delivery** brings what has passed to users in the steps above. For machine learning, there’s **continuous training**: new data starts training, and the model must pass the same gates.

!!! No model goes live without having to beat the one that is running.

?? The new model is better overall, but clearly worse for customers over 70. What do you do?
- Release it, since the mean counts
+ Don’t release it yet: find the cause, or keep the old one for this group
- Leave age out of the report
>> That’s why one measures groups separately. A mean can hide damage.

@src Ribeiro and others: Beyond accuracy, behavioral testing (CheckList) | https://arxiv.org/abs/2005.04118
@src Google Cloud: MLOps, continuous delivery and automation pipelines | https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
@src Breck and others: The ML test score | https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/

=== monitoring | Watch for change: drift | 2 | serving-models, hypothesis-tests

A model learns the world of yesterday. Then prices rise, a competitor opens, a sensor gets dusty. Nothing crashes. The answers just get worse.

## Three kinds of change

| Name | What changes? | Example |
|---|---|---|
| **Data drift** | the inputs $P(x)$ | suddenly many young customers |
| **Concept drift** | the relation $P(y \mid x)$ | what used to be harmless is fraud now |
| **Label drift** | the frequency $P(y)$ | illness in winter |

And the most common “drift” of all: **a bug in the pipeline.** Someone changed metres into feet.

@chart drift | Two distributions move apart

## Measure it

```py run Notice that something has changed
import numpy as np
from scipy.stats import ks_2samp
rng = np.random.default_rng(0)
before = rng.normal(50, 10, 5000)
def psi(a, b, bins=10):
    edges = np.quantile(a, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    p, q = (np.clip(np.histogram(x, edges)[0] / len(x), 1e-4, None) for x in (a, b))
    return ((q - p) * np.log(q / p)).sum()
for name, now in (("same", rng.normal(50, 10, 5000)), ("0.8 higher", rng.normal(50.8, 10, 5000)), ("8 higher", rng.normal(58, 10, 5000))):
    print(f"{name:<11} PSI {psi(before, now):.3f}   p-value {ks_2samp(before, now).pvalue:.4f}")
```

With a lot of data, a [test](#hypothesis-tests) finds even harmless changes significant. So look at the **size**: a PSI below 0.1 is calm, and above 0.25 is worth a look. These are habits, not laws.

## What really counts

Drift alone isn’t damage. What counts is: **are the predictions still right?** Often you learn it only weeks later (does the customer pay back the loan?). Until then, watch stand-ins:

- the distribution of the **predictions**: suddenly twice as many “fraud”?
- the share of missing values and unknown categories
- complaints, corrections by hand
- a small sample that people check

## When it happens

1. Bug or real change? First look at the pipeline.
2. Harmful? For whom?
3. Retrain with new data, adjust the threshold, or go back to a simple rule.

## When to retrain?

- **On a schedule:** simple and predictable. Usually enough.
- **When a measure falls:** needs quick labels.
- **How much history?** Try it: train on data from the last 3, 6 and 12 months, and test on the newest.

Beware of **feedback loops**: a model that decides who gets a loan sees repayments only from those it accepted. Allow a small random sample, or it will only ever confirm itself.

## Good alarms

Every alarm needs someone who can do something. Ten false ones a day, and nobody will read the eleventh.

?? The distribution of a feature has changed clearly, but the accuracy is stable. What do you do?
- Retrain at once
+ Find the cause and keep watching. There’s no damage yet
- Switch off the model
>> Drift is a hint, not proof of harm. But the cause could be a bug, so look.

@src Evidently AI: Data drift guide | https://www.evidentlyai.com/ml-in-production/data-drift
@src Chip Huyen: Data distribution shifts and monitoring | https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html
@src Klaise and others: Monitoring and explainability of models in production | https://arxiv.org/abs/2007.06299

=== orchestration | Pipelines that run by themselves | 2 | mlops-intro, big-data

Fetch at 2 am, clean, compute features, train on Sundays, check, publish. What if step 3 fails? Whoever does that by hand will soon do nothing else.

## A graph of tasks

@diagram pipeline | What waits for what?

An **orchestrator** knows the tasks and what depends on what (a **DAG**: a graph without circles). It starts them on time, repeats failures, runs independent parts at the same time, and tells you when something is stuck.

## Four habits

1. **Can be repeated safely:** running it twice gives the same as once. Write “replace the partition of 3 March”, not “append”.
2. **The date is a parameter.** Then you can catch up on last month (**backfill**).
3. **Small steps** with stored results in between. Carry on from step 4, not from the start.
4. **Check at the entrance**, before computing for three hours.

```py run A mini orchestrator
from concurrent.futures import ThreadPoolExecutor
store, tries = {}, {}
def load(day): return [3, 1, None, 4]
def clean(day): return [x for x in store["load", day] if x is not None]
def rates(day):
    tries[day] = tries.get(day, 0) + 1
    if tries[day] == 1: raise ConnectionError("exchange rate service is down")
    return 1.1
def report(day): return round(sum(store["clean", day]) * store["rates", day], 2)
DAG = {load: [], rates: [], clean: [load], report: [clean, rates]}
def run(day, retries=2):
    todo = {t for t in DAG if (t.__name__, day) not in store}                 # what is done stays done
    while todo:
        ready = [t for t in DAG if t in todo and not any(d in todo for d in DAG[t])]
        def attempt(t):
            for n in range(retries + 1):
                try: store[t.__name__, day] = t(day); return f"{t.__name__} ✔" + (f" (attempt {n + 1})" if n else "")
                except ConnectionError as e: last = e
            raise last
        with ThreadPoolExecutor() as pool: print("  ".join(pool.map(attempt, ready)))
        todo -= set(ready)
run("2026-03-03"); print("report:", store["report", "2026-03-03"]); run("2026-03-03"); print("second run: nothing left to do")
```

## Tools

- **cron, GitHub Actions:** for one or two jobs.
- **Airflow:** the widespread classic.
- **Dagster, Prefect:** newer, and pleasant to test on your own computer.
- **dbt:** for transformations in SQL.
- **Kubeflow, Metaflow, cloud services:** when training needs many machines.

Don’t begin with the largest. Move when the simple one hurts.

?? Your nightly job appends rows and is started twice by mistake. What was missing?
- An alarm
+ Repeatability: replace the day’s partition instead of appending
- A faster database
>> Every job will run twice some day. Then it must do no harm.

@src Airflow: Best practices | https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html
@src Dagster documentation | https://docs.dagster.io/
@src DataTalks.Club: Data Engineering Zoomcamp | https://github.com/DataTalksClub/data-engineering-zoomcamp

=== llmops | Operate language model systems | 2 | monitoring, agent-observability

With language models, you often don’t train anything. And yet something changes all the time: prompts, models, documents, and what people type in.

## What’s different

| Classic | Language models |
|---|---|
| Your weights | a foreign model that the provider may retire |
| One measure | text whose quality is hard to put into a number |
| Cost for each hour | cost for each token |
| Input in columns | anything at all, attacks included |

## The circle of improvement

@diagram eval-loop | Mistakes become test cases

1. Record requests and answers (with [privacy](#privacy) in mind).
2. **Read** 50 to 100 of them. Note what’s wrong in your own words, and group it.
3. The most frequent group gets a test case and an automatic check.
4. Change the prompt, the search or the model. Run **all** tests.
5. Release in steps.

This reading can’t be skipped. No tool tells you what *your* users mean by “good”.

## Three kinds of checks

- **Code:** valid JSON? Shorter than 100 words? Does the quoted passage exist? Always first.
- **A model as [judge](#llm-evaluation):** one yes-or-no question for each criterion, calibrated with people.
- **People:** a sample every week.

```py run A gate for changes to a prompt
tests = {"returns": (.92, .95), "delivery": (.88, .90), "says ‘don’t know’": (.80, .62), "valid JSON": (1.0, 1.0)}
floor = {"valid JSON": .99, "says ‘don’t know’": .75}
problems = [f"{t}: {old:.0%} → {new:.0%}" for t, (old, new) in tests.items() if new < floor.get(t, 0) or new < old - .05]
print("mean:", f"{sum(o for o, _ in tests.values()) / 4:.1%} → {sum(n for _, n in tests.values()) / 4:.1%}"); print("BLOCKED:" if problems else "ok", *problems)
```

## Versions

Store prompt, model name with its exact version, settings, state of the documents and tool definitions **together**. If you change only one of them, it’s a new version.

When a provider retires a model, you need your tests: run the new one, compare, adapt the prompt. Without tests, every switch is a leap in the dark.

## Costs under control

- Measure costs **per function** and per solved request.
- A limit for each user and day.
- [Routing, caching and batches](#inference).

## If the provider fails

A second provider, or a smaller model in reserve, *tested with your prompts*. Or an honest message: “This isn’t available right now.”

?? You improve the prompt for a complaint, and it now works. What’s missing?
- Nothing
+ The complaint as a new test case, and a run of all the others
- A larger model
>> A prompt change affects every request. Without all the tests, you don’t know what it broke.

@src Hamel Husain and Shreya Shankar: LLM evals FAQ | https://hamel.dev/blog/posts/evals-faq/
@src Eugene Yan and others: What we’ve learned from a year of building with LLMs | https://applied-llms.org/
@src MLflow: GenAI | https://mlflow.org/docs/latest/genai/

=== edge | On phones, in browsers, on tiny chips | 2 | quantisation, serving-models

The best data protection: the data never leaves the device. In addition, there’s no waiting for the network, and no server to pay for.

## For and against

| For | Against |
|---|---|
| Private | little memory and battery |
| Works offline | many different devices |
| No server costs | updates take time |
| Immediate | the model can be copied |

## How it gets small

1. Choose a **small architecture**: MobileNet, a small encoder, a language model with 1 to 4 billion weights.
2. [Distil](#distillation).
3. [Quantise](#quantisation) to 8 or 4 bits.
4. Convert it into the format of the device.

| Where | Format |
|---|---|
| Browser | ONNX Runtime Web, Transformers.js (WebGPU) |
| Android | LiteRT (formerly TensorFlow Lite) |
| Apple | Core ML, MLX |
| Tiny chips | LiteRT for Microcontrollers |
| Laptops | llama.cpp, Ollama |

```js A model in the browser with Transformers.js
import { pipeline } from "@huggingface/transformers";

const classify = await pipeline("sentiment-analysis");
console.log(await classify("The new version is wonderful."));
```

The first call downloads the model. Then it stays in the browser’s cache.

```py run Will it fit?
def fits(weights_billion, bits, ram_gb, free_share=.5, extra=1.2): need = weights_billion * bits / 8 * extra; return need, need <= ram_gb * free_share
for device, ram in (("phone, 8 GB", 8), ("laptop, 16 GB", 16), ("laptop, 64 GB", 64)):
    print(f"{device:<14}", "  ".join(f"{w}B: {'yes' if fits(w, 4, ram)[1] else 'no '} ({fits(w, 4, ram)[0]:.1f} GB)" for w in (1, 4, 8, 30)))
```

## Learn without collecting data

**Federated learning:** the model comes to the devices, learns a little on each, and only the *changes* are sent and averaged. That’s how some keyboards learn. The changes can still give something away, so one adds noise. See [privacy](#privacy).

## Test on real devices

And old ones. Measure time, memory, and heat after five minutes. A phone that gets hot slows down.

?? Why is on-device AI well suited to health data?
- It’s more accurate
+ The data needn’t leave the device
- It needs no testing
>> What is never sent can’t be intercepted or sold. Quality still has to be tested.

@src Transformers.js documentation | https://huggingface.co/docs/transformers.js/index
@src Google: LiteRT | https://ai.google.dev/edge/litert
@src McMahan and others: Federated learning | https://arxiv.org/abs/1602.05629
@src Harvard: Machine Learning Systems | https://mlsysbook.ai/
