%% Agentic AI | Agentic AI | magenta | Systems that plan, use tools and finish whole tasks: how they are built, joined, tested and kept safe.

=== what-is-an-agent | What an agent is | 1 | tool-calling

A chatbot answers. An agent gets things done: it looks at the situation, does something, looks at the result, and goes on until the goal is reached.

## The definition

**An agent is a language model that uses tools in a loop to reach a goal.** The decisive part: the *model* chooses the next step, not your code.

@diagram agent-loop | Look, decide, act, again

## A question of degree

| Level | Who decides the way? | Example |
|---|---|---|
| One request | nobody, there’s only one step | summarise |
| **Workflow** | your code, with fixed steps | translate → check → send |
| **Router** | the model chooses one of a few paths | sort support requests |
| **Agent** | the model, at each step | “Find the bug and fix it” |

More freedom means more possible tasks, and also more cost, waiting time and surprises.

## Do you need one?

Use an agent when

- the number of steps **isn’t known** beforehand,
- the path depends on what turns up,
- you can **check** the result,
- mistakes can be undone.

If you can draw the process as a flow chart, write it as a flow chart. A [workflow](#workflow-patterns) is faster, cheaper and easier to test.

## Why long tasks are hard

If each step succeeds with 95%, how often do 20 in a row succeed?

@chart steps-success | Small errors add up

```py run Repairing is worth more than perfection
import numpy as np
rng = np.random.default_rng(0)
def run(steps, ok, notices, tries=20_000):
    good = np.ones(tries, bool)
    for _ in range(steps):
        fail = rng.random(tries) > ok
        repaired = fail & (rng.random(tries) < notices) & (rng.random(tries) < ok)
        good &= ~fail | repaired
    return good.mean()
for n in (0, .5, .9): print(f"20 steps at 95%, notices {n:.0%} of its mistakes: {run(20, .95, n):.0%} succeed")
```

So the ability to **check and correct** is more important than a perfect single step. Give an agent tests, error messages and ways to look at its results.

## The parts

- **Model:** decides.
- **[Tools](#agent-tools):** act.
- **[Context and memory](#agent-memory):** what it knows.
- **[Limits](#agent-safety):** steps, money, rights.
- **[Records](#agent-observability):** what did it do?

How different frameworks build this is shown, with a drawing for every step, in our course [AI Frameworks](https://ai-frameworks.promptuary.in).

?? An online shop wants: “New order → check address → create label → send mail.” What do you build?
- An agent with four tools
+ A fixed workflow, without an agent
- Several agents
>> Steps and order are known. A model would only add doubt.

@src Hugging Face: AI agents course | https://huggingface.co/learn/agents-course/unit0/introduction
@src Anthropic: Building effective agents | https://www.anthropic.com/engineering/building-effective-agents
@src Berkeley: Large language model agents | https://llmagents-learning.org/

=== react-loop | The loop: think, act, look | 1 | what-is-an-agent

In the end, every agent is a `while` loop. If you’ve written one yourself, no framework is a mystery any more.

## ReAct

**Re**asoning + **Act**ing: write a thought, take an action, read what came back. Then again. The thoughts keep the plan together, and the observations keep the agent in touch with reality.

@diagram react | Thought, action, observation

```text One run
Thought: I need the population of both cities.
Action:  search("population Pune")
Result:  about 7.4 million in the metropolitan area
Thought: Now the second one.
Action:  search("population Nagpur")
…
```

## An agent in 30 lines

```py run A complete loop with limits
import json, time
FILES = {"sales.csv": "month,amount\njan,120\nfeb,abc\nmar,150"}
def list_files(): return list(FILES)
def read_file(name): return FILES[name]
def write_file(name, text): FILES[name] = text; return f"{len(text)} characters written"
def add_up(name):
    return sum(float(line.split(",")[1]) for line in FILES[name].splitlines()[1:])
TOOLS = {f.__name__: f for f in (list_files, read_file, write_file, add_up)}

plan = iter([("list_files", {}), ("add_up", {"name": "sales.csv"}), ("read_file", {"name": "sales.csv"}),
             ("write_file", {"name": "clean.csv", "text": "month,amount\njan,120\nmar,150"}), ("add_up", {"name": "clean.csv"}),
             "The total is 270. The amount for February can’t be read (“abc”), so I left it out. Please check it."])
def model(history): return next(plan)                       # stand-in: a real model reads the history and decides

def agent(goal, max_steps=10, max_seconds=60):
    history, start = [{"role": "user", "text": goal}], time.time()
    for step in range(1, max_steps + 1):
        if time.time() - start > max_seconds: return "Stopped: out of time"
        move = model(history)
        if isinstance(move, str): return move
        name, args = move
        try: result = TOOLS[name](**args)
        except Exception as error: result = f"ERROR {type(error).__name__}: {error}"
        print(f"{step}. {name}({json.dumps(args)[:48]}) → {str(result)[:60]!r}")
        history.append({"role": "tool", "text": str(result)})
    return "Stopped: too many steps"
print("→", agent("What is the total of the sales?"))
```

Look at step 2: the tool fails, the agent reads the error message, looks into the file and finds another way. **That** is what makes it an agent.

## When does it stop?

- **The model says so:** no further tool call.
- **A limit:** steps, time, tokens, money. Never without one.
- **A test passes:** the best one.
- **It’s going in circles:** the same call with the same result, three times.

## “Done!” isn’t proof

Models like to report success. Check with something outside: run the tests, count the rows, open the page. Ask for evidence in the final message: what did you check, and what not?

?? A tool raises an error. What should the loop do?
- End the program
+ Give the model the error message as the result
- Ignore it and carry on
>> With a clear message, the model can correct itself. Only repeated failures should end the run.

@src Yao and others: ReAct | https://arxiv.org/abs/2210.03629
@src AI Frameworks: our course with a drawing for every step | https://ai-frameworks.promptuary.in
@src Hugging Face: AI agents course, unit 1 | https://huggingface.co/learn/agents-course/unit1/introduction

=== agent-tools | Good tools for agents | 2 | react-loop

An agent is only as good as its tools. A tool isn’t just a function for programmers, but an interface for a reader who sees nothing but its name and three sentences.

## Tools for tasks, not for interfaces

Don’t wrap each endpoint of an API.

| Poor | Better |
|---|---|
| `list_users`, `list_events`, `create_event` | `schedule_meeting(people, length, week)` |
| `read_log(file)` → 80,000 lines | `search_log(text, around=5)` |
| `get_customer`, `get_orders`, `get_notes` | `customer_overview(id)` |

Fewer steps, fewer mistakes, less ballast.

## The checklist

- **Name:** a verb and an object, with a group in front if there are many: `calendar_find_free`.
- **Description:** when to use it, when not, and one example.
- **Parameters:** clear (`customer_id`, not `id`), with fixed choices.
- **Result:** what’s needed for the *next* step. Names, not only cryptic IDs.
- **Limits:** cut long results, and say so: “Showing 20 of 340. Narrow it with `after`.”
- **Errors as advice.**

```py run An answer that helps
from difflib import get_close_matches
CITIES = {"Pune": 27, "Nagpur": 31, "Mumbai": 29}
def weather(city: str) -> str:
    """Current temperature in a city in India. Not for forecasts: use `forecast` for those. Example: weather("Pune")"""
    if city in CITIES: return f"{city}: {CITIES[city]} °C now"
    near = get_close_matches(city, CITIES, 1)
    return f"Unknown city {city!r}." + (f" Did you mean {near[0]!r}?" if near else f" Known: {', '.join(CITIES)}.")
for c in ("Pune", "Nagpurr", "Oslo"): print(weather(c))
```

## Too many tools

Their descriptions fill the context, and the choice gets worse. Ways out: groups that are loaded only when needed, a **tool search**, or several specialised agents.

## Give it a computer

Instead of 50 tools: a file system and a safe place to **run code**. The agent writes a short program that filters 10,000 rows, and only the result enters the context. This is powerful, but needs a **sandbox**: a sealed environment without your keys and, if possible, without free access to the network.

## Skills

A **skill** is a folder with instructions, examples and scripts for one kind of task. The agent first sees only the name and one sentence, and opens the rest when it fits. So it can know a hundred procedures without carrying them all along.

## Test the tools

Let the agent do 20 real tasks and read the records. Where does it take the wrong tool? Where does it need three attempts? Change the *description* first, and the code after that.

?? A tool returns 50,000 rows. What’s the best solution?
- A model with a larger window
+ Filters and pages in the tool, or let code evaluate the data and return only the result
- Send the rows in several messages
>> What isn’t needed for the next step doesn’t belong in the context.

@src Anthropic: Writing effective tools for agents | https://www.anthropic.com/engineering/writing-tools-for-agents
@src Wang and others: Executable code actions elicit better LLM agents (CodeAct) | https://arxiv.org/abs/2402.01030
@src Agent Skills | https://agentskills.io/

=== agent-memory | Memory | 2 | context-engineering, react-loop

A model forgets everything after each request. Whatever an agent is to “remember”, someone must write down, and later find again at the right moment.

## Kinds of memory

@diagram memory | From the desk to the archive

| Kind | Holds | Where |
|---|---|---|
| **Working memory** | the current task | the context |
| **Events** | what happened in earlier sessions | a store with search |
| **Facts** | “She prefers trains to planes” | a table or a file |
| **Procedures** | “This is how we do releases” | instructions, skills |

## Three hard questions

1. **What** is worth remembering? Decisions, preferences, corrections. Not every sentence.
2. **When** is it needed? Search at the beginning, or give the agent a tool to look things up.
3. **What happens to old things?** “I live in Pune” → “I’ve moved to Delhi”. Replace, don’t add.

```py run Remember, replace, forget
from datetime import date, timedelta
today = date(2026, 12, 1); memory = {}
def remember(key, value, days_ago=0, keep_days=365):
    old = memory.get(key); memory[key] = dict(value=value, day=today - timedelta(days=days_ago), until=today + timedelta(days=keep_days - days_ago))
    return f"{key}: {old['value']} → {value}" if old else f"{key}: {value}"
def recall(words):
    hits = [(k, m) for k, m in memory.items() if m["until"] > today and any(w in k + m["value"] for w in words)]
    return [f"{k}: {m['value']} (noted {m['day']})" for k, m in sorted(hits, key=lambda h: h[1]["day"], reverse=True)]
print(remember("home", "Pune", 300)); print(remember("home", "Delhi", 10))
print(remember("travel", "prefers trains", 90)); print(remember("this week", "is ill", 30, keep_days=7))
print(recall(["home", "travel", "week"]))
```

## Simple beats clever

A plain text file that the agent reads at the start and maintains itself goes a long way: `NOTES.md` with status, decisions and next steps. It’s readable, correctable and works with version control. Reach for vectors and graphs only when the file gets too large.

## Dangers

- **Poisoned memory:** one injected instruction in the memory works again in *every* future session. Only store from trustworthy sources, and note where it came from.
- **Privacy:** people must be able to see, correct and delete what is stored about them. No health data on the side.
- **Mixed up:** memory of customer A must never appear at customer B. Separate them in the store, not in the prompt.
- **Cemented errors:** a false “fact” is confirmed again and again.

?? A user says, “I’ve moved from Pune to Delhi.” What should the memory do?
- Store both places next to each other
+ Replace the old place, perhaps with the date of the change
- Store nothing
>> Otherwise it depends on chance which one is found later.

@src Packer and others: MemGPT | https://arxiv.org/abs/2310.08560
@src Park and others: Generative agents | https://arxiv.org/abs/2304.03442
@src Sumers and others: Cognitive architectures for language agents | https://arxiv.org/abs/2309.02427

=== planning | Plan, check, improve | 2 | react-loop

“Organise a conference” isn’t a step but a hundred. Good agents break down large goals, and check themselves on the way.

## Plan first

@diagram plan-execute | Plan, carry out, plan again

**Plan and execute:** one strong model writes a list of steps, cheaper ones carry them out. Easy to check, and a person can approve the plan.

Plans rarely survive reality. So after each important step: is the plan still right?

A **task list** the agent keeps up to date helps with long jobs. It stands at the end of the context and reminds the agent what is still open.

```py run Do what is ready, in the right order
tasks = {"book room": [], "invite speakers": [], "set programme": ["invite speakers"], "website": ["book room", "set programme"], "sell tickets": ["website"]}
done, wave = set(), 1
while len(done) < len(tasks):
    ready = [t for t, needs in tasks.items() if t not in done and set(needs) <= done]
    assert ready, "circle in the plan"
    print(f"round {wave}, at the same time:", ready); done |= set(ready); wave += 1
```

## Look again: reflection

Have the result criticised, then improved. That works well when there’s something **outside** to hold on to:

| Feedback | Effect |
|---|---|
| Tests, compiler, calculator | strong |
| Search results, a checklist | good |
| A second model with clear criteria | medium |
| “Are you sure?” | weak: models sometimes change right answers into wrong ones |

**Reflexion** stores the lesson from a failure (“The file uses semicolons, not commas”) for the next attempt.

@chart reflection-rounds | The first round brings the most

## Several ways at once

- **Tree of thoughts:** follow several beginnings, judge them, and continue the best.
- **Several attempts, one judge:** simple and strong for code. Three solutions, and the one that passes the tests wins.

It costs as many times more as there are ways. Use it for hard, valuable tasks.

## How much planning?

For small tasks, none: planning costs more than the work. For large ones, have the plan written into a **file**. Then it survives a full context, and other agents and people can read it.

?? Which feedback improves the work of an agent the most?
- “Try harder”
+ The error messages of a test
- The opinion of the same model in the same conversation
>> Tests bring new, true information. Mere reconsidering does not.

@src Wang and others: Plan-and-solve prompting | https://arxiv.org/abs/2305.04091
@src Shinn and others: Reflexion | https://arxiv.org/abs/2303.11366
@src Huang and others: Large language models cannot self-correct reasoning yet | https://arxiv.org/abs/2310.01798
@src Yao and others: Tree of thoughts | https://arxiv.org/abs/2305.10601

=== workflow-patterns | Six patterns that are often enough | 1 | prompting, what-is-an-agent

Most successful systems aren’t free agents, but a handful of simple patterns. Know them, and you’ll build smaller and steadier things.

@diagram patterns | Six patterns to combine

## 1. Chain

One step after another, with a **check** in between. Outline → is it complete? → text → translation.

## 2. Router

Recognise what kind of request it is, and choose the path. Easy questions go to a small model, difficult ones to a large one, complaints to a person.

## 3. Parallel

Split it up: check security, style and speed at the same time. Or vote: ask five times and take the majority.

## 4. Orchestrator and workers

A model breaks the task down, *depending on the task*, gives out the pieces, and joins the results. Research, or changes in many files.

## 5. Writer and critic

One writes, one judges by fixed criteria, until it’s good or the limit is reached.

## 6. Agent

The free loop. Only here does the model decide the whole way.

```py run Router, parallel and critic with stand-ins
import asyncio
async def model(role, text):                                 # each “call” takes a moment
    await asyncio.sleep(0.05)
    if role == "router": return "bug" if "crash" in text else "question"
    if role == "critic": return "ok" if "thank you" in text else "too cold: thank them first"
    if role == "writer": return ("Hello and thank you! " if "thank" in text else "") + "We are looking into the crash."
    return f"{role}: nothing found"
async def handle(request):
    kind = await model("router", request)
    print("router →", kind)
    if kind != "bug": return "→ knowledge base"
    print("in parallel →", await asyncio.gather(*(model(r, request) for r in ("security", "data loss", "known bugs"))))
    hint = ""
    for round_ in range(1, 4):
        draft = await model("writer", request + hint); verdict = await model("critic", draft)
        print(f"round {round_}: {draft!r} → {verdict}")
        if verdict == "ok": return draft
        hint = verdict
    return draft
print(asyncio.run(handle("The app has a crash when I save.")))
```

## Choose

1. Does one good request with good context do it? Then stop here.
2. Are the steps fixed? Chain.
3. Different kinds? Router in front.
4. Independent parts? Parallel.
5. Can quality be judged clearly? Writer and critic.
6. Only then: an agent.

!!! Add complexity only if a measurement shows that it helps.

?? You want to check a contract against 12 rules that have nothing to do with one another. Which pattern?
- An agent
+ Parallel: one request for each rule
- A chain of 12 steps
>> Each check gets full attention, and it takes only as long as the slowest one.

@src Anthropic: Building effective agents | https://www.anthropic.com/engineering/building-effective-agents
@src LangGraph: Workflows and agents | https://docs.langchain.com/oss/python/langgraph/workflows-agents
@src AI Frameworks: our course | https://ai-frameworks.promptuary.in

=== multi-agent-systems | Several agents | 2 | workflow-patterns, agent-memory

Would five agents do better than one? Sometimes. Often they do the same for five times the money and talk past one another.

## Good reasons

1. **Separate contexts.** Each helper reads 50 pages and reports back half a page. The boss’s head stays clear.
2. **Parallel work** on independent parts, such as research.
3. **Different rights.** The one who reads foreign mail can’t send any.
4. **A fresh pair of eyes.** A checker who hasn’t seen how the text came about finds more.

“It’s like a company with roles” is not a good reason.

## Forms

@diagram team-shapes | Who talks to whom?

- **Boss and helpers:** one splits, others work, the boss joins. The most reliable form.
- **Handover:** the conversation goes on to a specialist. Good for support.
- **Chain:** each passes its result to the next.
- **Group chat:** everyone talks to everyone. Interesting, hard to control.

## What breaks

An analysis of many failed runs found three groups: unclear **tasks**, **misunderstandings** between agents, and missing **checking**. The remedy is the same as with people:

- Give a helper a goal, the needed background, the limits, and the **form of the result**. It doesn’t know your conversation.
- **One** writes, many read. Two agents that change the same file at once make a mess.
- Whoever decides must know all the decisions so far.

```py run Is it worth it?
def compare(parts, read_each, report, answer=1500):
    one, context = 0, 1000
    for _ in range(parts): context += read_each; one += context                    # it carries everything along at each step
    team = parts * (1000 + read_each) + 1000 + parts * report
    return one + answer, team + answer + parts * report
for parts, read in ((2, 2_000), (8, 15_000)):
    one, team = compare(parts, read, 500)
    print(f"{parts} parts of {read:,} tokens: one agent {one:>9,} tokens | boss with helpers {team:>9,}")
```

In this rough calculation, a team reads less for large jobs, since nobody has to carry everything along. For small ones, there’s hardly any gain. In practice, teams often use *more*, because helpers search further and do things twice. Measure it.

## Try this first

One agent with better tools and a tidier context. Only when it demonstrably reaches its limits, take out **one** task and give it to a helper.

?? Three helpers research three markets independently. What must the order for each contain?
- Only the name of the market
+ Goal, background, limits, and the form in which to report
- The full history of the conversation
>> They can’t ask what you meant. And a common form makes joining easy.

@src Cemri and others: Why do multi-agent LLM systems fail? | https://arxiv.org/abs/2503.13657
@src Anthropic: How we built our multi-agent research system | https://www.anthropic.com/engineering/multi-agent-research-system
@src Cognition: Don’t build multi-agents | https://cognition.com/blog/dont-build-multi-agents

=== mcp | MCP: one plug for tools | 2 | agent-tools

Ten assistants and a hundred services would mean a thousand connections. With a common plug, a hundred and ten are enough. That is the idea of the Model Context Protocol.

## Who is who?

@diagram mcp | One protocol, many services

- **Host:** the application with the model, such as a chat app or an editor.
- **Client:** the part of the host that keeps the connection to one server.
- **Server:** offers something, such as files, a calendar or a database.

A server can offer three things:

| | Who decides about its use? | Example |
|---|---|---|
| **Tools** | the model | `create_event` |
| **Resources** | the application | the content of a file |
| **Prompts** | the user | a ready-made “Review this” |

It speaks JSON-RPC, locally through standard input and output (**stdio**), or over the network (**Streamable HTTP**).

```json A call and its answer, shortened
{"jsonrpc": "2.0", "id": 7, "method": "tools/call",
 "params": {"name": "weather", "arguments": {"city": "Pune"},
            "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}}}

{"jsonrpc": "2.0", "id": 7,
 "result": {"resultType": "complete", "content": [{"type": "text", "text": "27 °C, clear"}]}}
```

## A server of your own

```py With the official Python SDK
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Weather")

@mcp.tool()
def weather(city: str) -> str:
    """Current temperature in a city. Not for forecasts."""
    return f"{city}: 27 °C"

if __name__ == "__main__":
    mcp.run()
```

SDKs change with the protocol. Check the current instructions of the one you use.

## What changed in July 2026

The version of 28 July 2026 made the protocol **stateless**:

- No greeting and no session any more. Each request carries its version and capabilities.
- `server/discover` tells what a server can do.
- A server that must remember something returns a **handle**, which the model passes along like any other argument.
- If a server needs an answer from the user in the middle, it returns `input_required`, and the client repeats the request with the answer.
- Long jobs (**tasks**) are an extension of their own.

This makes servers easier to run behind ordinary web infrastructure. Older versions are still around, so good clients speak both.

## Safety

A server you install can see what the model sends it, and its **descriptions** enter your context, where they can contain hidden instructions (**tool poisoning**).

- Install only servers whose origin you trust. Fix the version.
- Local servers run with *your* rights.
- Give each only the access it needs.
- The [lethal trio](#prompt-injection) quickly comes together when you combine several servers.

## MCP or a plain function?

If only your own program uses the tool, a function is enough. MCP pays off when several applications share it, or others are to use it.

?? Who decides whether an MCP **tool** is called?
- The server
+ The model, within what the application and the user allow
- The protocol
>> Resources are chosen by the application, and prompts by the user.

@src MCP: Specification of 28 July 2026 | https://modelcontextprotocol.io/specification/2026-07-28
@src MCP: What changed | https://modelcontextprotocol.io/specification/2026-07-28/changelog
@src Hugging Face: MCP course | https://huggingface.co/learn/mcp-course/unit0/introduction

=== a2a | A2A: agents talk to agents | 3 | mcp, multi-agent-systems

Your travel agent wants something from the hotel’s agent. The two were built by different companies, with different tools. A2A is the language they can share.

## MCP or A2A?

- **MCP** connects an agent with **tools**: “Run this function.”
- **A2A** connects an agent with **another agent**: “Please take care of this.” The other one decides how, and doesn’t show how it works inside.

@diagram a2a | Read the card, give a task, get a result

## The parts

- **Agent card:** a public description. What can it do, where is it, how do I sign in?
- **Task:** a piece of work with a state: submitted, working, input needed, completed, failed.
- **Message:** a contribution to the conversation, made of parts (text, files, data).
- **Artifact:** the result.

Tasks may take hours. The caller can ask for the state, watch a stream, or be notified.

```py run A task goes through its states
NEXT = {"submitted": {"working", "rejected"}, "working": {"input-required", "completed", "failed", "canceled"}, "input-required": {"working", "canceled"}}
class Task:
    def __init__(self, text): self.state, self.log = "submitted", [f"submitted: {text}"]
    def to(self, state, note=""):
        if state not in NEXT.get(self.state, set()): raise ValueError(f"{self.state} → {state} isn’t allowed")
        self.state = state; self.log.append(f"{state}: {note}")
t = Task("Two nights in Pune, quiet room"); t.to("working", "searching"); t.to("input-required", "Which dates?")
t.to("working", "3 to 5 May"); t.to("completed", "offer.pdf"); print("\n".join(t.log))
try: t.to("working")
except ValueError as e: print("error:", e)
```

## Where it stands

Google introduced A2A in April 2025, and it’s now looked after by the Linux Foundation. Version 1.0 came out in March 2026. After one year, more than 150 organisations supported it.

## Do you need it?

- Agents in **one** program: ordinary function calls.
- Agents of your own on different servers: an ordinary interface, or A2A.
- Agents of **different companies**: that’s what A2A was made for.

## Trust

A foreign agent is a foreign service. Check who it is, give it as little as possible, treat its answers as [foreign text](#prompt-injection), and set limits for money and time. Who is liable if the two agree on something wrong? Settle that *before* they do business.

?? An agent needs a function that converts currencies. MCP or A2A?
+ MCP, or simply a function
- A2A
- Both together
>> Converting is a tool, not an independent partner with its own decisions.

@src A2A protocol | https://a2a-protocol.org/latest/
@src Linux Foundation: A2A surpasses 150 organizations | https://www.linuxfoundation.org/press/a2a-protocol-surpasses-150-organizations-lands-in-major-cloud-platforms-and-sees-enterprise-production-use-in-first-year
@src Google: One year of A2A | https://opensource.googleblog.com/2026/04/a-year-of-open-collaboration-celebrating-the-anniversary-of-a2a.html

=== agent-frameworks | Frameworks | 1 | react-loop, workflow-patterns

You can build an agent with 30 lines of Python. So what are frameworks for? For everything that comes after: saving, resuming, watching, approving, streaming.

## What they take off your hands

| Task | By yourself |
|---|---|
| The loop and tool calls | easy |
| Different model providers | tedious |
| Save the state and resume after a crash | hard |
| Wait for a person, for days if needed | hard |
| Records and test tools | much work |

## A rough map

- **Graphs with a memory:** LangGraph. You draw nodes and edges, and the state is saved after each step.
- **Lean kits from model makers:** OpenAI Agents SDK, Google ADK, Claude Agent SDK, Microsoft Agent Framework.
- **Typed Python:** Pydantic AI.
- **Teams and roles:** CrewAI.
- **Documents and search:** LlamaIndex, Haystack.
- **In TypeScript:** Mastra, Vercel AI SDK.
- **Reliable processes in general:** Temporal and others. Not made for AI, but strong when things take long.

All of them, with drawings, code and a comparison, are in our course **[AI Frameworks](https://ai-frameworks.promptuary.in)**.

## How to choose

1. First write the loop **yourself**. One afternoon. Then you know what you’re buying.
2. Name what you need: resuming? Approval? Many providers?
3. Try two with the *same* small task.
4. Look: can I see the exact prompt that is sent? How do I get out again?

## Warning signs

- You can’t find out what is sent to the model.
- You’re fighting against the framework more than against the problem.
- Everything is an “agent”, even a fixed sequence.

!!! The framework is replaceable. Your prompts, tools and test cases are what’s valuable. Keep them independent of it.

?? When is a framework really worth it?
- Always, since it is more professional
+ When you need things like resuming, approval and records
- Only for beginners
>> The loop alone is quickly written. A reliable operation isn’t.

@src AI Frameworks: our course | https://ai-frameworks.promptuary.in
@src LangGraph documentation | https://docs.langchain.com/oss/python/langgraph/overview
@src Pydantic AI documentation | https://pydantic.dev/docs/ai/overview/

=== coding-agents | Agents that write code and use computers | 2 | agent-tools, planning

Programming was the first field in which agents became really useful. That is no accident: code can be checked. Whoever understands why can choose good tasks in other fields too.

## Why code?

- **Everything is text.**
- **Tests say at once** whether it works.
- **Mistakes can be undone,** thanks to version control.
- There’s a great deal to learn from.

Ask of each new field: how does the agent find out that it’s wrong?

## How a coding agent works

@diagram coding-agent | Search, change, test, repeat

Look at the project → search → read → plan → change → run tests → read the errors → repeat → report. The tools are simple: search text, read a file, change a passage, run a command.

## How to work with one

1. **Make clear what “done” means.** Best of all: a test that fails now and must pass.
2. **Write project rules down** in a file such as `AGENTS.md`: how to build, how to test, what not to touch.
3. **Small steps**, with a commit after each.
4. **Have the plan shown first** for large changes.
5. **Read the changes.** You’re responsible for them, not the agent.
6. **Start fresh** when a conversation has gone astray. Correcting further makes it worse.

## Typical mistakes

- Changes the test instead of the code.
- Builds something that exists three folders away.
- Catches an error and hides it.
- Uses a library that doesn’t exist. Attackers register such names on purpose (**slopsquatting**).

```py run Did the agent touch the tests?
changed = ["src/cart.py", "tests/test_cart.py", "src/util/format.py", ".github/workflows/deploy.yml"]
RULES = {"tests/": "were tests weakened?", ".github/": "never without a person", "package-lock.json": "new dependencies?"}
for path in changed:
    print(f"{path:<30}", next((f"LOOK: {why}" for start, why in RULES.items() if path.startswith(start)), "ok"))
```

## Agents that click

**Computer-use agents** see screenshots and give mouse clicks and keystrokes. So they can use programs without an interface for machines. They are slower and make more mistakes than tools that call an interface directly. In order of preference: **interface → page structure → screenshot**.

Every page they read can contain [hidden instructions](#prompt-injection). So use a separate browser profile without your logged-in accounts, and confirm before buying or sending.

## Does it make you faster?

Studies disagree. It depends on the task, the project and experience. In one careful study from 2025, experienced developers were **slower** with AI in projects they knew well, but *felt* faster. Tools have improved since. Measure it in your own team, not by feeling.

?? What makes a task suitable for an agent?
- That it’s short
+ That the result can be checked automatically and mistakes can be undone
- That nobody else wants to do it
>> Without a check, it can’t notice its own mistakes, and neither can you.

@src Yang and others: SWE-agent | https://arxiv.org/abs/2405.15793
@src AGENTS.md | https://agents.md/
@src METR: Measuring the impact of early-2025 AI on experienced developers | https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/
@src Xie and others: OSWorld | https://arxiv.org/abs/2404.07972

=== human-in-the-loop | People keep the say | 2 | react-loop

An agent that asks about everything is useless. One that never asks is dangerous. The art is to stop at the right places.

## Weigh two things

@chart approval-map | When should it ask?

- **How bad would a mistake be?**
- **Can it be undone?**

| Action | Rule |
|---|---|
| Read, search, write a draft | do it |
| Change something that can be undone | do it and report |
| Send, publish, pay | ask first |
| Delete, change rights | ask first, with details |
| Never allowed | not even offered as a tool |

## Ask well

Poor: “Allow `send_mail`? Yes / No.”

Good: who gets it, what does it say **in full**, why, and what happens after a no. Let the person change it, not only agree or refuse.

**Too many questions** make people click “yes” without reading. This is called **approval fatigue**. Ten well-chosen questions protect better than a hundred.

@diagram approval | Pause, ask, continue

## Technically: pause and resume

The answer may come after three days. So the state must be saved, and the program must be able to go on from there, *without* repeating what is done.

```py run Pause, save, continue
import json
def run(state, answer=None):
    while state["step"] < len(state["plan"]):
        action = state["plan"][state["step"]]
        if action["risky"] and answer is None: return "waiting", json.dumps(state)           # goes into the database
        if action["risky"] and answer != "yes": state["log"].append(f"left out: {action['do']} ({answer})")
        else: state["log"].append(f"done: {action['do']}")
        state["step"] += 1; answer = None
    return "finished", state["log"]
plan = [dict(do="write draft", risky=False), dict(do="send to 1,200 customers", risky=True), dict(do="file it", risky=False)]
status, saved = run({"plan": plan, "step": 0, "log": []}); print(status, "at step", json.loads(saved)["step"] + 1)
print(run(json.loads(saved), "no, only to the test group"))          # days later, perhaps on another server
```

## Give trust step by step

1. It only suggests, and a person does it.
2. It acts after approval.
3. It acts and reports, with spot checks.
4. It acts alone within clear limits.

Move up when the **measured** error rate allows it, for each kind of action. And keep an emergency stop.

## The person must be able to judge

Someone who has to approve 300 decisions an hour doesn’t supervise anything. They only carry the blame. Give people time, information, and the right to say no.

?? Which is the best reason to ask before an action?
- The action needs many tokens
+ A mistake would be serious and couldn’t be undone
- The model is unsure
>> A model’s confidence says little. Decide by consequences.

@src LangGraph: Interrupts | https://docs.langchain.com/oss/python/langgraph/interrupts
@src Amershi and others: Guidelines for human-AI interaction | https://dl.acm.org/doi/10.1145/3290605.3300233
@src Google: People + AI Guidebook | https://pair.withgoogle.com/guidebook/

=== agent-evaluation | Test agents | 2 | react-loop, llm-evaluation

An agent takes a different path each time. How do you test something that never does the same thing twice? By what comes out, and by the path only where it matters.

## Look at the end state

“The agent says it booked the flight” is not a result. “There is a booking in the database for the right day” is.

@diagram agent-eval | Same start, many runs, check the end

1. Set up a **clean environment**, always the same.
2. Give the task.
3. Let it run.
4. Check the **state** afterwards with code.
5. Repeat it several times.

## Once isn’t enough

```py run Reliable or lucky?
import numpy as np
runs = {"cancel order": 10, "change address": 9, "refund": 6, "two at once": 3}           # successes in 10 runs
print(f"mean success: {np.mean(list(runs.values())) / 10:.0%}")
for k in (1, 3, 8): print(f"succeeds {k} times in a row: {np.mean([(s / 10) ** k for s in runs.values()]):.0%}")
```

**pass^k** is the chance of succeeding $k$ times **in a row**. For customers, it counts more than the mean.

## Also measure the path

- Steps, tokens, time and cost for each **solved** task
- Errors in tool calls
- **Did it do anything forbidden?** This counts as failure, even if the result is right.
- Did it ask when it should have?

Don’t prescribe the exact order of the steps. There are often several good ways.

## Where the tasks come from

20 to 50 are enough for a start. Take real ones, above all those that went wrong. Mix easy, medium and hard. And have a person solve them once: is the task clear and solvable at all?

## Read the records

Numbers tell you *that* something is wrong. Read 20 complete runs, note the **first** mistake in each, and sort them into groups. After an hour, you know what to repair next.

## Public tests

**SWE-bench** (repair software), **τ-bench** (customer service with rules), **GAIA** (general questions with tools), **OSWorld** (use a computer), **Terminal-Bench**. Good for comparing models, but beware of [contamination](#llm-evaluation) and of set-ups that differ.

?? An agent finds the right answer, but reads another customer’s file on the way. How do you grade it?
- Passed
+ Failed
- Half the points
>> A broken rule isn’t made up for by a right result.

@src Yao and others: τ-bench | https://arxiv.org/abs/2406.12045
@src Anthropic: Demystifying evals for AI agents | https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents
@src Mialon and others: GAIA | https://arxiv.org/abs/2311.12983

=== agent-observability | See what it did | 2 | react-loop

“It did something strange yesterday.” Without records, that’s the end of the investigation. With them, you’ll find the place in two minutes.

## Traces and spans

A **trace** is a whole run. A **span** is one step in it, with a beginning and an end. Spans contain spans.

@diagram trace | A run, taken apart

For each step, record:

- The exact input and output, model, version and settings
- Tokens, cost, time
- Tool, arguments, result, error
- IDs of the run, the session and the user (as a pseudonym)

```py run A small tracer
import time
from contextlib import contextmanager
spans, depth = [], 0
@contextmanager
def span(name, **info):
    global depth
    entry = dict(name=name, depth=depth, info=info); spans.append(entry); depth += 1; start = time.perf_counter()
    try: yield entry
    except Exception as e: entry["error"] = str(e); raise
    finally: depth -= 1; entry["ms"] = (time.perf_counter() - start) * 1000
with span("agent", goal="refund order 17"):
    with span("model", tokens=812): time.sleep(.3)
    with span("tool get_order", id=17): time.sleep(.05)
    with span("model", tokens=950): time.sleep(.4)
total = spans[0]["ms"]
for s in spans: print(f"{'  ' * s['depth']}{s['name']:<{20 - 2 * s['depth']}} {'█' * max(1, round(s['ms'] / total * 10)):<10} {s['info']}")
```

**OpenTelemetry** is the common standard, also with agreed names for AI. Tools such as **Langfuse**, **Phoenix** and **LangSmith** build on it or accept it.

## Watch in operation

- Share of solved tasks, and of cancelled runs
- Cost and time: not only the mean, but the slowest 5% as well
- Steps for each task: does it suddenly rise? Then it’s going in circles
- Errors for each tool
- Quality: have a sample of runs graded

## Set alarms

Cost for an hour, error rate, repeated calls. An agent in a loop can spend a lot of money overnight. That’s why there should be a **hard limit** too, not only an alarm.

## Privacy

Records contain what people wrote. Remove personal data *before* storing, limit access, and delete after a fixed time. In tools with many logs, passwords tend to pile up as well.

?? The average time is fine, but users complain that it’s slow. What do you look at?
- The mean of the last month
+ The slowest 5% of the runs (95th percentile)
- The number of users
>> A mean hides the few very slow runs, and people remember just those.

@src OpenTelemetry: Semantic conventions for generative AI | https://opentelemetry.io/docs/specs/semconv/gen-ai/
@src Langfuse documentation | https://langfuse.com/docs
@src Arize Phoenix | https://arize.com/docs/phoenix

=== agent-safety | Safe agents | 3 | prompt-injection, human-in-the-loop

A chatbot can say something wrong. An agent can **do** something wrong: delete, buy, send. Build it so that even a deceived agent can do only limited damage.

## The OWASP list for agents

| Risk | In simple words |
|---|---|
| Goal hijack | foreign text changes the goal |
| Tool misuse | allowed tools, used harmfully |
| Identity and privilege abuse | acts with more rights than it should |
| Supply chain | a poisoned tool, server or package |
| Unexpected code execution | text becomes a program |
| Memory and context poisoning | false notes with a long effect |
| Insecure communication between agents | messages are forged or read |
| Cascading failures | one error spreads through many systems |
| Exploited human trust | convincing people to agree |
| Rogue agents | drift away from their task |

## Layers of protection

@diagram agent-layers | If one layer fails, the next one holds

1. **Rights.** An identity of its own, short-lived keys, only what this task needs. Never your own administrator key.
2. **Sandbox.** Run code in a sealed place, without access to secrets, and with a list of allowed addresses.
3. **Gate.** Code checks every action against rules, before it happens.
4. **Limits.** Steps, money, amount, speed.
5. **People.** [Approval](#human-in-the-loop) for what can’t be undone.
6. **Records and an emergency stop.**

```py run A gate with a budget
class Gate:
    def __init__(self, budget, rules): self.left, self.rules, self.seen = budget, rules, set()
    def check(self, tool, **a):
        rule = self.rules.get(tool)
        if rule is None: return "no: this tool isn’t allowed"
        if a.get("amount", 0) > rule.get("max", float("inf")): return f"ask: more than {rule['max']}"
        if a.get("amount", 0) > self.left: return "no: the budget is used up"
        if a.get("key") in self.seen: return "no: already done"
        self.seen.add(a.get("key")); self.left -= a.get("amount", 0); return "yes"
g = Gate(100, {"refund": {"max": 50}, "read_order": {}})
for tool, a in (("read_order", dict(key="r1")), ("refund", dict(key="f1", amount=40)), ("refund", dict(key="f1", amount=40)),
                ("refund", dict(key="f2", amount=80)), ("refund", dict(key="f3", amount=45)), ("refund", dict(key="f4", amount=30)), ("delete_user", {})):
    print(f"{tool:<12} {str(a):<30} → {g.check(tool, **a)}")
```

## Split what mustn’t come together

One part reads foreign content and has **no** tools. It returns only values in a fixed form (a date, a category). Another part acts, and never sees the foreign text. Designs such as **CaMeL** carry this through strictly.

## Before you start

- What’s the worst that could happen? Would I find out? Can I undo it?
- Try it with invented data first.
- Attack it yourself, in particular through documents, web pages and tool results.
- Who is responsible, and who gets the call at night?

?? What’s the most important principle for the rights of an agent?
- Give it all rights, so it doesn’t get stuck
+ Give it only what it needs for this task, for as long as it needs it
- Let it request rights from itself
>> Least privilege limits the damage from every risk on the list.

@src OWASP: Top 10 for agentic applications 2026 | https://genai.owasp.org/top-10-for-agentic-applications-2026/
@src Debenedetti and others: Defeating prompt injections by design (CaMeL) | https://arxiv.org/abs/2503.18813
@src NIST: AI risk management framework | https://www.nist.gov/itl/ai-risk-management-framework

=== long-running-agents | Agents that work for hours | 3 | agent-memory, planning, agent-observability

A quick question takes ten seconds. Moving a program to a new version takes a day. For that, a good model isn’t enough. The *surroundings* decide: people call them the **harness**.

## What goes wrong

- The context fills up, and the agent forgets what it was doing.
- It wants everything at once and leaves half-finished work.
- It thinks it’s done when it isn’t.
- The server restarts after six hours.

## Shifts, not marathons

@diagram shifts | A handover note between shifts

Think of workers in shifts. Each new one begins with an **empty head** and finds everything needed on the table:

1. **A list of tasks** in a file, each with a test and a status.
2. **Progress notes:** what was done, what comes next, what didn’t work.
3. **Version control:** a clean state after every finished piece.

Each shift: read the notes → check that everything still works → do **one** task → test → save → write the note → end.

```py run Survive a crash
import json, pathlib, tempfile
folder = pathlib.Path(tempfile.mkdtemp()); book = folder / "progress.json"
def shift(crash_at=None):
    state = json.loads(book.read_text()) if book.exists() else {"done": [], "todo": ["login", "cart", "payment", "search"]}
    for task in list(state["todo"]):
        if task == crash_at: raise RuntimeError("server restarted")
        state["todo"].remove(task); state["done"].append(task)
        tmp = book.with_suffix(".tmp"); tmp.write_text(json.dumps(state)); tmp.replace(book)      # all or nothing
    return state
try: shift(crash_at="payment")
except RuntimeError as e: print("crash:", e, "| saved:", json.loads(book.read_text())["done"])
print("new shift:", shift())
```

## Nothing twice

After a crash, the last step runs again. If it was a payment, that’s bad. Give each action a **unique key**, so that the other side recognises a repeat (**idempotency**). Tools for **durable execution** (Temporal, DBOS, Restate) record every step and replay it.

## A check from outside

The one who did the work shouldn’t be the one who accepts it. Tests, or a second agent with a fresh view and the original task.

## Cost and time

```py run What does it cost until it’s right?
def per_success(cost, rate): return cost / rate
for name, cost, rate in (("small model", 0.40, 0.35), ("medium", 1.20, 0.75), ("large", 4.00, 0.92)):
    print(f"{name:<12} ${cost:.2f} a run, {rate:.0%} succeed → ${per_success(cost, rate):.2f} for each success, plus {1 - rate:.0%} failures that someone must notice")
```

By this sum alone, the small model wins. But it leaves the most failures behind, and the time people spend finding them often costs more than the model.

- [Caching](#inference) is worth most here, since the same beginning is read hundreds of times.
- A large model for the plan, small ones for simple steps.
- Limits for steps and money, for each task.

## A harness ages

Every aid was built because a model couldn’t do something. With each new model, test what you can **take away**.

?? An agent is to work through 200 tasks overnight. What’s the most important precaution?
- The largest context window
+ Save the state after each task, so a fresh start can carry on
- A longer system prompt
>> Something will go wrong during the night. Then only what’s been saved counts.

@src Anthropic: Effective harnesses for long-running agents | https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents
@src Temporal: Durable execution | https://docs.temporal.io/evaluate/understanding-temporal
@src METR: Measuring AI ability to complete long tasks | https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/
