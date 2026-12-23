# Promptuary AI

A free course on AI and data science, from the first line of Python to agents: [ai.promptuary.in](https://ai.promptuary.in). Part of [Promptuary](https://promptuary.in).

198 lessons in 21 modules: maths, statistics, data, machine learning, deep learning, vision, language, transformers, generative models, graphs, reinforcement learning, language models, building with them, agents, running models, responsible AI, and projects. With drawings you step through, charts you can move, examples that were really run, a question in every lesson, practice quizzes and flash cards.

It is a static page. Nothing is uploaded: your progress stays in your browser.

## Work on it

```bash
npm install
npm start                      # http://localhost:8600, builds again when content/ changes
uv run tools/run.py            # runs new or changed Python examples and records what they print
npm run check                  # every lesson in real Chrome, in about a minute
npm run links                  # opens every outside link
```

The lessons are in `content/`. How they are written is explained in [CLAUDE.md](CLAUDE.md).
