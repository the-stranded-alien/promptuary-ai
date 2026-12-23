# Promptuary AI

The course on AI and data science at `ai.promptuary.in`. Kind `course`, amber, logo from `../brand/logos/ai.svg`. Every push to `main` checks and deploys `site/`, and only that, to GitHub Pages. Two looks, for every theme: **Calm** (the default, `kit/calm.css`: thin lines, no shadows, made for long reading) and **Bold** (`kit/kit.css`: ink lines, flat fills, hard shadows), chosen in Settings, Appearance. Check both after a change. Sepia works with both. The rules in `../CLAUDE.md` and `../brand/BRAND.md` apply. This file adds what is special here. How the three courses share their engine, and how to add a lesson, a path or a feature, is in the `promptuary-learn` skill (`../.claude/skills/promptuary-learn/SKILL.md`).

## Commands

```bash
npm start                      # the page at http://localhost:8600, built again when content/ changes
uv run tools/run.py            # new or changed examples → content/outputs.json (--all, or --check to compare)
node tools/kit/build.mjs       # content/ → site/ (--check changes nothing and fails if site/ is old)
node tools/kit/check.mjs       # every lesson in real Chrome (--only look1,sizes,use; --shots <folder>)
node tools/kit/links.mjs       # every outside link
npm run assets                 # icons and libraries, after changing the lists. Needs ../brand
```

`site/kit/`, `tools/kit/` and `tests/kit/` are copies of `../learn-kit`, shared by the three courses. Never edit them here: change `../learn-kit`, then run `../scripts/sync-learn-kit.sh --write`. `site/config.js` has the name, the words, the version (same as in `package.json`), the release notes and the storage names. `site/style.css` has only what this course needs beyond `kit/kit.css`. `tools/course.mjs` says what the tools need to know. `npm test` reads what earlier versions stored (`tests/saved-data.json`: never change it).

After changing a lesson: run, build, check. Commit `content/outputs.json` and `site/` with it: CI does not run Python.

## Lessons: `content/NN-*.md`

- `%%` starts a module. `=== id | Name | level | needs` starts a lesson. Level 1 to 3; 0 is a page that isn't a lesson. The first paragraph is the lead. Ids are saved as people's progress: never rename one.
- ```` ```py run Title ```` is run and shown with its output. Without `run` it is only shown. Examples must be seeded, print the same every time, and finish in seconds. Read what they print before writing about it.
- `$…$` and `$$…$$` are formulas, turned into MathML by the build.
- `@diagram name | Heading`, `@chart name | Heading`, `!!!` something to remember, `@src Title | https://…`. Every lesson with a level needs a source.
- A question: `??`, then `-` wrong and `+` right answers (exactly one), then `>>` why.
- `[text](#lesson-id)` links to a lesson. The build stops at a bad link.
- `paths.txt` and `glossary.txt` hold the paths and the glossary, which also makes the flash cards. `course.json` holds the date of the last check of the facts: change it only after really checking them.

## Drawings and charts

- `site/scenes.js` explains its short language at the top. Three columns fit a page, five scroll. Every arrow a step uses needs a line. Drawings don't show formulas.
- `site/chart-list.js`: `draw()` gets the slider values and returns the ECharts option and one sentence with the result. Every slider must change the sentence. Fixed random numbers only. A curve that isn't calculated from a real rule says that it is a sketch.
- `site/course.js`, `site/chapters/`, `search.json`, `questions.json`, `words.json`, `sw.js`, `icons.js`, `vendor/` and `promptuary.css` are made or copied. Don't edit them by hand.

## Look

Each part of the course has its colour (`colour` in the `%%` line). In `main`, sizes use the `--fs-*` tokens or `calc(… * var(--s, 1))`, or they won't follow Settings, Reading.

## Writing

Plain words, short sentences, British spelling. Say what a method is for before how it works, and when not to use it. No product recommendations: name several, or none. Numbers come from a source or from running the example.

## Don't change

The storage names in `site/config.js` (`ai-read`, `ai-theme`, …): they hold people's progress.

## Addresses

Every lesson is a real page, such as `/vectors/`, written by the build from `tools/kit/page.template.html`. Never edit `<lesson>/index.html`, `index.html`, `404.html`, `sitemap.xml`, `robots.txt`, `built.js` or `sw.js` by hand: run `npm run build`. In the lessons a link is still `#id` or `#id/section`; the build and the page turn it into an address. Old links such as `/#id/section` must work for ever. A lesson that gets a new id loses its links, so don't rename one.
