// What the tools in tools/kit/ need to know about this course.
import { python } from './python.mjs'
import { esc } from '../site/kit/text.js'
export default {
  id: 'ai', site: 'site', port: 8600,
  run: 'uv run tools/run.py', // records what the examples print
  curly: false,
  highlight: (lang, code) => (lang === 'py' ? python(code) : esc(code)),
  scenes: async () => (await import('../site/scenes.js')).SCENES,
  page: { // what search engines and shared links say
    description: "A free course on AI and data science, from the first line of Python to agents. Lessons with drawings, charts you can move, code that was really run, and quizzes.",
    share: "Promptuary AI: a free course on AI and data science",
  },
  check: { // which lessons the browser check tries
    done: 'numpy', next: ['vectors', 'matrices'], find: 'grouped-query', drawing: 'self-attention', offline: 'transformer-block',
    pictures: [['welcome', 1280], ['paths', 1280], ['map', 1280], ['self-attention', 1280], ['gradient-descent', 1280], ['numpy', 1280], ['welcome', 390], ['self-attention', 390], ['bayesian', 390]],
  },
}
