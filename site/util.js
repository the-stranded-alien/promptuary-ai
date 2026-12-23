export const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

const TOKENS = /("""[\s\S]*?"""|'''[\s\S]*?''')|(#.*)|([fr]?"(?:\\.|[^"\\\n])*"|[fr]?'(?:\\.|[^'\\\n])*')|(^\s*@[\w.]+)|\b(and|as|async|await|break|class|continue|def|del|elif|else|except|False|finally|for|from|if|import|in|is|lambda|None|not|or|pass|raise|return|True|try|while|with|yield)\b|\b(\d+(?:\.\d+)?)\b/gm;
export function python(source) {
  let out = "", at = 0;
  for (const m of source.matchAll(TOKENS)) {
    const kind = m[1] ? "m" : m[2] ? "m" : m[3] ? "s" : m[4] ? "d" : m[5] ? "k" : "n";
    out += esc(source.slice(at, m.index)) + `<span class="${kind}">${esc(m[0])}</span>`;
    at = m.index + m[0].length;
  }
  return out + esc(source.slice(at));
}
