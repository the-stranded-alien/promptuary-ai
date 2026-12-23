// Every chart of the course. draw() gets the slider values and returns the picture and one sentence that says what it shows.
// All numbers are calculated here, from the rule the lesson explains. Where a curve is only a sketch, the sentence says so.
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const V = () => css("--pr-violet-ink"), M = () => css("--pr-magenta"), C = () => css("--pr-coral"), A = () => css("--pr-amber"), T = () => css("--pr-teal"), INK = () => css("--text-1"), DIM = () => css("--text-4");
const n = (v, digits = 0) => (+v.toFixed(digits) || 0).toLocaleString("en-GB", { minimumFractionDigits: 0, maximumFractionDigits: digits }), pct = (v, digits = 0) => `${n(v * 100, digits)}%`;
const range = (from, to, count = 121) => Array.from({ length: count }, (_, i) => from + ((to - from) * i) / (count - 1)), curve = (f, from, to, count) => range(from, to, count).map((x) => [x, f(x)]);
const sum = (list) => list.reduce((a, b) => a + b, 0), mean = (list) => sum(list) / list.length, clip = (v, a, b) => Math.max(a, Math.min(b, v)), sig = (z) => 1 / (1 + Math.exp(-z));
const soft = (z, t = 1) => { const top = Math.max(...z), e = z.map((v) => Math.exp((v - top) / t)), s = sum(e); return e.map((v) => v / s); };
/** Random numbers that are the same on every visit. */
const dice = (seed) => { let a = seed; const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return { r, g: () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()) }; };
const bell = (x, m = 0, s = 1) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI));
/** The normal curve up to z (Zelen and Severo). */
const phi = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), p = bell(z) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };
const logGamma = (x) => { const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.001208650973866179, -0.000005395239384953]; let y = x, t = x + 5.5; t -= (x + 0.5) * Math.log(t); return -t + Math.log((2.5066282746310005 * (1.000000000190015 + sum(c.map((v) => v / ++y)))) / x); };
const choose = (a, b) => Math.exp(logGamma(a + 1) - logGamma(b + 1) - logGamma(a - b + 1));

const ln = (name, data, color, more = {}) => ({ name, type: "line", data, smooth: false, showSymbol: false, itemStyle: { color }, ...more, lineStyle: { width: 3, color, ...more.lineStyle } });
const sc = (name, data, color, size = 12, more = {}) => ({ name, type: "scatter", data, symbolSize: size, itemStyle: { color, borderColor: css("--ink-line"), borderWidth: 1.5 }, ...more });
const dash = { lineStyle: { type: "dashed", width: 2 } };
/** Two number axes. x and y are [name, min, max]. */
const plot = (series, x = [], y = [], more = {}) => ({
  legend: { show: series.filter((s) => s.name).length > 1, top: 0, data: series.filter((s) => s.name).map((s) => s.name) }, tooltip: { trigger: "item", formatter: (p) => `${p.seriesName ? `${p.seriesName}<br>` : ""}${(Array.isArray(p.value) ? p.value : [p.value]).slice(0, 2).map((v) => (typeof v === "number" ? n(v, 3) : v)).join(" · ")}` },
  grid: { left: 12, right: 24, top: series.filter((s) => s.name).length > 1 ? 56 : 28, bottom: x[0] ? 32 : 12, containLabel: true },
  xAxis: { type: "value", name: x[0], nameLocation: "middle", nameGap: 28, min: x[1], max: x[2], scale: true, splitLine: { show: false }, ...more.xAxis },
  yAxis: { type: "value", name: y[0], nameLocation: "end", nameTextStyle: { align: "left" }, min: y[1], max: y[2], scale: true, ...more.yAxis }, series,
});
/** Lying bars: rows of [name, value, colour]. */
const bars = (rows, show = (v) => n(v, 2), max) => ({
  grid: { left: 8, right: 74, top: 8, bottom: 8, containLabel: true }, xAxis: { type: "value", max, axisLabel: { formatter: show, hideOverlap: true } }, tooltip: { trigger: "item", valueFormatter: show },
  yAxis: { type: "category", inverse: true, data: rows.map((r) => r[0]), axisLabel: { width: 130, overflow: "break", color: INK() } },
  series: [{ type: "bar", barMaxWidth: 30, data: rows.map(([, value, color]) => ({ value, itemStyle: { color: color || V(), borderColor: css("--ink-line"), borderWidth: 2, borderRadius: 0 } })), label: { show: true, position: "right", color: INK(), fontWeight: 700, formatter: ({ value }) => show(value) } }],
});
const columns = (names, values, color, x, y, more = {}) => ({ grid: { left: 12, right: 20, top: 32, bottom: 32, containLabel: true }, tooltip: { trigger: "item" }, xAxis: { type: "category", data: names, name: x, nameLocation: "middle", nameGap: 28 }, yAxis: { type: "value", name: y, nameTextStyle: { align: "left" }, ...more }, series: [{ type: "bar", data: values, barMaxWidth: 46, itemStyle: { color, borderColor: css("--ink-line"), borderWidth: 1.5, borderRadius: 0 } }] });
const pick = (label, ...names) => [label, names.map((t) => [t])];

// --- data used by several charts ---
const TWO = (() => { const d = dice(5); return Array.from({ length: 60 }, (_, i) => { const c = i % 2; return [clip((c ? 6.3 : 3.7) + d.g() * 1.5, 0.3, 9.7), clip((c ? 6 : 4) + d.g() * 1.6, 0.3, 9.7), c]; }); })();
const LINE = (() => { const d = dice(3); return range(1, 9, 12).map((x) => [x, 2 + 0.8 * x + d.g() * 0.9]); })();
const BEST = (() => { const mx = mean(LINE.map((p) => p[0])), my = mean(LINE.map((p) => p[1])), w = sum(LINE.map(([x, y]) => (x - mx) * (y - my))) / sum(LINE.map(([x]) => (x - mx) ** 2)); return [w, my - w * mx]; })();
const split = (points, k) => points.filter((p) => p[2] === k).map((p) => p.slice(0, 2));
/** Least squares with powers of x, by Gaussian elimination. */
const powers = (points, degree) => {
  const m = degree + 1, a = Array.from({ length: m }, (_, i) => [...Array.from({ length: m }, (_, j) => sum(points.map(([x]) => x ** (i + j))) + (i === j ? 1e-9 : 0)), sum(points.map(([x, y]) => y * x ** i))]);
  for (let i = 0; i < m; i++) { let p = i; for (let r = i; r < m; r++) if (Math.abs(a[r][i]) > Math.abs(a[p][i])) p = r; [a[i], a[p]] = [a[p], a[i]]; for (let r = 0; r < m; r++) if (r !== i) { const f = a[r][i] / a[i][i]; for (let c = i; c <= m; c++) a[r][c] -= f * a[i][c]; } }
  const w = a.map((row, i) => row[m] / row[i]); return (x) => w.reduce((s, v, i) => s + v * x ** i, 0);
};
const WAVE = (() => { const d = dice(11), f = (x) => Math.sin(3 * x); return { f, train: range(-0.95, 0.95, 14).map((x) => [x, f(x) + d.g() * 0.3]), test: range(-0.92, 0.92, 40).map((x) => [x, f(x) + d.g() * 0.3]) }; })();
const rmse = (f, points) => Math.sqrt(mean(points.map(([x, y]) => (f(x) - y) ** 2)));

export const CHARTS = {
  // --- mathematics and statistics ---
  anscombe: { height: 320, choices: pick("Data set", "I", "II", "III", "IV"), draw({ choice }) {
    const x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], ys = [[8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68], [9.14, 8.14, 8.74, 8.77, 9.26, 8.1, 6.13, 3.1, 9.13, 7.26, 4.74], [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73], [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.5, 5.56, 7.91, 6.89]];
    const xs = choice === 3 ? x.map((_, i) => (i === 7 ? 19 : 8)) : x;
    return { option: plot([sc("", xs.map((v, i) => [v, ys[choice][i]]), V(), 14), ln("", [[3, 4.5], [20, 13]], DIM(), dash)], ["x", 2, 20], ["y", 2, 14]), says: `Mean 7.50, correlation 0.82, and the same best line as the other three. ${["Here the summary fits.", "But this is a curve.", "But one outlier bends the line.", "But a single point creates the whole relation."][choice]}` };
  } },
  "dot-product": { height: 340, sliders: [["angle", "Angle of the second arrow, in degrees", 0, 180, 40, 5], ["length", "Its length", 0.5, 2, 1.5, 0.1]], draw({ angle, length }) {
    const r = (angle * Math.PI) / 180, b = [length * Math.cos(r), length * Math.sin(r)], dot = 2 * b[0];
    return { option: plot([ln("a, length 2", [[0, 0], [2, 0]], V(), { lineStyle: { width: 6 } }), ln("b", [[0, 0], b], C(), { lineStyle: { width: 6 } }), ln("Shadow of b on a", [[0, 0], [b[0], 0]], A(), { lineStyle: { width: 10, opacity: 0.6 } })], ["", -2.2, 2.2], ["", -0.4, 2.2]), says: `a · b = 2 × ${n(length, 1)} × cos ${angle}° = ${n(dot, 2)}, and the cosine similarity is ${n(Math.cos(r), 2)}. ${angle < 80 ? "Both point in a similar direction." : angle <= 100 ? "Nearly at a right angle: they have little in common." : "They point in opposite directions."}` };
  } },
  "matrix-moves": { height: 360, sliders: [["a", "a", -2, 2, 1.5, 0.25], ["b", "b", -2, 2, 0.5, 0.25], ["c", "c", -2, 2, 0, 0.25], ["d", "d", -2, 2, 1, 0.25]], draw({ a, b, c, d }) {
    const go = ([x, y]) => [a * x + b * y, c * x + d * y], square = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], det = a * d - b * c;
    return { option: plot([ln("Before", square, DIM(), dash), ln("After", square.map(go), V(), { lineStyle: { width: 4 } }), ln("Where (1, 0) lands", [[0, 0], [a, c]], C()), ln("Where (0, 1) lands", [[0, 0], [b, d]], T())], ["", -4, 4], ["", -4, 4]), says: `The matrix [${a} ${b}; ${c} ${d}] has the determinant ${n(det, 2)}. ${Math.abs(det) < 1e-9 ? "The square is squashed flat, and that can’t be undone." : `Areas get ${n(Math.abs(det), 2)} times as large${det < 0 ? ", and left and right are swapped" : ""}.`}` };
  } },
  "svd-rank": { height: 300, sliders: [["k", "Directions kept", 1, 12, 3]], draw({ k }) {
    const s = Array.from({ length: 12 }, (_, i) => 40 * 0.62 ** i + 0.6), all = sum(s.map((v) => v * v)), kept = sum(s.slice(0, k).map((v) => v * v)) / all;
    const o = columns(s.map((_, i) => i + 1), s.map((value, i) => ({ value, itemStyle: { color: i < k ? V() : css("--surface-3") } })), V(), "Direction", "Singular value");
    return { option: o, says: `The first ${k} of 12 directions hold ${pct(kept, 1)} of the squares. For a table with 1,000 rows and 500 columns, that means storing ${n(k * 1501)} numbers instead of 500,000.` };
  } },
  slope: { height: 320, sliders: [["x", "x", -2, 2, 1, 0.1], ["h", "Step h", 0.01, 2, 1, 0.01]], draw({ x, h }) {
    const f = (v) => v * v, m = (f(x + h) - f(x)) / h;
    return { option: plot([ln("x²", curve(f, -2.5, 4), V()), ln("Line through two points", [[-2.5, f(x) + m * (-2.5 - x)], [4, f(x) + m * (4 - x)]], C(), { lineStyle: { width: 2 } }), sc("", [[x, f(x)], [x + h, f(x + h)]], A(), 14)], ["x", -2.5, 4], ["", -4, 16]), says: `Between ${n(x, 1)} and ${n(x + h, 2)}, the slope is ${n(m, 2)}. The derivative at ${n(x, 1)} is 2x = ${n(2 * x, 1)}. ${h <= 0.05 ? "They nearly agree." : "Make h smaller, and the two meet."}` };
  } },
  "learning-rate": { height: 320, sliders: [["rate", "Learning rate", 0.02, 1.1, 0.1, 0.02]], draw({ rate }) {
    let x = 4; const path = [[4, 16]]; for (let i = 0; i < 20; i++) { x -= rate * 2 * x; path.push([clip(x, -30, 30), Math.min(x * x, 900)]); }
    const end = Math.abs(x);
    return { option: plot([ln("Loss", curve((v) => v * v, -6, 6), DIM()), ln("Steps", path.filter((p) => Math.abs(p[0]) <= 6), V(), { showSymbol: true, symbolSize: 9, lineStyle: { width: 2 } })], ["Weight", -6, 6], ["Loss", 0, 36]), says: `After 20 steps with a rate of ${rate}, the weight is ${end > 1000 ? "far outside the picture" : end < 0.001 ? "practically 0" : n(x, 3)}. ${rate > 1 ? "Each step is larger than the last: it explodes." : rate > 0.5 ? "It jumps over the bottom each time." : rate < 0.06 ? "Safe, but slow." : "It arrives quickly."}` };
  } },
  bayes: { height: 240, sliders: [["ill", "People who are ill, in %", 0.1, 30, 1, 0.1], ["finds", "The test finds the illness in %", 50, 100, 90, 1], ["false_", "False alarms among healthy people in %", 0, 20, 9, 0.5]], draw({ ill, finds, false_ }) {
    const right = 100 * ill * (finds / 100), wrong = (10000 - 100 * ill) * (false_ / 100), p = right / (right + wrong);
    return { option: bars([["Ill and positive", right, C()], ["Healthy, but positive", wrong, A()]], (v) => n(v)), says: `Of 10,000 people, ${n(right + wrong)} test positive, and ${n(right)} of them are ill. So a positive test means a ${pct(p, 1)} chance of being ill.` };
  } },
  distributions: { height: 320, sliders: [["m", "Middle", -3, 3, 0, 0.5], ["s", "Spread", 0.5, 3, 1, 0.1]], choices: pick("Shape", "Normal", "Uniform", "Exponential"), draw({ m, s, choice }) {
    const f = [(x) => bell(x, m, s), (x) => (Math.abs(x - m) <= s * Math.sqrt(3) ? 1 / (2 * s * Math.sqrt(3)) : 0), (x) => (x >= m - s ? Math.exp(-(x - m + s) / s) / s : 0)][choice];
    const inside = [0.6827, 1 / Math.sqrt(3), 1 - Math.exp(-2)][choice];
    return { option: plot([ln("", curve(f, -10, 10, 401), V(), { areaStyle: { opacity: 0.25 } })], ["", -10, 10], ["Density", 0, 1]), says: `Mean ${n(m, 1)}, standard deviation ${n(s, 1)}. Between ${n(m - s, 1)} and ${n(m + s, 1)}, one spread on each side, lie ${pct(inside)} of the values.` };
  } },
  entropy: { height: 300, sliders: [["p", "Chance of heads, in %", 0, 100, 50, 1]], draw({ p }) {
    const h = (q) => (q <= 0 || q >= 1 ? 0 : -q * Math.log2(q) - (1 - q) * Math.log2(1 - q)), v = h(p / 100);
    return { option: plot([ln("", curve(h, 0, 1), V()), sc("", [[p / 100, v]], C(), 16)], ["Chance of heads", 0, 1], ["Bits", 0, 1.1]), says: `With a ${p}% chance of heads, one toss holds ${n(v, 2)} ${n(v, 2) === "1" ? "bit" : "bits"}. ${v > 0.99 ? "That is the maximum: you can’t guess it." : v < 0.01 ? "You know the result beforehand." : "The surer the result, the less you learn from it."}` };
  } },
  clt: { height: 320, sliders: [["k", "Dice in each average", 1, 30, 2]], draw({ k }) {
    let p = [1]; for (let i = 0; i < k; i++) { const q = Array(p.length + 5).fill(0); p.forEach((v, a) => { for (let f = 0; f < 6; f++) q[a + f] += v / 6; }); p = q; }
    const spread = Math.sqrt(35 / 12 / k);
    return { option: plot([ln("Average of the dice", p.map((v, i) => [(i + k) / k, v * k]), V(), { showSymbol: k < 8, symbolSize: 8, areaStyle: { opacity: 0.25 } }), ln("Normal curve", curve((x) => bell(x, 3.5, spread), 1, 6), C(), dash)], ["Average", 1, 6], ["Density", 0]), says: `The average of ${k} ${k === 1 ? "die" : "dice"} is 3.5 with a spread of ${n(spread, 2)}. ${k < 3 ? "The shape isn’t a bell yet." : "The shape is close to a bell, though a single die is flat."} Four times as many dice halve the spread.` };
  } },
  likelihood: { height: 300, sliders: [["tosses", "Tosses", 5, 100, 10, 5], ["heads", "Heads, in %", 0, 100, 70, 10], ["p", "Your guess for the coin, in %", 1, 99, 50, 1]], draw({ tosses, heads, p }) {
    const h = Math.round((tosses * heads) / 100), f = (q) => (q <= 0 ? +(h === 0) : q >= 1 ? +(h === tosses) : Math.exp(h * Math.log(q) + (tosses - h) * Math.log(1 - q)) * choose(tosses, h)), best = h / tosses;
    return { option: plot([ln("", curve(f, 0, 1, 201), V()), sc("", [[p / 100, f(p / 100)]], C(), 16)], ["Chance of heads", 0, 1], ["Likelihood", 0]), says: `${h} heads in ${tosses} tosses. A coin with ${p}% would give exactly that in ${pct(f(p / 100), 1)} of cases. The best explanation is ${pct(best)}, with ${pct(f(best), 1)}.` };
  } },
  intervals: { height: 380, sliders: [["size", "People in each study", 10, 200, 40, 10], ["level", "Confidence, in %", 50, 99, 95, 1]], draw({ size, level }) {
    const d = dice(7), z = (() => { let a = 0, b = 5; for (let i = 0; i < 40; i++) { const m = (a + b) / 2; phi(m) * 2 - 1 < level / 100 ? (a = m) : (b = m); } return a; })(), half = (z * 15) / Math.sqrt(size);
    const all = Array.from({ length: 50 }, (_, i) => { const m = 100 + (d.g() * 15) / Math.sqrt(size); return { i, m, hit: Math.abs(m - 100) <= half }; }), miss = all.filter((s) => !s.hit).length;
    return { option: plot([...all.map((s) => ({ type: "line", smooth: false, data: [[s.m - half, s.i], [s.m + half, s.i]], showSymbol: false, silent: true, lineStyle: { width: 3, color: s.hit ? T() : C() } })), { type: "line", smooth: false, data: [[100, -1], [100, 50]], showSymbol: false, silent: true, lineStyle: { color: INK(), type: "dashed", width: 2 } }], ["", 80, 120], ["", -1, 50], { yAxis: { show: false } }), says: `${50 - miss} of 50 intervals contain the true value 100, and ${miss} ${miss === 1 ? "misses" : "miss"} it. Each is ${n(2 * half, 1)} wide. Over many studies, ${level}% would contain it.` };
  } },
  "many-tests": { height: 300, sliders: [["tests", "Tests", 1, 100, 20], ["alpha", "Limit α, in %", 1, 10, 5, 1]], draw({ tests, alpha }) {
    const f = (k) => 1 - (1 - alpha / 100) ** k, fair = 1 - (1 - alpha / 100 / tests) ** tests;
    return { option: plot([ln("At least one false alarm", curve(f, 1, 100, 100), C()), sc("", [[tests, f(tests)]], V(), 16)], ["Number of tests", 0, 100], ["Chance", 0, 1]), says: `With ${tests} ${tests === 1 ? "test" : "tests"} of things that do nothing, the chance of at least one “discovery” is ${pct(f(tests))}. With Bonferroni’s correction, it is ${pct(fair, 1)}.` };
  } },
  "sample-size": { height: 300, sliders: [["base", "Buyers now, in %", 1, 50, 5, 1], ["lift", "Improvement you want to see, in %", 2, 50, 10, 1]], draw({ base, lift }) {
    const p = base / 100, need = (l) => (16 * p * (1 - p)) / (p * l) ** 2;
    return { option: plot([ln("", curve((l) => need(l / 100), 2, 50, 97), V()), sc("", [[lift, need(lift / 100)]], C(), 16)], ["Relative improvement, in %", 0, 50], ["Users in each group"], { yAxis: { type: "log", scale: false } }), says: `From ${base}% to ${n(base * (1 + lift / 100), 2)}% buyers: about ${n(need(lift / 100))} users in each group. For half that improvement, ${n(need(lift / 200))}.` };
  } },
  "beta-update": { height: 320, sliders: [["heads", "Heads seen", 0, 50, 7], ["tails", "Tails seen", 0, 50, 3], ["prior", "Strength of your belief that it is fair", 1, 50, 2]], draw({ heads, tails, prior }) {
    const beta = (a, b) => (x) => (x <= 0 || x >= 1 ? 0 : Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) + logGamma(a + b) - logGamma(a) - logGamma(b))), a = prior + heads, b = prior + tails, m = a / (a + b), s = Math.sqrt((m * (1 - m)) / (a + b + 1));
    return { option: plot([ln("Before", curve(beta(prior, prior), 0.002, 0.998, 200), DIM(), dash), ln("After", curve(beta(a, b), 0.002, 0.998, 200), V(), { areaStyle: { opacity: 0.25 } })], ["Chance of heads", 0, 1], ["Belief", 0]), says: `After ${heads} heads and ${tails} tails, you expect ${pct(m)} ± ${n(200 * s)} points. The data alone says ${heads + tails ? pct(heads / (heads + tails)) : "nothing yet"}. ${prior > 9 ? "Your strong belief needs many tosses to move." : "Your weak belief moves quickly."} (Strength ${prior})` };
  } },
  "story-chart": { height: 300, choices: pick("Version", "Everything at once", "One message"), draw({ choice }) {
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"], rows = { Pune: [410, 420, 430, 610, 680, 720], Delhi: [520, 515, 530, 525, 520, 530], Mumbai: [610, 600, 615, 605, 620, 610], Nagpur: [220, 230, 225, 235, 230, 240] }, tone = { Pune: V(), Delhi: C(), Mumbai: T(), Nagpur: A() };
    return { option: { legend: { show: !choice, top: 0 }, tooltip: { trigger: "axis" }, grid: { left: 12, right: choice ? 70 : 20, top: 40, bottom: 12, containLabel: true }, xAxis: { type: "category", data: months, boundaryGap: false }, yAxis: { type: "value", name: "Orders", nameTextStyle: { align: "left" }, splitLine: { show: !choice } },
      series: Object.entries(rows).map(([name, data]) => ({ name, type: "line", smooth: false, data, showSymbol: !choice, symbolSize: 8, itemStyle: { color: choice && name !== "Pune" ? DIM() : tone[name] }, lineStyle: { width: choice && name === "Pune" ? 5 : 2, color: choice && name !== "Pune" ? DIM() : tone[name] }, endLabel: { show: !!choice, formatter: "{a}", color: INK(), fontWeight: name === "Pune" ? 700 : 400 } })) }, says: choice ? "The message: since the new shop opened in April, orders in Pune have risen by two thirds. The other cities are there only for comparison." : "Four colours, a legend and all points. Nothing is wrong, but the reader has to search for the message." };
  } },

  // --- classical machine learning ---
  "fit-line": { height: 320, sliders: [["w", "Slope w", -1, 2, 0.2, 0.05], ["b", "Start b", 0, 8, 4, 0.1]], draw({ w, b }) {
    const f = (x) => w * x + b, err = (g) => mean(LINE.map(([x, y]) => (g(x) - y) ** 2)), best = err((x) => BEST[0] * x + BEST[1]);
    return { option: plot([sc("Data", LINE, V(), 13), ln("Your line", [[0, f(0)], [10, f(10)]], C()), ...LINE.map(([x, y]) => ({ type: "line", smooth: false, data: [[x, y], [x, f(x)]], showSymbol: false, silent: true, lineStyle: { color: A(), width: 2 } }))], ["", 0, 10], ["", -2, 14]), says: `Mean squared error ${n(err(f), 2)}. The best possible line has ${n(best, 2)}, with w = ${n(BEST[0], 2)} and b = ${n(BEST[1], 2)}. ${err(f) < best * 1.1 ? "You’re practically there." : "Keep going."}` };
  } },
  polynomial: { height: 320, sliders: [["degree", "Highest power of x", 1, 11, 1]], draw({ degree }) {
    const f = powers(WAVE.train, degree), a = rmse(f, WAVE.train), b = rmse(f, WAVE.test);
    return { option: plot([sc("Training", WAVE.train, V(), 12), sc("New points", WAVE.test, A(), 7), ln("Model", curve(f, -1, 1, 161).map(([x, y]) => [x, clip(y, -3, 3)]), C())], ["", -1, 1], ["", -2, 2]), says: `Up to the power ${degree}: the error is ${n(a, 2)} on the training points and ${n(b, 2)} on new ones. ${degree < 3 ? "Too stiff to follow the wave." : degree < 7 ? "A good fit." : "It now also follows the noise."}` };
  } },
  overfit: { height: 300, sliders: [["degree", "Size of the model (highest power of x)", 1, 11, 4]], draw({ degree }) {
    const all = range(1, 11, 11).map((d) => { const f = powers(WAVE.train, d); return [d, rmse(f, WAVE.train), rmse(f, WAVE.test)]; }), best = all.reduce((x, y) => (y[2] < x[2] ? y : x))[0], now = all[degree - 1];
    return { option: plot([ln("Training error", all.map((r) => [r[0], r[1]]), V(), { showSymbol: true, symbolSize: 8 }), ln("Test error", all.map((r) => [r[0], Math.min(r[2], 1)]), C(), { showSymbol: true, symbolSize: 8 }), { type: "line", smooth: false, data: [[degree, 0], [degree, 1]], showSymbol: false, silent: true, lineStyle: { type: "dashed", color: INK(), width: 2 } }], ["Size of the model", 1, 11], ["Error", 0, 1]), says: `Size ${degree}: training error ${n(now[1], 2)}, test error ${n(now[2], 2)}. ${degree < best ? "Still too simple." : degree === best ? "This is the lowest test error." : `The best was size ${best}. Beyond it, the model learns noise.`}` };
  } },
  descent: { height: 320, sliders: [["steps", "Steps", 0, 40, 6], ["rate", "Learning rate", 0.005, 0.058, 0.02, 0.001]], draw({ steps, rate }) {
    const mx = mean(LINE.map((p) => p[0])), at = (w) => mean(LINE.map(([x, y]) => (w * (x - mx) - (y - mean(LINE.map((p) => p[1])))) ** 2)), vx = mean(LINE.map(([x]) => (x - mx) ** 2));
    let w = -1.5; const path = [[w, at(w)]]; for (let i = 0; i < steps; i++) { w -= rate * 2 * vx * (w - BEST[0]) * 1.5; path.push([w, at(w)]); }
    return { option: plot([ln("Loss for each slope", curve(at, -2, 3.6), DIM()), ln("Your way down", path, V(), { showSymbol: true, symbolSize: 10, lineStyle: { width: 2 } })], ["Slope w", -2, 3.6], ["Loss", 0]), says: `After ${steps} steps, the slope is ${n(w, 3)} and the loss ${n(at(w), 3)}. The bottom is at ${n(BEST[0], 3)}. With a rate of ${rate}, each step leaves ${pct(Math.abs(1 - 3 * vx * rate))} of the distance.` };
  } },
  sigmoid: { height: 300, sliders: [["w", "Weight w", -5, 5, 1, 0.5], ["b", "Bias b", -10, 10, 0, 0.5]], draw({ w, b }) {
    const f = (x) => sig(w * x + b);
    return { option: plot([ln("", curve(f, -10, 10, 201), V()), ln("", [[-10, 0.5], [10, 0.5]], DIM(), dash)], ["x", -10, 10], ["Probability", 0, 1]), says: w ? `At x = 0, the probability is ${pct(f(0))}. It crosses 50% at x = ${n(-b / w, 2)}. ${Math.abs(w) > 3 ? "A large weight makes a sharp step." : "A small weight makes a gentle slope."} (w = ${w})` : `With w = 0, x has no influence. The probability is always ${pct(f(0))}.` };
  } },
  threshold: { height: 340, sliders: [["t", "Threshold, in %", 2, 98, 50, 1]], draw({ t }) {
    const q = t / 100, good = (x) => bell(x, 0.35, 0.15), badly = (x) => bell(x, 0.65, 0.15), fp = 900 * (1 - phi((q - 0.35) / 0.15)), tp = 100 * (1 - phi((q - 0.65) / 0.15));
    return { option: plot([ln("Real mails", curve(good, 0, 1), T(), { areaStyle: { opacity: 0.3 } }), ln("Spam", curve(badly, 0, 1), C(), { areaStyle: { opacity: 0.3 } }), ln("", [[q, 0], [q, 3]], INK(), dash)], ["Score of the model", 0, 1], ["", 0, 3]), says: `Of 100 spam mails, ${n(tp)} are caught. Of 900 real ones, ${n(fp)} are lost. Precision ${pct(tp / (tp + fp))}, recall ${pct(tp / 100)}.` };
  } },
  "ridge-lasso": { height: 320, sliders: [["power", "Strength λ (powers of ten)", -2, 2, -1, 0.1]], choices: pick("Method", "Ridge", "Lasso"), draw({ power, choice }) {
    const w = [3, -2, 1.2, 0.5, -0.2], names = ["w1", "w2", "w3", "w4", "w5"], tone = [V(), C(), T(), A(), M()], f = (v, l) => (choice ? Math.sign(v) * Math.max(0, Math.abs(v) - l) : v / (1 + l)), l = 10 ** power, now = w.map((v) => f(v, l));
    return { option: plot([...w.map((v, i) => ln(names[i], curve((p) => f(v, 10 ** p), -2, 2, 161), tone[i])), { type: "line", smooth: false, data: [[power, -2.2], [power, 3.2]], showSymbol: false, silent: true, lineStyle: { color: INK(), type: "dashed", width: 2 } }], ["λ, as a power of ten", -2, 2], ["Weight", -2.2, 3.2]), says: `λ = ${n(l, 2)}: the weights are ${now.map((v) => n(v, 2)).join(", ")}. ${choice ? `${now.filter((v) => v === 0).length} of 5 are exactly zero.` : "Ridge makes all of them smaller, but none exactly zero."}` };
  } },
  knn: { height: 360, sliders: [["k", "Neighbours k", 1, 41, 1, 2]], draw({ k }) {
    const ask = (x, y, skip) => { const near = TWO.map((p, i) => [(p[0] - x) ** 2 + (p[1] - y) ** 2, p[2], i]).filter((p) => p[2] !== skip).sort((a, b) => a[0] - b[0]).slice(0, k); return sum(near.map((p) => p[1])) / k; };
    const cells = [[], []]; for (let x = 0.25; x < 10; x += 0.5) for (let y = 0.25; y < 10; y += 0.5) cells[+(ask(x, y) > 0.5)].push([x, y]);
    const own = mean(TWO.map((p) => +((ask(p[0], p[1]) > 0.5) === !!p[2]))), left = mean(TWO.map((p, i) => +((ask(p[0], p[1], i) > 0.5) === !!p[2])));
    const area = (data, color) => ({ type: "scatter", data, symbol: "rect", symbolSize: 9, silent: true, itemStyle: { color, opacity: 0.28 } });
    return { option: plot([area(cells[0], V()), area(cells[1], C()), sc("Class A", split(TWO, 0), V()), sc("Class B", split(TWO, 1), C())], ["", 0, 10], ["", 0, 10]), says: `k = ${k}: right on ${pct(own)} of its own points, and on ${pct(left)} when each point is left out. ${k === 1 ? "Every point makes its own island." : k > 30 ? "The border is getting too coarse." : "The border gets smoother."}` };
  } },
  "svm-margin": { height: 340, sliders: [["c", "C, as a power of ten", -3, 2, -1, 0.5]], draw({ c }) {
    const data = TWO.map(([x, y, k]) => [x - 5, y - 5, k ? 1 : -1]), cost = 10 ** c; let w = [0.1, 0.1], b = 0, sw = [0, 0], sb = 0;
    for (let i = 1; i <= 4000; i++) { const lr = 1 / (i + 50) / 0.5, g = [w[0], w[1]]; let gb = 0; for (const [x, y, t] of data) if (t * (w[0] * x + w[1] * y + b) < 1) { g[0] -= cost * t * x; g[1] -= cost * t * y; gb -= cost * t; } const len = Math.max(1, Math.hypot(...g, gb) / 5); w = w.map((v, j) => v - (lr * g[j]) / len); b -= (lr * gb) / len; if (i > 3000) { sw = sw.map((v, j) => v + w[j] / 1000); sb += b / 1000; } }
    const line = (k) => [[0, 5 + (k - sb - sw[0] * -5) / sw[1]], [10, 5 + (k - sb - sw[0] * 5) / sw[1]]], width = 2 / Math.hypot(...sw), inside = data.filter(([x, y, t]) => t * (sw[0] * x + sw[1] * y + sb) < 1).length, wrong = data.filter(([x, y, t]) => t * (sw[0] * x + sw[1] * y + sb) < 0).length;
    return { option: plot([sc("Class A", split(TWO, 0), V()), sc("Class B", split(TWO, 1), C()), ln("", line(0), INK()), ln("", line(1), DIM(), dash), ln("", line(-1), DIM(), dash)].map((s) => ({ ...s, clip: true })), ["", 0, 10], ["", 0, 10]), says: `C = 10^${c}: the street is ${n(width, 1)} wide. ${inside} points are inside it or on the wrong side, and ${wrong} of them are misjudged.` };
  } },
  "boosting-steps": { height: 320, sliders: [["trees", "Trees", 0, 60, 3], ["rate", "Learning rate", 0.05, 1, 0.3, 0.05]], draw({ trees, rate }) {
    const data = WAVE.train, base = mean(data.map((p) => p[1])), stumps = []; let left = data.map((p) => p[1] - base);
    for (let i = 0; i < trees; i++) { let best = null; for (let c = 1; c < data.length; c++) { const l = mean(left.slice(0, c)), r = mean(left.slice(c)), e = sum(left.map((v, j) => (v - (j < c ? l : r)) ** 2)); if (!best || e < best.e) best = { e, at: (data[c - 1][0] + data[c][0]) / 2, l, r }; } stumps.push(best); left = left.map((v, j) => v - rate * (data[j][0] < best.at ? best.l : best.r)); }
    const f = (x) => base + rate * sum(stumps.map((s) => (x < s.at ? s.l : s.r)));
    return { option: plot([sc("Training", data, V(), 12), ln("Model", curve(f, -1, 1, 241), C(), { step: false }), ln("Truth", curve(WAVE.f, -1, 1), DIM(), dash)], ["", -1, 1], ["", -1.8, 1.8]), says: `${trees} trees with a rate of ${rate}: training error ${n(rmse(f, data), 2)}, error on new points ${n(rmse(f, WAVE.test), 2)}. ${trees ? "Each tree corrects a little of what was left." : "Without trees, the model says the mean everywhere."}` };
  } },
  reliability: { height: 320, choices: pick("Model", "Well calibrated", "Too sure", "Too careful"), draw({ choice }) {
    const f = [(p) => p, (p) => sig(0.45 * Math.log(p / (1 - p))), (p) => sig(2.2 * Math.log(p / (1 - p)))][choice], xs = range(0.05, 0.95, 10), gap = mean(xs.map((p) => Math.abs(f(p) - p)));
    return { option: plot([ln("Perfect", [[0, 0], [1, 1]], DIM(), dash), ln("Model", xs.map((p) => [p, f(p)]), V(), { showSymbol: true, symbolSize: 11 })], ["Promised probability", 0, 1], ["What happened", 0, 1]), says: `When the model says 85%, it happens in ${pct(f(0.85))} of cases. On average, promise and reality are ${n(gap * 100)} points apart. ${["You can take its numbers literally.", "It exaggerates in both directions.", "It is better than it claims."][choice]}` };
  } },
  "grid-random": { height: 340, choices: pick("Search", "Grid", "Random"), draw({ choice }) {
    const d = dice(21), good = (x) => 0.7 + 0.25 * Math.exp(-((x - 0.63) ** 2) / 0.008), pts = choice ? Array.from({ length: 9 }, (_, i) => [(i + d.r()) / 9, d.r()]) : [0.17, 0.5, 0.83].flatMap((x) => [0.17, 0.5, 0.83].map((y) => [x, y])), best = Math.max(...pts.map((p) => good(p[0])));
    return { option: plot([ln("How good (depends on x only)", curve(good, 0, 1).map(([x, y]) => [x, (y - 0.7) * 2 + 1.05]), DIM()), sc("Tries", pts, V(), 15), ln("", [[0, 1], [1, 1]], DIM(), { lineStyle: { width: 1 } })], ["The setting that matters", 0, 1], ["The one that doesn’t", 0, 1.6]), says: `Nine tries test ${choice ? "nine" : "only three"} different values of the setting that matters. The best result is ${pct(best, 1)}. The peak would be 95%.` };
  } },
  kmeans: { height: 360, sliders: [["round", "Round", 0, 8, 0], ["k", "Groups k", 2, 5, 3]], draw({ round, k }) {
    const d = dice(9), pts = Array.from({ length: 90 }, (_, i) => { const c = [[2.5, 7.5], [7.5, 7], [5, 2.5]][i % 3]; return [clip(c[0] + d.g(), 0.2, 9.8), clip(c[1] + d.g(), 0.2, 9.8)]; });
    let at = pts.slice(4, 4 + k).map((p) => [...p]), who = []; const assign = () => { who = pts.map((p) => at.reduce((b, c, i) => { const q = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2; return q < b[0] ? [q, i] : b; }, [Infinity, 0])); }; assign();
    for (let r = 0; r < round; r++) { at = at.map((c, i) => { const mine = pts.filter((_, j) => who[j][1] === i); return mine.length ? [mean(mine.map((p) => p[0])), mean(mine.map((p) => p[1]))] : c; }); assign(); }
    const tone = [V(), C(), T(), A(), M()];
    return { option: plot([...at.map((_, i) => sc("", pts.filter((_, j) => who[j][1] === i), tone[i], 9)), sc("", at, INK(), 22, { symbol: "diamond" })], ["", 0, 10], ["", 0, 10]), says: `Round ${round}, k = ${k}: the sum of squared distances is ${n(sum(who.map((w) => w[0])), 1)}. ${round ? "Points go to the nearest centre, and centres move to the middle of their points." : "The centres start at random points."}` };
  } },
  pca: { height: 340, sliders: [["angle", "Direction of the line, in degrees", 0, 175, 0, 5]], draw({ angle }) {
    const d = dice(13), pts = Array.from({ length: 50 }, () => { const a = d.g() * 2.2, b = d.g() * 0.7; return [a * 0.85 - b * 0.53, a * 0.53 + b * 0.85]; }), r = (angle * Math.PI) / 180, u = [Math.cos(r), Math.sin(r)], m = [mean(pts.map((p) => p[0])), mean(pts.map((p) => p[1]))];
    const shade = pts.map((p) => (p[0] - m[0]) * u[0] + (p[1] - m[1]) * u[1]), keep = sum(shade.map((v) => v * v)) / sum(pts.map((p) => (p[0] - m[0]) ** 2 + (p[1] - m[1]) ** 2));
    return { option: plot([sc("Points", pts, V(), 9), ln("Line", [-6, 6].map((k) => [m[0] + k * u[0], m[1] + k * u[1]]), INK(), { lineStyle: { width: 2 } }), sc("Shadows", shade.map((k) => [m[0] + k * u[0], m[1] + k * u[1]]), C(), 7)], ["", -6, 6], ["", -5, 5]), says: `At ${angle}°, the shadows keep ${pct(keep)} of the spread. ${keep > 0.88 ? "This is close to the first principal component." : "Turn the line until the shadows are as wide as possible."}` };
  } },
  "time-parts": { height: 320, sliders: [["trend", "Trend", 0, 3, 1, 0.25], ["season", "Weekly pattern", 0, 30, 15, 1], ["noise", "Noise", 0, 20, 5, 1]], draw({ trend, season, noise }) {
    const d = dice(17), g = Array.from({ length: 56 }, () => d.g()), t = g.map((_, i) => 100 + trend * i), s = g.map((_, i) => season * Math.sin((2 * Math.PI * i) / 7)), y = g.map((v, i) => t[i] + s[i] + noise * v), vs = (l) => { const m = mean(l); return mean(l.map((v) => (v - m) ** 2)); }, rest = vs(g.map((v) => noise * v)), se = vs(s);
    return { option: plot([ln("Sales", y.map((v, i) => [i, v]), V()), ln("Trend", t.map((v, i) => [i, v]), C(), dash)], ["Day", 0, 55], [""]), says: `Eight weeks, with ${n(trend * 7, 1)} more each week and a weekly swing of ±${season}. ${se + rest ? `Besides the trend, the pattern explains ${pct(se / (se + rest))} of the ups and downs` : "Besides the trend, there is nothing left"}. The noise is ${noise}.` };
  } },

  // --- deep learning ---
  "relu-sum": { height: 320, sliders: [["units", "Neurons", 1, 20, 3]], draw({ units }) {
    const f = (x) => Math.sin(x) * 1.2 + 0.3 * x, knots = range(0, 6.3, units + 1), ys = knots.map(f), g = (x) => { let i = 0; while (i < units - 1 && x > knots[i + 1]) i++; const t = (x - knots[i]) / (knots[i + 1] - knots[i]); return ys[i] + t * (ys[i + 1] - ys[i]); }, worst = Math.max(...range(0, 6.3, 400).map((x) => Math.abs(f(x) - g(x))));
    return { option: plot([ln("Wanted", curve(f, 0, 6.3), DIM(), dash), ln("Network", knots.map((x, i) => [x, ys[i]]), V(), { showSymbol: true, symbolSize: 8 })], ["", 0, 6.3], ["", -1, 3]), says: `${units} ReLU ${units === 1 ? "neuron gives a straight piece" : `neurons give ${units} straight pieces`}. The largest gap is ${n(worst, 2)}. Twice as many pieces make it about four times smaller.` };
  } },
  activations: { height: 320, choices: pick("Function", "Sigmoid", "Tanh", "ReLU", "Leaky ReLU", "GELU", "SiLU"), draw({ choice }) {
    const f = [sig, Math.tanh, (x) => Math.max(0, x), (x) => Math.max(0.01 * x, x), (x) => x * phi(x), (x) => x * sig(x)][choice], g = (x) => (f(x + 1e-3) - f(x - 1e-3)) / 2e-3, note = ["The steepest slope is only 0.25, so signals fade through many layers.", "Slope 1 in the middle, but flat outside.", "Slope 1 on the right, and 0 on the left.", "On the left, a tiny slope remains, so a neuron can’t die.", "Like ReLU, but smooth, with a small dip on the left.", "Almost the same shape as GELU."][choice];
    return { option: plot([ln("Function", curve(f, -4, 4, 161), V()), ln("Slope", curve(g, -4, 4, 161), C(), dash)], ["", -4, 4], ["", -1.2, 3]), says: `At −3 the slope is ${n(g(-3), 3)}, at 0.5 it is ${n(g(0.5), 2)}, and at 3 it is ${n(g(3), 3)}. ${note}` };
  } },
  losses: { height: 320, sliders: [["e", "Your error", -4, 4, 2, 0.1]], draw({ e }) {
    const s = (x) => x * x, a = Math.abs, h = (x) => (a(x) <= 1 ? (x * x) / 2 : a(x) - 0.5);
    return { option: plot([ln("Squared", curve(s, -4, 4), V()), ln("Absolute", curve(a, -4, 4), C()), ln("Huber", curve(h, -4, 4), T()), sc("", [[e, s(e)], [e, a(e)], [e, h(e)]], A(), 12)], ["Error", -4, 4], ["Loss", 0, 10]), says: `An error of ${n(e, 1)} costs ${n(s(e), 2)} squared, ${n(a(e), 2)} absolute and ${n(h(e), 2)} with Huber. Twice the error costs four times as much squared, but only about twice as much otherwise.` };
  } },
  optimisers: { height: 340, sliders: [["steps", "Steps", 1, 80, 20]], draw({ steps }) {
    const loss = ([x, y]) => (x * x) / 20 + y * y, grad = ([x, y]) => [x / 10, 2 * y], start = [-9, 2.5];
    const run = (rule) => { let p = [...start]; const m = [0, 0], v = [0, 0], path = [p]; for (let t = 1; t <= steps; t++) { const g = grad(p); p = p.map((c, i) => c + rule(g[i], i, t, m, v)); path.push(p); } return path; };
    const all = { SGD: run((g) => -0.9 * g), Momentum: run((g, i, t, m) => { m[i] = 0.85 * m[i] + g; return -0.12 * m[i]; }), RMSProp: run((g, i, t, m, v) => { v[i] = 0.9 * v[i] + 0.1 * g * g; return (-0.25 * g) / (Math.sqrt(v[i]) + 1e-6); }), Adam: run((g, i, t, m, v) => { m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.99 * v[i] + 0.01 * g * g; return (-0.4 * m[i]) / (1 - 0.9 ** t) / (Math.sqrt(v[i] / (1 - 0.99 ** t)) + 1e-6); }) };
    const ring = [0.3, 1, 2.2, 4, 6].map((c) => ({ type: "line", smooth: false, data: range(0, 2 * Math.PI, 60).map((a) => [Math.sqrt(20 * c) * Math.cos(a), Math.sqrt(c) * Math.sin(a)]), showSymbol: false, silent: true, lineStyle: { color: DIM(), width: 1, opacity: 0.6 } }));
    return { option: plot([...ring, ...Object.entries(all).map(([k, p], i) => ln(k, p, [DIM(), C(), T(), V()][i], { showSymbol: true, symbolSize: 5, lineStyle: { width: 2 } }))], ["", -11, 6], ["", -3, 3]), says: `Loss after ${steps} ${steps === 1 ? "step" : "steps"}: ${Object.entries(all).map(([k, p]) => `${k} ${n(loss(p.at(-1)), 3)}`).join(", ")}. The order depends on the settings and on the landscape, so test it.` };
  } },
  schedules: { height: 300, sliders: [["warm", "Warm-up, in % of the training", 0, 30, 5, 1]], choices: pick("After that", "Cosine", "Linear", "Steps", "Constant"), draw({ warm, choice }) {
    const w = warm / 100, f = (t) => { if (t < w) return t / w; const d = (t - w) / (1 - w); return [(1 + Math.cos(Math.PI * d)) / 2, 1 - d, d < 0.4 ? 1 : d < 0.75 ? 0.1 : 0.01, 1][choice]; };
    return { option: plot([ln("", curve(f, 0, 1, 301), V())], ["Share of the training", 0, 1], ["Learning rate (highest = 1)", 0, 1.05]), says: `${warm ? `The rate rises during the first ${warm}%.` : "No warm-up: it starts at full speed, which is risky for transformers."} In the middle it is at ${pct(f(0.5))}, and at 90% of the training at ${pct(f(0.9))}.` };
  } },
  "loss-curves": { height: 300, choices: pick("Situation", "Healthy", "Overfitting", "Too small", "Rate too high", "Rate too low"), draw({ choice }) {
    const d = dice(4), wob = Array.from({ length: 61 }, () => d.g()), tr = [(t) => 0.25 + 2 * Math.exp(-t / 9), (t) => 0.03 + 2.2 * Math.exp(-t / 9), (t) => 1.35 + 0.9 * Math.exp(-t / 6), (t) => 1.6 + 0.6 * Math.exp(-t / 5), (t) => 2.25 - 0.006 * t][choice], va = [(t) => 0.36 + 1.9 * Math.exp(-t / 9), (t) => 0.55 + 1.7 * Math.exp(-t / 8) + 0.0004 * Math.max(0, t - 14) ** 2, (t) => 1.42 + 0.85 * Math.exp(-t / 6), (t) => 1.75 + 0.6 * Math.exp(-t / 5), (t) => 2.28 - 0.0058 * t][choice], k = choice === 3 ? 0.22 : 0.02, make = (f, o) => range(0, 60, 61).map((t, i) => [t, f(t) + k * wob[(i + o) % 61]]);
    return { option: plot([ln("Training", make(tr, 0), V()), ln("Validation", make(va, 17), C())], ["Epoch", 0, 60], ["Loss", 0, 2.8]), says: ["Sketch: both fall and level off close together. Stop when the validation loss no longer improves.", "Sketch: training goes on falling, while validation rises again from about epoch 20. Keep the version from there, and regularise.", "Sketch: both level off early and high. The model is too weak, the features are missing, or there’s a bug.", "Sketch: the loss jumps around and doesn’t get down. Try a rate three to ten times lower.", "Sketch: after 60 epochs, hardly anything has happened. Try a rate ten times higher."][choice] };
  } },
  memory: { height: 260, sliders: [["b", "Weights, in billions", 1, 100, 7]], choices: pick("Stored in", "16 bits", "8 bits", "4 bits"), draw({ b, choice }) {
    const run = b * [2, 1, 0.5][choice], use = run * 1.2, train = b * 16, lora = run + b * 0.01 * 16 + 2;
    return { option: bars([["Run it", use, T()], ["Fine-tune with LoRA", lora * 1.3, A()], ["Train all weights", train, C()]], (v) => `${n(v, 1)} GB`), says: `A model with ${b} billion weights needs about ${n(use, 1)} GB to run, ${n(lora * 1.3, 1)} GB for LoRA, and ${n(train)} GB for full training with Adam. Rough guides: long inputs need more.` };
  } },
  iou: { height: 340, sliders: [["dx", "Shift to the right", 0, 6, 1, 0.25], ["dy", "Shift upwards", 0, 6, 1, 0.25]], draw({ dx, dy }) {
    const box = (x, y) => [[x, y], [x + 4, y], [x + 4, y + 4], [x, y + 4], [x, y]], w = Math.max(0, 4 - dx), h = Math.max(0, 4 - dy), both = w * h, v = both / (32 - both);
    return { option: plot([ln("Truth", box(1, 1), T(), { lineStyle: { width: 4 } }), ln("Guess", box(1 + dx, 1 + dy), C(), { lineStyle: { width: 4 } })], ["", 0, 12], ["", 0, 12]), says: `Shared area ${n(both, 1)}, total ${n(32 - both, 1)}: IoU ${n(v, 2)} (moved by ${dx} and ${dy}). ${v >= 0.5 ? "Counts as found at the usual limit of 0.5." : v ? "Looks close, yet it doesn’t count at a limit of 0.5." : "They don’t touch."}` };
  } },
  "word-map": { height: 340, choices: pick("Relation", "man → woman", "country → capital"), draw({ choice }) {
    const sets = [[["man", 2, 2], ["woman", 2.6, 5], ["king", 6, 2.6], ["queen", 6.5, 5.7], ["uncle", 4, 1.6], ["aunt", 4.6, 4.5]], [["France", 2, 2], ["Paris", 5, 3.2], ["Italy", 2.2, 4], ["Rome", 5.1, 5.3], ["India", 2.6, 6], ["Delhi", 5.7, 7.1]]][choice], pairs = [0, 2, 4].map((i) => [sets[i], sets[i + 1]]);
    return { option: plot([...pairs.map(([a, b]) => ({ type: "line", smooth: false, data: [a.slice(1), b.slice(1)], showSymbol: false, silent: true, lineStyle: { color: DIM(), width: 2 } })), { ...sc("", sets.map(([name, x, y], i) => ({ name, value: [x, y], itemStyle: { color: i % 2 ? C() : V() } })), V(), 14), label: { show: true, position: "right", formatter: "{b}", color: INK(), fontSize: 14 } }], ["", 1, 8], ["", 0, 8], { xAxis: { axisLabel: { show: false } }, yAxis: { axisLabel: { show: false } } }), says: `${choice ? "From each country to its capital" : "From each male word to the female one"}, the step is nearly the same. A drawing of the idea, not measured vectors: real ones have hundreds of dimensions.` };
  } },
  "positions-wave": { height: 320, sliders: [["pos", "Position", 0, 60, 5]], draw({ pos }) {
    const code = (p) => Array.from({ length: 16 }, (_, i) => (i % 2 ? Math.cos : Math.sin)(p / 10000 ** ((2 * Math.floor(i / 2)) / 16))), a = code(pos), sim = (q) => sum(a.map((v, i) => v * code(q)[i])) / 8;
    return { option: { grid: { left: 12, right: 20, top: 32, bottom: 32, containLabel: true }, tooltip: { trigger: "item", valueFormatter: (v) => n(v, 2) }, xAxis: { type: "category", data: a.map((_, i) => i + 1), name: "Number in the vector", nameLocation: "middle", nameGap: 28 }, yAxis: { type: "value", min: -1, max: 1 }, series: [{ type: "bar", data: a.map((value, i) => ({ value, itemStyle: { color: i % 2 ? C() : V(), borderRadius: 0 } })) }] }, says: `The pattern of position ${pos}. The first numbers change quickly from place to place, and the last ones hardly at all. Similarity with the next position: ${n(sim(pos + 1), 2)}, with one 20 further on: ${n(sim(pos + 20), 2)}.` };
  } },
  "kv-memory": { height: 260, sliders: [["tokens", "Tokens in the context, in thousands", 1, 256, 32], ["layers", "Layers", 16, 96, 32, 8]], draw({ tokens, layers }) {
    const gb = (heads) => (2 * layers * heads * 128 * 2 * tokens * 1000) / 1e9;
    return { option: bars([["Every head its own (32)", gb(32), C()], ["Groups share (8)", gb(8), A()], ["All share one (1)", gb(1), T()]], (v) => `${n(v, 1)} GB`), says: `${tokens},000 tokens in ${layers} layers, with 128 numbers for each head in 16 bits: ${n(gb(32), 1)} GB for a single conversation, or ${n(gb(8), 1)} GB with grouped heads.` };
  } },
  "generative-families": { height: 300, choices: pick("What matters to you?", "Quality", "Speed", "Variety"), draw({ choice }) {
    const f = { "GAN": [3, 3, 1], VAE: [1, 3, 3], Flow: [1, 3, 3], "Diffusion, many steps": [3, 1, 3], "Autoregressive": [3, 1, 3] }, rows = Object.entries(f).map(([k, v]) => [k, v[choice], [C(), T(), A()][choice]]).sort((a, b) => b[1] - a[1]);
    const o = bars(rows, (v) => ["", "low", "medium", "high"][v] ?? "", 3); o.xAxis.interval = 1;
    return { option: o, says: `${["Quality: GANs, diffusion and autoregressive models lead. VAEs and flows are weaker on their own.", "Speed: GANs, VAEs and flows need one pass. Diffusion and autoregressive models need many.", "Variety: GANs tend to forget parts of the data. The others cover it."][choice]} A rough guide for the classic forms: newer ones, such as diffusion in a few steps, close the gaps.` };
  } },
  "noise-schedule": { height: 300, sliders: [["t", "Step, in % of the way", 0, 100, 30, 1]], draw({ t }) {
    const lin = (u) => Math.exp(-(0.1 * u + (19.9 * u * u) / 2)), cos = (u) => Math.cos((((u + 0.008) / 1.008) * Math.PI) / 2) ** 2 / Math.cos(((0.008 / 1.008) * Math.PI) / 2) ** 2, u = t / 100;
    return { option: plot([ln("Linear schedule", curve(lin, 0, 1), C()), ln("Cosine schedule", curve(cos, 0, 1), V()), sc("", [[u, lin(u)], [u, cos(u)]], A(), 13)], ["Share of the steps", 0, 1], ["ᾱ: share of the picture", 0, 1]), says: `After ${t}% of the steps, ${pct(lin(u))} of the picture’s strength is left with the linear schedule and ${pct(cos(u))} with the cosine one. The cosine destroys it more evenly.` };
  } },
  guidance: { height: 320, sliders: [["w", "Guidance w", 0, 8, 1, 0.25]], draw({ w }) {
    const all = (x) => 0.5 * bell(x, 0, 2) + 0.5 * bell(x, 2, 1.2), withText = (x) => bell(x, 2, 1.2), raw = curve((x) => withText(x) ** w * all(x) ** (1 - w), -6, 8, 281).map(([x, y]) => [x, Number.isFinite(y) ? y : 0]), area = sum(raw.map((p) => p[1])) * 0.05, dens = raw.map(([x, y]) => [x, y / area]), m = sum(dens.map(([x, y]) => x * y)) * 0.05, s = Math.sqrt(sum(dens.map(([x, y]) => (x - m) ** 2 * y)) * 0.05);
    return { option: plot([ln("Without text", curve(all, -6, 8), DIM(), dash), ln("With text", curve(withText, -6, 8), T(), dash), ln("Guided", dens, V(), { areaStyle: { opacity: 0.25 } })], ["", -6, 8], ["", 0]), says: `w = ${w}: the results centre on ${n(m, 2)} with a spread of ${n(s, 2)}. ${w === 0 ? "The text is ignored." : w <= 1 ? "At 1, exactly what the model learned for this text." : "Clearer, and less varied."} A model in one dimension.` };
  } },

  // --- reinforcement learning ---
  discount: { height: 300, sliders: [["g", "Discount γ", 0.5, 0.99, 0.9, 0.01]], draw({ g }) {
    const half = Math.log(0.5) / Math.log(g);
    return { option: plot([ln("", curve((t) => g ** t, 0, 60, 61), V(), { areaStyle: { opacity: 0.25 } })], ["Steps into the future", 0, 60], ["Worth today", 0, 1]), says: `With γ = ${g}, a reward in 10 steps counts ${pct(g ** 10)} today. After ${n(half, 1)} steps it is worth half. The agent looks about ${n(1 / (1 - g))} steps ahead.` };
  } },
  "value-iteration": { height: 340, sliders: [["round", "Rounds", 0, 14, 2]], draw({ round }) {
    const W = 7, H = 5, wall = (x, y) => x === 3 && y > 0 && y < 4, goal = (x, y) => x === 6 && y === 2; let v = Array.from({ length: H }, (_, y) => Array.from({ length: W }, (_, x) => +goal(x, y)));
    for (let r = 0; r < round; r++) v = v.map((row, y) => row.map((_, x) => (goal(x, y) ? 1 : wall(x, y) ? 0 : 0.9 * Math.max(...[[1, 0], [-1, 0], [0, 1], [0, -1]].map(([a, b]) => { const p = x + a, q = y + b; return p < 0 || q < 0 || p >= W || q >= H || wall(p, q) ? v[y][x] : v[q][p]; }))))); 
    const cells = v.flatMap((row, y) => row.map((z, x) => wall(x, y) ? { value: [x, y, 0], visualMap: false, itemStyle: { color: css("--text-3") }, label: { formatter: "wall", color: css("--surface") } } : [x, y, +z.toFixed(2)])), known = cells.filter((c) => c[2] > 0).length;
    return { option: { grid: { left: 8, right: 8, top: 8, bottom: 8 }, tooltip: { show: false }, xAxis: { type: "category", show: false, data: range(0, W - 1, W) }, yAxis: { type: "category", show: false, data: range(0, H - 1, H) }, visualMap: { show: false, min: 0, max: 1, inRange: { color: [css("--surface-2"), css("--pr-coral")] } }, series: [{ type: "heatmap", data: cells, label: { show: true, color: INK(), formatter: (p) => (p.value[2] === 1 ? "goal" : p.value[2] ? n(p.value[2], 2) : "") }, itemStyle: { borderColor: css("--ink-line"), borderWidth: 1 } }] }, says: `After ${round} rounds, ${known} of 32 places know the way to the goal. In each round, the value spreads one step further, around the wall, and shrinks to 90%.` };
  } },
  "ppo-clip": { height: 300, sliders: [["e", "Clip ε", 0.05, 0.5, 0.2, 0.05]], choices: pick("The action was", "Better than expected", "Worse than expected"), draw({ e, choice }) {
    const a = choice ? -1 : 1, f = (r) => Math.min(r * a, clip(r, 1 - e, 1 + e) * a);
    return { option: plot([ln("Without a limit", curve((r) => r * a, 0, 2), DIM(), dash), ln("PPO", curve(f, 0, 2, 201), V())], ["New chance ÷ old chance", 0, 2], ["Gain", choice ? -2 : 0, choice ? 0 : 2]), says: choice ? `Making it less likely pays only down to ${n(1 - e, 2)} times the old chance. If it has become *more* likely by mistake, the pull back stays strong.`.replaceAll("*", "") : `Making it more likely pays only up to ${n(1 + e, 2)} times the old chance. Beyond that the curve is flat, so there’s no reason to go further.` };
  } },
  goodhart: { height: 300, sliders: [["push", "How hard you push the measure", 0, 10, 3, 0.5]], draw({ push }) {
    const proxy = (x) => 1 - Math.exp(-x / 3.2), real = (x) => 1.55 * (1 - Math.exp(-x / 2.4)) - 0.115 * x, top = 4.18;
    return { option: plot([ln("What you measure", curve(proxy, 0, 10), C()), ln("What you want", curve(real, 0, 10), V()), sc("", [[push, proxy(push)], [push, real(push)]], A(), 13)], ["Pressure on the measure", 0, 10], ["", 0, 1.1]), says: `A sketch. At a pressure of ${push}, ${push < top ? "both still rise together." : "the measure goes on rising, while what you really wanted falls."}` };
  } },

  // --- language models ---
  scaling: { height: 300, sliders: [["power", "Computing, in powers of ten", 18, 27, 22, 0.5]], draw({ power }) {
    const f = (p) => 1.7 + 330 * 10 ** (-0.105 * p), now = f(power), next = f(power + 1);
    return { option: plot([ln("", curve(f, 18, 28), V()), sc("", [[power, now], [power + 1, next]], C(), 13)], ["Operations, as a power of ten", 18, 28], ["Loss"]), says: `A model of the law, with made-up constants. With 10^${power} operations, the loss is ${n(now, 2)}. Ten times as much brings ${n(next, 2)}: an improvement of ${n(now - next, 2)}. Each further tenfold brings less.` };
  } },
  emergence: { height: 300, sliders: [["steps", "Steps that must all be right", 1, 30, 10]], draw({ steps }) {
    const one = (x) => sig(x - 2), all = (x) => one(x) ** steps;
    return { option: plot([ln("A single step", curve(one, 0, 10), DIM(), dash), ln(`All ${steps} in a row`, curve(all, 0, 10), V())], ["Size of the model", 0, 10], ["Right", 0, 1]), says: `One step gets better smoothly. ${steps} in a row reach ${pct(all(4))} at size 4 and ${pct(all(7))} at size 7. ${steps > 5 ? "This looks like a sudden jump." : "With few steps, there is no jump."}` };
  } },
  majority: { height: 300, sliders: [["p", "Chance that one attempt is right, in %", 30, 95, 65, 1], ["k", "Attempts", 1, 41, 5, 2]], draw({ p, k }) {
    const f = (m) => sum(Array.from({ length: m + 1 }, (_, i) => (i > m / 2 ? choose(m, i) * (p / 100) ** i * (1 - p / 100) ** (m - i) : 0))), all = range(1, 41, 21).map((m) => [m, f(Math.round(m))]);
    return { option: plot([ln("", all, V(), { showSymbol: true, symbolSize: 6 }), sc("", [[k, f(k)]], C(), 16)], ["Attempts", 0, 42], ["Majority is right", 0, 1]), says: `One attempt is right in ${p}% of cases, and the majority of ${k} in ${pct(f(k))}. ${p < 50 ? "Below 50%, voting makes it worse." : p === 50 ? "At 50%, voting doesn’t help." : "This holds if the attempts err independently, which is only partly true."}` };
  } },
  quantise: { height: 320, sliders: [["bits", "Bits", 2, 8, 3]], draw({ bits }) {
    const top = 2 ** (bits - 1) - 1, f = (x) => (Math.round((x / 1) * top) / top), err = Math.sqrt(mean(range(-1, 1, 2001).map((x) => (f(x) - x) ** 2)));
    return { option: plot([ln("Exact", [[-1, -1], [1, 1]], DIM(), dash), ln("Rounded", curve(f, -1, 1, 1001), V(), { lineStyle: { width: 2 } })], ["Weight", -1, 1], ["Stored", -1, 1]), says: `${bits} bits give ${2 * top + 1} steps. The typical error is ${pct(err, 1)} of the largest weight. A model with 8 billion weights needs ${n(bits, 0)} GB instead of 16.` };
  } },
  "distil-temperature": { height: 260, sliders: [["t", "Temperature T", 1, 10, 1, 0.5]], draw({ t }) {
    const names = ["cat", "lynx", "dog", "car"], p = soft([9, 6.5, 5, -2], t);
    return { option: bars(names.map((w, i) => [w, p[i], [V(), M(), C(), DIM()][i]]), (v) => pct(v, 1), 1), says: `T = ${t}: cat ${pct(p[0], 1)}, lynx ${pct(p[1], 1)}, dog ${pct(p[2], 1)}, car ${pct(p[3], 2)}. ${t < 2 ? "The student sees little more than “cat”." : t < 7 ? "Now it’s visible that a lynx is more like a cat than a car is." : "Almost flat: the differences begin to disappear."}` };
  } },
  "eval-margin": { height: 300, sliders: [["q", "Questions", 20, 2000, 100, 20], ["p", "Share answered correctly, in %", 50, 99, 80, 1]], draw({ q, p }) {
    const f = (m) => 196 * Math.sqrt(((p / 100) * (1 - p / 100)) / m);
    return { option: plot([ln("", curve(f, 20, 2000, 200), V()), sc("", [[q, f(q)]], C(), 16)], ["Questions", 0, 2000], ["± points", 0]), says: `With ${q} questions and ${p}% right, the true value lies within about ±${n(f(q), 1)} points. To halve that, you need ${n(q * 4)} questions.` };
  } },
  "guess-or-abstain": { height: 300, sliders: [["sure", "How sure is it? In %", 0, 100, 40, 1], ["fine", "Points lost for a wrong answer", 0, 4, 0, 0.5]], draw({ sure, fine }) {
    const f = (x) => x - fine * (1 - x), v = f(sure / 100), limit = fine / (1 + fine);
    return { option: plot([ln("Guess", curve(f, 0, 1), V()), ln("“I don’t know”", [[0, 0], [1, 0]], C(), dash), sc("", [[sure / 100, v]], A(), 15)], ["How sure", 0, 1], ["Expected points", -4, 1]), says: `${sure}% sure, ${n(fine, 1)} points lost for a mistake: guessing brings ${n(v, 2)} points on average. ${fine ? `It pays only above ${pct(limit)}.` : "Without a penalty, guessing always pays, however unsure you are."} ${v > 0 ? "So it guesses." : "So it’s better to say “I don’t know”."}` };
  } },
  temperature: { height: 320, sliders: [["t", "Temperature", 0.1, 3, 1, 0.1]], draw({ t }) {
    const words = ["sofa", "bed", "roof", "table", "moon", "tax"], p = soft([3.2, 2.9, 2, 1.5, -0.5, -2], t);
    return { option: bars(words.map((w, i) => [w, p[i], V()]), (v) => pct(v, 1), 1), says: `“The cat sleeps on the …” At ${t}, “sofa” has ${pct(p[0])} and “tax” ${pct(p[5], 2)}. ${t < 0.4 ? "Nearly always the same word." : t < 1.4 ? "Varied, but sensible." : "Nonsense gets its chance."}` };
  } },
  ann: { height: 300, sliders: [["ef", "How thoroughly it looks (ef_search)", 10, 500, 60, 10]], draw({ ef }) {
    const rec = (e) => 1 - 0.42 * Math.exp(-((e / 32) ** 0.72)), ms = (e) => 0.12 + 0.0065 * e;
    return { option: plot([ln("", range(10, 500, 99).map((e) => [ms(e), rec(e)]), V()), sc("", [[ms(ef), rec(ef)]], C(), 16)], ["Time for each search, in ms", 0, 3.5], ["Recall@10", 0.6, 1.01]), says: `A typical shape, not a measurement. At ${ef}, it finds ${pct(rec(ef), 1)} of the true ten nearest in ${n(ms(ef), 2)} ms. The last percent costs the most time.` };
  } },
  retrieved: { height: 300, sliders: [["k", "Passages in the prompt", 1, 60, 10]], draw({ k }) {
    const found = (m) => 0.97 - 0.42 * Math.exp(-(m - 1) / 6), used = (m) => 0.98 - 0.0045 * (m - 1), all = (m) => found(m) * used(m);
    return { option: plot([ln("The right one is there", curve(found, 1, 60), T(), dash), ln("The model uses it well", curve(used, 1, 60), C(), dash), ln("Right answer", curve(all, 1, 60), V()), sc("", [[k, all(k)]], A(), 14)], ["Passages", 0, 60], ["", 0.4, 1]), says: `A sketch. With ${k} ${k === 1 ? "passage" : "passages"}, the right one is there in ${pct(found(k))} of cases, and the answer is right in ${pct(all(k))}. Measure where the peak is with your own questions.` };
  } },
  "lost-middle": { height: 300, sliders: [["place", "Position of the fact, in % of the text", 0, 100, 50, 1], ["size", "Length of the text, in thousand tokens", 4, 200, 60, 4]], draw({ place, size }) {
    const dip = 0.42 * (1 - Math.exp(-size / 90)), f = (x) => 0.97 - dip * Math.sin(Math.PI * x) ** 0.8 - dip * 0.12 * x, v = f(place / 100);
    return { option: plot([ln("", curve(f, 0, 1, 101), V()), sc("", [[place / 100, v]], C(), 16)], ["Position in the text", 0, 1], ["Found", 0.4, 1]), says: `A sketch of what studies found, not of one model: with ${size},000 tokens, a fact at ${place}% of the text is found in about ${pct(v)} of cases. Newer models dip less, but the shape remains.` };
  } },

  // --- agents and operations ---
  "steps-success": { height: 300, sliders: [["p", "Chance that one step succeeds, in %", 80, 99.5, 95, 0.5], ["steps", "Steps", 1, 100, 20]], draw({ p, steps }) {
    const f = (k) => (p / 100) ** k;
    return { option: plot([ln("", curve(f, 0, 100, 101), V(), { areaStyle: { opacity: 0.2 } }), sc("", [[steps, f(steps)]], C(), 16)], ["Steps", 0, 100], ["All succeed", 0, 1]), says: `${p}% for each step and ${steps} ${steps === 1 ? "step" : "steps"}: everything goes well in ${pct(f(steps), 1)} of cases, unless the agent notices its mistakes.` };
  } },
  "reflection-rounds": { height: 300, sliders: [["found", "Share of mistakes the feedback finds, in %", 0, 90, 60, 5]], draw({ found }) {
    const f = (r) => 1 - 0.4 * (1 - (found / 100) * 0.8) ** r, xs = range(0, 5, 6);
    return { option: columns(xs, xs.map(f).map((v) => +v.toFixed(3)), V(), "Rounds of improvement", "Right", { min: 0, max: 1 }), says: `A simple model: 60% are right at first, and 80% of the mistakes found are repaired. If feedback finds ${found}%, one round brings ${pct(f(1))}, two ${pct(f(2))} and three ${pct(f(3))}. ${found ? "Each round brings less than the one before." : "Without useful feedback, nothing changes."}` };
  } },
  "approval-map": { height: 340, sliders: [["harm", "How bad would a mistake be?", 0, 10, 7], ["undo", "How hard is it to undo?", 0, 10, 8]], draw({ harm, undo }) {
    const v = harm * 0.6 + undo * 0.4, what = [["Read a file", 1, 1], ["Write a draft", 2, 1], ["Change a setting", 4, 3], ["Post in a team chat", 4, 6], ["Send to customers", 7, 9], ["Delete a database", 10, 10], ["Pay an invoice", 8, 7]];
    return { option: plot([ln("Ask above this line", [1.4, 8.3].map((x) => [x, (5 - 0.6 * x) / 0.4]), C(), dash), { ...sc("Examples", what.map(([name, x, y]) => ({ name, value: [x, y], label: { position: y < 2 ? (x < 2 ? "top" : "right") : "left" } })), V(), 11), label: { show: true, position: "left", formatter: "{b}", color: INK() } }, sc("Your action", [[harm, undo]], A(), 20)], ["How bad", 0, 10.5], ["How hard to undo", 0, 10.5]), says: `Harm ${harm}, undoing ${undo}: ${v >= 8.5 ? "consider not offering this as a tool at all." : v >= 5 ? "ask a person first." : v >= 3 ? "do it, and report it." : "just do it."} Where exactly the lines lie is your decision.` };
  } },
  drift: { height: 320, sliders: [["shift", "How far has it moved?", 0, 3, 0.5, 0.1]], draw({ shift }) {
    const edges = range(-1.2816, 1.2816, 7), cut = [-Infinity, -1.2816, -0.8416, -0.5244, -0.2533, 0, 0.2533, 0.5244, 0.8416, 1.2816, Infinity], q = cut.slice(1).map((c, i) => Math.max(1e-4, (c === Infinity ? 1 : phi(c - shift)) - (cut[i] === -Infinity ? 0 : phi(cut[i] - shift)))), psi = edges && sum(q.map((v) => (v - 0.1) * Math.log(v / 0.1)));
    return { option: plot([ln("In training", curve((x) => bell(x), -4, 7), T(), { areaStyle: { opacity: 0.25 } }), ln("Now", curve((x) => bell(x, shift), -4, 7), C(), { areaStyle: { opacity: 0.25 } })], ["", -4, 7], ["", 0]), says: `Moved by ${n(shift, 1)} standard deviations: PSI ${n(psi, 2)}. ${psi < 0.1 ? "Calm." : psi < 0.25 ? "Keep an eye on it." : "Worth a look: a bug, or has the world changed?"}` };
  } },
  fairness: { height: 340, sliders: [["a", "Threshold for group A", 20, 80, 50, 1], ["b", "Threshold for group B", 20, 80, 50, 1]], draw({ a, b }) {
    const over = (t, m) => 1 - phi((t - m) / 12), r = [[a, 0.5], [b, 0.3]].map(([t, s]) => ({ yes: s * over(t, 60) + (1 - s) * over(t, 38), good: over(t, 60), wrong: over(t, 38) }));
    const rows = [["Accepted", "yes"], ["Suitable people accepted", "good"], ["Others accepted", "wrong"]];
    return { option: { legend: { top: 0 }, tooltip: { trigger: "item", valueFormatter: (v) => pct(v) }, grid: { left: 8, right: 20, top: 48, bottom: 8, containLabel: true }, xAxis: { type: "category", data: rows.map((x) => x[0]), axisLabel: { interval: 0, width: 90, overflow: "break" } }, yAxis: { type: "value", max: 1, axisLabel: { formatter: (v) => pct(v) } }, series: ["Group A", "Group B"].map((name, i) => ({ name, type: "bar", data: rows.map(([, k]) => r[i][k]), itemStyle: { color: [V(), C()][i], borderColor: css("--ink-line"), borderWidth: 1.5, borderRadius: 0 }, label: { show: true, position: "top", color: INK(), formatter: ({ value }) => pct(value) } })) }, says: `Thresholds ${a} and ${b}: ${pct(r[0].yes)} of A and ${pct(r[1].yes)} of B are accepted. Of the suitable people, ${pct(r[0].good)} and ${pct(r[1].good)}. Try to make both pairs equal at the same time: half of A are suitable, but only 30% of B, so it doesn’t work.` };
  } },
  membership: { height: 300, sliders: [["over", "How much the model has overfitted", 0, 3, 1.5, 0.1]], draw({ over }) {
    const hit = phi(over / 2);
    return { option: plot([ln("Was in the training data", curve((x) => bell(x, over), -4, 7), C(), { areaStyle: { opacity: 0.25 } }), ln("Was not", curve((x) => bell(x), -4, 7), T(), { areaStyle: { opacity: 0.25 } })], ["How sure the model is", -4, 7], ["", 0]), says: `With a distance of ${n(over, 1)}, an attacker who only sees the confidence guesses right in ${pct(hit)} of cases. ${over ? "The more it overfits, the more it gives away." : "50% is pure guessing: nothing is given away."} A simple model.` };
  } },
  energy: { height: 320, sliders: [["q", "Text questions a day", 1, 500, 20], ["wh", "Watt-hours for each", 0.1, 5, 0.3, 0.1]], draw({ q, wh }) {
    const kwh = (q * wh * 365) / 1000;
    return { option: bars([["Your questions", kwh, V()], ["Boiling a kettle a day", 36.5, A()], ["A fridge", 150, T()], ["An electric car, 10,000 km", 1700, C()]], (v) => `${n(v, v < 10 ? 1 : 0)} kWh`), says: `${q} questions a day at ${n(wh, 1)} Wh make ${n(kwh, 1)} kWh a year, or ${pct(kwh / 150)} of a fridge. The comparison values are rough. Long reasoning and video need many times more for each request.` };
  } },
  "project-score": { height: 300, sliders: [["hours", "Hours for the project", 10, 100, 40, 5]], draw({ hours }) {
    const parts = [["Question and measure", 0.1, A()], ["Data: get, look, clean", 0.35, T()], ["Models", 0.2, V()], ["Test and find mistakes", 0.2, C()], ["Write and show", 0.15, M()]];
    return { option: bars(parts.map(([t, s, c]) => [t, hours * s, c]), (v) => `${n(v, 1)} h`), says: `A suggestion for ${hours} hours: ${n(hours * 0.35, 1)} for the data, but only ${n(hours * 0.2, 1)} for models, and ${n(hours * 0.15, 1)} for writing it up. Most people save on the first and the last, and those are what others notice.` };
  } },
  "half-life": { height: 300, sliders: [["years", "Years from now", 0, 15, 5]], draw({ years }) {
    const f = [["Mathematics and statistics", 60, T()], ["Clean testing, good questions", 40, A()], ["Architectures and libraries", 6, V()], ["Names of the best models", 0.6, C()]].map(([t, h, c]) => [t, 0.5 ** (years / h), c]);
    return { option: bars(f, (v) => pct(v), 1), says: `An opinion, drawn as a chart. After ${years} years, you can still use about ${pct(f[0][1])} of what you learned in mathematics, ${pct(f[2][1])} of what you know about libraries, and ${pct(f[3][1])} of the model names.` };
  } },
};
