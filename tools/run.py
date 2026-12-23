"""Runs every ```py run example in content/ and records what it prints, in content/outputs.json.

    uv run tools/run.py            only the examples that are new or changed
    uv run tools/run.py --all      every example again
    uv run tools/run.py --check    run every example, change nothing, fail if one prints something else
"""
import hashlib, json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONTENT = Path(__file__).parent.parent / "content"
OUT = CONTENT / "outputs.json"
ENV = {**os.environ, "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONWARNINGS": "ignore", "COLUMNS": "100"}

def key(code): return hashlib.sha256(code.strip().encode()).hexdigest()[:16]

def run(job):
    where, code = job
    began = time.time()
    with tempfile.TemporaryDirectory() as folder:
        try:
            done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=90, cwd=folder, env=ENV)
            ok, text = done.returncode == 0, done.stdout if done.returncode == 0 else done.stdout + done.stderr[-1500:]
        except subprocess.TimeoutExpired:
            ok, text = False, "took more than 90 seconds"
    return where, key(code), {"ok": ok, "out": text.rstrip()}, time.time() - began

jobs = {}
for file in sorted(CONTENT.glob("[0-9][0-9]-*.md")):
    for lesson in re.split(r"^=== ", file.read_text(), flags=re.M)[1:]:
        for code in re.findall(r"^```py run ?.*\n([\s\S]*?)^```$", lesson, flags=re.M):
            code = code.removesuffix("\n")
            jobs[key(code)] = (lesson.split("|")[0].strip(), code)

saved = json.loads(OUT.read_text()) if OUT.exists() else {}
again = {"--all", "--check"} & set(sys.argv)
todo = [job for k, job in jobs.items() if again or not saved.get(k, {}).get("ok")]
new, failed = {}, 0
with ThreadPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 2))) as pool:
    for where, k, result, took in pool.map(run, todo):
        new[k] = result
        changed = "--check" in sys.argv and saved.get(k, {}).get("out") != result["out"]
        if not result["ok"] or changed or took > 20:
            print(f"{'✘' if not result['ok'] or changed else '•'} {where} ({took:.0f} s){' prints something else now' if changed else ''}\n{result['out'][-900:] if not result['ok'] or changed else ''}")
        failed += not result["ok"] or changed
if "--check" not in sys.argv:
    OUT.write_text(json.dumps({k: new.get(k) or saved[k] for k in jobs if k in new or k in saved}, indent=0, ensure_ascii=False, sort_keys=True) + "\n")
print(f"{len(todo)} run, {len(jobs) - len(todo)} unchanged, {failed} failed")
sys.exit(1 if failed else 0)
