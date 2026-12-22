"""Run real Yosys syntheses on open-source Verilog and record measurements."""
import csv, json, os, random, re, subprocess, sys, tempfile, threading, time
from pathlib import Path

FLOWS = {"generic": "synth", "flat": "synth -flatten", "ice40": "synth_ice40", "xilinx": "synth_xilinx"}
FIELDS = ["project", "module", "flow", "src_lines", "src_files", "cells", "wires", "wire_bits",
          "elab_cpu_s", "elab_mem_mb", "runtime_s", "cpu_s", "peak_mem_mb"]
OUT = Path("eda_runs.csv")

def run(script, timeout=90):
    """Run Yosys; return (ok, wall seconds, CPU seconds, peak memory MB)."""
    with tempfile.NamedTemporaryFile("w", suffix=".ys") as f:
        f.write(script); f.flush()
        start = time.perf_counter()
        p = subprocess.Popen(["yosys", "-q", "-s", f.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        timer = threading.Timer(timeout, p.kill); timer.start()
        _, status, use = os.wait4(p.pid, 0)
        timer.cancel()
        return status == 0, time.perf_counter() - start, use.ru_utime + use.ru_stime, use.ru_maxrss / 1024

def targets():
    for proj in sorted(Path("designs").iterdir()):
        for f in sorted(proj.rglob("*.v")):
            if re.search(r"(^|/)(tb|test|sim|bench|example|syn|formal)", str(f.relative_to(proj))):
                continue
            for m in re.findall(r"^\s*module\s+(\w+)", f.read_text(errors="ignore"), re.M):
                yield proj, f, m

def main(budget):
    done = set()
    if OUT.exists():
        done = {(r["project"], r["module"], r["flow"]) for r in csv.DictReader(OUT.open())}
    tried_file = Path("tried.txt")
    tried = set(tried_file.read_text().split()) if tried_file.exists() else set()
    items = list(targets()); random.Random(42).shuffle(items)
    t0 = time.time()
    with OUT.open("a", newline="") as fh, tried_file.open("a") as log:
        w = csv.DictWriter(fh, FIELDS)
        if fh.tell() == 0: w.writeheader()
        for proj, f, m in items:
            if time.time() - t0 > budget: return print("paused", len(tried))
            key = f"{proj.name}:{m}"
            if key in tried: continue
            with tempfile.TemporaryDirectory() as d:
                stat = Path(d) / "s.json"
                head = f"read_verilog -I{f.parent} {f}\nhierarchy -check -libdir {f.parent} -top {m}\n"
                ok, _, cpu, mem = run(head + f"proc\nflatten\ntee -q -o {stat} stat -json\n", 30)
                if ok:
                    text = stat.read_text()
                    s = json.loads(text[text.index("{"):text.rindex("}") + 1])["design"]
                    lines = len(f.read_text(errors="ignore").splitlines())
                    for flow, cmd in FLOWS.items():
                        if (proj.name, m, flow) in done: continue
                        good, wall, c, pm = run(head + f"{cmd} -top {m}\n")
                        if good:
                            w.writerow(dict(zip(FIELDS, [proj.name, m, flow, lines, len(list(f.parent.glob('*.v'))),
                                s["num_cells"], s["num_wires"], s["num_wire_bits"], round(cpu, 4), round(mem, 2),
                                round(wall, 4), round(c, 4), round(pm, 2)])))
                            fh.flush()
            log.write(key + "\n"); log.flush()
        print("complete")

main(int(sys.argv[1]) if len(sys.argv) > 1 else 10**9)
