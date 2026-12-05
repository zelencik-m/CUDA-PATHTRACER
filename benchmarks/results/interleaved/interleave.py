#!/usr/bin/env python3
"""Interleaved single-threaded timing of several binaries, robust to slow drift.

Each round runs every binary once per case in a shuffled order. Reports the
median render_s per binary and the median over rounds of the per-round ratio
reference/binary (a paired comparison: drift affects both sides of a round).
The first stage is the reference. THREADS=N in the environment sets the
worker count (default 1).

usage: interleave.py [ROUNDS] [STAGE,STAGE,...] [OUT_NAME]
"""
import json, os, random, statistics, subprocess, sys, tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[3]  # benchmarks/results/interleaved/
stages = sys.argv[2].split(",") if len(sys.argv) > 2 else ["base", "a5", "a3", "a7-mt-edges", "a7-mt-deferred", "a7-bw"]
out_name = sys.argv[3] if len(sys.argv) > 3 else "interleave"
cases_wanted = ["mesh-bunny", "spheres-many", "mesh-teapot", "spheres-small"]
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 15
threads = os.environ.get("THREADS", "1")
reference = stages[0]
suite = {c["name"]: c for c in json.loads((root / "benchmarks/suite.json").read_text())["cases"]}
rng = random.Random(1)
times = {(s, c): [] for s in stages for c in cases_wanted}

with tempfile.TemporaryDirectory() as tmp:
    stats = Path(tmp) / "s.json"
    def run(stage, case):
        c = suite[case]
        subprocess.run([str(root / "build/stages" / stage / "pathtracer"), "--scene", c["scene"],
                        "--width", str(c["width"]), "--height", str(c["height"]),
                        "--samples-per-pixel", str(c["spp"]), "--max-bounces", str(c["max_bounces"]),
                        "--seed", str(c["seed"]), "--threads", threads, "-q", "--stats-json", str(stats),
                        "-o", str(Path(tmp) / "i.ppm")], cwd=root, check=True)
        return json.loads(stats.read_text())["timings_s"]["render"]
    for case in cases_wanted:          # warm-up
        for stage in stages:
            run(stage, case)
    for r in range(rounds):
        for case in cases_wanted:
            order = stages[:]
            rng.shuffle(order)
            for stage in order:
                times[(stage, case)].append(run(stage, case))
        print(f"round {r + 1}/{rounds} done", file=sys.stderr)

result = {"rounds": rounds, "threads": threads, "times": {f"{s}|{c}": v for (s, c), v in times.items()}}
(root / f"build/stages/{out_name}.json").write_text(json.dumps(result, indent=1))
for case in cases_wanted:
    print(f"\n{case}  (render_s median, cv; paired speedup vs {reference} and vs previous stage, median [interquartile range] over rounds)")
    prev = None
    for stage in stages:
        t = times[(stage, case)]
        cv = statistics.stdev(t) / statistics.mean(t)
        def paired(ref):
            ratios = [a / b for a, b in zip(times[(ref, case)], t)]
            q = statistics.quantiles(ratios, n=4)
            return f"{statistics.median(ratios):.3f}× [{q[0]:.3f}–{q[2]:.3f}]"
        line = f"  {stage:15} {statistics.median(t):.4f} s  cv {cv:4.1%}  vs {reference} {paired(reference)}"
        if prev:
            line += f"  vs {prev} {paired(prev)}"
        print(line)
        prev = stage
