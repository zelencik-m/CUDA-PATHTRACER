#!/usr/bin/env python3
"""Benchmark runner for the path tracer (standard library only).

Everyday use, via the ./bench wrapper in the repo root:

  ./bench test                 build Debug and run the unit tests
  ./bench run [LABEL]          benchmark all cases (5 repeats), save a result
  ./bench run LABEL --quick    faster, rougher run (2 repeats, no warmup)
  ./bench run LABEL --threads 1   single-threaded (default: all cores)
  ./bench run LABEL --preset cuda-release --backend cuda   the CUDA backend
  ./bench compare              compare the two newest results
  ./bench compare baseline     compare result "baseline" with the newest one
  ./bench compare A B          compare results A and B (labels or file paths)
  ./bench profile [CASE]       show where time goes (default: spheres-small)
  ./bench scale [CASE ...]     speedup vs thread count, one table per case
  ./bench list                 show cases and saved results
  ./bench reference            render reference images (once, from good code)

Advanced flags: run --cases A B --repeats N --warmup N --threads N --tile-size N --binary PATH --no-build;
compare --metric render_s|total_s|process_s|scene_load_s|bvh_build_s|gpu_kernel_s; profile --spp N --threads N --top N --report FILE --tool ...
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SUITE_PATH = REPO / "benchmarks" / "suite.json"
RESULTS_DIR = REPO / "benchmarks" / "results"
OUT_DIR = REPO / "benchmarks" / "out"
REF_DIR = REPO / "benchmarks" / "references"
PROFILE_DIR = REPO / "benchmarks" / "profiles"
# A subdirectory, so compare/list (which glob results/*.json) never pick up
# scaling files, whose structure is cases x thread counts.
SCALING_DIR = RESULTS_DIR / "scaling"

NOISY_CV = 0.03  # render-time coefficient of variation above which we warn
MIN_EFFECT = 0.03  # median change below which compare never claims faster/slower
CHECK_RATIO = 1.10  # rmse may grow by at most 10% before compare flags it
SUMMARY_KEYS = ["scene_load_s", "bvh_build_s", "render_s", "render_cpu_s", "output_s", "total_s",
                "process_s", "mrays_per_s", "cpu_busy"]
# CUDA backend only (stats["gpu"]): summarized when every run has them.
# gpu_init_s is not part of render_s; the others are.
GPU_KEYS = {"gpu_init_s": "init_s", "gpu_convert_s": "convert_s", "gpu_upload_s": "upload_s",
            "gpu_kernel_s": "kernel_s", "gpu_download_s": "download_s"}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def _paint(code, s, err=False):
    """ANSI color only when the target stream is a terminal and NO_COLOR is unset."""
    stream = sys.stderr if err else sys.stdout
    on = stream.isatty() and "NO_COLOR" not in os.environ
    return f"\x1b[{code}m{s}\x1b[0m" if on else str(s)


def bold(s, err=False): return _paint("1", s, err)
def dim(s, err=False): return _paint("2", s, err)
def cyan(s, err=False): return _paint("36", s, err)
def green(s, err=False): return _paint("32", s, err)
def yellow(s, err=False): return _paint("33", s, err)
def red(s, err=False): return _paint("31", s, err)


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def vlen(s):
    """Visible width: ANSI codes stripped. ×, →, ⚠, ±, ✓ are single-width."""
    return len(_ANSI.sub("", s))


def table(rows, header=None, right=(), indent="  ", gap="  "):
    """Print rows (lists of strings, may contain ANSI) as aligned columns.
    Columns whose index is in `right` are right-aligned."""
    allrows = ([header] if header else []) + rows
    ncol = max(len(r) for r in allrows)
    widths = [max(vlen(r[i]) if i < len(r) else 0 for r in allrows) for i in range(ncol)]

    def fmt(r):
        cells = []
        for i in range(ncol):
            c = r[i] if i < len(r) else ""
            pad = " " * (widths[i] - vlen(c))
            cells.append(pad + c if i in right else c + pad)
        return indent + gap.join(cells).rstrip()

    if header:
        print(fmt([dim(h) if h else "" for h in header]))
        print(indent + dim("─" * (sum(widths) + len(gap) * (ncol - 1))))
    for r in rows:
        print(fmt(r))


def warn(msg):
    print(f"{yellow('⚠', True)} {msg}", file=sys.stderr)


def die(msg):
    print(f"{red('error:', True)} {msg}", file=sys.stderr)
    sys.exit(1)


def rel(path):
    """Repo-relative string path (results must not contain absolute paths)."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def probe(cmd, cwd=None):
    """Run a command and return stripped stdout, or None on any failure.
    Every environment probe goes through this so that a missing tool never
    crashes a benchmark run."""
    try:
        r = subprocess.run(cmd, cwd=cwd or REPO, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def load_suite():
    try:
        return json.loads(SUITE_PATH.read_text())
    except (OSError, ValueError) as e:
        die(f"cannot read {SUITE_PATH}: {e}")


def select_cases(suite, names):
    cases = suite["cases"]
    if not names:
        return cases
    by_name = {c["name"]: c for c in cases}
    missing = [n for n in names if n not in by_name]
    if missing:
        die(f"unknown case(s): {', '.join(missing)} (available: {', '.join(by_name)})")
    return [by_name[n] for n in names]


# ----------------------------------------------------------------------------
# Environment / git
# ----------------------------------------------------------------------------

def git_info():
    full = probe(["git", "rev-parse", "HEAD"])
    short = probe(["git", "rev-parse", "--short", "HEAD"])
    branch = probe(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    status = probe(["git", "status", "--porcelain", "--untracked-files=no"])
    return {"commit": full, "commit_short": short or "unknown", "branch": branch,
            "dirty": None if status is None else bool(status)}


def cpu_model():
    if sys.platform == "darwin":
        return probe(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def power_source():
    """'AC' or 'Battery' on macOS, None elsewhere. Battery runs can throttle."""
    if sys.platform != "darwin":
        return None
    out = probe(["pmset", "-g", "batt"])
    if not out:
        return None
    if "'AC Power'" in out:
        return "AC"
    if "'Battery Power'" in out:
        return "Battery"
    return None


def gpu_model():
    """'NAME, driver VERSION' of the first NVIDIA GPU, or None (no GPU, or macOS)."""
    if not shutil.which("nvidia-smi"):
        return None
    out = probe(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    if not out:
        return None
    name, _, driver = out.splitlines()[0].partition(",")
    return f"{name.strip()}, driver {driver.strip()}" if driver else name.strip()


def cmake_flags(binary):
    """Read the build flags that actually produced this binary from CMakeCache."""
    wanted = {"CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_CXX_FLAGS", "PATHTRACER_CUDA"}
    cache = {}
    try:
        for line in (Path(binary).parent / "CMakeCache.txt").read_text().splitlines():
            if ":" in line and "=" in line and not line.startswith(("//", "#")):
                key, rest = line.split(":", 1)
                cache[key] = rest.split("=", 1)[1]
    except OSError:
        return {k: None for k in sorted(wanted)}
    build_type = cache.get("CMAKE_BUILD_TYPE", "")
    if build_type:
        wanted.add(f"CMAKE_CXX_FLAGS_{build_type.upper()}")
    return {k: cache.get(k) for k in sorted(wanted)}


def environment(binary, git):
    perf = probe(["sysctl", "-n", "hw.perflevel0.physicalcpu"]) if sys.platform == "darwin" else None
    eff = probe(["sysctl", "-n", "hw.perflevel1.physicalcpu"]) if sys.platform == "darwin" else None
    return {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": git["commit"],
        "git_commit_short": git["commit_short"],
        "git_branch": git["branch"],
        "git_dirty": git["dirty"],
        "host": platform.node(),
        "os": platform.platform(),
        "cpu_model": cpu_model(),
        "gpu_model": gpu_model(),
        "logical_cpus": os.cpu_count(),
        "perf_cores": int(perf) if perf and perf.isdigit() else None,
        "efficiency_cores": int(eff) if eff and eff.isdigit() else None,
        "power_source": power_source(),
        "python": platform.python_version(),
        "cmake": cmake_flags(binary),
    }


# ----------------------------------------------------------------------------
# Building and running the renderer
# ----------------------------------------------------------------------------

def build(preset):
    """Configure + build quietly; the full output is shown only if the build fails."""
    print(f"  building {preset} …", flush=True)
    t0 = time.perf_counter()
    for cmd in (["cmake", "--preset", preset], ["cmake", "--build", "--preset", preset]):
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stdout.write(r.stdout)
            sys.stderr.write(r.stderr)
            die(f"build failed: {' '.join(cmd)}")
    print(f"  {green('✓')} built {preset} ({time.perf_counter() - t0:.1f} s)", flush=True)


def binary_for(preset):
    return REPO / "build" / preset / "pathtracer"


def case_args(case, spp=None, threads=None, tile_size=None, backend=None, gpu_block=None,
              gpu_schedule=None):
    # Repo-relative paths (the renderer runs with cwd=REPO) keep machine-specific
    # absolute paths out of the committed result files.
    args = ["--scene", case["scene"],
            "--width", str(case["width"]), "--height", str(case["height"]),
            "--samples-per-pixel", str(spp if spp is not None else case["spp"]),
            "--max-bounces", str(case["max_bounces"]), "--seed", str(case["seed"])]
    # None means the renderer's default (all cores, 16 px tiles). Threads and
    # tile size change how fast, never what is rendered, so they are not part of
    # workload_hash: comparing 1 thread with 10 is the speedup we want to see.
    if threads is not None:
        args += ["--threads", str(threads)]
    if tile_size is not None:
        args += ["--tile-size", str(tile_size)]
    if backend is not None:
        args += ["--backend", backend]
    # Like threads: changes speed only (tested bit for bit), not the workload.
    if gpu_block is not None:
        args += ["--gpu-block", gpu_block]
    if gpu_schedule is not None:
        args += ["--gpu-schedule", gpu_schedule]
    return args


def render_once(binary, case, image_path, spp=None, threads=None, tile_size=None, backend=None,
                gpu_block=None, gpu_schedule=None):
    """Run the renderer once. Returns (stats_dict, process_seconds).
    process_s is measured outside the process, so it includes start-up."""
    image_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stats_path = Path(tmp) / "stats.json"
        cmd = [str(binary)] + case_args(case, spp, threads, tile_size, backend, gpu_block, gpu_schedule) + [
            "--quiet", "--stats-json", str(stats_path), "-o", rel(image_path)]
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        process_s = time.perf_counter() - t0
        if r.returncode != 0:
            print(r.stderr, file=sys.stderr)
            die(f"renderer exited with {r.returncode} on case {case['name']}")
        try:
            return json.loads(stats_path.read_text()), process_s
        except (OSError, ValueError) as e:
            die(f"renderer did not write valid stats JSON: {e}")


def scene_dependencies(scene_path):
    """Scene file plus every OBJ it references (paths are relative to the scene).
    These bytes are part of the workload: editing a mesh changes the workload."""
    files = [scene_path]

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "obj" and isinstance(node.get("path"), str):
                files.append((scene_path.parent / node["path"]).resolve())
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    try:
        walk(json.loads(scene_path.read_text()))
    except (OSError, ValueError) as e:
        die(f"cannot parse scene {scene_path}: {e}")
    return files


def workload_hash(case):
    """Identity of a workload: case parameters + all input bytes. compare refuses
    to compute speedups between results whose hashes differ."""
    h = hashlib.sha256()
    h.update(json.dumps(case, sort_keys=True, separators=(",", ":")).encode())
    for f in scene_dependencies((REPO / case["scene"]).resolve()):
        try:
            h.update(f.read_bytes())
        except OSError as e:
            die(f"cannot read scene dependency {f}: {e}")
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Statistics and image comparison
# ----------------------------------------------------------------------------

def summarize(values):
    """Median is the headline number: a single slow run (background job, thermal
    dip) shifts the mean but barely moves the median. min/max give the range used
    by `compare`; cv = stdev/mean tells how much to trust the numbers."""
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"median": statistics.median(values), "min": min(values), "max": max(values),
            "mean": mean, "stdev": sd, "cv": sd / mean if mean else 0.0}


def read_ppm(path):
    """Minimal ASCII PPM (P3) reader. Returns (width, height, flat list of floats in [0,1])."""
    tokens = Path(path).read_text().split()
    if not tokens or tokens[0] != "P3":
        raise ValueError(f"{path}: only ASCII PPM (P3) is supported, got {tokens[:1]}")
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    data = [int(t) / maxval for t in tokens[4:4 + w * h * 3]]
    if len(data) != w * h * 3:
        raise ValueError(f"{path}: expected {w * h * 3} values, found {len(data)}")
    return w, h, data


def downsample(img, block=4):
    """Box filter: average block x block pixels per channel; partial edge blocks dropped."""
    w, h, data = img
    nw, nh = w // block, h // block
    out = []
    for by in range(nh):
        for bx in range(nw):
            for c in range(3):
                total = 0.0
                for y in range(by * block, (by + 1) * block):
                    row = (y * w + bx * block) * 3 + c
                    for x in range(block):
                        total += data[row + x * 3]
                out.append(total / (block * block))
    return nw, nh, out


def rmse(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def compare_images(path_a, path_b):
    """Returns dict(rmse, rmse_lowfreq, max_abs_diff). The low-frequency RMSE
    averages 4x4 blocks first, which cancels most Monte Carlo noise, so a
    missing object or light (a systematic error) stands out from mere noise."""
    a, b = read_ppm(path_a), read_ppm(path_b)
    if a[:2] != b[:2]:
        raise ValueError(f"image sizes differ: {a[:2]} vs {b[:2]}")
    la, lb = downsample(a), downsample(b)
    return {"rmse": rmse(a[2], b[2]),
            "rmse_lowfreq": rmse(la[2], lb[2]),
            "max_abs_diff": max(abs(x - y) for x, y in zip(a[2], b[2]))}


def correctness_for(case_name, image_path):
    ref = REF_DIR / f"{case_name}.ppm"
    if not ref.exists():
        return None  # the caller reports "no reference"
    try:
        res = compare_images(image_path, ref)
    except ValueError as e:
        warn(f"correctness check failed for {case_name}: {e}")
        return None
    ref_sha = sha256_file(ref)
    return {"reference_sha256": ref_sha, **res,
            "identical": sha256_file(image_path) == ref_sha}


# ----------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------

def unique_stem(label, git):
    date = datetime.date.today().isoformat()
    stem = f"{date}_{git['commit_short']}{'-dirty' if git['dirty'] else ''}_{label}"
    candidate, n = stem, 1
    while (RESULTS_DIR / f"{candidate}.json").exists():
        n += 1
        candidate = f"{stem}-{n}"
    return candidate


def run_case(binary, case, run_id, repeats, warmup, namew=0, threads=None, tile_size=None,
             display=None, backend=None, gpu_block=None, gpu_schedule=None):
    name = case["name"]
    image_path = OUT_DIR / run_id / f"{name}.ppm"
    tty = sys.stdout.isatty()
    label = (display or name).ljust(namew)

    def progress(text):  # one line, rewritten in place (terminals only)
        if tty:
            print(f"\r\x1b[2K  {dim(label)}   {dim(text)}", end="", flush=True)

    # Warmup: first runs pay for cold file caches, page faults and CPU clock
    # ramp-up; discarding them makes the timed runs representative.
    for i in range(warmup):
        progress(f"warmup {i + 1}/{warmup}")
        render_once(binary, case, image_path, threads=threads, tile_size=tile_size,
                                       backend=backend, gpu_block=gpu_block,
                                       gpu_schedule=gpu_schedule)

    runs, hashes = [], []
    for i in range(repeats):
        progress(f"run {i + 1}/{repeats}")
        stats, process_s = render_once(binary, case, image_path, threads=threads, tile_size=tile_size,
                                       backend=backend, gpu_block=gpu_block,
                                       gpu_schedule=gpu_schedule)
        t = stats["timings_s"]
        runs.append({"scene_load_s": t["scene_load"],
                     "bvh_build_s": t.get("bvh_build", 0.0), "render_s": t["render"],
                     "render_cpu_s": t.get("render_cpu", 0.0),
                     "output_s": t["output"], "total_s": t["total"],
                     "process_s": process_s,
                     "mrays_per_s": stats["derived"]["mrays_per_s"],
                     "cpu_busy": stats["derived"].get("cpu_busy", 0.0),
                     "rays": stats["counters"]["rays"], "stats": stats,
                     **{k: stats["gpu"][v] for k, v in GPU_KEYS.items() if stats.get("gpu")}})
        hashes.append(sha256_file(image_path))
        progress(f"run {i + 1}/{repeats}  {t['render']:.2f} s")

    summary = {k: summarize([r[k] for r in runs]) for k in SUMMARY_KEYS}
    for k in GPU_KEYS:
        if all(k in r for r in runs):
            summary[k] = summarize([r[k] for r in runs])
    correctness = correctness_for(name, image_path)
    deterministic = len(set(hashes)) == 1
    s = summary
    parts = [f"{s['render_s']['median']:.3f} s", f"±{s['render_s']['cv']:.1%}",
             f"{s['mrays_per_s']['median']:.3g} Mrays/s"]
    if "gpu_kernel_s" in s:
        parts.append(f"kernel {s['gpu_kernel_s']['median']:.4f} s")
    else:
        parts.append(f"{s['cpu_busy']['median']:.0%} busy")
    mem = runs[-1]["stats"].get("memory")
    if mem:
        parts.append(dim(mib(mem["peak_resident_bytes"])))
    if correctness is None:
        parts.append(dim("no reference"))
    elif correctness["identical"]:
        parts.append(green("identical to reference"))
    else:
        parts.append(f"rmse {correctness['rmse']:.4f}")
    if not deterministic:
        parts.append(yellow("non-deterministic"))
    if tty:
        print("\r\x1b[2K", end="")
    print(f"  {green('✓')} {label}   " + "  ".join(parts), flush=True)
    if correctness is None:
        print(dim(f"      no reference; run `./bench reference --cases {name}`"))

    rays = {r["rays"] for r in runs}
    if len(rays) > 1:
        warn(f"{name}: ray count differs across repeats: {sorted(rays)}")
    if summary["render_s"]["cv"] > NOISY_CV:
        warn(f"{name}: noisy measurement (render cv {summary['render_s']['cv']:.1%} > {NOISY_CV:.0%})")

    build_info = runs[0]["stats"].get("build", {})
    config = runs[0]["stats"].get("config", {})
    return {
        "definition": case,
        "workload_hash": workload_hash(case),
        # What actually ran (the renderer's default when not given).
        "backend": runs[0]["stats"].get("backend", "cpu"),
        "threads": config.get("threads", 1),
        "tile_size": config.get("tile_size"),
        "runs": [{k: v for k, v in r.items()} for r in runs],
        "summary": summary,
        "rays": runs[0]["rays"],
        "aabb_tests_per_ray": runs[0]["stats"]["derived"].get("aabb_tests_per_ray"),
        "primitive_tests_per_ray": runs[0]["stats"]["derived"].get("primitive_tests_per_ray"),
        "image": rel(image_path),
        "image_sha256": hashes[-1],
        "deterministic": deterministic,
        "build_type": build_info.get("type"),
        "compiler": build_info.get("compiler"),
        "correctness": correctness,
        # Memory is (nearly) identical across repeats; keep the last run's numbers.
        "memory": runs[-1]["stats"].get("memory"),
    }


def mib(nbytes):
    return f"{nbytes / (1024 * 1024):.1f} MiB"


def memory_notes(ma, mb):
    """Notes for compare when memory behaviour changed. Older results have no memory data."""
    if not ma or not mb:
        return []
    notes = []
    pa, pb = ma["peak_resident_bytes"], mb["peak_resident_bytes"]
    if pa and abs(pb - pa) / pa > 0.10:
        notes.append(f"peak memory {mib(pa)} → {mib(pb)}")
    ra, rb = ma["render_allocations"], mb["render_allocations"]
    if rb > ra:
        notes.append(f"allocations while rendering {ra} → {rb}")
    elif rb < ra:
        notes.append(f"fewer allocations while rendering {ra} → {rb}")
    return notes


def tests_per_ray(c):
    box, prim = c.get("aabb_tests_per_ray"), c.get("primitive_tests_per_ray")
    if box is None or prim is None:
        return "-"
    return f"{box:.1f} / {prim:.1f}"


def ray_notes(ca, cb):
    """Equal workloads on one backend trace exactly the same rays. Across backends
    (float GPU vs double CPU) a few paths end differently, so only a change of
    more than 0.1% points to a sampling change."""
    a, b = ca["rays"], cb["rays"]
    if a == b:
        return []
    if ca.get("backend", "cpu") != cb.get("backend", "cpu") and abs(a - b) <= 1e-3 * max(a, b):
        return []
    return [f"ray count changed {a} → {b} (sampling change?)"]


def work_notes(ca, cb):
    notes = []
    for key, label in (("aabb_tests_per_ray", "box tests/ray"),
                       ("primitive_tests_per_ray", "prim tests/ray")):
        a, b = ca.get(key), cb.get(key)
        # The CUDA backend does not count traversal tests (reported as 0).
        if ca.get("backend", "cpu") != cb.get("backend", "cpu") and not (a and b):
            continue
        if a is not None and b is not None and abs(a - b) > 1e-9 * max(a, b, 1.0):
            notes.append(f"{label} {a:.3g} → {b:.3g}")
    return notes


def print_run_table(cases):
    header = ["case", "render med (s)", "cv", "total med (s)", "Mrays/s", "busy / kernel (s)",
              "tests/ray box / prim",
              "peak mem", "render allocs", "determ.", "rmse vs ref"]
    rows = []
    for name, c in cases.items():
        s, cor = c["summary"], c["correctness"]
        rows.append([name, f"{s['render_s']['median']:.4f}", f"{s['render_s']['cv']:.1%}",
                     f"{s['total_s']['median']:.4f}", f"{s['mrays_per_s']['median']:.3g}",
                     f"{s['gpu_kernel_s']['median']:.4f}" if "gpu_kernel_s" in s
                     else f"{s['cpu_busy']['median']:.0%}" if "cpu_busy" in s else "-",
                     tests_per_ray(c),
                     mib(c["memory"]["peak_resident_bytes"]) if c.get("memory") else "-",
                     str(c["memory"]["render_allocations"]) if c.get("memory") else "-",
                     "yes" if c["deterministic"] else yellow("NO"),
                     f"{cor['rmse']:.4f} (lf {cor['rmse_lowfreq']:.4f})" if cor else "-"])
    table(rows, header, right=(1, 2, 3, 4, 5, 6, 7, 8))


def cmd_run(args):
    if args.quick:
        args.repeats, args.warmup = 2, 0
    suite = load_suite()
    cases = select_cases(suite, args.cases)
    binary = Path(args.binary).resolve() if args.binary else binary_for(args.preset)
    print()
    if not args.no_build:
        build(args.preset)
    if not binary.exists():
        die(f"binary not found: {binary}")

    git = git_info()
    env = environment(binary, git)
    commit = env["git_commit_short"] or "unknown"
    if git["dirty"]:
        commit += " " + yellow("dirty")
    print()
    threads_text = str(args.threads) if args.threads else "renderer default (all cores)"
    tile_text = str(args.tile_size) if args.tile_size else "renderer default (16)"
    for k, v in (("label", bold(args.label)), ("commit", commit), ("host", env["host"] or "unknown"),
                 ("cpu", env["cpu_model"] or "unknown"), ("gpu", env["gpu_model"] or "none"),
                 ("build", args.preset), ("threads", f"{threads_text} {dim('·')} tile {tile_text}"),
                 ("runs", f"{args.repeats} timed + {args.warmup} warmup per case")):
        print(f"  {dim(f'{k:<8}')}{v}")
    print()
    if env["power_source"] == "Battery":
        warn("running on battery power; the CPU may be throttled")

    prev = result_files()
    run_id = unique_stem(args.label, git)
    namew = max(len(c["name"]) for c in cases)
    results = {}
    for case in cases:
        results[case["name"]] = run_case(binary, case, run_id, args.repeats, args.warmup, namew,
                                         threads=args.threads, tile_size=args.tile_size,
                                         backend=args.backend, gpu_block=args.gpu_block,
                                         gpu_schedule=args.gpu_schedule)
    for name, c in results.items():
        if c["build_type"] != "Release":
            warn(f"{name}: build type is {c['build_type']!r}, not 'Release'; timings are not representative")
            break

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{run_id}.json"
    out.write_text(json.dumps({
        "schema_version": 1, "label": args.label, "run_id": run_id,
        "settings": {"repeats": args.repeats, "warmup": args.warmup, "preset": args.preset,
                     "threads": args.threads, "tile_size": args.tile_size,
                     "backend": args.backend, "gpu_block": args.gpu_block,
                     "gpu_schedule": args.gpu_schedule, "binary": rel(binary), "built": not args.no_build,
                     "suite_description": suite.get("description")},
        "environment": env, "cases": results}, indent=2) + "\n")
    print()
    print_run_table(results)
    print(f"\n  {dim('saved')}  {rel(out)}")
    if prev:
        print(dim(f"  next: ./bench compare {load_result(prev[-1]).get('label', '?')} {args.label}"))
    else:
        print(dim(f"  next: ./bench run {args.label}"))


# ----------------------------------------------------------------------------
# compare
# ----------------------------------------------------------------------------

def load_result(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        die(f"cannot read result {path}: {e}")


def result_files():
    """Saved results, oldest first. Ordered by the time each run was written."""
    return sorted(RESULTS_DIR.glob("*.json"), key=lambda f: (f.stat().st_mtime, f.name))


def find_result(name):
    """Accept a file path, or a label: the newest result with that label wins."""
    if Path(name).is_file():
        return Path(name)
    for f in reversed(result_files()):
        try:
            label = json.loads(f.read_text()).get("label")
        except (OSError, ValueError):
            continue
        if name in (label, f.stem, f.name):
            return f
    die(f"no result named '{name}'. Saved labels: "
        + ", ".join(sorted({load_result(f).get('label', '?') for f in result_files()})))


def verdict(a, b):
    """Classify B relative to A using two conditions, both required:

    1. The ranges of repeated runs do not overlap (B's slowest run beats A's
       fastest, or the reverse). This guards against run-to-run noise.
    2. The medians differ by at least MIN_EFFECT. Separate `run` invocations
       also drift (thermals, background load), which within-run spread does not
       capture; the A/A test showed ~2% differences between identical binaries.

    Otherwise we refuse to claim a change: "within noise"."""
    change = abs(b["median"] - a["median"]) / a["median"] if a["median"] else 0.0
    if change < MIN_EFFECT:
        return "within noise"
    if b["max"] < a["min"]:
        return "faster"
    if b["min"] > a["max"]:
        return "slower"
    return "within noise"


def image_note(ca, cb):
    if ca["image_sha256"] == cb["image_sha256"]:
        return "identical"
    xa, xb = ca.get("correctness"), cb.get("correctness")
    if xa and xb and xa["reference_sha256"] == xb["reference_sha256"]:
        r1 = xb["rmse"] / xa["rmse"] if xa["rmse"] else float("inf")
        r2 = xb["rmse_lowfreq"] / xa["rmse_lowfreq"] if xa["rmse_lowfreq"] else float("inf")
        flag = " ⚠ CHECK" if max(r1, r2) > CHECK_RATIO else ""
        return f"rmse ×{r1:.2f}, lowfreq ×{r2:.2f}{flag}"
    pa, pb = REPO / ca["image"], REPO / cb["image"]
    if pa.exists() and pb.exists():
        try:
            return f"changed (rmse {compare_images(pa, pb)['rmse']:.4f})"
        except ValueError:
            pass
    return "changed (no reference)"


def verdict_cell(v):
    return {"faster": green, "slower": red}.get(v, dim)(v)


def image_cell(note):
    if "CHECK" in note:
        return bold(red(note))
    return green(note) if note == "identical" else note


def result_backends(R):
    """Backends a result ran with, e.g. 'cpu'. Older results predate the field."""
    return "/".join(sorted({c.get("backend", "cpu") for c in R["cases"].values()}))


def result_threads(R):
    """Thread count a result ran with. Results from before --threads existed
    have no such field and were single-threaded."""
    counts = {c.get("threads", 1) for c in R["cases"].values()}
    return counts.pop() if len(counts) == 1 else "mixed"


def threads_text(n):
    return f"{n} thread" + ("" if n == 1 else "s")


def cmd_compare(args):
    files = result_files()
    if args.a is None:  # no arguments: the two newest results
        if len(files) < 2:
            die("need at least two saved results; run `./bench run` twice")
        path_a, path_b = files[-2], files[-1]
    elif args.b is None:  # one argument: that result vs the newest one
        path_a, path_b = find_result(args.a), files[-1]
    else:
        path_a, path_b = find_result(args.a), find_result(args.b)
    if path_a == path_b:
        die(f"both sides are the same result ({rel(path_a)}); run a new benchmark first")
    md = args.markdown
    A, B = load_result(path_a), load_result(path_b)
    # Quick runs (few repeats, no warmup) are fine for spotting big effects but
    # too noisy for a faster/slower claim; re-run without --quick for that.
    rough = any(r.get("settings", {}).get("repeats", 0) < 3 or r.get("settings", {}).get("warmup", 1) == 0
                for r in (A, B))
    ea, eb = A["environment"], B["environment"]
    same_cpu = ea.get("cpu_model") == eb.get("cpu_model")
    cpu = f"{ea.get('cpu_model')}" + ("" if same_cpu else f" vs {eb.get('cpu_model')}")
    ta, tb = result_threads(A), result_threads(B)
    if md:
        print(f"<!-- {rel(path_a)} vs {rel(path_b)} -->")
        print(f"**A (before):** `{A['label']}` commit {ea.get('git_commit_short')}"
              f"{' (dirty)' if ea.get('git_dirty') else ''}, {ea.get('date')}, {threads_text(ta)}  ")
        print(f"**B (after):** `{B['label']}` commit {eb.get('git_commit_short')}"
              f"{' (dirty)' if eb.get('git_dirty') else ''}, {eb.get('date')}, {threads_text(tb)}  ")
        print(f"**CPU:** {cpu}  ")
        print(f"**Metric:** `{args.metric}` (median of repeated runs)\n")
    else:
        def side(tag, word, R, e, threads):
            dirty = " " + yellow("dirty") if e.get("git_dirty") else ""
            date = (e.get("date") or "")[:16].replace("T", " ")
            print(f"  {dim(f'{tag} {word:<6}')} {bold(R['label'])}  {dim('·')}  "
                  f"{e.get('git_commit_short')}{dirty}  {dim('·')}  {date}  {dim('·')}  "
                  f"{bold(threads_text(threads))}")
        print()
        print(f"  {bold(cyan('compare'))}  {args.metric} {dim('· median of repeated runs')}")
        print()
        side("A", "before", A, ea, ta)
        side("B", "after", B, eb, tb)
        print(f"  {dim('cpu     ')} {cpu}")
        print()
    if not same_cpu:
        warn("CPU differs between A and B; timings are not comparable")
    if ta != tb:
        print(dim(f"  threads differ (A {ta}, B {tb}): the speedup includes parallelism\n"))
    ba, bb = result_backends(A), result_backends(B)
    if ba != bb:
        print(dim(f"  backends differ (A {ba}, B {bb}): images may differ slightly "
                  "(float vs double), so compare them by rmse\n"))
    if ea.get("cmake") != eb.get("cmake"):
        warn(f"CMake build flags differ between A and B:\n  A: {ea.get('cmake')}\n  B: {eb.get('cmake')}")

    common = [n for n in A["cases"] if n in B["cases"]]
    md_rows, rows = [], []
    for name in common:
        ca, cb = A["cases"][name], B["cases"][name]
        if ca["workload_hash"] != cb["workload_hash"]:
            md_rows.append(f"| {name} | | | workload differs — not comparable | | | | | | |")
            rows.append([name, "", "", "", "", "", "", yellow("workload differs"), "", ""])
            continue
        if args.metric not in ca["summary"] or args.metric not in cb["summary"]:
            md_rows.append(f"| {name} | | | {args.metric} n/a in one result | | | | | | |")
            rows.append([name, "", "", "", "", "", "", yellow(f"{args.metric} n/a"), "", ""])
            continue
        sa, sb = ca["summary"][args.metric], cb["summary"][args.metric]
        speed = sa["median"] / sb["median"] if sb["median"] else float("inf")
        mra, mrb = ca["summary"]["mrays_per_s"]["median"], cb["summary"]["mrays_per_s"]["median"]
        notes = "; ".join(ray_notes(ca, cb) + work_notes(ca, cb)
                          + memory_notes(ca.get("memory"), cb.get("memory")))
        v = verdict(sa, sb) if not rough else "rough (quick run)"
        note = image_note(ca, cb)
        md_rows.append(f"| {name} | {sa['median']:.4f} | {sb['median']:.4f} | {speed:.2f}× | "
                       f"{sa['cv']:.1%} | {sb['cv']:.1%} | {mra:.3g} → {mrb:.3g} | {v} | "
                       f"{note} | {notes} |")
        rows.append([name, f"{sa['median']:.4f}", f"{sb['median']:.4f}", f"{speed:.2f}×",
                     f"{sa['cv']:.1%}", f"{sb['cv']:.1%}", f"{mra:.3g} → {mrb:.3g}",
                     verdict_cell(v), image_cell(note), dim(notes)])
    if md:
        print("| case | A median (s) | B median (s) | speedup | A cv | B cv | Mrays/s A→B | verdict | image | notes |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for r in md_rows:
            print(r)
    else:
        header = ["case", "A (s)", "B (s)", "speedup", "A cv", "B cv", "Mrays/s A→B", "verdict", "image", "notes"]
        if not any(r[9] for r in rows):  # drop an empty notes column
            header, rows = header[:9], [r[:9] for r in rows]
        table(rows, header, right=(1, 2, 3, 4, 5))
    only_a = [n for n in A["cases"] if n not in B["cases"]]
    only_b = [n for n in B["cases"] if n not in A["cases"]]
    if only_a:
        print(f"\nOnly in A: {', '.join(only_a)}")
    if only_b:
        print(f"\nOnly in B: {', '.join(only_b)}")
    if not md:
        print(dim(f"\n  paste into notes: ./bench compare {A['label']} {B['label']} --markdown"))


# ----------------------------------------------------------------------------
# scale
# ----------------------------------------------------------------------------

def scaling_rows(per_count):
    """Rows of one case's scaling table. Speedups are relative to 1 thread."""
    base = per_count[1]
    render_1 = base["summary"]["render_s"]["median"]
    process_1 = base["summary"]["process_s"]["median"]
    rows = []
    for n, c in per_count.items():
        s = c["summary"]
        render, process = s["render_s"]["median"], s["process_s"]["median"]
        speedup = render_1 / render if render else float("inf")
        if n == 1:
            image = "—"
        elif c["image_sha256"] == base["image_sha256"]:
            image = "identical"
        else:
            image = "DIFFERENT"
        rows.append({"threads": n, "render": render, "cv": s["render_s"]["cv"],
                     "speedup": speedup, "efficiency": speedup / n,
                     "busy": s["cpu_busy"]["median"], "process": process,
                     "e2e": process_1 / process if process else float("inf"), "image": image})
    return rows


def print_scaling_table(case, per_count, markdown):
    rows = scaling_rows(per_count)
    title = f"{case['name']} · {case['width']}×{case['height']} · {case['spp']} spp"
    if markdown:
        print(f"\n**{title}**\n")
        print("| threads | render (s) | cv | speedup | efficiency | busy | process (s) | e2e speedup | image |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in rows:
            print(f"| {r['threads']} | {r['render']:.4f} | {r['cv']:.1%} | {r['speedup']:.2f}× | "
                  f"{r['efficiency']:.0%} | {r['busy']:.0%} | {r['process']:.4f} | {r['e2e']:.2f}× | "
                  f"{r['image']} |")
        return
    print(f"\n  {bold(title)}")
    image_cell = {"—": dim("—"), "identical": green("identical"), "DIFFERENT": red("DIFFERENT")}
    table([[str(r["threads"]), f"{r['render']:.4f}", f"{r['cv']:.1%}", f"{r['speedup']:.2f}×",
            f"{r['efficiency']:.0%}", f"{r['busy']:.0%}", f"{r['process']:.4f}", f"{r['e2e']:.2f}×",
            image_cell[r["image"]]] for r in rows],
          ["threads", "render (s)", "cv", "speedup", "efficiency", "busy", "process (s)",
           "e2e speedup", "image"], right=(0, 1, 2, 3, 4, 5, 6, 7))


def default_scale_counts():
    """1 2 4 6 8 12, then the last two logical CPUs: on a 10-core M1 Pro that is
    1 2 4 6 8 9 10, on a 16-thread Ryzen 1 2 4 6 8 12 15 16."""
    n = os.cpu_count() or 1
    return sorted(c for c in {1, 2, 4, 6, 8, 12, n - 1, n} if 1 <= c <= n)


def cmd_scale(args):
    suite = load_suite()
    cases = select_cases(suite, args.cases or None)
    if args.threads is None:
        args.threads = default_scale_counts()
    if any(n <= 0 for n in args.threads):
        die("--threads expects positive counts")
    counts = sorted(set(args.threads) | {1})  # speedups need the 1-thread baseline
    binary = binary_for(args.preset)
    print()
    build(args.preset)
    git = git_info()
    env = environment(binary, git)
    commit = env["git_commit_short"] or "unknown"
    if git["dirty"]:
        commit += " " + yellow("dirty")
    print()
    for k, v in (("label", bold(args.label)), ("commit", commit), ("host", env["host"] or "unknown"),
                 ("cpu", env["cpu_model"] or "unknown"), ("gpu", env["gpu_model"] or "none"),
                 ("build", args.preset), ("threads", " ".join(map(str, counts))),
                 ("runs", f"{args.repeats} timed + {args.warmup} warmup per case and thread count")):
        print(f"  {dim(f'{k:<8}')}{v}")
    print()
    if env["power_source"] == "Battery":
        warn("running on battery power; the CPU may be throttled")

    stem = unique_stem(args.label, git)
    results = {}
    for case in cases:
        print(f"  {bold(case['name'])}")
        per_count = {}
        for n in counts:
            # One image folder per thread count, so the images can be compared.
            per_count[n] = run_case(binary, case, f"scaling-{stem}/t{n}", args.repeats, args.warmup,
                                    namew=11, threads=n, display=threads_text(n))
        results[case["name"]] = per_count
        print_scaling_table(case, per_count, args.markdown)
        if any(r["image"] == "DIFFERENT" for r in scaling_rows(per_count)):
            warn(f"{case['name']}: image differs between thread counts; that is a bug")
        print()

    SCALING_DIR.mkdir(parents=True, exist_ok=True)
    out = SCALING_DIR / f"{stem}.json"
    out.write_text(json.dumps({
        "schema_version": 1, "kind": "scaling", "label": args.label, "run_id": stem,
        "settings": {"threads": counts, "repeats": args.repeats, "warmup": args.warmup,
                     "preset": args.preset},
        "environment": env,
        "cases": {name: {str(n): c for n, c in per.items()} for name, per in results.items()},
        "tables": {name: scaling_rows(per) for name, per in results.items()},
    }, indent=2) + "\n")
    print(f"  {dim('saved')}  {rel(out)}")


# ----------------------------------------------------------------------------
# reference
# ----------------------------------------------------------------------------

def cmd_reference(args):
    suite = load_suite()
    cases = select_cases(suite, args.cases)
    mult = args.multiplier or suite.get("reference_spp_multiplier", 16)
    build(args.preset)
    binary = binary_for(args.preset)
    git = git_info()
    warn("references define 'correct'; generate them only from a known-good commit")
    if git["dirty"]:
        warn("git working tree is dirty")
    REF_DIR.mkdir(parents=True, exist_ok=True)
    for case in cases:
        spp = case["spp"] * mult
        print(f"[{case['name']}] rendering reference at {spp} spp ...", flush=True)
        t0 = time.perf_counter()
        stats, _ = render_once(binary, case, REF_DIR / f"{case['name']}.ppm", spp)
        elapsed = time.perf_counter() - t0
        (REF_DIR / f"{case['name']}.json").write_text(json.dumps({
            "case": case["name"], "git_commit": git["commit"], "git_dirty": git["dirty"],
            "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "spp": spp, "spp_multiplier": mult, "workload_hash": workload_hash(case),
            "render_s": stats["timings_s"]["render"]}, indent=2) + "\n")
        print(f"  done in {elapsed:.1f}s")


# ----------------------------------------------------------------------------
# profile
# ----------------------------------------------------------------------------

def record_with_sample(cmd, out_path):
    """macOS `sample`: a command-line sampling profiler that ships with the OS
    (no Xcode needed). It attaches to a running process and records the call
    stack every 1 ms until the process exits."""
    proc = subprocess.Popen(cmd, cwd=REPO)
    time.sleep(0.3)  # skip process start-up (dyld) so samples cover rendering
    r = subprocess.run(["sample", str(proc.pid), "3600", "1", "-mayDie", "-file", str(out_path)],
                       cwd=REPO, capture_output=True, text=True)
    proc.wait()
    if r.returncode != 0 or not out_path.exists():
        print(r.stderr, file=sys.stderr)
        die("sample failed")


# --- analysing a `sample` report --------------------------------------------
#
# The report's "Call graph" section is a tree. Each line is one stack frame:
#     + ! : | 336 pathtracer::TriangleMesh::intersect(...) (in pathtracer) + 268 [0x..]  TriangleMesh.cpp:52
# The number is how many samples passed through that frame; the leading
# "+ ! : |" characters encode the depth. A frame's *self* samples are its count
# minus its children's counts: the CPU was executing that code itself, at the
# given source line.

_FRAME = re.compile(r"^([\s+!:|]*?)(\d+) (.+)$")


def short_name(name):
    """'pathtracer::Sphere::intersect(pathtracer::Ray const&, ...) const' -> 'Sphere::intersect'."""
    name = name.replace("pathtracer::", "")
    if name.startswith("operator()"):
        return "operator()"
    cut = name.find("(")
    return name[:cut] if cut > 0 else name


def parse_sample_report(path):
    """Returns the call-graph root: dict(name, loc, count, children)."""
    lines = Path(path).read_text().splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("Call graph:")) + 1
    except StopIteration:
        die(f"no call graph in {path}")
    root = {"name": "<all>", "loc": None, "count": 0, "children": []}
    stack = [(-1, root)]
    for line in lines[start:]:
        if not line.strip():
            break
        m = _FRAME.match(line)
        if not m:
            continue
        depth, count, rest = len(m.group(1)), int(m.group(2)), m.group(3)
        func = rest.split("  (in ")[0].strip()
        loc = None
        if "]  " in rest:
            loc = rest.rsplit("]  ", 1)[1].strip() or None
        lib = re.search(r"\(in ([^)]+)\)", rest)
        node = {"name": short_name(func), "loc": loc, "count": count, "children": [],
                "lib": lib.group(1) if lib else None}
        while stack[-1][0] >= depth:
            stack.pop()
        stack[-1][1]["children"].append(node)
        stack.append((depth, node))
    root["count"] = sum(c["count"] for c in root["children"])
    return root


def _walk(node, ancestors=()):
    yield node, ancestors
    for child in node["children"]:
        yield from _walk(child, ancestors + (node["name"],))


def analyse_sample(root):
    """Self and total samples per function, and self samples per source line."""
    self_t, total_t, lines = {}, {}, {}
    for node, ancestors in _walk(root):
        if node is root:
            continue
        own = node["count"] - sum(c["count"] for c in node["children"])
        name = node["name"]
        self_t[name] = self_t.get(name, 0) + own
        # Count a function's total once per stack, even if it appears twice
        # (recursion), otherwise percentages could exceed 100%.
        if name not in ancestors:
            total_t[name] = total_t.get(name, 0) + node["count"]
        if own > 0:
            key = (node["loc"] or f"({node.get('lib') or '?'})", name)
            lines[key] = lines.get(key, 0) + own
    return self_t, total_t, lines


def source_line(loc):
    """Text of 'File.cpp:42' from the repo's src/ tree, or '' if not found."""
    m = re.match(r"(.+):(\d+)$", loc or "")
    if not m:
        return ""
    for f in (REPO / "src").rglob(m.group(1)):
        try:
            return f.read_text().splitlines()[int(m.group(2)) - 1].strip()
        except (OSError, IndexError):
            return ""
    return ""


def merged_tree(node):
    """Merge children with the same function name (different call sites/addresses)."""
    merged = {}
    for child in node["children"]:
        m = merged.setdefault(child["name"], {"name": child["name"], "count": 0, "children": []})
        m["count"] += child["count"]
        m["children"].extend(child["children"])
    return sorted(merged.values(), key=lambda n: -n["count"])


def print_call_tree(node, total, threshold=0.02, depth=0, max_depth=10):
    for child in merged_tree(node):
        if child["count"] / total < threshold or depth > max_depth:
            continue
        own = child["count"] - sum(c["count"] for c in child["children"])
        label = f"{'  ' * depth}{child['name']}"
        print(f"  {child['count'] / total:6.1%}  {label}  {dim(f'self {own / total:.1%}')}")
        print_call_tree(child, total, threshold, depth + 1, max_depth)


def report_sample(path, top):
    root = parse_sample_report(path)
    total = root["count"]
    if not total:
        die(f"no samples in {path}")
    self_t, total_t, hot_lines = analyse_sample(root)
    pct = lambda n: f"{n / total:.1%}"

    print(f"\n  {bold('Hottest functions')}  {dim(f'{total} samples, 1 ms each')}")
    print(f"  {dim('self = time in the function itself; total = including functions it calls')}\n")
    rows = [[pct(n), pct(total_t.get(name, 0)), name]
            for name, n in sorted(self_t.items(), key=lambda kv: -kv[1])[:top] if n]
    table(rows, header=["self", "total", "function"], right=(0, 1))

    print(f"\n  {bold('Where the total time goes')}  {dim('functions sorted by total time')}\n")
    skip = {"<all>", "start", "main"}
    rows = [[pct(n), pct(self_t.get(name, 0)), name]
            for name, n in sorted(total_t.items(), key=lambda kv: -kv[1])
            if name not in skip and not name.startswith(("Thread_", "_dyld", "dyld"))][:top]
    table(rows, header=["total", "self", "function"], right=(0, 1))

    print(f"\n  {bold('Hottest source lines')}  {dim('self time at each line')}\n")
    rows = []
    for (loc, name), n in sorted(hot_lines.items(), key=lambda kv: -kv[1])[:top]:
        code = source_line(loc)
        rows.append([pct(n), loc, name, dim(code[:60] + ("…" if len(code) > 60 else ""))])
    table(rows, header=["self", "line", "function", "code"], right=(0,))

    print(f"\n  {bold('Call tree')}  {dim('total time, paths with at least 2%')}\n")
    mains = [n for n, _ in _walk(root) if n["name"] == "main"]
    for m in mains[:1]:
        print_call_tree({"children": [m]}, total)
    print(f"\n  {dim('report')}  {rel(path)}")


def perf_blocked():
    """The perf_event_paranoid level if it stops unprivileged `perf record` (> 1), else None."""
    try:
        level = int(Path("/proc/sys/kernel/perf_event_paranoid").read_text())
    except (OSError, ValueError):
        return None
    return level if level > 1 else None


def cmd_profile(args):
    if args.report:  # re-analyse a saved report without running anything
        report_sample(Path(args.report), args.top)
        return 0
    case = select_cases(load_suite(), [args.case])[0]
    tool = args.tool
    if tool == "auto":
        if sys.platform == "darwin":
            tool = "xctrace"
        elif sys.platform.startswith("linux"):
            tool = "perf"
        else:
            die(f"profiling is not supported on {sys.platform}")
    if tool == "perf" and not shutil.which("perf"):
        die("perf not found; install it (e.g. `sudo apt install linux-tools-common linux-tools-generic`)")

    build("profile")
    binary = binary_for("profile")
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    spp = args.spp if args.spp is not None else case["spp"]
    # One thread by default: comparable with earlier profiles, and the call tree
    # stays under main (helper threads' stacks start in their own entry point).
    cmd = [str(binary)] + case_args(case, spp, threads=args.threads) + [
        "--quiet", "-o", rel(PROFILE_DIR / f"{case['name']}.ppm")]
    stem = f"{case['name']}-{git_info()['commit_short']}-{datetime.datetime.now():%H%M%S}"

    if tool == "xctrace":
        trace = PROFILE_DIR / f"{stem}.trace"
        full = ["xcrun", "xctrace", "record", "--template", "Time Profiler",
                "--output", str(trace), "--launch", "--"] + cmd
        print(f"  profiling with xctrace …", flush=True)
        r = subprocess.run(full, cwd=REPO, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"  {dim('trace')}  {rel(trace)}")
            if not args.no_open:
                subprocess.run(["open", str(trace)])
            return 0
        if args.tool == "xctrace":
            sys.stderr.write(r.stdout + r.stderr)
            die("xctrace failed")
        # Instruments can fail when Xcode is newer than the OS supports;
        # the built-in `sample` tool still works in that case.
        warn("xctrace failed; falling back to the built-in `sample` profiler")
        tool = "sample"

    if tool == "sample":
        print("  profiling with sample …", flush=True)
        report = PROFILE_DIR / f"{stem}.sample.txt"
        record_with_sample(cmd, report)
        report_sample(report, args.top)
    else:
        data = PROFILE_DIR / f"{stem}.perf.data"
        # perf stat first: IPC, cache and branch miss rates show *what kind* of
        # bottleneck we have before perf record shows *where* it is.
        for full in (["perf", "stat", "-d", "--"] + cmd,
                     ["perf", "record", "-g", "--call-graph", "dwarf", "-o", str(data), "--"] + cmd):
            print("+", " ".join(full), flush=True)
            if subprocess.run(full, cwd=REPO).returncode != 0:
                level = perf_blocked()
                if level is not None:
                    die(f"{full[0]} {full[1]} failed: kernel.perf_event_paranoid is {level}; "
                        "allow user profiling with `sudo sysctl kernel.perf_event_paranoid=1`")
                die(f"{full[0]} {full[1]} failed")
        print(f"next: perf report -i {rel(data)}")
    return 0


# ----------------------------------------------------------------------------
# list
# ----------------------------------------------------------------------------

def cmd_list(_args):
    suite = load_suite()
    print(f"\n  {bold('Benchmark cases')}  {dim(rel(SUITE_PATH))}\n")
    table([[c["name"], c["scene"], f"{c['width']}×{c['height']}", str(c["spp"]), str(c["max_bounces"])]
           for c in suite["cases"]], ["case", "scene", "size", "spp", "bounces"], right=(3, 4))
    print(f"\n  {bold('Saved results')}  {dim('newest first; use the label with ./bench compare')}\n")
    files = list(reversed(result_files()))
    rows = []
    for f in files:
        r = load_result(f)
        env = r.get("environment", {})
        commit = env.get("git_commit_short", "?") + (" " + yellow("dirty") if env.get("git_dirty") else "")
        rows.append([r.get("label", "?"), commit, (env.get("date") or "")[:16].replace("T", " "),
                     ", ".join(r.get("cases", {}))])
    if rows:
        table(rows, ["label", "commit", "date", "cases"])
    else:
        print(dim("  (none yet: run `./bench run baseline`)"))
    print()


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def cmd_test(_args):
    """Unit tests run in the Debug build, where assertions are enabled."""
    print()
    build("debug")
    r = subprocess.run(["ctest", "--preset", "debug"], cwd=REPO, capture_output=True, text=True)
    m = re.search(r"(\d+)% tests passed, (\d+) tests? failed out of (\d+)", r.stdout)
    if r.returncode != 0 or not m or int(m.group(2)) > 0:
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        die("ctest failed")
    total = int(m.group(3))
    print(f"  {green('✓')} {total - int(m.group(2))}/{total} tests passed\n")
    return 0


def main():
    p = argparse.ArgumentParser(prog="./bench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="run the suite and save a result file")
    r.add_argument("label", nargs="?", default="run", help="name for this result (default: run)")
    r.add_argument("--quick", action="store_true",
                   help="2 repeats, no warmup: for checking work in progress, not for the report")
    r.add_argument("--cases", nargs="+", metavar="CASE", help="only these cases (see ./bench list)")
    r.add_argument("--repeats", type=int, default=5, metavar="N", help="timed runs per case (default: 5)")
    r.add_argument("--warmup", type=int, default=1, metavar="N",
                   help="untimed runs first, to warm caches and CPU clocks (default: 1)")
    r.add_argument("--preset", default="release", help="CMake preset to build (default: release)")
    r.add_argument("--binary", help="benchmark this binary instead of build/<preset>/pathtracer")
    r.add_argument("--no-build", action="store_true", help="use the existing binary without rebuilding")
    r.add_argument("--threads", type=int, metavar="N",
                   help="worker threads (default: renderer default, all cores); use 1 for single-thread experiments")
    r.add_argument("--tile-size", type=int, metavar="N", help="tile edge in pixels (default: renderer default, 16)")
    r.add_argument("--backend", choices=["cpu", "cuda"],
                   help="renderer backend (default: renderer default, cpu); cuda needs --preset cuda-release")
    r.add_argument("--gpu-block", metavar="WxH|N",
                   help="CUDA thread-block shape, e.g. 16x16 or 256 (default: renderer default, 8x16)")
    r.add_argument("--gpu-schedule", choices=["blocks", "persistent"],
                   help="CUDA work distribution (default: renderer default, blocks)")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="compare two result files (--markdown for notes)")
    c.add_argument("a", nargs="?", help="before: label or file (default: second newest)")
    c.add_argument("b", nargs="?", help="after: label or file (default: newest)")
    c.add_argument("--markdown", action="store_true",
                   help="print GitHub-Markdown (plain text) for pasting into notes")
    c.add_argument("--metric", default="render_s", choices=["render_s", "total_s", "process_s", "scene_load_s", "bvh_build_s",
                                                         "gpu_kernel_s"],
                   help="render_s: rendering only (default); total_s: load+render+output; "
                        "process_s: whole program incl. start-up; "
                        "scene_load_s / bvh_build_s: the serial setup phases")
    c.set_defaults(func=cmd_compare)

    f = sub.add_parser("reference", help="render high-spp reference images")
    f.add_argument("--cases", nargs="+", metavar="CASE", help="only these cases")
    f.add_argument("--preset", default="release")
    f.add_argument("--multiplier", type=int, metavar="N", help="spp multiplier (default: from suite.json)")
    f.set_defaults(func=cmd_reference)

    sc = sub.add_parser("scale", help="speedup vs thread count, one table per case")
    sc.add_argument("cases", nargs="*", metavar="CASE", help="cases to measure (default: all)")
    sc.add_argument("--threads", type=int, nargs="+", default=None, metavar="N",
                    help="thread counts (default: 1 2 4 6 8 12 and the last two logical CPUs, "
                         "up to all of them; 1 is always added)")
    sc.add_argument("--repeats", type=int, default=5, metavar="N", help="timed runs per point (default: 5)")
    sc.add_argument("--warmup", type=int, default=1, metavar="N", help="untimed runs first (default: 1)")
    sc.add_argument("--label", default="scale", help="name for the result file (default: scale)")
    sc.add_argument("--preset", default="release", help="CMake preset to build (default: release)")
    sc.add_argument("--markdown", action="store_true", help="print tables as Markdown for notes")
    sc.set_defaults(func=cmd_scale)

    pr = sub.add_parser("profile", help="profile one case")
    pr.add_argument("case", nargs="?", default="spheres-small",
                    help="case to profile (default: spheres-small)")
    pr.add_argument("--spp", type=int, metavar="N", help="override samples per pixel (longer run = more samples)")
    pr.add_argument("--threads", type=int, default=1, metavar="N",
                    help="worker threads (default: 1, so the call tree stays under main)")
    pr.add_argument("--no-open", action="store_true", help="do not open the Instruments trace")
    pr.add_argument("--top", type=int, default=12, metavar="N", help="rows per table (default: 12)")
    pr.add_argument("--report", metavar="FILE",
                    help="analyse an existing .sample.txt report instead of profiling")
    pr.add_argument("--tool", choices=["auto", "xctrace", "sample", "perf"], default="auto",
                    help="auto: xctrace on macOS (falls back to sample), perf on Linux")
    pr.set_defaults(func=cmd_profile)

    t = sub.add_parser("test", help="build Debug and run the unit tests")
    t.set_defaults(func=cmd_test)

    l = sub.add_parser("list", help="list cases and results")
    l.set_defaults(func=cmd_list)

    args = p.parse_args()
    if args.cmd is None:
        p.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
