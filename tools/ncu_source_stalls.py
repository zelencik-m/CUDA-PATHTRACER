#!/usr/bin/env python3
"""Attribute Nsight Compute warp-stall samples to source lines and code regions.

ncu's CLI shows per-instruction (SASS) samples but not CUDA source lines for
inlined code. This joins the SASS page of a report with the line table that
nvdisasm prints for the same binary (needs -lineinfo, on in all CUDA builds).

Usage:
  tools/ncu_source_stalls.py REPORT.ncu-repz BINARY [--kernel megakernel] [--lines N]

The binary must be the exact build that was profiled.
"""

import argparse
import collections
import csv
import io
import pathlib
import re
import subprocess
import sys
import tempfile

# Regions of src/cuda/GpuIntersect.h, found by anchor text in the copy of the
# file the binary was compiled from (its path is in the line table), so one
# table works across versions. A region starts at the first line matching one
# of its patterns and ends before the next region's start. Lines outside every
# region count as "other". Patterns cover the 32-byte-node traversal (up to
# e428a00) and the 64-byte-node one (experiment 017).
REGION_FILE = "GpuIntersect.h"
REGION_ANCHORS = [
    ("sphere test", [r"float intersect_sphere\("]),
    ("triangle test", [r"float intersect_triangle\("]),
    ("primitive ref + dispatch", [r"float intersect_primitive\("]),
    ("slab test (child boxes)", [r"float intersect_aabb\(", r"void clip_slab\("]),
    ("traversal setup", [r"GpuHit closest_hit_bvh\("]),
    ("stack pop (+ node load before e428a00)", [r"while \(size > 0\)"]),
    ("leaf loop", [r"if \(node\.count > 0\)", r"if \(gpu_bvh_is_leaf\(ref\)\)"]),
    ("child order + push (+ node load from 017)",
     [r"const std::uint32_t left = node\.first_or_left;", r"// Four aligned 16-byte loads"]),
    (None, [r"GpuHit closest_hit_brute_force\("]),
]


def find_regions(source_path):
    """[(name, first line, last line)] for the regions found in source_path."""
    lines = pathlib.Path(source_path).read_text().splitlines()
    starts = []
    for name, patterns in REGION_ANCHORS:
        for number, text in enumerate(lines, start=1):
            if any(re.search(p, text) for p in patterns):
                # A region starts at its comment block, if one precedes it.
                while number > 1 and lines[number - 2].lstrip().startswith("//"):
                    number -= 1
                starts.append((number, name))
                break
        else:
            sys.exit(f"region anchor not found in {source_path}: {patterns}")
    starts.sort()
    return [(name, first, nxt - 1)
            for (first, name), (nxt, _) in zip(starts, starts[1:]) if name]


def line_table(binary, kernel):
    """Offset within the kernel -> (file name, line, opcode)."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["cuobjdump", "-xelf", "all", str(pathlib.Path(binary).resolve())],
                       cwd=tmp, check=True, capture_output=True)
        for cubin in pathlib.Path(tmp).glob("*.cubin"):
            sass = subprocess.run(["nvdisasm", "-g", "-c", str(cubin)],
                                  capture_output=True, text=True).stdout
            if kernel in sass:
                break
        else:
            sys.exit(f"no cubin in {binary} contains {kernel}")
    table, current, inside, paths = {}, ("?", 0), False, {}
    for text in sass.splitlines():
        if text.startswith(".text."):
            inside = kernel in text
        if not inside:
            continue
        m = re.search(r'File "(.*)", line (\d+)', text)
        if m:
            current = (m.group(1).split("/")[-1], int(m.group(2)))
            paths[current[0]] = m.group(1)
            continue
        m = re.match(r"\s+/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;", text)
        if m:
            op = re.sub(r"^@!?U?P\w+\s+", "", m.group(2)).split()[0].split(".")[0]
            table[int(m.group(1), 16)] = (*current, op)
    return table, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report")
    parser.add_argument("binary")
    parser.add_argument("--kernel", default="megakernel")
    parser.add_argument("--lines", type=int, default=20, help="hottest source lines to print")
    args = parser.parse_args()

    table, paths = line_table(args.binary, args.kernel)
    regions = find_regions(paths[REGION_FILE])
    out = subprocess.run(["ncu", "-i", args.report, "--page", "source", "--csv",
                          "--print-source", "sass"], capture_output=True, text=True, check=True)
    rows = list(csv.reader(io.StringIO(out.stdout)))
    header, data = rows[1], rows[2:]
    col = {h: i for i, h in enumerate(header)}
    stalls = [h for h in header if h.startswith("stall_") and "Not Issued" not in h]
    base = int(data[0][col["Address"]], 16)

    def value(row, key):
        return float(row[col[key]] or 0)

    by_line = collections.defaultdict(collections.Counter)
    by_region = collections.defaultdict(collections.Counter)
    ops = collections.Counter()
    total = collections.Counter()
    for row in data:
        file, line, op = table.get(int(row[col["Address"]], 16) - base, ("?", 0, "?"))
        region = next((name for name, a, b in regions if file == REGION_FILE and a <= line <= b),
                      "other (shading, RNG, math helpers)")
        sample = collections.Counter({
            "samples": value(row, "# Samples"),
            "inst": value(row, "Instructions Executed"),
            "threads": value(row, "Thread Instructions Executed"),
            **{s: value(row, s) for s in stalls},
        })
        by_line[f"{file}:{line}"].update(sample)
        by_region[region].update(sample)
        total.update(sample)
        ops[op] += sample["inst"]

    def pct(part, whole):
        return 100 * part / whole if whole else 0.0

    print(f"threads per warp instruction: {total['threads'] / total['inst']:.2f}")
    print("\nstall reasons (% of samples):")
    for s in sorted(stalls, key=lambda s: -total[s])[:10]:
        print(f"  {s[6:]:20s} {pct(total[s], total['samples']):5.1f}%")
    print("\nopcodes (% of warp instructions):")
    print("  " + ", ".join(f"{op} {pct(n, total['inst']):.1f}%" for op, n in ops.most_common(16)))
    print("\n| region | samples | instructions | threads/warp | long scoreboard |")
    print("|---|---|---|---|---|")
    for name, c in sorted(by_region.items(), key=lambda kv: -kv[1]["samples"]):
        print(f"| {name} | {pct(c['samples'], total['samples']):.1f}% "
              f"| {pct(c['inst'], total['inst']):.1f}% | {c['threads'] / max(c['inst'], 1):.1f} "
              f"| {pct(c['stall_long_sb'], c['samples']):.0f}% |")
    print(f"\n{'line':22s} {'samp%':>6s} {'inst%':>6s} {'thr/warp':>8s}  top stalls")
    for key, c in sorted(by_line.items(), key=lambda kv: -kv[1]["samples"])[:args.lines]:
        top = sorted(stalls, key=lambda s: -c[s])[:3]
        print(f"{key:22s} {pct(c['samples'], total['samples']):6.1f} "
              f"{pct(c['inst'], total['inst']):6.1f} {c['threads'] / max(c['inst'], 1):8.1f}  "
              + ", ".join(f"{s[6:]} {pct(c[s], c['samples']):.0f}%" for s in top))


if __name__ == "__main__":
    main()
