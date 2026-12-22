#!/usr/bin/env python3
"""Standard repository verification CLI.

Subcommands:
  deps            Report active Python files, cross-file AST edges, and cycles.
  unused-imports  Report unused or duplicate top-level imports in target files.
  links           Verify relative Markdown links in target documentation files.
  e2e-baseline    Run 4-policy fixed-seed E2E simulation and save/compare JSON.
  hw-boundary     Verify approach/ and offline/ have no bypassed modeling imports.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = (
    "README.md",
    "CLAUDE.md",
    "doc/ARCHITECTURE.md",
    "doc/dev/refactor_retrospective_2026.md",
    "doc/spec/sim/execution_backend_interface.md",
)
KEY_MODULES = (
    "offline/sched/global_sched_alloc.py",
    "offline/sched/offline_greedy/repack.py",
    "offline/sched/bin_list_utils.py",
    "offline/sim_main.py",
    "approach/approach_def.py",
)
E2E_CONFIGS = (
    ("cyc", {"policy": "cyc", "num_bins": -1, "exec_t_comp_ratioA": 0.7, "exec_t_comp_ratioB": -1}),
    ("glb", {"policy": "glb", "num_bins": 1, "exec_t_comp_ratioA": 0.7, "exec_t_comp_ratioB": -1}),
    ("pglb", {"policy": "pglb", "num_bins": 2, "exec_t_comp_ratioA": 0.7, "exec_t_comp_ratioB": -1}),
    ("reserv", {"policy": "reserv", "num_bins": 2, "exec_t_comp_ratioA": 0.7, "exec_t_comp_ratioB": 0.5}),
)


def _active_py_files() -> list[str]:
    files = subprocess.check_output(
        ["git", "ls-files", "*.py"], cwd=ROOT, text=True
    ).splitlines()
    return [
        f
        for f in files
        if not f.startswith(("old/", "trash/", "tests/", "example/", "run/", "analyze/"))
    ]


def _build_dep_graph(active: list[str]) -> dict[str, set[str]]:
    mod_to_path = {
        (".".join(Path(f).parent.parts) if Path(f).name == "__init__.py" else ".".join(Path(f).with_suffix("").parts)): f
        for f in active
    }
    edges: dict[str, set[str]] = {}
    for f in active:
        tree = ast.parse((ROOT / f).read_text(errors="ignore"), filename=f)
        out: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = mod_to_path.get(alias.name)
                    if target and target != f:
                        out.add(target)
            elif isinstance(node, ast.ImportFrom) and node.module:
                target = mod_to_path.get(node.module)
                if target and target != f:
                    out.add(target)
                else:
                    for alias in node.names:
                        cand = mod_to_path.get(f"{node.module}.{alias.name}")
                        if cand and cand != f:
                            out.add(cand)
        edges[f] = out
    return edges


def cmd_deps(_args: argparse.Namespace) -> int:
    active = _active_py_files()
    edges = _build_dep_graph(active)
    total_edges = sum(len(v) for v in edges.values())
    print(f"ACTIVE_FILES={len(active)}")
    print(f"TOTAL_EDGES={total_edges}")
    for mod in KEY_MODULES:
        if mod in edges:
            legacy_out = sorted(t for t in edges[mod] if t.startswith("offline/sched/runtime_legacy/"))
            print(f"{mod}: out={len(edges[mod])}, legacy_out={len(legacy_out)}")
    seen: set[tuple[str, str]] = set()
    bidir: list[tuple[str, str]] = []
    for a, targets in sorted(edges.items()):
        for b in sorted(targets):
            if a in edges.get(b, set()) and (b, a) not in seen:
                seen.add((a, b))
                bidir.append((a, b))
    print(f"BIDIR_COUNT={len(bidir)}")
    for a, b in bidir:
        print(f"BIDIR: {a} <-> {b}")
    return 0


def _find_unused_imports(rel_path: str) -> tuple[list[tuple[int, str]], dict[str, list[int]]]:
    src = (ROOT / rel_path).read_text()
    tree = ast.parse(src, filename=rel_path)
    tc_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            t = node.test
            if (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
                isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING"
            ):
                for sub in ast.walk(node):
                    tc_nodes.add(id(sub))
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used.add(node.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", node.value):
                used.add(tok)
    unused: list[tuple[int, str]] = []
    seen: dict[str, list[int]] = defaultdict(list)
    for node in tree.body:
        if id(node) in tc_nodes:
            continue
        if isinstance(node, ast.Import):
            for a in node.names:
                bound = a.asname or a.name.split(".")[0]
                seen[bound].append(node.lineno)
                if bound not in used:
                    unused.append((node.lineno, bound))
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            for a in node.names:
                if a.name == "*":
                    continue
                bound = a.asname or a.name
                seen[bound].append(node.lineno)
                if bound not in used:
                    unused.append((node.lineno, bound))
    dups = {k: v for k, v in seen.items() if len(v) > 1}
    return unused, dups


def cmd_unused_imports(args: argparse.Namespace) -> int:
    targets = args.files or _active_py_files()
    issues = 0
    for rel in targets:
        unused, dups = _find_unused_imports(rel)
        if unused or dups:
            issues += 1
            print(f"{rel}: unused={unused} dups={dups}")
    if issues == 0:
        print(f"OK: 0 unused/duplicate imports across {len(targets)} files")
    return 0


def cmd_links(args: argparse.Namespace) -> int:
    docs = args.docs or list(DEFAULT_DOCS)
    pat = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")
    missing: list[tuple[str, str]] = []
    for rel in docs:
        p = ROOT / rel
        for match in pat.finditer(p.read_text()):
            link = match.group(1)
            if link.startswith(("http://", "https://", "mailto:")):
                continue
            if not (p.parent / link).resolve().exists():
                missing.append((rel, link))
    if missing:
        for rel, link in missing:
            print(f"MISSING: {rel} -> {link}")
        return 1
    print(f"OK: all markdown links valid across {len(docs)} docs")
    return 0


def cmd_e2e_baseline(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT))
    from scripts.exp_common import (
        ParamTemplate,
        mapping_args,
        run_main_approach_inproc,
        runtime_args,
        specific_args,
    )

    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="repo_check_e2e_") as tmp_dir:
        tmp_rel = Path(tmp_dir).name
        try:
            for name, overrides in E2E_CONFIGS:
                tpl = ParamTemplate(mapping_args, runtime_args, specific_args).with_updates(
                    mapping={
                        "num_bins": overrides["num_bins"],
                        "exec_t_comp_ratioA": overrides["exec_t_comp_ratioA"],
                        "exec_t_comp_ratioB": overrides["exec_t_comp_ratioB"],
                        "n_p": args.num_hp,
                        "seed": args.seed,
                    },
                    runtime={"policy": overrides["policy"], "n_p": args.num_hp},
                    specific={"root_dir": f"{tmp_rel}_{name}", "verbose": False},
                )
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    collector = run_main_approach_inproc(tpl.to_run_args())
                realloc = collector.get_realloc_info()
                dist_metrics = {}
                for attr in (
                    "dist_overall_idle",
                    "dist_overall_miss",
                    "dist_overall_miss_count",
                    "dist_overall_realloc",
                    "dist_overall_total_load",
                ):
                    h = getattr(collector, attr, None)
                    if h is not None:
                        dist_metrics[attr] = {
                            "count": h.total_processed_count,
                            "mean": round(float(h.get_mean()), 12) if h.total_processed_count > 0 else None,
                        }
                results[name] = {
                    "realloc_mean_count": round(float(realloc["realloc_mean_count"]), 12),
                    "realloc_mean_ratio": round(float(realloc["realloc_mean_ratio"]), 12),
                    "dist_metrics": dist_metrics,
                }
        finally:
            for name, _ in E2E_CONFIGS:
                p = ROOT / f"{tmp_rel}_{name}"
                if p.exists():
                    shutil.rmtree(p, ignore_errors=True)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    if args.compare:
        baseline = json.loads(Path(args.compare).read_text())
        for name in results:
            b = baseline[name]
            a = results[name]
            for key in ("realloc_mean_count",):
                if b.get(key, b.get("realloc", {}).get(key)) != a[key]:
                    print(f"DIFF {name}.{key}: baseline={b.get(key, b.get('realloc', {}).get(key))} actual={a[key]}")
                    return 1
            for attr in ("dist_overall_total_load", "dist_overall_miss", "dist_overall_miss_count"):
                bm = b["dist_metrics"][attr]["mean"]
                am = a["dist_metrics"][attr]["mean"]
                if bm != am:
                    print(f"DIFF {name}.{attr}.mean: baseline={bm} actual={am}")
                    return 1
        print("OK: deterministic E2E metrics match baseline exactly")
    else:
        print(json.dumps(results, indent=2, sort_keys=True))
    return 0



FORBIDDEN_HW_PREFIXES = (
    "modeling.hardware.compute",
    "modeling.hardware.comm",
    "modeling.hardware.reallocation",
    "modeling.hardware.placement",
    "modeling.hardware.simulators",
    "modeling.hardware.approach_Eq",
    "modeling.hardware.performance",
    "modeling.hardware.noc",
    "modeling.hardware.mapper",
    "modeling.hardware.exec_backend",
    "modeling.hardware.hw_adapters",
)
FORBIDDEN_APPROACH_ONLY_PREFIXES = ("modeling.hardware.legacy",)
FORBIDDEN_HW_CONSTANTS = frozenset({
    "FLOPS_PER_CORE",
    "BW_DRAM",
    "GLB_BUFFER_SIZE_PER_CORE",
    "AVG_HOP_NUM",
    "LAT_PER_HOP",
    "AVG_HEAD_LAT",
    "BROADCAST_SCALER",
})


def _is_forbidden_hw_module(mod: str, is_approach: bool) -> bool:
    if any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_HW_PREFIXES):
        return True
    if is_approach and any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_APPROACH_ONLY_PREFIXES):
        return True
    return False


def find_hw_boundary_violations() -> list[str]:
    violations: list[str] = []
    for rel in _active_py_files():
        if not rel.startswith(("approach/", "offline/")):
            continue
        is_approach = rel.startswith("approach/")
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8", errors="ignore"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden_hw_module(alias.name, is_approach):
                        violations.append(f"{rel}:{node.lineno}: forbidden import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if _is_forbidden_hw_module(node.module, is_approach):
                    violations.append(f"{rel}:{node.lineno}: forbidden import from {node.module}")
                elif node.module == "cfgs.hardware":
                    for alias in node.names:
                        if alias.name in FORBIDDEN_HW_CONSTANTS:
                            violations.append(
                                f"{rel}:{node.lineno}: forbidden hardware constant import {alias.name}"
                            )
    return sorted(violations)


def cmd_hw_boundary(_args: argparse.Namespace) -> int:
    violations = find_hw_boundary_violations()
    if violations:
        for item in violations:
            print(f"VIOLATION: {item}")
        return 1
    print("OK: zero forbidden modeling/hardware-constant imports in approach/ and offline/")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_deps = sub.add_parser("deps", help="Report AST dependency graph metrics")
    p_deps.set_defaults(func=cmd_deps)

    p_imp = sub.add_parser("unused-imports", help="Report unused/duplicate imports")
    p_imp.add_argument("files", nargs="*")
    p_imp.set_defaults(func=cmd_unused_imports)

    p_links = sub.add_parser("links", help="Verify relative Markdown links")
    p_links.add_argument("docs", nargs="*")
    p_links.set_defaults(func=cmd_links)

    p_e2e = sub.add_parser("e2e-baseline", help="Run 4-policy E2E check")
    p_e2e.add_argument("--out", default=None)
    p_e2e.add_argument("--compare", default=None)
    p_e2e.add_argument("--num-hp", type=int, default=3)
    p_e2e.add_argument("--seed", type=int, default=42)
    p_e2e.set_defaults(func=cmd_e2e_baseline)

    p_hwb = sub.add_parser("hw-boundary", help="Check AST hardware modeling boundary")
    p_hwb.set_defaults(func=cmd_hw_boundary)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
