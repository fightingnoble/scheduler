"""AST boundary guard ensuring approach/ and offline/ route through v2 interfaces."""

from scripts.repo_check import find_hw_boundary_violations


import ast
from pathlib import Path


def test_no_bypassed_modeling_or_hardware_constant_imports():
    violations = find_hw_boundary_violations()
    assert violations == [], f"Hardware boundary violations found:\n" + "\n".join(violations)


def test_sim_time_is_leaf_module():
    """modeling/sim_time.py must not import hardware, approach, or offline modules."""
    src = Path("modeling/sim_time.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="modeling/sim_time.py")
    forbidden = ("modeling.hardware", "approach", "offline")
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name == p or alias.name.startswith(p + '.') for p in forbidden):
                    bad.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if any(node.module == p or node.module.startswith(p + '.') for p in forbidden):
                bad.append(node.module)
    assert bad == [], f"modeling/sim_time.py reverse imports: {bad}"
