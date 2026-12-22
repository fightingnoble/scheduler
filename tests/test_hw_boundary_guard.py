"""AST boundary guard ensuring approach/ and offline/ route through v2 interfaces."""

from scripts.repo_check import find_hw_boundary_violations


def test_no_bypassed_modeling_or_hardware_constant_imports():
    violations = find_hw_boundary_violations()
    assert violations == [], f"Hardware boundary violations found:\n" + "\n".join(violations)
