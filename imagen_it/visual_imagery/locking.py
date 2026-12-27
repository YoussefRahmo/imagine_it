"""Guards confirmatory data access with the committed analysis plan."""
from __future__ import annotations

import subprocess
from pathlib import Path


ANALYSIS_PLAN_TAG = "analysis-plan-v2"
ANALYSIS_PLAN_RELATIVE_PATH = Path("docs/analysis_plan_locked_v2.md")


def require_analysis_plan_lock(repository_root: Path) -> None:
    """Require the working plan to match the version committed at the lock tag."""
    repository_root = Path(repository_root)
    plan_path = repository_root / ANALYSIS_PLAN_RELATIVE_PATH
    if not plan_path.is_file():
        raise RuntimeError(
            f"Confirmatory access is blocked: {plan_path} does not exist"
        )

    tag_result = subprocess.run(
        ["git", "rev-parse", "--verify", f"refs/tags/{ANALYSIS_PLAN_TAG}"],
        cwd=repository_root,
        capture_output=True,
        check=False,
        text=True,
    )
    if tag_result.returncode != 0:
        raise RuntimeError(
            f"Confirmatory access is blocked: Git tag {ANALYSIS_PLAN_TAG!r} is missing"
        )

    tagged_plan = subprocess.run(
        ["git", "show", f"{ANALYSIS_PLAN_TAG}:{ANALYSIS_PLAN_RELATIVE_PATH.as_posix()}"],
        cwd=repository_root,
        capture_output=True,
        check=False,
        text=True,
    )
    if tagged_plan.returncode != 0:
        raise RuntimeError(
            f"Git tag {ANALYSIS_PLAN_TAG!r} does not contain "
            f"{ANALYSIS_PLAN_RELATIVE_PATH.as_posix()}"
        )

    current_text = plan_path.read_text(encoding="utf-8")
    if "**Status:** LOCKED" not in current_text:
        raise RuntimeError(
            "Confirmatory access is blocked: analysis plan is not marked LOCKED"
        )
    if current_text != tagged_plan.stdout:
        raise RuntimeError(
            "Confirmatory access is blocked: analysis plan differs from its tagged version"
        )
