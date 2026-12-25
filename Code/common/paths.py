import os
from pathlib import Path


def project_root() -> Path:
    """Root of the repo, regardless of where it's checked out."""
    # Code/common/paths.py -> Code/common -> Code -> <repo root>
    return Path(__file__).resolve().parents[2]


def scratch_dir() -> Path:
    """Disposable/large-output root. Create it if missing."""
    d = Path(os.environ.get("SLM_SCRATCH_DIR", project_root() / ".scratch_local"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def home_dir() -> Path:
    """Permanent/small-output root. Create it if missing."""
    d = Path(os.environ.get("SLM_HOME_DIR", project_root() / "results_final"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def datasets_dir() -> Path:
    return project_root() / "Datasets"


def raw_results_dir() -> Path:
    """Per-sample raw benchmark CSVs -- large, disposable, goes on scratch."""
    d = scratch_dir() / "benchmark_results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def metrics_dir() -> Path:
    """Small aggregated metrics/tables -- permanent, goes to home."""
    d = home_dir() / "metrics"
    d.mkdir(parents=True, exist_ok=True)
    return d


def figures_dir() -> Path:
    d = home_dir() / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def hf_cache_dir() -> Path:
    d = scratch_dir() / "hf_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d
