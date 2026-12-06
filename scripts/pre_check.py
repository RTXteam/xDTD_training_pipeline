#!/usr/bin/env python3
"""Preflight dry-run check for the xDTD training pipeline.

Validates that everything is in place BEFORE step 1:
  - Conda env installed with all required packages
  - System resources (CPU, RAM, GPU) match config
  - config.yaml is valid
  - External APIs are reachable
  - Manual download files are present (gt_pairs_raw.tsv, drugbank.xml)
  - KG JSONL files present and correctly formatted
  - Sufficient disk space


Exit code 0 = all checks pass; non-zero = at least one critical check failed.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import yaml

pathlist = os.getcwd().split(os.path.sep)
ROOTindex = pathlist.index("xDTD_training_pipeline")
ROOTPath = os.path.sep.join([*pathlist[:(ROOTindex + 1)]])

# Package name → Python import name (where they differ)
IMPORT_MAP = {
    'pytorch': 'torch',
    'graph-tool': 'graph_tool',
    'scikit-learn': 'sklearn',
    'scikit-optimize': 'skopt',
    'pyyaml': 'yaml',
    'hummingbird-ml': 'hummingbird.ml',
}
# Package name → importlib.metadata name (where they differ)
METADATA_MAP = {
    'pytorch': 'torch',
    'pyyaml': 'PyYAML',
}
# Build-only packages: skip import/version checks
SKIP_PACKAGES = {'pip', 'cxx-compiler', 'pybind11'}


# ─────────────────────────────────────────────────────────────────────────────
# Result tracking
# ─────────────────────────────────────────────────────────────────────────────

class CheckResult:
    def __init__(self):
        self.passed = 0
        self.warned = 0
        self.failed = 0
        self.details = []

    def ok(self, msg):
        self.passed += 1
        self.details.append(("PASS", msg))
        print(f"  ✅ {msg}")

    def warn(self, msg):
        self.warned += 1
        self.details.append(("WARN", msg))
        print(f"  ⚠️  {msg}")

    def fail(self, msg):
        self.failed += 1
        self.details.append(("FAIL", msg))
        print(f"  ❌ {msg}")

    def check(self, condition, pass_msg, fail_msg):
        if condition:
            self.ok(pass_msg)
        else:
            self.fail(fail_msg)
        return condition

    def summary(self):
        print(f"\n{'='*60}")
        print(f"PREFLIGHT SUMMARY: {self.passed} passed, "
              f"{self.warned} warnings, {self.failed} failed")
        if self.failed > 0:
            print("\nFailed checks:")
            for level, msg in self.details:
                if level == "FAIL":
                    print(f"  ❌ {msg}")
        if self.warned > 0:
            print("\nWarnings:")
            for level, msg in self.details:
                if level == "WARN":
                    print(f"  ⚠️  {msg}")
        return self.failed == 0


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_env_yaml(yaml_path):
    """Parse conda env YAML, return list of (name, constraint, source)."""
    with open(yaml_path) as f:
        spec = yaml.safe_load(f)

    packages = []
    for dep in spec.get('dependencies', []):
        if isinstance(dep, str):
            match = re.match(r'^([a-zA-Z0-9_-]+)(.*)', dep)
            if match:
                name = match.group(1)
                constraint = match.group(2).strip()
                packages.append((name, constraint, 'conda'))
        elif isinstance(dep, dict) and 'pip' in dep:
            for pip_dep in dep['pip']:
                match = re.match(r'^([a-zA-Z0-9_.-]+)(.*)', pip_dep)
                if match:
                    name = match.group(1)
                    constraint = match.group(2).strip()
                    packages.append((name, constraint, 'pip'))
    return packages


def _get_installed_version(pkg_name):
    """Get installed version via importlib.metadata, falling back to __version__."""
    from importlib.metadata import version as pkg_version, PackageNotFoundError

    metadata_name = METADATA_MAP.get(pkg_name, pkg_name)
    try:
        return pkg_version(metadata_name)
    except PackageNotFoundError:
        pass

    import_name = IMPORT_MAP.get(pkg_name, pkg_name)
    try:
        mod = __import__(import_name.split('.')[0])
        return getattr(mod, '__version__', None)
    except ImportError:
        return None


def _version_at_least(actual_str, constraint):
    """Check installed version is at least as new as the constraint.

    Only warns if installed version is OLDER than the spec.
    Newer versions are always fine.
    Returns (ok, detail_string).
    """
    if not constraint:
        return True, actual_str

    # Clean version strings like "2.98 (commit c96a6bf3, )" → "2.98"
    clean = re.match(r'[\d.]+', actual_str)
    actual_clean = clean.group() if clean else actual_str

    # Parse operator and expected version
    match = re.match(r'^([><=!~]+)(.*)', constraint)
    if not match:
        return True, f"{actual_str} (spec: {constraint})"

    expected_str = match.group(2).strip()
    if not expected_str:
        return True, actual_str

    try:
        from packaging.version import Version
        actual_v = Version(actual_clean)
        expected_v = Version(expected_str)

        if actual_v >= expected_v:
            return True, f"{actual_str} (spec: {constraint})"
        else:
            return False, (f"{actual_str} — OLDER than spec {constraint}")
    except Exception:
        actual_parts = actual_clean.split('.')[:2]
        expected_parts = expected_str.split('.')[:2]
        ok = actual_parts >= expected_parts
        return ok, f"{actual_str} (spec: {constraint})"


# ─────────────────────────────────────────────────────────────────────────────
# Check functions
# ─────────────────────────────────────────────────────────────────────────────

def check_conda_env(r):
    """Check conda env exists, is activated, and all YAML packages are installed."""
    print("\n=== Conda Environment ===")

    env_name = os.environ.get('CONDA_DEFAULT_ENV', '')

    # 1. Check whether env exists / is activated
    if env_name != 'xDTD_training_pipeline':
        try:
            result = subprocess.run(
                ['conda', 'env', 'list'],
                capture_output=True, text=True, timeout=10,
            )
            if 'xDTD_training_pipeline' in result.stdout:
                r.warn(
                    f"Env xDTD_training_pipeline exists but not activated "
                    f"(current: '{env_name}'). "
                    "Run: conda run -n xDTD_training_pipeline "
                    "python scripts/pre_check.py"
                )
            else:
                r.fail(
                    "Conda env xDTD_training_pipeline NOT found. "
                    "Create: conda env create -f "
                    "envs/xDTD_training_pipeline_env.yml"
                )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            r.fail("Cannot verify conda env — 'conda' command unavailable")
        return

    r.ok(f"Running in conda env: {env_name}")

    # 2. Parse YAML spec and verify all packages are installed
    yaml_path = os.path.join(
        ROOTPath, "envs", "xDTD_training_pipeline_env.yml")
    if not os.path.exists(yaml_path):
        r.warn("envs/xDTD_training_pipeline_env.yml not found — "
               "skipping package checks")
        return

    packages = _parse_env_yaml(yaml_path)

    for pkg_name, constraint, source in packages:
        if pkg_name in SKIP_PACKAGES:
            continue

        # Python version
        if pkg_name == 'python':
            actual = (f"{sys.version_info.major}.{sys.version_info.minor}"
                      f".{sys.version_info.micro}")
            ok, detail = _version_at_least(actual, constraint)
            if ok:
                r.ok(f"python: {detail}")
            else:
                r.warn(f"python: {detail}")
            continue

        # Check importability
        import_name = IMPORT_MAP.get(pkg_name, pkg_name)
        try:
            __import__(import_name.split('.')[0])
        except ImportError:
            r.fail(f"{pkg_name} ({import_name}) NOT importable — "
                   "install in conda env")
            continue

        # Check version (only warn if older than spec)
        actual_ver = _get_installed_version(pkg_name)
        if actual_ver and constraint:
            ok, detail = _version_at_least(actual_ver, constraint)
            if ok:
                r.ok(f"{pkg_name}: {detail}")
            else:
                r.warn(f"{pkg_name}: {detail}")
        else:
            suffix = f" ({actual_ver})" if actual_ver else ""
            r.ok(f"{pkg_name}: importable{suffix}")


def check_system_resources(r, cfg):
    """Check CPU cores, RAM, GPU count and VRAM vs config."""
    print("\n=== System Resources ===")

    n_cpus = os.cpu_count() or 0
    workers = cfg.get('PARALLEL_PRECOMPUTE', {}).get('WORKERS', 60)
    r.check(n_cpus >= workers,
            f"CPU cores: {n_cpus} ≥ {workers} workers configured",
            f"CPU cores: {n_cpus} < {workers} workers — "
            "reduce PARALLEL_PRECOMPUTE.WORKERS in config.yaml")

    n2v_workers = cfg.get('NODE2VEC', {}).get('WORKERS', 64)
    if n_cpus < n2v_workers:
        r.warn(f"CPU cores ({n_cpus}) < NODE2VEC.WORKERS ({n2v_workers})")
    else:
        r.ok(f"CPU cores ({n_cpus}) ≥ NODE2VEC.WORKERS ({n2v_workers})")

    try:
        import psutil
        total_ram_gb = psutil.virtual_memory().total / 1e9
        r.ok(f"System RAM: {total_ram_gb:.0f} GB")
        if total_ram_gb < 64:
            r.warn("Less than 64 GB RAM — step 19 workers may be "
                   "constrained")
    except ImportError:
        try:
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemTotal'):
                        total_kb = int(line.split()[1])
                        r.ok(f"System RAM: {total_kb / 1e6:.0f} GB")
                        break
        except Exception:
            r.warn("Cannot determine system RAM (psutil not installed)")

    gpu_ids = cfg.get('PARALLEL_PRECOMPUTE', {}).get('GPU_IDS', [])
    try:
        import torch
        if torch.cuda.is_available():
            n_gpus = torch.cuda.device_count()
            r.ok(f"CUDA available: {n_gpus} GPU(s)")
            for gid in gpu_ids:
                if gid < n_gpus:
                    name = torch.cuda.get_device_name(gid)
                    vram_mb = (torch.cuda.get_device_properties(gid)
                               .total_memory / 1e6)
                    r.ok(f"GPU {gid}: {name} ({vram_mb:.0f} MB VRAM)")
                    if vram_mb < 20000:
                        r.warn(f"GPU {gid}: {vram_mb:.0f} MB — "
                               "may OOM during path scoring")
                else:
                    r.fail(f"GPU {gid} not available "
                           f"(only {n_gpus} GPUs)")
        else:
            if gpu_ids:
                r.warn(f"CUDA not available but GPU_IDS={gpu_ids}")
            else:
                r.ok("No GPU configured (CPU-only mode)")
    except ImportError:
        r.fail("PyTorch not importable — cannot check GPU")


def check_config(cfg, r):
    """Validate config.yaml consistency."""
    print("\n=== Config Validation ===")

    pp = cfg.get('PARALLEL_PRECOMPUTE', {})
    r.check(pp.get('N_drugs', 0) > 0,
            f"N_drugs = {pp.get('N_drugs')}", "N_drugs missing or zero")
    r.check(pp.get('N_paths', 0) > 0,
            f"N_paths = {pp.get('N_paths')}", "N_paths missing or zero")
    r.check(pp.get('BATCH_SIZE', 0) > 0,
            f"BATCH_SIZE = {pp.get('BATCH_SIZE')}",
            "BATCH_SIZE missing or zero")
    r.check(pp.get('GPU_THRESHOLD', 0) > 0,
            f"GPU_THRESHOLD = {pp.get('GPU_THRESHOLD')}",
            "GPU_THRESHOLD missing or zero")

    gpu_ids = pp.get('GPU_IDS', [])
    r.check(isinstance(gpu_ids, list) and len(gpu_ids) > 0,
            f"GPU_IDS = {gpu_ids}", f"GPU_IDS invalid: {gpu_ids}")

    mp = cfg.get('MODELINFO', {}).get('PARAMS', {})
    r.check(mp.get('MAX_PATH', 0) > 0,
            f"MAX_PATH = {mp.get('MAX_PATH')}", "MAX_PATH missing or zero")
    r.check(mp.get('BANDWIDTH', 0) > 0,
            f"BANDWIDTH = {mp.get('BANDWIDTH')}",
            "BANDWIDTH missing or zero")
    r.check('SEED' in mp,
            f"SEED = {mp.get('SEED')}", "SEED missing in MODELINFO.PARAMS")

    db = cfg.get('DATABASE', {})
    r.check(db.get('DATABASE_NAME'),
            f"DATABASE_NAME = {db.get('DATABASE_NAME')}",
            "DATABASE_NAME missing")


def check_disk_space(r):
    """Check available disk space."""
    print("\n=== Disk Space ===")
    usage = shutil.disk_usage(ROOTPath)
    free_gb = usage.free / 1e9
    total_gb = usage.total / 1e9
    if free_gb < 50:
        r.fail(f"Disk: {free_gb:.0f} GB free — insufficient "
               "(need 50+ GB)")
    elif free_gb < 100:
        r.warn(f"Disk: {free_gb:.0f} GB free / {total_gb:.0f} GB total — "
               "may be tight for full pipeline")
    else:
        r.ok(f"Disk: {free_gb:.0f} GB free / {total_gb:.0f} GB total")


def check_api_connectivity(r):
    """Check external APIs and download URLs are reachable."""
    print("\n=== API Connectivity ===")

    import urllib.request

    urls = [
        ("Node Normalizer API",
         "https://nodenormalization-sri.renci.org/1.5/"
         "get_normalized_nodes?curie=MONDO:0005015"),
        ("DrugMechDB (GitHub)",
         "https://raw.githubusercontent.com/SuLab/DrugMechDB/main/"
         "indication_paths.yaml"),
        ("HuggingFace Datasets",
         "https://huggingface.co/api/datasets/everycure/drug-list"),
        ("MolePro AWS",
         "https://molepro.s3.amazonaws.com"),
        ("RxNav API",
         "https://rxnav.nlm.nih.gov/REST/version.json"),
    ]

    for name, url in urls:
        try:
            req = urllib.request.Request(url, method='HEAD')
            req.add_header('User-Agent', 'xDTD-preflight/1.0')
            resp = urllib.request.urlopen(req, timeout=10)
            r.ok(f"{name}: reachable (HTTP {resp.status})")
        except urllib.request.HTTPError as e:
            if e.code in (200, 301, 302, 403, 405):
                r.ok(f"{name}: reachable (HTTP {e.code})")
            else:
                r.warn(f"{name}: HTTP {e.code}")
        except Exception as e:
            r.warn(f"{name}: unreachable ({type(e).__name__})")


def check_manual_downloads(r):
    """Check manually downloaded files needed before the pipeline starts."""
    print("\n=== Manual Download Prerequisites ===")

    # gt_pairs_raw.tsv: needed by step 5
    gt_path = os.path.join(ROOTPath, "data", "gt_pairs_raw.tsv")
    if os.path.exists(gt_path):
        size = os.path.getsize(gt_path)
        r.ok(f"gt_pairs_raw.tsv exists ({size / 1e6:.1f} MB)")
        with open(gt_path) as f:
            header = f.readline().strip().split('\t')
            expected = ['source', 'target']
            missing = [c for c in expected if c not in header]
            r.check(len(missing) == 0,
                    f"gt_pairs_raw.tsv header: {header[:6]}",
                    f"gt_pairs_raw.tsv MISSING columns: {missing}")
            first = f.readline().strip().split('\t')
            if len(first) >= 2:
                r.check(':' in first[0] and ':' in first[1],
                        f"gt_pairs_raw.tsv CURIEs valid: "
                        f"{first[0]}, {first[1]}",
                        f"gt_pairs_raw.tsv CURIEs invalid: {first[:2]}")
    else:
        r.fail("gt_pairs_raw.tsv NOT FOUND — required for step 5. "
               "Place at data/gt_pairs_raw.tsv")

    # drugbank.xml: needed by step 7
    db_path = os.path.join(ROOTPath, "data", "drugbank.xml")
    if os.path.exists(db_path):
        size = os.path.getsize(db_path)
        r.ok(f"drugbank.xml exists ({size / 1e9:.1f} GB)")
        with open(db_path, 'rb') as f:
            header = f.read(100)
            r.check(b'<?xml' in header or b'<drugbank' in header,
                    "drugbank.xml is valid XML format",
                    "drugbank.xml not valid XML — may be corrupted")
    else:
        r.fail("drugbank.xml NOT FOUND — required for step 7. "
               "Download from https://go.drugbank.com/releases/latest")


def check_kg_jsonl(r):
    """Validate KG JSONL raw files are present and correctly formatted."""
    print("\n=== KG JSONL Format Check ===")

    nodes_path = os.path.join(
        ROOTPath, "data", "translator_kg", "nodes.jsonl")
    edges_path = os.path.join(
        ROOTPath, "data", "translator_kg", "edges.jsonl")

    any_missing = False
    for path, label in [(nodes_path, "nodes.jsonl"),
                        (edges_path, "edges.jsonl")]:
        if not os.path.exists(path):
            r.fail(f"{label} NOT found at data/translator_kg/ — "
                   "download KG before running the pipeline")
            any_missing = True
        else:
            r.ok(f"{label} exists "
                 f"({os.path.getsize(path) / 1e9:.1f} GB)")

    if any_missing:
        return

    # Validate node format
    with open(nodes_path) as f:
        try:
            node = json.loads(f.readline())
            req_keys = {'id', 'category', 'name'}
            missing = req_keys - set(node.keys())
            r.check(len(missing) == 0,
                    "Node required keys: id, category, name",
                    f"Node MISSING keys: {missing}")

            cat = node.get('category')
            r.check(isinstance(cat, list),
                    f"node.category is list "
                    f"(len={len(cat) if cat else 0})",
                    f"node.category is {type(cat).__name__} — "
                    "expects list")

            eq = node.get('equivalent_identifiers')
            r.check(eq is not None,
                    f"node.equivalent_identifiers present "
                    f"(len={len(eq) if eq else 0})",
                    "node.equivalent_identifiers MISSING — "
                    "step 7 needs it")

            r.check(isinstance(node.get('name', ''), (str, type(None))),
                    "node.name is string",
                    "node.name: unexpected type")
        except json.JSONDecodeError as e:
            r.fail(f"nodes.jsonl first line is not valid JSON: {e}")

    # Validate edge format
    with open(edges_path) as f:
        try:
            edge = json.loads(f.readline())
            req_keys = {'subject', 'object', 'predicate'}
            missing = req_keys - set(edge.keys())
            r.check(len(missing) == 0,
                    "Edge required keys: subject, object, predicate",
                    f"Edge MISSING keys: {missing}")

            sources = edge.get('sources', [])
            if sources and isinstance(sources, list):
                r.check(isinstance(sources[0], dict),
                        "edge.sources is list of dicts",
                        f"edge.sources[0] is "
                        f"{type(sources[0]).__name__}")
                if isinstance(sources[0], dict):
                    r.check('resource_id' in sources[0],
                            "edge.sources[0] has resource_id",
                            "MISSING resource_id in sources")
                    r.check('resource_role' in sources[0],
                            "edge.sources[0] has resource_role",
                            "MISSING resource_role in sources")
            else:
                r.warn("edge.sources empty on first edge")

            pubs = edge.get('publications', [])
            r.check(isinstance(pubs, (list, type(None))),
                    "edge.publications is list or None",
                    f"edge.publications: {type(pubs).__name__}")

            pred = edge.get('predicate', '')
            r.check(pred.startswith('biolink:'),
                    f"edge.predicate has biolink: prefix ({pred})",
                    f"edge.predicate unexpected: {pred}")
        except json.JSONDecodeError as e:
            r.fail(f"edges.jsonl first line is not valid JSON: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Preflight check for xDTD training pipeline. "
                    "Run before step 1 to verify all prerequisites.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config",
                        default=os.path.join(ROOTPath, "config.yaml"),
                        help="Path to config.yaml")
    args = parser.parse_args()

    print("xDTD Pipeline Preflight Check")
    print(f"Config: {args.config}")
    print(f"Root:   {ROOTPath}")
    print("=" * 60)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    r = CheckResult()

    check_conda_env(r)
    check_system_resources(r, cfg)
    check_config(cfg, r)
    check_disk_space(r)
    check_api_connectivity(r)
    check_manual_downloads(r)
    check_kg_jsonl(r)

    ok = r.summary()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
