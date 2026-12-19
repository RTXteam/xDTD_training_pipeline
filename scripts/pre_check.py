#!/usr/bin/env python3
"""Preflight dry-run check for the xDTD training pipeline.

Validates that everything is in place BEFORE step 1:
  - Conda env is activated, with all required packages
  - config.yaml has every key that Run_Pipeline.smk reads, with usable values
  - System resources (CPU, RAM, GPU, disk) match config.yaml
  - Download URLs and external APIs used by the pipeline respond
  - Manually placed files are present and complete (gt_pairs_raw.tsv, drugbank.xml)
  - Files shipped with the repository are present
  - KG JSONL files are correctly formatted, if they were already downloaded
    (step 1 downloads only the files that are missing)

Run it from inside the repository, like the pipeline itself.

Exit code 0 = no critical check failed; non-zero = at least one failed.
"""

import argparse
import csv
import importlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

try:
    import yaml
except ImportError:
    sys.exit("❌ PyYAML is not installed in this Python. Activate the pipeline "
             "environment first: conda activate xDTD_training_pipeline")

pathlist = os.getcwd().split(os.path.sep)
if "xDTD_training_pipeline" not in pathlist:
    sys.exit("❌ Run this from inside a folder named 'xDTD_training_pipeline': "
             "the pipeline scripts locate their files by that folder name")
ROOTindex = pathlist.index("xDTD_training_pipeline")
ROOTPath = os.path.sep.join([*pathlist[:(ROOTindex + 1)]])

# Disk use of one complete run: KG 28 GB, other data 22 GB, models 28 GB,
# results 11 GB, final database 39 GB = 128 GB.
FULL_RUN_GB = 130
DISK_MARGIN_GB = 70  # warn when less than this remains on top of the run itself

# Rows read from the start of each KG file; the last row is checked as well.
KG_SAMPLE_ROWS = 10000

NODE_NORM_URL = ("https://nodenormalization-sri.renci.org/1.5/"
                 "get_normalized_nodes")
RXNAV_URL = "https://rxnav.nlm.nih.gov/REST/version.json"
MOLEPRO_URL = "https://molepro.s3.amazonaws.com"
BIOLINK_URL = ("https://raw.githubusercontent.com/biolink/biolink-model/"
               "v{}/biolink-model.yaml")
BIOLINK_FALLBACK = "4.2.0"  # used by step 2 when the KG has no metadata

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

    # CONDA_DEFAULT_ENV is a full path for envs created with `conda create -p`
    env_name = os.path.basename(os.environ.get('CONDA_DEFAULT_ENV', ''))

    # 1. The env must be active: the pipeline steps run with its `python`
    if env_name != 'xDTD_training_pipeline':
        try:
            result = subprocess.run(
                ['conda', 'env', 'list'],
                capture_output=True, text=True, timeout=60,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            r.fail("Conda env xDTD_training_pipeline is not active, and the "
                   "'conda' command is unavailable")
            return
        exists = any(
            os.path.basename(field) == 'xDTD_training_pipeline'
            for line in result.stdout.splitlines() if not line.startswith('#')
            for field in line.split()
        )
        if exists:
            r.fail(f"Conda env xDTD_training_pipeline is not active (current: "
                   f"'{env_name}'), so its packages were not checked. "
                   "Run: conda activate xDTD_training_pipeline")
        else:
            r.fail("Conda env xDTD_training_pipeline NOT found. Create: "
                   "conda env create -f envs/xDTD_training_pipeline_env.yml")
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
            importlib.import_module(import_name)
        except Exception as e:  # broken binaries raise OSError, not ImportError
            r.fail(f"{pkg_name} ({import_name}) NOT importable — "
                   f"{type(e).__name__}: {e}")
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
    workers = cfg['PARALLEL_PRECOMPUTE'].get('WORKERS', 80)
    r.check(n_cpus >= workers,
            f"CPU cores: {n_cpus} ≥ {workers} workers configured",
            f"CPU cores: {n_cpus} < {workers} workers — "
            "reduce PARALLEL_PRECOMPUTE.WORKERS in config.yaml")

    n2v_workers = cfg['NODE2VEC']['WORKERS']
    if n_cpus < n2v_workers:
        r.warn(f"CPU cores ({n_cpus}) < NODE2VEC.WORKERS ({n2v_workers})")
    else:
        r.ok(f"CPU cores ({n_cpus}) ≥ NODE2VEC.WORKERS ({n2v_workers})")

    n_procs = cfg['MODELINFO']['PARAMS']['EXPERT_PATH_PROCESS']
    if n_cpus < n_procs:
        r.warn(f"CPU cores ({n_cpus}) < MODELINFO.PARAMS.EXPERT_PATH_PROCESS "
               f"({n_procs}) — step 10 will be oversubscribed")
    else:
        r.ok(f"CPU cores ({n_cpus}) ≥ EXPERT_PATH_PROCESS ({n_procs})")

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

    # GPU id → the config settings that use it
    gpu_users = {}
    for gid in cfg['PARALLEL_PRECOMPUTE']['GPU_IDS']:
        gpu_users.setdefault(gid, []).append("PARALLEL_PRECOMPUTE.GPU_IDS")
    gpu_users.setdefault(cfg['MODELINFO']['PARAMS']['GPU'], []).append(
        "MODELINFO.PARAMS.GPU")
    if cfg['ENSEMBLE']['DEVICE'] == 'cuda':
        # step 13 only uses the first entry
        gpu_users.setdefault(cfg['ENSEMBLE']['GPU_IDS'][0], []).append(
            "ENSEMBLE.GPU_IDS[0]")

    try:
        import torch
    except Exception as e:
        r.fail(f"PyTorch not importable — cannot check GPU "
               f"({type(e).__name__}: {e})")
        return
    if not torch.cuda.is_available():
        r.fail("CUDA not available — training would fall back to CPU and the "
               "step 19 GPU workers cannot start")
        return
    n_gpus = torch.cuda.device_count()
    r.ok(f"CUDA available: {n_gpus} GPU(s)")
    for gid, users in sorted(gpu_users.items()):
        if gid >= n_gpus:
            r.fail(f"GPU {gid} ({', '.join(users)}) not available "
                   f"(only {n_gpus} GPUs)")
            continue
        name = torch.cuda.get_device_name(gid)
        vram_mb = torch.cuda.get_device_properties(gid).total_memory / 1e6
        r.ok(f"GPU {gid} ({', '.join(users)}): {name} ({vram_mb:.0f} MB VRAM)")
        if vram_mb < 20000:
            r.warn(f"GPU {gid}: {vram_mb:.0f} MB — may OOM during path scoring")


# ── Config rules: every key Run_Pipeline.smk reads ───────────────────────────

def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


TEXT = ("non-empty text", lambda v: isinstance(v, str) and v.strip() != '')
URL = ("an http(s) URL",
       lambda v: isinstance(v, str) and v.startswith(('http://', 'https://')))
COUNT = ("an integer ≥ 1", lambda v: _is_int(v) and v >= 1)
INDEX = ("an integer ≥ 0", lambda v: _is_int(v) and v >= 0)
POSITIVE = ("a number > 0 (write 0.0005, not 5e-4)",
            lambda v: _is_num(v) and v > 0)
FRACTION = ("a number between 0 and 1", lambda v: _is_num(v) and 0 < v < 1)
GPU_LIST = ("a non-empty list of GPU ids, e.g. [0, 1]",
            lambda v: isinstance(v, list) and len(v) > 0
            and all(_is_int(g) and g >= 0 for g in v))

CONFIG_RULES = {
    'DRUGMECHDBINFO.LINK': URL,
    'DRUGMECHDBINFO.DRUGMECHDB_PATH': TEXT,
    'TRANSLATOR_KG.DOWNLOAD_URL': URL,
    'TRANSLATOR_KG.NODES_JSONL': TEXT,
    'TRANSLATOR_KG.EDGES_JSONL': TEXT,
    'GROUND_TRUTH_PAIRS.DIR': TEXT,
    'GROUND_TRUTH_PAIRS.GT_RAW_FILE': TEXT,
    'DRUG_DISEASE_LIST.DIR': TEXT,
    'DRUG_DISEASE_LIST.DRUG_DATASET': TEXT,
    'DRUG_DISEASE_LIST.DRUG_FILE': TEXT,
    'DRUG_DISEASE_LIST.DISEASE_DATASET': TEXT,
    'DRUG_DISEASE_LIST.DISEASE_FILE': TEXT,
    'EXTERNAL_DATA.DRUGBANK_XML': TEXT,
    'MODELINFO.PARAMS.BANDWIDTH': COUNT,
    'MODELINFO.PARAMS.MAX_PATH': COUNT,
    'MODELINFO.PARAMS.BUCKET_INTERVAL': COUNT,
    'MODELINFO.PARAMS.SEED': INDEX,
    'MODELINFO.PARAMS.GPU': INDEX,
    'MODELINFO.PARAMS.STATE_HISTORY': COUNT,
    'MODELINFO.PARAMS.LEARNING_RATE': POSITIVE,
    'MODELINFO.PARAMS.EXPERT_PATH_PROCESS': (
        "an integer ≥ 1, or -1 for all cores",
        lambda v: _is_int(v) and (v >= 1 or v == -1)),
    'MODELINFO.PARAMS.EXPERT_PATH_BATCH_SIZE': COUNT,
    'NODE2VEC.EMBEDDING_DIM': COUNT,
    'NODE2VEC.WALK_LENGTH': COUNT,
    'NODE2VEC.WALKS_PER_NODE': COUNT,
    'NODE2VEC.P': POSITIVE,
    'NODE2VEC.Q': POSITIVE,
    'NODE2VEC.ITERATIONS': COUNT,
    'NODE2VEC.WINDOW_SIZE': COUNT,
    'NODE2VEC.WORKERS': COUNT,
    'NODE2VEC.SEED': INDEX,
    'ENSEMBLE.N_SHARDS': COUNT,
    'ENSEMBLE.N_REPLACEMENTS': COUNT,
    'ENSEMBLE.SKOPT_N_CALLS': COUNT,
    'ENSEMBLE.SKOPT_N_RANDOM_STARTS': COUNT,
    'ENSEMBLE.DEVICE': (
        "'cpu' or 'cuda'",
        lambda v: v in ('cpu', 'cuda')),
    'ENSEMBLE.GPU_IDS': GPU_LIST,
    'ENSEMBLE.EARLY_STOPPING_ROUNDS': INDEX,
    'ENSEMBLE.HPO_INNER_TEST_SIZE': FRACTION,
    'SPLIT.TEST_SIZE': FRACTION,
    'SPLIT.VAL_SIZE': FRACTION,
    'PARALLEL_PRECOMPUTE.K': COUNT,
    'PARALLEL_PRECOMPUTE.N_drugs': COUNT,
    'PARALLEL_PRECOMPUTE.N_paths': COUNT,
    'PARALLEL_PRECOMPUTE.BATCH_SIZE': COUNT,
    'PARALLEL_PRECOMPUTE.GPU_IDS': GPU_LIST,
    'PARALLEL_PRECOMPUTE.GPU_THRESHOLD': COUNT,
    'DATABASE.DATABASE_NAME': TEXT,
}
# Run_Pipeline.smk has defaults for these, so they are only checked if present
OPTIONAL_CONFIG_RULES = {
    'KGINFO.REMOVE_KNOWLEDGE_SOURCES': (
        "a list of infores ids (may be empty)",
        lambda v: isinstance(v, list) and all(isinstance(s, str) for s in v)),
    'PARALLEL_PRECOMPUTE.WORKERS': COUNT,
    'PARALLEL_PRECOMPUTE.GPU_BATCH_SIZE': COUNT,
}


def load_config(path, r):
    """Read config.yaml. Returns a dict, or None if it cannot be used."""
    try:
        with open(path) as f:
            cfg = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        r.fail(f"Cannot read {path}: {e}")
        return None
    if not isinstance(cfg, dict):
        r.fail(f"{path} is empty or is not a set of `key: value` sections")
        return None
    return cfg


def check_config(cfg, r):
    """Check every config key the pipeline reads. Returns True if all are OK."""
    print("\n=== Config Validation ===")

    failed_before = r.failed
    if not isinstance(cfg.get('KGINFO'), dict):
        r.fail("KGINFO section missing")
    for key, (expected, is_valid) in {**CONFIG_RULES,
                                      **OPTIONAL_CONFIG_RULES}.items():
        value, found = cfg, True
        for part in key.split('.'):
            if not isinstance(value, dict) or part not in value:
                found = False
                break
            value = value[part]
        if not found:
            if key in CONFIG_RULES:
                r.fail(f"{key} missing")
        elif is_valid(value):
            r.ok(f"{key} = {value}")
        else:
            r.fail(f"{key} = {value!r} — expected {expected}")
    return r.failed == failed_before


def _data_path(*parts):
    return os.path.join(ROOTPath, "data", *parts)


def _size_gb(path):
    """Size of a file or folder in GB (0 if it does not exist)."""
    if os.path.isfile(path):
        return os.path.getsize(path) / 1e9
    return sum(
        os.path.getsize(os.path.join(folder, name))
        for folder, _, names in os.walk(path) for name in names
        if os.path.isfile(os.path.join(folder, name))
    ) / 1e9


def check_disk_space(r, cfg):
    """Check there is room for what a complete run still has to write."""
    print("\n=== Disk Space ===")
    present_gb = sum(_size_gb(os.path.join(ROOTPath, name)) for name in (
        "data", "models", "results", cfg['DATABASE']['DATABASE_NAME']))
    needed_gb = max(0, FULL_RUN_GB - present_gb)
    free_gb = shutil.disk_usage(ROOTPath).free / 1e9
    msg = (f"Disk: {free_gb:.0f} GB free, about {needed_gb:.0f} GB still needed "
           f"(a full run takes ~{FULL_RUN_GB} GB, {present_gb:.0f} GB present)")
    if free_gb < needed_gb:
        r.fail(msg)
    elif free_gb < needed_gb + DISK_MARGIN_GB:
        r.warn(msg + " — little headroom")
    else:
        r.ok(msg)


def _step1_missing(cfg):
    """The step 1 files that do not exist yet. Step 1 downloads only these."""
    lists = cfg['DRUG_DISEASE_LIST']
    files = {
        'drugmechdb': (cfg['DRUGMECHDBINFO']['DRUGMECHDB_PATH'],),
        'nodes': (cfg['TRANSLATOR_KG']['NODES_JSONL'],),
        'edges': (cfg['TRANSLATOR_KG']['EDGES_JSONL'],),
        'drug_list': (lists['DIR'], lists['DRUG_FILE']),
        'disease_list': (lists['DIR'], lists['DISEASE_FILE']),
    }
    return {name for name, parts in files.items()
            if not os.path.exists(_data_path(*parts))}


def check_step1_tools(r, cfg):
    """Check the command-line tools step 1 needs for the missing files."""
    print("\n=== Download Tools ===")
    missing = _step1_missing(cfg)
    tools = []
    if 'drugmechdb' in missing:
        tools += ["curl"]
    if missing & {'nodes', 'edges'}:
        tools += ["wget", "tar", "zstd"]
    if not tools:
        r.ok("No download tools needed")
    for tool in tools:
        r.check(shutil.which(tool), f"{tool} found",
                f"{tool} NOT found — step 1 needs it")


def _detect_biolink_version(kg_dir):
    """Same lookup as scripts/process_translator_kg.py; None if not found."""
    for name, key in (('content_metadata.json', 'biolink_model_version'),
                      ('graph-metadata.json', 'translator:biolinkVersion')):
        path = os.path.join(kg_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            with open(path) as f:
                version = json.load(f).get(key)
        except (ValueError, AttributeError):
            continue
        if version:
            return str(version).lstrip('v')
    return None


def _request(url, payload=None):
    """HEAD `url`, or POST `payload` as JSON. Returns (body, error)."""
    error = None
    for _ in range(2):  # one retry, so a brief glitch does not fail the check
        try:
            req = urllib.request.Request(
                url, method='HEAD' if payload is None else 'POST',
                data=None if payload is None else json.dumps(payload).encode(),
                headers={'User-Agent': 'xDTD-preflight/1.0',
                         'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read(), None
        except urllib.error.HTTPError as e:
            error = f"HTTP {e.code}"
        except Exception as e:
            error = f"unreachable ({type(e).__name__}: {e})"
    return None, error


def check_api_connectivity(r, cfg):
    """Check the download URLs and APIs the pipeline will call."""
    print("\n=== Downloads and APIs ===")

    # Step 1 downloads, with the URLs taken from config.yaml
    missing = _step1_missing(cfg)
    lists = cfg['DRUG_DISEASE_LIST']
    hf = "https://huggingface.co/api/datasets/"
    for name, files, url in (
        ("Translator KG archive", {'nodes', 'edges'},
         cfg['TRANSLATOR_KG']['DOWNLOAD_URL']),
        ("DrugMechDB", {'drugmechdb'},
         f"{cfg['DRUGMECHDBINFO']['LINK']}/"
         f"{cfg['DRUGMECHDBINFO']['DRUGMECHDB_PATH']}"),
        ("Drug list", {'drug_list'}, hf + lists['DRUG_DATASET']),
        ("Disease list", {'disease_list'}, hf + lists['DISEASE_DATASET']),
    ):
        if not files & missing:
            r.ok(f"{name}: already downloaded, step 1 will keep it")
            continue
        _, error = _request(url)
        r.check(error is None, f"{name}: reachable",
                f"{name}: {error} — step 1 needs {url}")

    # Node Normalizer: send the same kind of request as scripts/utils.py, which
    # treats a failed request as "unknown CURIE" and silently drops the entity
    curie = "MONDO:0005015"
    body, error = _request(NODE_NORM_URL, {
        "curies": [curie], "conflation": True, "drug_chemical_conflation": True})
    if error is None:
        try:
            if not json.loads(body)[curie]["id"]["identifier"]:
                error = "returned no identifier"
        except (ValueError, KeyError, TypeError):
            error = "returned an unexpected response"
    r.check(error is None, f"Node Normalizer: normalized {curie}",
            f"Node Normalizer: {error} — steps 4 and 5 would silently drop "
            "drugs and diseases")

    # Biolink model
    kg_dir = os.path.dirname(_data_path(cfg['TRANSLATOR_KG']['NODES_JSONL']))
    version = _detect_biolink_version(kg_dir) or BIOLINK_FALLBACK
    _, error = _request(BIOLINK_URL.format(version))
    r.check(error is None, f"Biolink model v{version}: reachable",
            f"Biolink model v{version}: {error} — steps 2-5 and 10 need it")

    # MolePro: step 8 only downloads it when the shipped backup is missing
    if not os.path.exists(
            _data_path("expert_path_files", "molepro_df_backup.txt")):
        for name in ("nodes.tsv", "edges.tsv"):
            _, error = _request(f"{MOLEPRO_URL}/{name}")
            r.check(error is None, f"MolePro {name}: reachable",
                    f"MolePro {name}: {error} — step 8 needs it")

    # RxNav is first used in step 18, long after this check, so only warn
    _, error = _request(RXNAV_URL)
    if error is None:
        r.ok("RxNav API: reachable")
    else:
        r.warn(f"RxNav API: {error} — step 18 needs it")


def _check_ground_truth(r, path):
    """gt_pairs_raw.tsv: step 5 reads the columns source, target and y."""
    n_rows = bad_shape = bad_curies = 0
    labels = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.reader(f, delimiter='\t')
        header = next(reader, [])
        missing = [c for c in ('source', 'target', 'y') if c not in header]
        if not r.check(not missing,
                       "gt_pairs_raw.tsv has columns source, target, y",
                       f"gt_pairs_raw.tsv MISSING columns: {missing}"):
            return
        src, tgt, lab = (header.index(c) for c in ('source', 'target', 'y'))
        for row in reader:
            if not row:
                continue
            n_rows += 1
            if len(row) != len(header):
                bad_shape += 1
                continue
            bad_curies += ':' not in row[src] or ':' not in row[tgt]
            labels[row[lab]] = labels.get(row[lab], 0) + 1

    r.check(bad_shape == 0, f"gt_pairs_raw.tsv: all {n_rows} rows complete",
            f"gt_pairs_raw.tsv: {bad_shape} of {n_rows} rows have the wrong "
            "number of columns")
    r.check(set(labels) == {'0', '1'},
            f"gt_pairs_raw.tsv: {labels.get('1', 0)} indications (y=1), "
            f"{labels.get('0', 0)} contraindications (y=0)",
            "gt_pairs_raw.tsv: y must contain both 0 and 1 and nothing else, "
            f"found {sorted(labels)[:5]}")
    if bad_curies:
        r.warn(f"gt_pairs_raw.tsv: {bad_curies} of {n_rows} rows have a source "
               "or target that is not a CURIE — step 5 will drop them")


def check_input_files(r, cfg):
    """Check files that must exist before the pipeline starts."""
    print("\n=== Input Files ===")

    # gt_pairs_raw.tsv: manually placed, needed by step 5
    gt_path = _data_path(cfg['GROUND_TRUTH_PAIRS']['GT_RAW_FILE'])
    if r.check(os.path.exists(gt_path), f"{gt_path} exists",
               f"{gt_path} NOT FOUND — required for step 5"):
        _check_ground_truth(r, gt_path)

    # drugbank.xml: manually placed, needed by step 7
    xml_path = _data_path(cfg['EXTERNAL_DATA']['DRUGBANK_XML'])
    if r.check(os.path.exists(xml_path), f"{xml_path} exists",
               f"{xml_path} NOT FOUND — required for step 7. Download from "
               "https://go.drugbank.com/releases/latest"):
        with open(xml_path, 'rb') as f:
            head = f.read(4096)
            f.seek(max(0, os.path.getsize(xml_path) - 4096))
            tail = f.read()
        r.check(b'<drugbank' in head and b'</drugbank>' in tail,
                f"drugbank.xml is complete ({_size_gb(xml_path):.1f} GB)",
                "drugbank.xml is not a complete DrugBank export — "
                "download it again")

    # Shipped with the repository
    mychem_path = _data_path("mychem_rxcui.json")
    try:
        with open(mychem_path) as f:
            mychem_ok = bool(json.load(f))
    except (OSError, ValueError):
        mychem_ok = False
    r.check(mychem_ok, "mychem_rxcui.json is readable",
            "data/mychem_rxcui.json missing or damaged — required for step 18. "
            "Restore: git checkout -- data/mychem_rxcui.json")
    backup = "data/expert_path_files/molepro_df_backup.txt"
    if os.path.exists(os.path.join(ROOTPath, backup)):
        r.ok("molepro_df_backup.txt exists")
    else:
        r.warn(f"{backup} missing — step 8 will download 24 GB from MolePro. "
               f"Restore: git checkout -- {backup}")


def _read_kg_sample(path):
    """Return (rows, error) for the first rows and the last row of a JSONL."""
    with open(path, 'rb') as f:
        lines = list(itertools.islice(f, KG_SAMPLE_ROWS))
        tail_start = max(0, os.path.getsize(path) - 2_000_000)
        f.seek(tail_start)
        tail = f.read().splitlines()
    if tail_start:
        tail = tail[1:]  # the first piece starts mid-line
    rows = []
    for i, line in enumerate(lines, 1):
        try:
            rows.append(json.loads(line))
        except ValueError as e:
            return [], f"line {i} is not valid JSON: {e}"
    try:
        rows.append(json.loads(tail[-1]))
    except (ValueError, IndexError):
        return [], "last line is not valid JSON — the download looks incomplete"
    if not all(isinstance(row, dict) for row in rows):
        return [], "rows are not JSON objects"
    return rows, None


def check_kg_jsonl(r, cfg):
    """Validate the KG JSONL files, if they were already downloaded."""
    print("\n=== KG JSONL Format Check ===")

    nodes_path = _data_path(cfg['TRANSLATOR_KG']['NODES_JSONL'])
    edges_path = _data_path(cfg['TRANSLATOR_KG']['EDGES_JSONL'])
    missing = _step1_missing(cfg) & {'nodes', 'edges'}
    if len(missing) == 2:
        r.ok("KG not downloaded yet — step 1 will download it")
        if _detect_biolink_version(os.path.dirname(nodes_path)):
            r.warn("KG metadata from an earlier download is present and step 1 "
                   "will keep it — delete it, or step 2 may read the wrong "
                   "Biolink version")
        return
    if missing:
        absent, present = (("nodes.jsonl", "edges.jsonl") if 'nodes' in missing
                           else ("edges.jsonl", "nodes.jsonl"))
        r.warn(f"{absent} is missing — step 1 will download it and keep your "
               f"{present}. They may come from different KG releases; delete "
               f"{present} as well to get a matching pair")

    def check_rows(label, rows, rules):
        for what, is_valid in rules:
            bad = sum(not is_valid(row) for row in rows)
            r.check(bad == 0, f"{label}: {what}",
                    f"{label}: {bad} of {len(rows)} sampled rows fail "
                    f"'{what}'")

    if 'nodes' not in missing:
        nodes, error = _read_kg_sample(nodes_path)
        if error:
            r.fail(f"nodes.jsonl: {error}")
        else:
            check_rows("nodes.jsonl", nodes, [
                ("id is text", lambda n: isinstance(n.get('id'), str)),
                ("category is a list of biolink: terms",
                 lambda n: isinstance(n.get('category'), list) and all(
                     str(c).startswith('biolink:') for c in n['category'])),
            ])
            for key, use in (('name', "node names"),
                             ('equivalent_identifiers', "DrugBank mapping, step 7")):
                r.check(any(n.get(key) for n in nodes), f"nodes.jsonl: has {key}",
                        f"nodes.jsonl: no sampled node has {key} ({use})")

    if 'edges' not in missing:
        edges, error = _read_kg_sample(edges_path)
        if error:
            r.fail(f"edges.jsonl: {error}")
        else:
            check_rows("edges.jsonl", edges, [
                ("subject and object are text",
                 lambda e: isinstance(e.get('subject'), str)
                 and isinstance(e.get('object'), str)),
                ("predicate starts with biolink:",
                 lambda e: str(e.get('predicate')).startswith('biolink:')),
                ("sources include a primary_knowledge_source with resource_id",
                 lambda e: isinstance(e.get('sources'), list) and any(
                     isinstance(s, dict) and s.get('resource_id')
                     and s.get('resource_role') == 'primary_knowledge_source'
                     for s in e['sources'])),
                ("publications is a list, if present",
                 lambda e: isinstance(e.get('publications'), (list, type(None)))),
            ])

    version = _detect_biolink_version(os.path.dirname(nodes_path))
    if version:
        r.ok(f"Biolink version {version} detected from the KG metadata")
    else:
        r.warn("No Biolink version in content_metadata.json or "
               f"graph-metadata.json — step 2 will use {BIOLINK_FALLBACK}")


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

    r = CheckResult()
    check_conda_env(r)
    cfg = load_config(args.config, r)
    if cfg is not None and check_config(cfg, r):
        check_system_resources(r, cfg)
        check_disk_space(r, cfg)
        check_step1_tools(r, cfg)
        check_api_connectivity(r, cfg)
        check_input_files(r, cfg)
        check_kg_jsonl(r, cfg)
    else:
        print("\nFix config.yaml and run this again: the remaining checks "
              "depend on it and were skipped.")

    ok = r.summary()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
