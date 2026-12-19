# Automatic Pipeline for KGML-xDTD Model Training

This repository provides an automated [Snakemake](https://snakemake.readthedocs.io/en/stable/)-based pipeline for training the [KGML-xDTD](https://github.com/chunyuma/KGML-xDTD) (Knowledge Graph-based Machine Learning for Explainable Drug Treatment Discovery) model for the [Translator](https://ncats.nih.gov/research/research-activities/biomedical-data-translator) knowledge graph.

The pipeline automates the full workflow from data acquisition to deployment-ready database generation. It downloads and processes knowledge graph data, curated ground-truth drug-disease pairs, generates demonstration/expert paths, trains a suite of models (XGBoost ensemble for prediction, [Node2Vec](https://arxiv.org/abs/1607.00653) for node embeddings, and an Adversarial Actor-Critic (ADAC) model for explainable path reasoning), pre-computes predictions for all drug-disease combinations, and builds a final SQLite database containing prediction scores, explanation paths, and KG metadata mapping tables.

The associated publication can be found here: https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giad057/7246583

Please cite via:

> Ma, C., Zhou, C., Wang, H., & Koslicki, D. (2023). KGML-xDTD: a knowledge graph-based machine learning framework for drug treatment prediction and mechanism description. *GigaScience*, 12, giad057. [https://doi.org/10.1093/gigascience/giad057](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giad057/7246583)

 

## Table of Contents

- [Installation](#installation)
- [Configuration](#configuration)
- [Prerequisites](#prerequisites)
- [Pre-flight Dry-Run](#pre-flight-dry-run)
- [Running the Pipeline](#running-the-pipeline)
- [Pipeline Steps](#pipeline-steps)
  - [Step 1 — Download Data](#step-1--download-data)
  - [Step 2 — Process Translator KG](#step-2--process-translator-kg)
  - [Step 3 — Filter Graph Nodes and Edges](#step-3--filter-graph-nodes-and-edges)
  - [Step 4 — Process Drug-Disease Lists](#step-4--process-drug-disease-lists)
  - [Step 5 — Convert Ground Truth Pairs](#step-5--convert-ground-truth-pairs)
  - [Step 6 — Preprocess Data](#step-6--preprocess-data)
  - [Step 7 — Process DrugBank Action Descriptions](#step-7--process-drugbank-action-descriptions)
  - [Step 8 — Integrate DrugBank Data with MolePro Data](#step-8--integrate-drugbank-data-with-molepro-data)
  - [Step 9 — Check Reachable Paths](#step-9--check-reachable-paths)
  - [Step 10 — Generate Expert Paths](#step-10--generate-expert-paths)
  - [Step 11 — Split Train / Validation / Test](#step-11--split-train--validation--test)
  - [Step 12 — Generate Node2Vec Embeddings](#step-12--generate-node2vec-embeddings)
  - [Step 13 — Train XGBoost Ensemble](#step-13--train-xgboost-ensemble)
  - [Step 14 — Generate Expert Path Transitions](#step-14--generate-expert-path-transitions)
  - [Step 15 — Pre-train Actor-Critic Model](#step-15--pre-train-actor-critic-model)
  - [Step 16 — Train ADAC Model](#step-16--train-adac-model)
  - [Step 17 — Select Best Model](#step-17--select-best-model)
  - [Step 18 — Split Diseases into K Pieces](#step-18--split-diseases-into-k-pieces)
  - [Step 19 — Pre-compute All Drug-Disease Pairs](#step-19--pre-compute-all-drug-disease-pairs)
  - [Step 20 — Build SQL Database](#step-20--build-sql-database)
  - [Step 21 — Build Mapping Database](#step-21--build-mapping-database)
  - [Step 22 — Validate Database](#step-22--validate-database)
- [Output Database](#output-database)
- [Contact](#contact)

---

## Installation

1. Install [conda](https://conda.io/projects/conda/en/latest/user-guide/install/index.html), then create the required environment:

```bash
conda env create -f envs/xDTD_training_pipeline_env.yml
```

2. Activate the main environment:

```bash
conda activate xDTD_training_pipeline
```

---

## Configuration

Edit `config.yaml` before running the pipeline. Key parameters you may need to adjust:

| Section | Parameter | Description |
|---------|-----------|-------------|
| `TRANSLATOR_KG` | `DOWNLOAD_URL` | URL to download the translator KG archive (`.tar.zst`) |
| `KGINFO` | `REMOVE_KNOWLEDGE_SOURCES` | List of knowledge sources to remove (e.g. `["infores:semmeddb"]`); empty = keep all |
| `MODELINFO.PARAMS` | `GPU` | GPU device index (set to `0` if you have a single GPU) |
| `NODE2VEC` | `EMBEDDING_DIM` | Node2Vec embedding dimension (default: 512) |
| `NODE2VEC` | `WORKERS` | Parallel workers for Node2Vec training (default: 64) |
| `ENSEMBLE` | `N_SHARDS` | Number of XGBoost ensemble shards (default: 3) |
| `ENSEMBLE` | `DEVICE` | XGBoost device: `cuda` for GPU, `cpu` for CPU-only |
| `ENSEMBLE` | `GPU_IDS` | GPU IDs for ensemble training |
| `SPLIT` | `TEST_SIZE` | Fraction of data reserved for test set (default: 0.1) |
| `SPLIT` | `VAL_SIZE` | Fraction of the expert-path TP pairs reserved for the RL validation split (default: 0.1). Step 17 picks its best checkpoint on it, and these pairs are withheld from XGBoost training so the reward model has never seen them.  |
| `PARALLEL_PRECOMPUTE` | `K` | Number of disease-set chunks for parallel pre-computation |
| `PARALLEL_PRECOMPUTE` | `WORKERS` | CPU pool worker count for pre-computation (default: 60) |
| `PARALLEL_PRECOMPUTE` | `GPU_THRESHOLD` | Diseases with ≥ this many candidate drugs are routed to GPU (default: 3000). Raise it to put less work on the GPUs, lower it to put more; aim for the GPU queue and the CPU pool finishing at about the same time |
| `PARALLEL_PRECOMPUTE` | `GPU_IDS` | GPU device IDs for pre-computation (default: `[0, 1]`) |
| `DATABASE` | `DATABASE_NAME` | Output SQLite database filename |

> **Note:** The Biolink model version is **auto-detected** from the KG's metadata (`content_metadata.json` or `graph-metadata.json`) and propagated to all downstream steps. No manual configuration is needed.

---

## Prerequisites

### Ground Truth Data

For Koslicki Lab internal use, you can find the ground truth file `gt_pairs_raw.tsv` under `/scratch/backup/xDTD_training_pipeline_files/`. Place the file in the `data/` folder before running the pipeline.
This file contains drug-disease pairs with indication/contraindication labels.

### DrugBank XML

You need a DrugBank account to download `drugbank.xml` from [DrugBank Releases](https://go.drugbank.com/releases/latest). For Koslicki Lab internal use, you can find it under `/scratch/backup/xDTD_training_pipeline_files`. Place the file in the `data/` folder before running the pipeline.

### Translator KG

You do not need to download the Translator KG: Step 1 does it. If you already have a copy, place `nodes.jsonl`, `edges.jsonl` and the archive's metadata file in `data/translator_kg/`, and Step 1 will keep them.

---

## Pre-flight Dry-Run

Before launching the pipeline, run the preflight check script to verify that all prerequisites are in place:

```bash
conda activate xDTD_training_pipeline
python scripts/pre_check.py
```

It checks:

| Category | What it checks |
|----------|---------------|
| **Conda environment** | `xDTD_training_pipeline` is active and all packages from `envs/xDTD_training_pipeline_env.yml` can be imported; warns if a version is **older** than the spec (newer is fine) |
| **Configuration** | `config.yaml` has every key the pipeline reads, with a usable value. If not, the remaining checks are skipped until it is fixed |
| **System resources** | CPU cores, RAM and GPU memory suit `config.yaml`; CUDA is available, and every GPU the pipeline will use exists |
| **Disk space** | Enough free space for a full run, about 130 GB including the KG and the final database, minus what is already present; warns if less than 70 GB would be left over |
| **Download tools** | The tools needed to download the missing files are installed (`curl`; `wget`, `tar` and `zstd` for the KG) |
| **Downloads and APIs** | The Step 1 downloads for files that are missing, Node Normalizer and the Biolink model respond; MolePro too, if its backup file is missing. An unreachable RxNav is only a warning, because it is first used in Step 18 |
| **Input files** | `gt_pairs_raw.tsv` has the required columns and valid labels in every row; `drugbank.xml` is a complete export; `mychem_rxcui.json` and `molepro_df_backup.txt`, which ship with this repository, are present |
| **KG JSONL** | For KG files that are already present: the first 10,000 rows and the last row of `nodes.jsonl` and `edges.jsonl` have the fields the pipeline needs, and a Biolink version can be detected |

Exit code `0` means no critical check failed, though there may be warnings worth reading; non-zero means at least one critical check failed. Fix any failures before starting the pipeline.

---

## Running the Pipeline

Run the [pre-flight dry-run](#pre-flight-dry-run) first, then launch the full pipeline:

```bash
python scripts/pre_check.py          # verify prerequisites
nohup snakemake --cores 16 -s Run_Pipeline.smk targets &
```

The `targets` rule runs all 22 steps end-to-end, including database building (Steps 20–21) and validation (Step 22). Step 22 exits non-zero if any check fails, preventing deployment of a broken database.

A from-scratch run needs only `gt_pairs_raw.tsv` and `drugbank.xml` placed in `data/` (see [Prerequisites](#prerequisites)); Step 1 downloads everything else.

To re-run individual steps (e.g. after a failure or config change), name the rule:

```bash
snakemake --cores 16 -s Run_Pipeline.smk step20_build_sql_database
snakemake --cores 16 -s Run_Pipeline.smk step21_build_mapping_database
snakemake --cores 16 -s Run_Pipeline.smk step22_validate_database
```

---

## Pipeline Steps

### Step 1 &mdash; Download Data

Downloads the required external datasets. **Only missing files are downloaded; existing files are never overwritten.** To refresh a file, delete it and run the pipeline again.

- **DrugMechDB**: `indication_paths.yaml` from [DrugMechDB](https://github.com/SuLab/DrugMechDB) (curated drug mechanism paths)
- **Translator KG**: `nodes.jsonl` and `edges.jsonl` from the Translator knowledge graph archive
- **Drug/Disease Lists**: drug and disease entity lists from [EveryCure datasets](https://huggingface.co/everycure) (`everycure/drug-list`, `everycure/disease-list`)

> **Note:** `gt_pairs_raw.tsv` and `drugbank.xml` must be manually placed in `data/` — see [Prerequisites](#prerequisites).

### Step 2 &mdash; Process Translator KG

Parses the raw translator KG JSONL files (`nodes.jsonl`, `edges.jsonl`) and converts them into tab-separated graph files:

- `graph_edges.txt` &mdash; all edges with subject, object, predicate
- `all_graph_nodes_info.txt` &mdash; node metadata (id, name, category)
- `biolink_version.txt` &mdash; Biolink model version auto-detected from `content_metadata.json` or `graph-metadata.json` (used by downstream steps)

### Step 3 &mdash; Filter Graph Nodes and Edges

Filters the full graph to remove:

- Nodes with categories not relevant to drug treatment prediction (e.g. `biolink:Cell`, `biolink:AnatomicalEntity`, etc.)
- Edges whose knowledge sources are entirely within the `REMOVE_KNOWLEDGE_SOURCES` list (default: keep all)
- Redundant edges based on Biolink predicate hierarchy (more specific predicates subsume ancestors)

Produces `filtered_graph_edges.txt` and `filtered_graph_nodes_info.txt`.

### Step 4 &mdash; Process Drug-Disease Lists

Processes the raw drug and disease entity lists, filtering to only include entities present in the filtered graph. Outputs `drug_list.txt` and `disease_list.txt`.

### Step 5 &mdash; Convert Ground Truth Pairs

Converts the raw ground truth file (`gt_pairs_raw.tsv`) into the pipeline's standard format by:

- Normalizing CURIEs via the [Node Normalization API](https://nodenormalization-sri.renci.org/)
- Separating indications (y=1) as TP pairs and contraindications (y=0) as TN pairs
- Dropping any pair that ends up labelled both TP and TN. The raw file holds no contradictions; they appear only when conflation collapses two different raw CURIEs — one an indication, one a contraindication — onto the same preferred CURIE. Each dropped pair is logged
- Filtering to entities present in the KG
- Augmenting the drug/disease lists with ground-truth entities that Step 4 did not keep

Outputs: `tp_pairs.txt` (true positives), `tn_pairs.txt` (true negatives), and the augmented `drug_list_augmented.txt` / `disease_list_augmented.txt`. The augmented lists are written to their own files rather than back into Step 4's `drug_list.txt` / `disease_list.txt`, so that re-running Step 4 cannot silently discard them. Step 13 trains and evaluates on the augmented lists.

If the Node Normalization API cannot be reached, the request is retried up to 3 times with a growing delay, and the step then fails rather than treating the unanswered CURIEs as non-existent and dropping them.

### Step 6 &mdash; Preprocess Data

Generates core data structures for model training:

- `entity2freq.txt`, `relation2freq.txt`, `type2freq.txt` &mdash; frequency mappings
- `adj_list.pkl` &mdash; adjacency list representation of the graph
- `entity2typeid.pkl` &mdash; entity-to-type mapping
- `kg.pgrk` &mdash; PageRank scores for all nodes

### Step 7 &mdash; Process DrugBank Action Descriptions

Parses `drugbank.xml` and the translator KG `nodes.jsonl` to extract drug-gene-action relationships. Outputs:

- `drugbank_dict.pkl` &mdash; DrugBank drug-target dictionary
- `drugbank_mapping.txt` &mdash; identifier mapping between DrugBank and the KG
- `p_expert_paths.txt` &mdash; expert paths derived from DrugBank

**Requires** `drugbank.xml` to be in the `data/` folder (see [Prerequisites](#prerequisites)).

### Step 8 &mdash; Integrate DrugBank Data with MolePro Data

Combines the DrugBank-derived expert paths with additional drug-gene data from MolePro to produce:

- `all_drugs.txt` &mdash; consolidated drug list
- `p_expert_paths_combined.txt` &mdash; merged expert paths from all sources

### Step 9 &mdash; Check Reachable Paths

Checks whether 3-hop reachable paths exist between each true positive drug-disease pair through intermediate genes. Produces:

- `reachable_expert_paths_max3.txt` &mdash; expert paths that are reachable in the graph
- `reachable_tp_pairs_max3.txt` / `unreachable_tp_pairs_max3.txt` &mdash; reachable/unreachable pair splits

### Step 10 &mdash; Generate Expert Paths

Generates expert demonstration paths for reinforcement learning training:

- Raw, filtered, translated, and relation-entity formats of expert paths
- Used as demonstrations for the Actor-Critic pre-training

### Step 11 &mdash; Split Train / Validation / Test

Splits the drug-disease pairs into training (90%) and test (10%) sets using **reserve-then-draw**, which guarantees by construction that no drug can appear only in the test set. The expert-path pairs are split three ways, adding a validation set for Step 17:

1. **Reserve** &mdash; every drug has one pair locked into training before anything is drawn. TP and TN reserve separately, since a drug needs a training example of each label.
2. **Draw** &mdash; the test set is taken from the remaining pairs breadth-first: one pair from each drug, then a second, and so on until the target size is reached.
3. Everything not drawn goes to training.

Other properties:

- TP pairs are separated into "in expert" and "not in expert" groups and drawn independently, preserving expert-path proportionality. Reservation, however, runs **across** both groups and prefers the expert group, so each drug reserves only one pair overall and that pair is its DrugMechDB demonstration &mdash; every drug with an expert path keeps one in training for the RL pipeline.
- A drug with only one pair of a given label is never testable for that label; its single pair is the reserved one.
- Expert demonstration paths are split by train/val/test for RL compatibility.

### Step 12 &mdash; Generate Node2Vec Embeddings

Generates 512-dimensional Node2Vec entity embeddings using [GRAPE/ensmallen](https://github.com/AnacletoLAB/ensmallen) (Rust) for fast random walk generation and [gensim](https://radimrehurek.com/gensim/) Word2Vec for training:

- Drug-disease edges are removed to prevent label leakage
- Default: walk_length=30, walks_per_node=10, p=1.0, q=1.0

### Step 13 &mdash; Train XGBoost Ensemble

Trains a 3-shard XGBoost ensemble for 3-class drug-disease prediction (true positive, true negative, unknown):

- Each shard uses different replacement-based synthetic negatives (2 drug + 2 disease replacements per positive pair)
- Hyperparameter optimization via [scikit-optimize](https://scikit-optimize.github.io/) Gaussian Process (20 calls per shard)
- Inner StratifiedShuffleSplit (10%) for HPO evaluation
- Best hyperparameters retrained on full training data per shard.
- Final prediction = mean of predict_proba across all shards
- Also saves `entity_embeddings.npy` for downstream RL pipeline compatibility

After training, generates an evaluation report (`reports/evaluation_report.md`) with:

- Classification metrics (renormalized 2-class)
- Ranking metrics (MRR, Hit@K, Recall@N), computed from the raw 3-class `P(TP)` score
- Visualization plots (treat score distribution, precision-recall curve, ranking performance)

### Step 14 &mdash; Generate Expert Path Transitions

Converts expert demonstration paths into state-action transition sequences with configurable history length, used as training signal for the Actor-Critic model.

### Step 15 &mdash; Pre-train Actor-Critic Model

Pre-trains the Actor-Critic (AC) model on expert demonstration paths. The actor learns to follow expert trajectories while the critic evaluates state values using the pre-trained XGBoost ensemble for reward shaping. Node2Vec embeddings are used for entity initialization.

### Step 16 &mdash; Train ADAC Model

Trains the Adversarial Actor-Critic (ADAC) model with:

- Warm-start from pre-trained AC weights
- Discriminator and meta-discriminator for adversarial imitation learning
- Configurable entropy weight, learning rates, and rollout count

### Step 17 &mdash; Select Best Model

Evaluates each saved policy model checkpoint, scoring them on mechanism-of-action (MOA) path quality. Selects and saves the best model as `best_moa_model.pt`, then deletes the other checkpoints.

### Step 18 &mdash; Split Diseases into K Pieces

Splits the disease list into K chunks for parallel pre-computation, and identifies the set of drug nodes to evaluate (those with an RxCUI).

### Step 19 &mdash; Pre-compute All Drug-Disease Pairs

This step first pre-computes disease complexity (candidate drug counts per disease), then launches a **coordinator** that builds a shared KG cache and routes diseases to GPU or CPU workers based on complexity:

1. **Disease complexity analysis** &mdash; for each disease, counts how many of the ~5,000 drug nodes can reach it within `MAX_PATH` hops (default: 3), ignoring edges whose only predicates are uninformative ones such as `biolink:related_to` — the same count the workers themselves use, so the routing matches the real workload. Diseases with ≥ `GPU_THRESHOLD` candidate drugs (default: 3000) are flagged as "heavy" because they require many path computations
2. **GPU workers** (`gpu_rescue.py`) &mdash; heavy diseases are dispatched to one worker per GPU using a shared dynamic queue. Workers share a KG cache directory to avoid redundant loading
3. **CPU pool** (`run_xDTD_pool.py`) &mdash; lighter diseases are handled by a configurable multi-process pool (set via `PARALLEL_PRECOMPUTE.WORKERS`)
4. **Deduplication** &mdash; both GPU and CPU workers append to a shared `completed.txt`; diseases already computed are skipped on restart, making the step **crash-resilient and resumable**

**This step runs in the background.**

### Step 20 &mdash; Build SQL Database

Reads the pre-computed results and builds the SQLite database with two tables:

| Table | Key Columns | Description |
|-------|-------------|-------------|
| `PREDICTION_SCORE_TABLE` | `drug_id`, `disease_id` | Drug-disease prediction scores (`tn_score`, `tp_score`, `unknown_score`) |
| `PATH_RESULT_TABLE` | `drug_id`, `disease_id` | Predicted explanation paths with path scores |

### Step 21 &mdash; Build Mapping Database

Reads the translator KG JSONL files and adds two mapping tables to the existing SQLite database:

| Table | Key | Columns |
|-------|-----|---------|
| `NODE_MAPPING_TABLE` | `id` | `name`, `category`, `extra_attributes` (JSON) |
| `EDGE_MAPPING_TABLE` | (`subject`, `predicate`, `object`) | `id`, `category`, `extra_attributes` (JSON) |

These tables enable looking up KG node/edge metadata when interpreting predicted paths.

### Step 22 &mdash; Validate Database

Runs automated integrity checks on the final SQLite database (30 checks total):

| Check Group | What it verifies |
|-------------|-----------------|
| **Schema** | All 4 required tables exist with correct columns |
| **Prediction scores** | Table is non-empty; every score is non-`NULL` and within `[0, 1]`; `tn_score + tp_score + unknown_score ≈ 1.0` for every row |
| **Path results** | Table is non-empty; paths are valid JSON arrays |
| **Node mapping** | No missing CURIEs, no empty names; row count matches `nodes.jsonl` |
| **Edge mapping** | No missing CURIEs, no empty names; row count matches `edges.jsonl` |
| **Attribute completeness** | 50 nodes and 50 edges, sampled at even intervals across each JSONL file  — every attribute of the source row is preserved in `extra_attributes` JSON (future-proof: handles new attributes in later KG versions automatically). |

The step fails (non-zero exit) if any check fails, preventing deployment of a broken database.

---

## Output Database

The final database (configured as `DATABASE.DATABASE_NAME` in `config.yaml`, e.g. `ExplainableDTD_v1.0-tier0-20260928-all_with_paths.db`) contains four tables:

| Table | Records | Purpose |
|-------|---------|---------|
| `PREDICTION_SCORE_TABLE` | ~millions | Drug-disease prediction scores |
| `PATH_RESULT_TABLE` | ~millions | Explanation paths for predictions |
| `NODE_MAPPING_TABLE` | ~1.7M | Translator KG node metadata |
| `EDGE_MAPPING_TABLE` | ~29.4M | Translator KG edge metadata |

---

## Contact

If you have any questions or need help, please contact [@chunyuma](https://github.com/chunyuma).
