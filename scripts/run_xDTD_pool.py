"""Fork-based worker pool for step 19 xDTD predictions.

Architecture (two-phase design to avoid fork + threading deadlocks)
-------------------------------------------------------------------
**Phase 1 — cache builder** (runs in an isolated subprocess):
  Loads the full KG (which triggers PyTorch / OMP / XGBoost thread pools),
  then saves the large data structures (action-space tensors, embeddings,
  graph-tool graph, indices) to a cache directory.  When the subprocess
  exits, all thread pools are destroyed.

**Phase 2 — clean fork** (main process):
  The main process never imports ``torch`` or ``graph_tool``.  It only loads
  the cache as numpy mmap arrays and pickle dicts, so no thread pools are
  created.  Workers are then safely forked.  Each worker independently
  imports ``torch``, wraps the mmap'd arrays with ``torch.from_numpy()``
  (zero-copy), builds its own models (~350 MB each), and processes diseases.

"""

import os
import sys

# ── Thread limits: set BEFORE any library import ────────────────────────────
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["POLARS_MAX_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import gc
import glob
import json
import logging
import logging.handlers
import multiprocessing as mp
import pickle
import time
import traceback

import numpy as np

pathlist = os.getcwd().split(os.path.sep)
ROOTindex = pathlist.index("xDTD_training_pipeline")
ROOTPath = os.path.sep.join([*pathlist[:(ROOTindex + 1)]])
sys.path.append(os.path.join(ROOTPath, "scripts"))

# NOTE: we intentionally do NOT import torch or graph_tool at module level.
# Those imports happen only inside worker processes (after fork) or inside
# the cache-builder subprocess.


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: Cache builder (runs in an isolated subprocess)
# ─────────────────────────────────────────────────────────────────────────────

def _build_cache(data_path, model_path, cache_dir, log_path):
    """Load KG + models, save large arrays to *cache_dir*.

    This function runs inside ``multiprocessing.Process`` so that all thread
    pools (PyTorch, OMP, XGBoost / Hummingbird) are destroyed when it exits.
    """
    os.makedirs(cache_dir, exist_ok=True)
    import utils

    logger = utils.get_logger(log_path)
    logger.info("Phase 1: building KG cache ...")
    t0 = time.time()

    # ── Tiny args namespace for KG construction ─────────────────────────────
    class _Args:
        pass
    args = _Args()
    args.logger = logger
    args.data_dir = data_path
    args.use_gpu = False
    args.gpu = 0
    args.device = "cpu"
    args.bandwidth = 3000
    args.entity_dim = 100
    args.relation_dim = 100
    args.entity_type_dim = 100
    args.emb_dropout_rate = 0
    args.bucket_interval = 50
    args.pretrain_model_path = os.path.join(
        model_path, "xgboost_model_3class", "xgboost_model.pt",
    )

    # ── Load indices (small, saved as pickle) ───────────────────────────────
    args.entity2id, args.id2entity = utils.load_index(
        os.path.join(data_path, "entity2freq.txt"))
    args.relation2id, args.id2relation = utils.load_index(
        os.path.join(data_path, "relation2freq.txt"))
    args.type2id, args.id2type = utils.load_index(
        os.path.join(data_path, "type2freq.txt"))
    with open(os.path.join(data_path, "entity2typeid.pkl"), "rb") as f:
        args.entity2typeid = pickle.load(f)

    index_bundle = {
        "entity2id": args.entity2id, "id2entity": args.id2entity,
        "relation2id": args.relation2id, "id2relation": args.id2relation,
        "type2id": args.type2id, "id2type": args.id2type,
        "entity2typeid": args.entity2typeid,
    }
    with open(os.path.join(cache_dir, "indices.pkl"), "wb") as f:
        pickle.dump(index_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Indices saved")

    # ── Build KG (creates action-space tensors — the big data) ──────────────
    from knowledge_graph import KnowledgeGraph
    import torch

    kg = KnowledgeGraph(
        args, bandwidth=args.bandwidth, entity_dim=args.entity_dim,
        entity_type_dim=args.entity_type_dim, relation_dim=args.relation_dim,
        emb_dropout_rate=args.emb_dropout_rate,
        bucket_interval=args.bucket_interval, load_graph=True,
    )

    # Save action-space buckets as numpy files.
    # Force mask to float32 so workers can use zero-copy torch.from_numpy().
    manifest = {}
    for key, ((r_space, e_space), mask) in kg.action_space_buckets.items():
        prefix = os.path.join(cache_dir, f"bucket_{key}")
        np.save(f"{prefix}_r.npy", r_space.numpy())           # int64
        np.save(f"{prefix}_e.npy", e_space.numpy())           # int64
        np.save(f"{prefix}_mask.npy", mask.float().numpy())   # float32
        manifest[int(key)] = prefix
    with open(os.path.join(cache_dir, "bucket_manifest.json"), "w") as f:
        json.dump(manifest, f)
    np.save(os.path.join(cache_dir, "entity2bucketid.npy"),
            kg.entity2bucketid.numpy())
    logger.info(f"Action-space buckets saved ({len(manifest)} buckets)")

    # Save graph dict (for graph-tool reconstruction)
    with open(os.path.join(cache_dir, "kg_graph_dict.pkl"), "wb") as f:
        pickle.dump(kg.graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Graph dict saved")

    # Save embedding weights as numpy
    np.save(os.path.join(cache_dir, "entity_embeddings.npy"),
            kg.entity_embeddings.weight.detach().numpy())
    np.save(os.path.join(cache_dir, "relation_embeddings.npy"),
            kg.relation_embeddings.weight.detach().numpy())
    logger.info("KG embedding weights saved")

    # Save adj_list (needed by KG to recompute out_degrees, etc.)
    with open(os.path.join(cache_dir, "adj_list.pkl"), "wb") as f:
        pickle.dump(kg.adj_list, f, protocol=pickle.HIGHEST_PROTOCOL)

    # ── Node2vec / graphsage embeddings ─────────────────────────────────────
    emb_dict = utils.load_graphsage_unsupervised_embeddings(data_path)
    with open(os.path.join(cache_dir, "node2vec_emb.pkl"), "wb") as f:
        pickle.dump(emb_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Node2vec embeddings saved")

    # ── Drug curie IDs ──────────────────────────────────────────────────────
    with open(os.path.join(data_path,
              "filtered_drug_nodes_for_precomputation.pkl"), "rb") as fh:
        drug_ids = pickle.load(fh)
    with open(os.path.join(cache_dir, "drug_curie_ids.pkl"), "wb") as f:
        pickle.dump(drug_ids, f, protocol=pickle.HIGHEST_PROTOCOL)

    # ── ML model: load XGBoost (needs CUDA) and convert to PyTorch ──────────
    # Workers will load the PyTorch version directly so they never need CUDA.
    import torch
    from xgb_ensemble import convert_to_pytorch

    ml_model = utils.load_ML_model(model_path)
    pretrain_pt = convert_to_pytorch(ml_model, logger=logger)
    torch.save(pretrain_pt, os.path.join(cache_dir, "pretrain_model_pt.pt"))
    logger.info("PyTorch reward model saved to cache")

    # ── RL policy weights (just copy the path info) ─────────────────────────
    policy_src = os.path.join(
        model_path, "ADAC_model", "policy_net", "best_moa_model.pt",
    )
    with open(os.path.join(cache_dir, "policy_path.txt"), "w") as f:
        f.write(policy_src)

    elapsed = time.time() - t0
    logger.info(f"Phase 1 complete in {elapsed:.1f}s — cache dir: {cache_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2: globals loaded from cache (NO torch at module level)
# ─────────────────────────────────────────────────────────────────────────────

_cache = None               # dict loaded in parent, inherited by workers via fork
_cache_dir = None           # path to cache directory
_parent_args = None         # parsed CLI args
_completed_diseases = None  # set of disease IDs already processed (from completed.txt)
_completed_log = None       # path to completed.txt (workers append to this)
_worker_ready = False       # per-worker flag


def _load_cache(cache_dir):
    """Load cached data using only numpy mmap and pickle — NO torch."""
    cache = {}

    # Indices
    with open(os.path.join(cache_dir, "indices.pkl"), "rb") as f:
        cache["indices"] = pickle.load(f)

    # Action-space buckets (numpy mmap — shared across forked workers)
    # mmap_mode='c' = copy-on-write: reads share physical pages via OS page
    # cache; accidental writes create private copies (never happens in practice
    # since inference is read-only).
    with open(os.path.join(cache_dir, "bucket_manifest.json")) as f:
        manifest = json.load(f)
    buckets = {}
    for key_str, prefix in manifest.items():
        key = int(key_str)
        r = np.load(f"{prefix}_r.npy", mmap_mode="c")
        e = np.load(f"{prefix}_e.npy", mmap_mode="c")
        m = np.load(f"{prefix}_mask.npy", mmap_mode="c")
        buckets[key] = (r, e, m)
    cache["buckets"] = buckets
    cache["entity2bucketid"] = np.load(
        os.path.join(cache_dir, "entity2bucketid.npy"), mmap_mode="c")

    # Graph dict
    with open(os.path.join(cache_dir, "kg_graph_dict.pkl"), "rb") as f:
        cache["graph_dict"] = pickle.load(f)

    # KG embedding weights (mmap'd — shared across workers)
    cache["entity_emb_np"] = np.load(
        os.path.join(cache_dir, "entity_embeddings.npy"), mmap_mode="c")
    cache["relation_emb_np"] = np.load(
        os.path.join(cache_dir, "relation_embeddings.npy"), mmap_mode="c")

    # Node2vec embeddings
    with open(os.path.join(cache_dir, "node2vec_emb.pkl"), "rb") as f:
        cache["node2vec_emb"] = pickle.load(f)

    # Drug curie IDs
    with open(os.path.join(cache_dir, "drug_curie_ids.pkl"), "rb") as f:
        cache["drug_curie_ids"] = pickle.load(f)

    # Adj list
    with open(os.path.join(cache_dir, "adj_list.pkl"), "rb") as f:
        cache["adj_list"] = pickle.load(f)

    return cache


# ─────────────────────────────────────────────────────────────────────────────
# Worker function (runs in forked child — imports torch HERE)
# ─────────────────────────────────────────────────────────────────────────────

_worker_dtd = None
_worker_logger = None


def _ensure_worker_ready():
    """Lazily initialise torch, models, and creativeDTD in this worker."""
    global _worker_dtd, _worker_logger, _worker_ready
    if _worker_ready:
        return

    # ── Import torch in the child (clean thread pool) ───────────────────────
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # no GPU needed (models on CPU)
    import torch
    torch.set_num_threads(1)
    cache_dir = _cache_dir

    import utils
    from creativeDTD import creativeDTD

    pid = os.getpid()
    args = _parent_args
    cache = _cache

    # ── Logger ──────────────────────────────────────────────────────────────
    log_dir = os.path.join(args.out_dir, "process_logs")
    os.makedirs(log_dir, exist_ok=True)
    _worker_logger = utils.get_logger(os.path.join(log_dir, f"worker_{pid}.log"))

    # ── Build a lightweight args namespace for creativeDTD ──────────────────
    class _Args:
        pass
    wargs = _Args()
    for k, v in vars(args).items():
        setattr(wargs, k, v)
    wargs.logger = _worker_logger
    wargs.data_dir = args.data_path
    wargs.use_gpu = False
    wargs.device = torch.device("cpu")
    wargs.pretrain_model_path = os.path.join(
        args.model_path, "xgboost_model_3class", "xgboost_model.pt",
    )

    # Indices
    idx = cache["indices"]
    wargs.entity2id = idx["entity2id"]
    wargs.id2entity = idx["id2entity"]
    wargs.relation2id = idx["relation2id"]
    wargs.id2relation = idx["id2relation"]
    wargs.type2id = idx["type2id"]
    wargs.id2type = idx["id2type"]
    wargs.entity2typeid = idx["entity2typeid"]

    # ── Build KG from cached arrays ─────────────────────────────────────────
    from knowledge_graph import KnowledgeGraph
    import collections

    kg = KnowledgeGraph.__new__(KnowledgeGraph)
    nn_module_init = torch.nn.Module.__init__
    nn_module_init(kg)

    kg.args = wargs
    kg.logger = _worker_logger
    kg.bandwidth = wargs.bandwidth
    kg.data_dir = wargs.data_dir
    kg.bucket_interval = wargs.bucket_interval
    kg.use_gpu = False
    kg.load_graph = True

    kg.entity2id = wargs.entity2id
    kg.id2entity = wargs.id2entity
    kg.relation2id = wargs.relation2id
    kg.id2relation = wargs.id2relation
    kg.type2id = wargs.type2id
    kg.id2type = wargs.id2type
    kg.entity2typeid = wargs.entity2typeid

    kg.adj_list = cache["adj_list"]
    kg.graph = cache["graph_dict"]

    # Out-degrees
    kg.out_degrees = collections.defaultdict(int)
    for source in kg.adj_list:
        for relation in kg.adj_list[source]:
            kg.out_degrees[source] += len(kg.adj_list[source][relation])

    # Action-space buckets from mmap'd numpy → torch (TRUE zero-copy).
    # torch.from_numpy() on mmap arrays shares the OS page-cache pages.
    # No np.array() wrapper — that would copy the entire array!
    kg.action_space_buckets = {}
    for key, (r_np, e_np, m_np) in cache["buckets"].items():
        r_t = torch.from_numpy(r_np)
        e_t = torch.from_numpy(e_np)
        m_t = torch.from_numpy(m_np)
        if m_t.dtype != torch.float32:
            m_t = m_t.float()      # old cache saved mask as int64
        kg.action_space_buckets[key] = ((r_t, e_t), m_t)
    kg.entity2bucketid = torch.from_numpy(cache["entity2bucketid"])

    # Embedding weights (zero-copy from mmap, already float32)
    entity_emb = torch.from_numpy(cache["entity_emb_np"])
    relation_emb = torch.from_numpy(cache["relation_emb_np"])
    kg.entity_embeddings = torch.nn.Embedding.from_pretrained(entity_emb, freeze=True, padding_idx=0)
    kg.relation_embeddings = torch.nn.Embedding.from_pretrained(relation_emb, freeze=True, padding_idx=0)
    kg.EDropout = torch.nn.Dropout(wargs.emb_dropout_rate)
    kg.ETDropout = torch.nn.Dropout(wargs.emb_dropout_rate)
    kg.RDropout = torch.nn.Dropout(wargs.emb_dropout_rate)

    kg.train_targets = None
    kg.val_targets = None
    kg.all_targets = None
    kg.train_target_vectors = None
    kg.val_target_vectors = None
    kg.all_target_vectors = None
    kg.action_space = None

    # ── Build creativeDTD from cached data ──────────────────────────────────
    dtd = creativeDTD.__new__(creativeDTD)
    dtd.args = wargs
    dtd.entity_embeddings_dict = cache["node2vec_emb"]
    dtd.drug_curie_ids = cache["drug_curie_ids"]
    dtd.kg = kg

    # ML model + RL pretrain model: load the PyTorch version from cache
    # (avoids XGBoost CUDA dependency entirely)
    pretrain_model = torch.load(
        os.path.join(cache_dir, "pretrain_model_pt.pt"),
        map_location="cpu", weights_only=False,
    )
    dtd.ML_model = pretrain_model  # same predict_proba() API

    # KG Environment
    from kg_env import KGEnvironment
    dtd.env = KGEnvironment(
        wargs, pretrain_model, kg,
        max_path_len=wargs.max_path, state_pre_history=wargs.state_history,
    )

    # RL model (ADAC)
    from models import DiscriminatorActorCritic
    dtd.RL_model = DiscriminatorActorCritic(
        wargs, kg, wargs.state_history, wargs.gamma, wargs.target_update,
        wargs.ac_hidden, wargs.disc_hidden, wargs.metadisc_hidden,
    )
    with open(os.path.join(cache_dir, "policy_path.txt")) as f:
        policy_path = f.read().strip()
    policy_state = torch.load(policy_path, map_location="cpu", weights_only=False)
    state_dict = dtd.RL_model.policy_net.state_dict()
    state_dict.update(policy_state)
    dtd.RL_model.policy_net.load_state_dict(state_dict)
    del policy_state, state_dict
    dtd.RL_model.policy_net.eval()

    # Graph-tool graph
    dtd.G, dtd.etype = utils.load_gt_kg(kg)

    # Relation IDs to filter out of paths
    UNINFORMATIVE_PREDICATES = frozenset([
        "biolink:related_to", "biolink:part_of",
        "biolink:coexists_with", "biolink:contraindicated_for",
    ])
    dtd._filter_edge_ids = np.array([
        wargs.relation2id[e] for e in UNINFORMATIVE_PREDICATES
        if e in wargs.relation2id
    ])
    dtd._uninformative_set = frozenset(dtd._filter_edge_ids.tolist())

    # Prune edges whose ONLY relations are uninformative (speeds up BFS)
    if dtd._uninformative_set:
        import graph_tool.all as gt
        keep = dtd.G.new_edge_property("bool")
        for e in dtd.G.edges():
            keep[e] = bool(dtd.etype[e] - dtd._uninformative_set)
        dtd.G.set_edge_filter(keep)

    dtd.disease_curie = None
    dtd.top_N_drugs = None
    dtd._filtered_drug_pool = None

    _worker_dtd = dtd
    _worker_ready = True
    _worker_logger.info(f"Worker {pid} ready")


def _mark_completed(disease):
    """Append disease ID to completed.txt (atomic short append on Linux)."""
    with open(_completed_log, "a") as f:
        f.write(disease + "\n")


def _worker_process_disease(disease):
    """Process one disease.  Called inside a forked child."""
    _ensure_worker_ready()
    logger = _worker_logger
    args = _parent_args
    dtd = _worker_dtd
    output_path = args.out_dir
    t0 = time.time()

    import torch
    import polars as pl

    try:
        pred_file = os.path.join(
            output_path, "prediction_scores",
            f"top{args.N_drugs}drugs_{disease}.txt",
        )
        if os.path.exists(pred_file) or disease in _completed_diseases:
            return ("skipped", disease, 0.0, None)

        with torch.no_grad():
            if not dtd.set_query_disease(disease):
                _mark_completed(disease)
                return ("no_curie", disease, time.time() - t0, None)
            if not dtd.filter_drugs_with_paths():
                _mark_completed(disease)
                return ("no_paths", disease, time.time() - t0, None)
            predicted_drugs = dtd.predict_top_N_drugs(
                args.N_drugs, args.threshold,
            )
            if predicted_drugs is None:
                _mark_completed(disease)
                return ("no_drugs", disease, time.time() - t0, None)

            predicted_paths = dtd.predict_top_M_paths(args.N_paths)

        rows = []
        if predicted_paths:
            for pair, paths in predicted_paths.items():
                for path in paths:
                    if path is not None and len(path) >= 2:
                        rows.append([pair[0], pair[1], path[0], path[1]])
        path_table = pl.DataFrame(
            rows, schema=["drug_id", "disease_id", "path", "path_score"],
            orient="row",
        )
        if path_table.height > 0:
            # Only keep drug-disease predictions that have valid paths.
            drugs_with_paths = set(path_table["drug_id"].unique().to_list())
            predicted_drugs = predicted_drugs.filter(
                pl.col("drug_id").is_in(drugs_with_paths)
            )
            path_table = (
                path_table.join(
                    predicted_drugs.select(
                        ["drug_id", "drug_name", "disease_id", "disease_name"],
                    ),
                    on=["drug_id", "disease_id"], how="left",
                ).select([
                    "drug_id", "drug_name", "disease_id", "disease_name",
                    "path", "path_score",
                ])
            )
            path_table.write_csv(
                os.path.join(output_path, "path_results",
                             f"top{args.N_paths}paths_{disease}.txt"),
                separator="\t",
            )

        # Write prediction scores only for drugs that have valid paths.
        if predicted_drugs.height > 0 and path_table.height > 0:
            predicted_drugs.write_csv(pred_file, separator="\t")
        else:
            _mark_completed(disease)
            return ("no_valid_paths", disease, time.time() - t0, None)

        elapsed = time.time() - t0
        _mark_completed(disease)
        logger.info(f"Completed {disease} in {elapsed:.1f}s")
        return ("done", disease, elapsed, None)

    except Exception:
        tb = traceback.format_exc()
        logger.error(f"FAILED {disease}:\n{tb}")
        return ("error", disease, time.time() - t0, tb)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global _cache, _cache_dir, _parent_args, _completed_diseases, _completed_log

    parser = argparse.ArgumentParser(
        description="Fork-pool xDTD predictions (shared-memory Option D)",
    )
    parser.add_argument("--log_dir", type=str,
                        default=os.path.join(ROOTPath, "log_folder"))
    parser.add_argument("--log_name", type=str, default="step19_pool.log")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--data_path", type=str,
                        default=os.path.join(ROOTPath, "data"))
    parser.add_argument("--model_path", type=str,
                        default=os.path.join(ROOTPath, "models"))
    parser.add_argument("--disease_dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=60)
    parser.add_argument("--use_gpu", action="store_true", default=False)
    parser.add_argument("--build_cache_only", action="store_true", default=False,
                        help="Build the shared KG cache and exit, without "
                             "processing any disease. Used by the coordinator "
                             "so that GPU workers never start before the cache "
                             "they read has been written.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--N_drugs", type=int, default=25)
    parser.add_argument("--N_paths", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--factor", type=float, default=0.9)
    parser.add_argument("--entity_dim", type=int, default=100)
    parser.add_argument("--relation_dim", type=int, default=100)
    parser.add_argument("--entity_type_dim", type=int, default=100)
    parser.add_argument("--max_path", type=int, default=3)
    parser.add_argument("--bandwidth", type=int, default=3000)
    parser.add_argument("--bucket_interval", type=int, default=50)
    parser.add_argument("--state_history", type=int, default=1)
    parser.add_argument("--emb_dropout_rate", type=float, default=0)
    parser.add_argument("--disc_hidden", type=int, nargs="*",
                        default=[512, 512])
    parser.add_argument("--disc_dropout_rate", type=float, default=0.3)
    parser.add_argument("--metadisc_hidden", type=int, nargs="*",
                        default=[512, 256])
    parser.add_argument("--metadisc_dropout_rate", type=float, default=0.3)
    parser.add_argument("--ac_hidden", type=int, nargs="*",
                        default=[512, 512])
    parser.add_argument("--actor_dropout_rate", type=float, default=0.3)
    parser.add_argument("--critic_dropout_rate", type=float, default=0.3)
    parser.add_argument("--act_dropout", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--target_update", type=float, default=0.05)

    args = parser.parse_args()
    _parent_args = args

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "prediction_scores"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "path_results"), exist_ok=True)

    log_path = os.path.join(args.log_dir, args.log_name)
    print(f"[pool] Logging to {log_path}", flush=True)

    # ── Phase 1: build cache in isolated subprocess ─────────────────────────
    cache_dir = os.path.join(args.out_dir, ".kg_cache")
    _cache_dir = cache_dir
    # _build_cache writes policy_path.txt last, so its presence (not the
    # earlier bucket_manifest.json) is what proves the cache is complete.
    # A run killed between the two would otherwise look finished.
    cache_marker = os.path.join(cache_dir, "policy_path.txt")

    if not os.path.exists(cache_marker):
        print("[pool] Phase 1: building KG cache (subprocess) ...", flush=True)
        ctx = mp.get_context("spawn")
        builder = ctx.Process(
            target=_build_cache,
            args=(args.data_path, args.model_path, cache_dir, log_path),
        )
        builder.start()
        builder.join()
        if builder.exitcode != 0:
            print(f"[pool] Phase 1 FAILED (exit {builder.exitcode})",
                  file=sys.stderr)
            sys.exit(1)
        print("[pool] Phase 1 complete — cache built", flush=True)
    else:
        print("[pool] Cache already exists, skipping Phase 1", flush=True)

    if args.build_cache_only:
        print("[pool] --build_cache_only given; cache is ready, exiting",
              flush=True)
        return

    # ── Phase 2: load cache (NO torch import) ───────────────────────────────
    print("[pool] Phase 2: loading cache (numpy mmap + pickle) ...", flush=True)
    t_load = time.time()
    _cache = _load_cache(cache_dir)
    print(f"[pool] Cache loaded in {time.time() - t_load:.1f}s", flush=True)

    # ── Collect diseases ────────────────────────────────────────────────────
    all_diseases = []
    disease_files = sorted(
        f for f in os.listdir(args.disease_dir)
        if f.startswith("disease_set") and f.endswith(".txt")
    )
    for dfile in disease_files:
        with open(os.path.join(args.disease_dir, dfile)) as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            all_diseases.extend(row["id"] for row in reader)

    seen = set()
    unique = []
    for d in all_diseases:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    all_diseases = unique

    pred_dir = os.path.join(args.out_dir, "prediction_scores")
    prefix = f"top{args.N_drugs}drugs_"
    existing = {
        f.replace(prefix, "").replace(".txt", "")
        for f in os.listdir(pred_dir)
        if f.startswith(prefix) and f.endswith(".txt")
    }

    # Load completed.txt — diseases already processed (including those with
    # no qualifying drugs that produced no prediction file).
    _completed_log = os.path.join(args.out_dir, "completed.txt")
    if os.path.exists(_completed_log):
        with open(_completed_log) as fh:
            _completed_diseases = {line.strip() for line in fh if line.strip()}
    else:
        _completed_diseases = set()

    done_set = existing | _completed_diseases
    diseases_to_run = [d for d in all_diseases if d not in done_set]

    print(f"[pool] Diseases: {len(all_diseases)} total, "
          f"{len(existing)} with pred files, "
          f"{len(_completed_diseases)} in completed.txt, "
          f"{len(diseases_to_run)} remaining", flush=True)
    if not diseases_to_run:
        print("[pool] Nothing to do.", flush=True)
        return

    # ── Freeze GC and fork ──────────────────────────────────────────────────
    gc.collect()
    gc.freeze()

    mp.set_start_method("fork", force=True)
    n_workers = min(args.workers, len(diseases_to_run))
    print(f"[pool] Forking {n_workers} workers for "
          f"{len(diseases_to_run)} diseases ...", flush=True)

    done_count = 0
    error_count = 0
    skip_count = 0
    total_elapsed = 0.0
    failed_diseases = []

    from tqdm import tqdm

    with mp.Pool(n_workers) as pool:
        results = pool.imap_unordered(
            _worker_process_disease, diseases_to_run,
        )
        pbar = tqdm(results, total=len(diseases_to_run),
                    desc="Diseases", file=sys.stderr)
        for status, disease, elapsed, tb in pbar:
            if status == "done":
                done_count += 1
                total_elapsed += elapsed
            elif status == "error":
                error_count += 1
                failed_diseases.append(disease)
            elif status in ("skipped", "no_curie", "no_paths", "no_drugs"):
                skip_count += 1

            avg_t = total_elapsed / done_count if done_count else 0
            pbar.set_postfix(done=done_count, err=error_count,
                             skip=skip_count, avg=f"{avg_t:.0f}s")

    print(f"\n[pool] Done: {done_count} ok, {error_count} failed, "
          f"{skip_count} skipped", flush=True)
    if failed_diseases:
        print(f"[pool] Failed: {failed_diseases}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
