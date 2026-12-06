#!/usr/bin/env python3
"""GPU-accelerated worker for heavy diseases.

Loads the KG + RL model on a single GPU and processes diseases sequentially.
Supports two modes:

  Static list (manual):
    CUDA_VISIBLE_DEVICES=0 python scripts/gpu_rescue.py \
        --diseases MONDO:0005070 MONDO:0004975 --gpu 0

  Dynamic queue (used by coordinator — multiple GPUs share one queue file):
    CUDA_VISIBLE_DEVICES=0 python scripts/gpu_rescue.py \
        --queue_file results/gpu_queue.txt --gpu 0 &
    CUDA_VISIBLE_DEVICES=1 python scripts/gpu_rescue.py \
        --queue_file results/gpu_queue.txt --gpu 0 &

In queue mode, each worker atomically claims the next disease via file
locking, so GPUs stay busy until the queue is exhausted.
"""

import os
import sys
import time
import argparse
import pickle
import json
import collections
import traceback
import logging

import numpy as np

pathlist = os.getcwd().split(os.path.sep)
ROOTindex = pathlist.index("xDTD_training_pipeline")
ROOTPath = os.path.sep.join([*pathlist[:(ROOTindex + 1)]])
sys.path.append(os.path.join(ROOTPath, "scripts"))


def get_logger(log_path):
    logger = logging.getLogger(f"gpu_rescue_{os.getpid()}")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  [%(levelname)s]  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="a")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def load_on_gpu(cache_dir, data_path, model_path, gpu_id, logger):
    """Load KG + models from cache and move everything to GPU."""
    import torch
    torch.set_num_threads(1)

    device = torch.device(f"cuda:{gpu_id}")
    logger.info(f"Loading on {device} ({torch.cuda.get_device_name(gpu_id)})")

    import utils
    from creativeDTD import creativeDTD

    # ── Args namespace ──────────────────────────────────────────────────────
    class _Args:
        pass
    args = _Args()
    args.logger = logger
    args.data_dir = data_path
    args.use_gpu = True
    args.gpu = gpu_id
    args.device = device
    args.bandwidth = 3000
    args.entity_dim = 100
    args.relation_dim = 100
    args.entity_type_dim = 100
    args.emb_dropout_rate = 0
    args.bucket_interval = 50
    args.batch_size = 2000
    args.max_path = 3
    args.factor = 0.9
    args.state_history = 2
    args.ac_hidden = [512, 512]
    args.disc_hidden = [512, 512]
    args.metadisc_hidden = [512, 256]
    args.actor_dropout_rate = 0.3
    args.critic_dropout_rate = 0.3
    args.disc_dropout_rate = 0.3
    args.metadisc_dropout_rate = 0.3
    args.act_dropout = 0.3
    args.gamma = 0.99
    args.target_update = 0.05
    args.pretrain_model_path = os.path.join(
        model_path, "xgboost_model_3class", "xgboost_model.pt",
    )

    # ── Indices ─────────────────────────────────────────────────────────────
    with open(os.path.join(cache_dir, "indices.pkl"), "rb") as f:
        idx = pickle.load(f)
    for k, v in idx.items():
        setattr(args, k, v)

    # Disease IDs (needed by reward function)
    disease_ids = [args.entity2id[e] for e in args.entity2id
                   if e.startswith("MONDO:")]
    args.disease_ids = disease_ids
    args.tp_reward = 1.0

    # ── Build KG on GPU ─────────────────────────────────────────────────────
    from knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph.__new__(KnowledgeGraph)
    torch.nn.Module.__init__(kg)

    kg.args = args
    kg.logger = logger
    kg.bandwidth = args.bandwidth
    kg.data_dir = args.data_dir
    kg.bucket_interval = args.bucket_interval
    kg.use_gpu = True
    kg.load_graph = True

    kg.entity2id = args.entity2id
    kg.id2entity = args.id2entity
    kg.relation2id = args.relation2id
    kg.id2relation = args.id2relation
    kg.type2id = args.type2id
    kg.id2type = args.id2type
    kg.entity2typeid = args.entity2typeid

    with open(os.path.join(cache_dir, "adj_list.pkl"), "rb") as f:
        kg.adj_list = pickle.load(f)
    with open(os.path.join(cache_dir, "kg_graph_dict.pkl"), "rb") as f:
        kg.graph = pickle.load(f)

    kg.out_degrees = collections.defaultdict(int)
    for source in kg.adj_list:
        for relation in kg.adj_list[source]:
            kg.out_degrees[source] += len(kg.adj_list[source][relation])

    # Action-space buckets → GPU
    with open(os.path.join(cache_dir, "bucket_manifest.json")) as f:
        manifest = json.load(f)

    kg.action_space_buckets = {}
    total_gpu_mb = 0
    for key_str, prefix in manifest.items():
        key = int(key_str)
        r_np = np.load(f"{prefix}_r.npy", mmap_mode="r")
        e_np = np.load(f"{prefix}_e.npy", mmap_mode="r")
        m_np = np.load(f"{prefix}_mask.npy", mmap_mode="r")
        r_t = torch.from_numpy(np.array(r_np)).to(device)
        e_t = torch.from_numpy(np.array(e_np)).to(device)
        m_t = torch.from_numpy(np.array(m_np)).float().to(device)
        kg.action_space_buckets[key] = ((r_t, e_t), m_t)
        total_gpu_mb += (r_t.nbytes + e_t.nbytes + m_t.nbytes) / 1e6
    kg.entity2bucketid = torch.from_numpy(
        np.load(os.path.join(cache_dir, "entity2bucketid.npy"))
    ).to(device)
    logger.info(f"Action-space buckets on GPU: {total_gpu_mb:.0f} MB")

    # Embeddings → GPU
    entity_emb = torch.from_numpy(
        np.load(os.path.join(cache_dir, "entity_embeddings.npy"))
    ).to(device)
    relation_emb = torch.from_numpy(
        np.load(os.path.join(cache_dir, "relation_embeddings.npy"))
    ).to(device)
    kg.entity_embeddings = torch.nn.Embedding.from_pretrained(
        entity_emb, freeze=True, padding_idx=0,
    )
    kg.relation_embeddings = torch.nn.Embedding.from_pretrained(
        relation_emb, freeze=True, padding_idx=0,
    )
    kg.EDropout = torch.nn.Dropout(args.emb_dropout_rate)
    kg.ETDropout = torch.nn.Dropout(args.emb_dropout_rate)
    kg.RDropout = torch.nn.Dropout(args.emb_dropout_rate)

    kg.train_targets = None
    kg.val_targets = None
    kg.all_targets = None
    kg.train_target_vectors = None
    kg.val_target_vectors = None
    kg.all_target_vectors = None
    kg.action_space = None

    # dummy_r, dummy_e, and self_edge are read-only properties on
    # KnowledgeGraph that return constants from utils.py.

    # ── creativeDTD ─────────────────────────────────────────────────────────
    dtd = creativeDTD.__new__(creativeDTD)
    dtd.args = args

    with open(os.path.join(cache_dir, "node2vec_emb.pkl"), "rb") as f:
        dtd.entity_embeddings_dict = pickle.load(f)
    with open(os.path.join(cache_dir, "drug_curie_ids.pkl"), "rb") as f:
        dtd.drug_curie_ids = pickle.load(f)
    dtd.kg = kg

    # ML model (pretrained PyTorch version)
    pretrain_model = torch.load(
        os.path.join(cache_dir, "pretrain_model_pt.pt"),
        map_location=device, weights_only=False,
    )
    dtd.ML_model = pretrain_model

    # KG Environment → GPU
    from kg_env import KGEnvironment
    dtd.env = KGEnvironment(
        args, pretrain_model, kg,
        max_path_len=args.max_path, state_pre_history=args.state_history,
    )

    # RL model → GPU
    from models import DiscriminatorActorCritic
    dtd.RL_model = DiscriminatorActorCritic(
        args, kg, args.state_history, args.gamma, args.target_update,
        args.ac_hidden, args.disc_hidden, args.metadisc_hidden,
    )
    with open(os.path.join(cache_dir, "policy_path.txt")) as f:
        policy_path = f.read().strip()
    policy_state = torch.load(policy_path, map_location=device,
                              weights_only=False)
    state_dict = dtd.RL_model.policy_net.state_dict()
    state_dict.update(policy_state)
    dtd.RL_model.policy_net.load_state_dict(state_dict)
    del policy_state, state_dict
    dtd.RL_model.policy_net.to(device)
    dtd.RL_model.policy_net.eval()

    # Graph-tool graph
    dtd.G, dtd.etype = utils.load_gt_kg(kg)

    # Uninformative predicate filter
    UNINFORMATIVE = frozenset([
        "biolink:related_to", "biolink:part_of",
        "biolink:coexists_with", "biolink:contraindicated_for",
    ])
    dtd._filter_edge_ids = np.array([
        args.relation2id[e] for e in UNINFORMATIVE
        if e in args.relation2id
    ])
    dtd._uninformative_set = frozenset(dtd._filter_edge_ids.tolist())

    if dtd._uninformative_set:
        import graph_tool.all as gt_mod
        keep = dtd.G.new_edge_property("bool")
        for e in dtd.G.edges():
            keep[e] = bool(dtd.etype[e] - dtd._uninformative_set)
        dtd.G.set_edge_filter(keep)
        logger.info(f"Graph pruning applied ({len(dtd._uninformative_set)} uninformative relation IDs)")

    dtd.disease_curie = None
    dtd.top_N_drugs = None
    dtd._filtered_drug_pool = None

    gpu_mem = torch.cuda.memory_allocated(device) / 1e9
    logger.info(f"Model loaded on GPU. VRAM used: {gpu_mem:.2f} GB")

    return dtd, args


def _mark_completed(out_dir, disease):
    """Append disease ID to completed.txt (matches CPU pool behavior)."""
    with open(os.path.join(out_dir, "completed.txt"), "a") as f:
        f.write(disease + "\n")


def process_disease(dtd, args, disease, out_dir, logger,
                    N_drugs=150, N_paths=50, threshold=0.3):
    """Process a single disease on GPU. Returns status string."""
    import torch
    import polars as pl

    pred_dir = os.path.join(out_dir, "prediction_scores")
    path_dir = os.path.join(out_dir, "path_results")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(path_dir, exist_ok=True)

    pred_file = os.path.join(pred_dir, f"top{N_drugs}drugs_{disease}.txt")
    path_file = os.path.join(path_dir, f"top{N_paths}paths_{disease}.txt")

    if os.path.exists(pred_file) and os.path.exists(path_file):
        logger.info(f"Skipping {disease} — already completed")
        return "skipped"

    t0 = time.time()
    try:
        with torch.no_grad():
            if not dtd.set_query_disease(disease):
                logger.warning(f"{disease}: not in entity2id")
                _mark_completed(out_dir, disease)
                return "no_curie"
            if not dtd.filter_drugs_with_paths():
                logger.warning(f"{disease}: no drugs with paths")
                _mark_completed(out_dir, disease)
                return "no_paths"
            predicted_drugs = dtd.predict_top_N_drugs(N_drugs, threshold)
            if predicted_drugs is None:
                logger.warning(f"{disease}: no drugs above threshold")
                _mark_completed(out_dir, disease)
                return "no_drugs"

            predicted_paths = dtd.predict_top_M_paths(N_paths)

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
            path_table.write_csv(path_file, separator="\t")

        if predicted_drugs.height > 0 and path_table.height > 0:
            predicted_drugs.write_csv(pred_file, separator="\t")
        else:
            elapsed = time.time() - t0
            logger.info(f"{disease}: no valid paths ({elapsed:.1f}s)")
            _mark_completed(out_dir, disease)
            return "no_valid_paths"

        elapsed = time.time() - t0
        _mark_completed(out_dir, disease)
        logger.info(f"Completed {disease} in {elapsed:.1f}s "
                    f"({elapsed/3600:.1f}h)")
        return "done"

    except Exception:
        tb = traceback.format_exc()
        logger.error(f"FAILED {disease}:\n{tb}")
        return "error"


def _claim_next_disease(queue_file, out_dir, logger, N_drugs=150, N_paths=50):
    """Atomically claim the next unprocessed disease from a shared queue file.

    Uses fcntl file locking so multiple GPU workers can safely share one queue.
    Returns the disease CURIE, or None if the queue is exhausted.
    """
    import fcntl

    pred_dir = os.path.join(out_dir, "prediction_scores")
    path_dir = os.path.join(out_dir, "path_results")

    with open(queue_file, "r+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            lines = [l.strip() for l in fh.readlines() if l.strip()]
            claimed = None
            remaining = []
            for idx, disease in enumerate(lines):
                pred = os.path.join(pred_dir, f"top{N_drugs}drugs_{disease}.txt")
                path = os.path.join(path_dir, f"top{N_paths}paths_{disease}.txt")
                if os.path.exists(pred) and os.path.exists(path):
                    logger.info(f"Queue: {disease} already has output files, skipping")
                    continue
                claimed = disease
                remaining = lines[idx + 1:]
                break
            fh.seek(0)
            fh.truncate()
            fh.write("\n".join(remaining) + "\n" if remaining else "")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return claimed


def main():
    parser = argparse.ArgumentParser(
        description="GPU-accelerated rescue for ultra-heavy diseases",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--diseases", nargs="+",
                       help="Disease CURIE IDs to process (static list)")
    group.add_argument("--queue_file",
                       help="Shared queue file for dynamic GPU assignment")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU device index (within CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--out_dir", type=str,
                        default=os.path.join(ROOTPath, "results", "gpu_rescue"),
                        help="Output directory (separate from CPU output)")
    parser.add_argument("--cache_dir", type=str,
                        default=os.path.join(ROOTPath, "results", ".kg_cache"),
                        help="Path to KG cache directory")
    parser.add_argument("--data_path", type=str,
                        default=os.path.join(ROOTPath, "data"),
                        help="Path to data directory")
    parser.add_argument("--model_path", type=str,
                        default=os.path.join(ROOTPath, "models"),
                        help="Path to models directory")
    parser.add_argument("--N_drugs", type=int, default=150)
    parser.add_argument("--N_paths", type=int, default=50)
    parser.add_argument("--threshold", type=float, default=0.3)
    cli = parser.parse_args()

    log_dir = os.path.join(cli.out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    logger = get_logger(os.path.join(log_dir, f"gpu{cli.gpu}_{os.getpid()}.log"))

    mode = "queue" if cli.queue_file else "static"
    if mode == "static":
        logger.info(f"=== GPU Rescue (static): {len(cli.diseases)} diseases on GPU {cli.gpu} ===")
        logger.info(f"Diseases: {cli.diseases}")
    else:
        logger.info(f"=== GPU Rescue (dynamic queue): GPU {cli.gpu} ===")
        logger.info(f"Queue file: {cli.queue_file}")
    logger.info(f"Output dir: {cli.out_dir}")

    t_start = time.time()
    dtd, args = load_on_gpu(cli.cache_dir, cli.data_path, cli.model_path,
                            cli.gpu, logger)
    logger.info(f"Model loading took {time.time() - t_start:.1f}s")

    n_processed = 0
    if mode == "static":
        for disease in cli.diseases:
            logger.info(f"\n{'='*60}")
            logger.info(f"Processing {disease}")
            logger.info(f"{'='*60}")
            status = process_disease(dtd, args, disease, cli.out_dir, logger,
                                     cli.N_drugs, cli.N_paths, cli.threshold)
            logger.info(f"Result: {status}")
            n_processed += 1
    else:
        while True:
            disease = _claim_next_disease(cli.queue_file, cli.out_dir, logger,
                                          cli.N_drugs, cli.N_paths)
            if disease is None:
                logger.info("Queue exhausted — no more diseases to process")
                break
            logger.info(f"\n{'='*60}")
            logger.info(f"Claimed {disease} from queue")
            logger.info(f"{'='*60}")
            status = process_disease(dtd, args, disease, cli.out_dir, logger,
                                     cli.N_drugs, cli.N_paths, cli.threshold)
            logger.info(f"Result: {status}")
            n_processed += 1

    total = time.time() - t_start
    logger.info(f"\n=== All done! {n_processed} diseases in {total:.1f}s ({total/3600:.1f}h) ===")


if __name__ == "__main__":
    main()
