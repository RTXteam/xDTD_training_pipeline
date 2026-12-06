"""Pre-compute disease complexity (candidate drug count within cutoff hops).

Produces a TSV with columns: disease_id, candidate_drugs
This file is used by the coordinator to route heavy diseases to GPU workers.

Usage:
    python scripts/precompute_disease_complexity.py \
        --disease_dir data/disease_sets \
        --data_path data \
        --model_path models \
        --output data/disease_complexity.tsv \
        --cutoff 3
"""
import argparse, os, sys, logging, time

sys.path.insert(0, os.path.dirname(__file__))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--disease_dir', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--cutoff', type=int, default=3)
    parser.add_argument('--gpu_threshold', type=int, default=3000,
                        help="GPU routing threshold (for summary log only)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s  [%(levelname)s]  %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S')
    logger = logging.getLogger(__name__)

    import numpy as np
    import graph_tool.all as gt
    import utils

    logger.info("Loading KG data...")
    data_path = os.path.abspath(args.data_path)
    model_path = os.path.abspath(args.model_path)

    entity2id = utils.load_index(os.path.join(data_path, 'entity2freq.txt'))
    relation2id = utils.load_index(os.path.join(data_path, 'relation2freq.txt'))
    id2entity = {v: k for k, v in entity2id.items()}

    import knowledge_graph as KG
    kg = KG.KnowledgeGraph(data_path, model_path, bandwidth=3000,
                           entity2id=entity2id, relation2id=relation2id,
                           max_path=args.cutoff, use_gpu=False)

    logger.info("Building graph-tool graph...")
    G, etype = utils.load_gt_kg(kg)
    logger.info(f"Graph: {G.num_vertices()} vertices, {G.num_edges()} edges")

    drug_file = os.path.join(data_path, 'filtered_drug_nodes_for_precomputation.pkl')
    import pickle
    with open(drug_file, 'rb') as f:
        drug_curies = pickle.load(f)
    drug_ids = set()
    for curie in drug_curies:
        if curie in entity2id:
            drug_ids.add(entity2id[curie])
    logger.info(f"Drug nodes: {len(drug_ids)}")

    disease_files = sorted([
        os.path.join(args.disease_dir, f)
        for f in os.listdir(args.disease_dir) if f.endswith('.txt')
    ])
    diseases = set()
    for df in disease_files:
        with open(df) as fh:
            for line in fh:
                parts = line.strip().split('\t')
                if parts[0] == 'id' or not parts[0]:
                    continue
                diseases.add(parts[0])
    diseases = sorted(diseases)
    logger.info(f"Diseases to evaluate: {len(diseases)}")

    logger.info("Computing candidate drug counts...")
    t0 = time.time()
    results = []
    for i, disease_curie in enumerate(diseases):
        disease_id = entity2id.get(disease_curie)
        if disease_id is None:
            results.append((disease_curie, 0))
            continue

        count = 0
        try:
            dist_map = gt.shortest_distance(G, source=G.vertex(disease_id),
                                            max_dist=args.cutoff)
            dists = dist_map.a
            for did in drug_ids:
                if dists[did] <= args.cutoff:
                    count += 1
        except Exception:
            count = 0

        results.append((disease_curie, count))

        if (i + 1) % 1000 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(diseases) - i - 1) / rate / 60
            logger.info(f"  {i+1}/{len(diseases)} ({rate:.0f}/s, ETA {eta:.1f} min)")

    elapsed = time.time() - t0
    logger.info(f"Done in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        f.write("disease_id\tcandidate_drugs\n")
        for disease_curie, count in results:
            f.write(f"{disease_curie}\t{count}\n")
    logger.info(f"Wrote {len(results)} entries to {args.output}")

    above = sum(1 for _, c in results if c >= args.gpu_threshold)
    logger.info(f"Diseases with >={args.gpu_threshold} candidates (GPU-routed): {above}")


if __name__ == '__main__':
    main()
