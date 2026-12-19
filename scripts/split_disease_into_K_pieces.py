import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np
import polars as pl
from tqdm import tqdm

## Import Personal Packages
pathlist = os.getcwd().split(os.path.sep)
ROOTindex = pathlist.index("xDTD_training_pipeline")
ROOTPath = os.path.sep.join([*pathlist[:(ROOTindex + 1)]])
sys.path.append(os.path.join(ROOTPath, 'scripts'))
import utils
from drugconflator import DrugConflator

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Split diseases into K pieces')
    parser.add_argument("--log_dir", type=str, help="The path of logfile folder", default=os.path.join(ROOTPath, "log_folder"))
    parser.add_argument("--log_name", type=str, help="log file name", default="step22_split_disease_into_K_pieces.log")
    parser.add_argument('--K', type=int, default=5, help='K for data seperation')
    parser.add_argument('--data_dir', type=str, help='Full path of data folder', default=os.path.join(ROOTPath, "data"))
    args = parser.parse_args()

    logger = utils.get_logger(os.path.join(args.log_dir, args.log_name))
    logger.info(args)

    ## ── Create output directory ───────────────────────────────────────────────────────
    out_dir = os.path.join(args.data_dir, 'disease_sets')
    logger.info(f"Output Directory: {out_dir}")
    os.makedirs(out_dir, exist_ok=True)

    ## ── Load datasets ───────────────────────────────────────────────────────────────
    logger.info(f"Load datasets from {args.data_dir}")
    entity2id, id2entity = utils.load_index(os.path.join(args.data_dir, 'entity2freq.txt'))
    relation2id, id2relation = utils.load_index(os.path.join(args.data_dir, 'relation2freq.txt'))
    type2id, id2type = utils.load_index(os.path.join(args.data_dir, 'type2freq.txt'))
    with open(os.path.join(args.data_dir, 'entity2typeid.pkl'), 'rb') as infile:
        entity2typeid = pickle.load(infile)
    all_graph_nodes_info = pl.read_csv(os.path.join(args.data_dir, 'all_graph_nodes_info.txt'), separator='\t')

    ## ── Get disease meta info ───────────────────────────────────────────────────────
    disease_type = ['biolink:Disease', 'biolink:PhenotypicFeature']
    disease_type_ids = [type2id[x] for x in disease_type]
    disease_curie_ids = [id2entity[index] for index, typeid in enumerate(entity2typeid) if typeid in disease_type_ids]
    filtered_disease_nodes = [x for x in disease_curie_ids if 'MONDO' in x]
    disease_meta_info = all_graph_nodes_info.filter(pl.col('id').is_in(filtered_disease_nodes)).select(['id', 'name'])

    ## ── Split data into K pieces ─────────────────────────────────────────────────────
    logger.info(f"Split disease into {args.K} pieces")
    shuffled = disease_meta_info.sample(fraction=1.0, shuffle=True)
    chunks = np.array_split(np.arange(shuffled.height), args.K)
    disease_meta_info_K = [shuffled[chunk.tolist()] for chunk in chunks]
    for index, df in enumerate(disease_meta_info_K):
        df.write_csv(os.path.join(out_dir, f'disease_set{index+1}.txt'), separator='\t')

    ## ── Get drug info ───────────────────────────────────────────────────────────────
    drug_type = ['biolink:Drug','biolink:SmallMolecule','biolink:ChemicalEntity']
    drug_type_ids = [type2id[x] for x in drug_type]
    drug_nodes = [id2entity[index] for index, typeid in enumerate(entity2typeid) if typeid in drug_type_ids]

    ## ── Use DrugConflator to filter drugs that has RxCUI ids ───────────────────────
    dc = DrugConflator(mychem_data_path=os.path.join(args.data_dir, 'mychem_rxcui.json'))

    os.makedirs(os.path.join(args.data_dir, 'filtered_drugs'), exist_ok=True)

    ## ── Filter drug nodes by RxCUI ids ──────────────────────────────────────────────
    BATCH_SIZE = 1000
    filtered_dir = os.path.join(args.data_dir, 'filtered_drugs')
    batch_files = sorted(glob.glob(os.path.join(filtered_dir, 'batch_*.tsv')))

    existing_drug_curies = set()
    for path in batch_files:
        existing_drug_curies.update(pl.read_csv(path, separator='\t')['curie'].to_list())

    batch_numbers = [int(m.group(1)) for m in
                     (re.fullmatch(r'batch_(\d+)\.tsv', os.path.basename(p)) for p in batch_files)
                     if m]
    next_batch = max(batch_numbers, default=0) + 1

    drug_list = sorted(set(drug_nodes).difference(existing_drug_curies))
    logger.info(f"{len(existing_drug_curies)} drugs already recorded in {len(batch_files)} "
                f"batch file(s); {len(drug_list)} left to process, "
                f"next batch number {next_batch}")

    def flush(rows, batch_number):
        """Write one batch via a temporary file, so an interrupted run cannot
        leave a half-written batch that a later resume would read as complete."""
        out_df = pl.DataFrame(rows, schema=['curie', 'has_rxcui'], orient='row')
        final_path = os.path.join(filtered_dir, f"batch_{batch_number}.tsv")
        if os.path.exists(final_path):
            raise RuntimeError(f"Refusing to overwrite existing batch file {final_path}")
        tmp_path = final_path + '.part'
        out_df.write_csv(tmp_path, separator='\t')
        os.replace(tmp_path, final_path)
        logger.info(f"Wrote {len(rows)} drugs to {final_path}")

    filtered_drug_nodes = []
    for drug_curie in tqdm(drug_list):
        logger.info(f"Processing {drug_curie}")
        has_rxcui = len(dc.get_rxcui_results(drug_curie, use_curie_name=False)) > 0
        filtered_drug_nodes.append((drug_curie, has_rxcui))
        if len(filtered_drug_nodes) == BATCH_SIZE:
            flush(filtered_drug_nodes, next_batch)
            next_batch += 1
            filtered_drug_nodes = []
    if filtered_drug_nodes:
        flush(filtered_drug_nodes, next_batch)

    ## group all drug results together and save it to a pkl file
    batch_files = sorted(glob.glob(os.path.join(filtered_dir, 'batch_*.tsv')))
    all_recorded = pl.concat([pl.read_csv(p, separator='\t') for p in batch_files])

    missing = set(drug_nodes) - set(all_recorded['curie'].to_list())
    if missing:
        raise RuntimeError(
            f"{len(missing)} drug node(s) have no record in filtered_drugs/, "
            f"e.g. {sorted(missing)[:5]}"
        )

    existing_drug_curies = all_recorded.filter(
        pl.col('has_rxcui') == True)['curie'].to_list()
    logger.info(f"{all_recorded.height} drugs recorded across {len(batch_files)} "
                f"batch file(s); {len(existing_drug_curies)} have an RxCUI")
    with open(os.path.join(args.data_dir, 'filtered_drug_nodes_for_precomputation.pkl'), 'wb') as f:
        pickle.dump(existing_drug_curies, f)

