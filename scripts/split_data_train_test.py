"""Generate a single train/test split for drug-disease prediction.

  - Single 90/10 train/test split
  - Reserve-then-draw: every drug has one pair locked into training before
    anything is drawn, so no drug can appear only in the test set
  - The test set is drawn breadth-first (one pair per drug, then a second,
    ...) so it covers as many distinct drugs as the quota allows
  - TP pairs separated into 'in expert' and 'not in expert' groups, drawn
    independently to preserve expert-path proportionality; reservation runs
    across both groups, preferring expert pairs so each drug keeps its
    DrugMechDB demonstration in training
  - No y=2 synthetic negatives (generated per-shard in XGBoost ensemble script)
  - Optionally splits expert demonstration paths by train/test for RL pipeline
"""
import argparse
import collections
import os
import pickle
import random
import sys

import polars as pl

## Import Personal Packages
pathlist = os.getcwd().split(os.path.sep)
ROOTindex = pathlist.index("xDTD_training_pipeline")
ROOTPath = os.path.sep.join([*pathlist[:(ROOTindex + 1)]])
sys.path.append(os.path.join(ROOTPath, 'scripts'))
import utils


def _reserve_training_pairs(groups, rng, logger):
    """Lock one pair per drug into the training set.

    This is what guarantees that no drug can end up only in the test set:
    before anything is drawn for test, every drug already has a pair the
    draw cannot touch. It replaces the old reliance on sklearn's stratified
    split, which silently switched itself off whenever the test set had
    fewer slots than there were distinct drugs — the case for both TP
    groups on this ground truth — leaving no guarantee at all.

    *groups* is an ordered list of (name, pairs). A drug reserves its pair
    from the first group it appears in, so passing the expert-path group
    first keeps a DrugMechDB demonstration in training for every drug that
    has one, while still only costing that drug a single reserved pair.
    """
    reserved = {name: set() for name, _ in groups}
    claimed = set()

    for name, pairs in groups:
        by_drug = collections.defaultdict(list)
        for src, tgt in zip(pairs['source'].to_list(), pairs['target'].to_list()):
            by_drug[src].append(tgt)

        n_new = 0
        for drug in sorted(by_drug):
            if drug in claimed:
                continue
            reserved[name].add((drug, rng.choice(sorted(by_drug[drug]))))
            claimed.add(drug)
            n_new += 1
        logger.info(f"  {name}: reserved {n_new} pair(s) for training "
                    f"({len(by_drug)} drugs in group)")

    return reserved


def _round_robin_draw(pairs, excluded, target_n, rng, logger, name):
    """Draw *target_n* pairs breadth-first: one per drug, then a second, ...

    Drawing uniformly over pairs would let heavily curated drugs dominate —
    one drug here has 207 pairs while 446 have just two — so roughly half
    the eligible drugs would never be drawn at all. Taking one pair from
    every drug before taking a second spreads the draw across as many drugs
    as the quota allows.

    *excluded* holds pairs that are not available: those reserved for
    training, plus anything an earlier draw already took.
    """
    eligible = collections.defaultdict(list)
    for src, tgt in zip(pairs['source'].to_list(), pairs['target'].to_list()):
        if (src, tgt) not in excluded:
            eligible[src].append(tgt)
    for targets in eligible.values():
        rng.shuffle(targets)

    order = sorted(eligible)
    rng.shuffle(order)

    drawn, depth = [], 0
    while len(drawn) < target_n:
        added = False
        for drug in order:
            if len(drawn) >= target_n:
                break
            if len(eligible[drug]) > depth:
                drawn.append((drug, eligible[drug][depth]))
                added = True
        if not added:
            break
        depth += 1

    if len(drawn) < target_n:
        logger.warning(
            f"  {name}: only {len(drawn)} pair(s) available for a target of "
            f"{target_n}; everything else is reserved or already drawn"
        )
    return set(drawn)


def _as_frame(keys):
    """(source, target) keys -> a polars frame, empty-safe."""
    if not keys:
        return pl.DataFrame(schema={'source': pl.Utf8, 'target': pl.Utf8})
    return pl.DataFrame(sorted(keys), schema=['source', 'target'], orient='row')


def _split_group(pairs, reserved, label, rng, logger, name,
                 test_size, val_size=0.0):
    """Reserve-then-draw split of one group into train/test (and optionally val).

    Test is drawn first so its size does not depend on whether a validation
    set was asked for. Validation is then drawn from what is left, and
    everything undrawn — including every reserved pair — becomes training.
    """
    pairs = pairs.select(['source', 'target'])

    test_keys = _round_robin_draw(
        pairs, reserved, round(pairs.height * test_size), rng, logger, f"{name} test")

    val_keys = set()
    if val_size > 0:
        val_keys = _round_robin_draw(
            pairs, reserved | test_keys, round(pairs.height * val_size),
            rng, logger, f"{name} val")

    test_df, val_df = _as_frame(test_keys), _as_frame(val_keys)
    train_df = pairs.join(_as_frame(test_keys | val_keys),
                          on=['source', 'target'], how='anti')

    logger.info(
        f"  {name}: train={train_df.height}, "
        f"val={val_df.height} ({len({d for d, _ in val_keys})} drugs), "
        f"test={test_df.height} ({len({d for d, _ in test_keys})} drugs)"
    )
    lab = lambda d: d.with_columns(pl.lit(label).alias('y'))
    return lab(train_df), lab(val_df), lab(test_df)


def _filter_expert_paths(split_pairs, entity2id, edf_idx, expert_rel_ent):
    """Select expert-demonstration rows whose (source, target) match split_pairs."""
    src_ids = [entity2id[s] for s in split_pairs['source'].to_list()]
    tgt_ids = [entity2id[t] for t in split_pairs['target'].to_list()]

    ids = []
    for sid, tid in zip(src_ids, tgt_ids):
        matches = edf_idx.filter(
            (pl.col('0') == sid) & (pl.col('3') == tid)
        )['idx'].to_list()
        ids.extend(matches)

    return [expert_rel_ent[0][ids], expert_rel_ent[1][ids]]


def _pairs_to_set(df, src='source', tgt='target'):
    return set(zip(df[src].to_list(), df[tgt].to_list()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Generate single train/test split")
    parser.add_argument("--log_dir", type=str, default=os.path.join(ROOTPath, "log_folder"))
    parser.add_argument("--log_name", type=str, default="step11_split_data.log")
    parser.add_argument("--graph_edges", type=str,
                        default=os.path.join(ROOTPath, "data", "filtered_graph_edges.txt"))
    parser.add_argument('--tp_pairs', type=str,
                        default=os.path.join(ROOTPath, "data", "ground_truth_pairs", "tp_pairs.txt"))
    parser.add_argument('--tn_pairs', type=str,
                        default=os.path.join(ROOTPath, "data", "ground_truth_pairs", "tn_pairs.txt"))
    parser.add_argument('--entity2freq', type=str,
                        default=os.path.join(ROOTPath, "data", "entity2freq.txt"))
    parser.add_argument('--type2freq', type=str,
                        default=os.path.join(ROOTPath, "data", "type2freq.txt"))
    parser.add_argument('--entity2typeid', type=str,
                        default=os.path.join(ROOTPath, "data", "entity2typeid.pkl"))
    parser.add_argument('--filtered_expert_paths', type=str, default=None,
                        help='Filtered expert paths pickle (optional, for RL pipeline)')
    parser.add_argument('--filtered_path_relation_entity', type=str, default=None,
                        help='Expert path relation/entity pickle (optional, for RL pipeline)')
    parser.add_argument('--max_path', type=int, default=3,
                        help='Maximum path length (for expert path output naming)')
    parser.add_argument('--test_size', type=float, default=0.1,
                        help="Fraction of GT pairs in test")
    parser.add_argument('--val_size', type=float, default=0.1,
                        help="Fraction of the expert-path TP group held out as "
                             "the RL validation set. Step 17 selects its best "
                             "ADAC checkpoint on it, so these pairs are also "
                             "kept out of XGBoost training: the XGBoost model "
                             "is the RL reward function, and a reward model "
                             "that had memorised them would make the selection "
                             "meaningless. Set 0 to disable.")
    parser.add_argument('--seed', type=int, default=1023)
    parser.add_argument("--output_folder", type=str,
                        default=os.path.join(ROOTPath, "data"))
    args = parser.parse_args()

    random.seed(args.seed)

    logger = utils.get_logger(os.path.join(args.log_dir, args.log_name))
    logger.info(args)

    ## ── Build unified triple set ──────────────────────────────────────────────
    graph_edges = (
        pl.read_csv(args.graph_edges, separator='\t')
        .select(['source', 'target', 'predicate'])
        .unique(maintain_order=True)
    )
    tp_triples = pl.read_csv(args.tp_pairs, separator='\t').select([
        pl.col('drug_id').alias('source'), pl.col('disease_id').alias('target'),
    ]).with_columns(pl.lit('biolink:has_effect').alias('predicate'))
    tn_triples = pl.read_csv(args.tn_pairs, separator='\t').select([
        pl.col('drug_id').alias('source'), pl.col('disease_id').alias('target'),
    ]).with_columns(pl.lit('biolink:has_no_effect').alias('predicate'))

    all_triples = pl.concat([graph_edges, tp_triples, tn_triples]).unique(maintain_order=True)
    all_triples.write_csv(os.path.join(args.output_folder, 'all_triples.txt'), separator='\t')

    ## ── Load entity/type mappings ────────────────────────────────────────────
    entity2id, id2entity = utils.load_index(args.entity2freq)
    type2id, id2type = utils.load_index(args.type2freq)
    with open(args.entity2typeid, 'rb') as f:
        entity2typeid = pickle.load(f)

    disease_type_ids = {type2id[t] for t in ['biolink:Disease', 'biolink:PhenotypicFeature']}
    drug_type_ids = {type2id[t] for t in ['biolink:Drug', 'biolink:SmallMolecule', 'biolink:ChemicalEntity']}
    disease_ids = [id2entity[i] for i, tid in enumerate(entity2typeid) if tid in disease_type_ids]
    drug_ids = [id2entity[i] for i, tid in enumerate(entity2typeid) if tid in drug_type_ids]

    ## A pair labelled both ways would be split into train as y=1 and test as
    ## y=0, so catch it here where the cause is obvious rather than later as a
    ## puzzling train/test overlap.
    conflicts = (_pairs_to_set(tp_triples) & _pairs_to_set(tn_triples))
    if conflicts:
        raise RuntimeError(
            f"{len(conflicts)} pair(s) are labelled both TP and TN, "
            f"e.g. {sorted(conflicts)[:5]}. Re-run step 5 "
            f"(convert_ec_ground_truth.py), which drops conflicting pairs."
        )

    logger.info(f"TP pairs: {tp_triples.height}, TN pairs: {tn_triples.height}")
    logger.info(f"Drug entities: {len(drug_ids)}, Disease entities: {len(disease_ids)}")

    ## ── Load expert paths if provided (for RL pipeline) ──────────────────────
    expert_paths = None
    expert_rel_ent = None
    if args.filtered_expert_paths and os.path.isfile(args.filtered_expert_paths):
        with open(args.filtered_expert_paths, 'rb') as f:
            expert_paths = pickle.load(f)
        logger.info(f"Loaded expert paths: {len(expert_paths)} pairs")
    if args.filtered_path_relation_entity and os.path.isfile(args.filtered_path_relation_entity):
        with open(args.filtered_path_relation_entity, 'rb') as f:
            expert_rel_ent = pickle.load(f)
        logger.info(f"Loaded expert path relation/entity data")

    ## ── Generate split(s) ────────────────────────────────────────────────────
    pretrain_dir = os.path.join(
        args.output_folder,
        'pretrain_reward_shaping_model_train_val_test_data_3class',
    )
    os.makedirs(pretrain_dir, exist_ok=True)

    rng = random.Random(args.seed)

    ## ── Split TP pairs: separate 'in expert' and 'not in expert' groups ──
    # The two groups are drawn separately so the test set keeps the same
    # expert / non-expert proportions as the ground truth. Reservation,
    # however, runs across both: a drug needs one TP pair in training, not
    # one per group, and taking it from the expert group first means its
    # DrugMechDB demonstration is the pair that stays.
    tp_pairs_only = tp_triples.select(['source', 'target']).unique(maintain_order=True)
    tn_pairs_only = tn_triples.select(['source', 'target']).unique(maintain_order=True)

    if expert_paths is not None:
        expert_tp_pairs = pl.DataFrame(
            list(expert_paths.keys()), schema=['source', 'target'], orient='row')

        tp_in_expert = tp_pairs_only.join(
            expert_tp_pairs, on=['source', 'target'], how='inner')
        tp_not_in_expert = tp_pairs_only.join(
            expert_tp_pairs, on=['source', 'target'], how='anti')

        logger.info(f"TP separation: {tp_in_expert.height} in expert, "
                    f"{tp_not_in_expert.height} not in expert")

        logger.info("Reserving one training pair per drug (expert pairs first):")
        tp_groups = [('TP in-expert', tp_in_expert),
                     ('TP not-in-expert', tp_not_in_expert)]
        tp_reserved = _reserve_training_pairs(tp_groups, rng, logger)

        # Only the expert group gets a validation split: it is the only group
        # the RL policy ever sees, so holding pairs out elsewhere would cost
        # XGBoost training data for nothing.
        train_tp_ie, val_tp_ie, test_tp_ie = _split_group(
            tp_in_expert, tp_reserved['TP in-expert'], 1, rng, logger,
            'TP in-expert', test_size=args.test_size, val_size=args.val_size)
        train_tp_nie, _, test_tp_nie = _split_group(
            tp_not_in_expert, tp_reserved['TP not-in-expert'], 1, rng, logger,
            'TP not-in-expert', test_size=args.test_size)

        # val_tp_ie is deliberately absent from both: XGBoost must not train on
        # the pairs Step 17 selects on, and must not report on them either.
        train_tp = pl.concat([train_tp_ie, train_tp_nie])
        test_tp = pl.concat([test_tp_ie, test_tp_nie])
        if val_tp_ie.height:
            logger.info(f"Held out {val_tp_ie.height} expert pair(s) as the RL "
                        f"validation set, excluded from XGBoost train and test")
    else:
        # Without the expert-path file there is no group to prefer, so every
        # drug simply reserves one TP pair. Flagged because the RL pipeline
        # then has no demonstration split to go with the result.
        logger.warning(
            "No expert-path file loaded: TP is split as a single group and no "
            "DrugMechDB demonstration is guaranteed to stay in training. Pass "
            "--filtered_expert_paths for the RL pipeline."
        )
        expert_tp_pairs = None
        val_tp_ie = pl.DataFrame(schema={'source': pl.Utf8, 'target': pl.Utf8, 'y': pl.Int32})
        tp_reserved = _reserve_training_pairs([('TP', tp_pairs_only)], rng, logger)
        train_tp, _, test_tp = _split_group(
            tp_pairs_only, tp_reserved['TP'], 1, rng, logger, 'TP',
            test_size=args.test_size)

    ## ── Split TN pairs ──────────────────────────────────────────────────
    ## Reserved independently of TP: a drug needs a training example of each
    ## label, and a TP pair tells the model nothing about its contraindications.
    logger.info("Reserving one training pair per drug for TN:")
    tn_reserved = _reserve_training_pairs([('TN', tn_pairs_only)], rng, logger)
    train_tn, _, test_tn = _split_group(
        tn_pairs_only, tn_reserved['TN'], 0, rng, logger, 'TN',
        test_size=args.test_size)

    ## ── Combine and save pretrain data ──────────────────────────────────
    train_data = pl.concat([train_tp, train_tn]).sample(
        fraction=1.0, shuffle=True, seed=args.seed)
    test_data = pl.concat([test_tp, test_tn]).sample(
        fraction=1.0, shuffle=True, seed=args.seed)

    train_data.write_csv(os.path.join(pretrain_dir, 'train_pairs.txt'), separator='\t')
    test_data.write_csv(os.path.join(pretrain_dir, 'test_pairs.txt'), separator='\t')

    logger.info(
        f"Split: train={train_data.height} "
        f"(TP={train_data.filter(pl.col('y')==1).height}, "
        f"TN={train_data.filter(pl.col('y')==0).height}), "
        f"test={test_data.height} "
        f"(TP={test_data.filter(pl.col('y')==1).height}, "
        f"TN={test_data.filter(pl.col('y')==0).height})"
    )

    ## ── Verify every drug in test has been seen in train ──────────────────
    ## A failure here means the split is unusable, so it stops the pipeline
    ## instead of being logged and carried into training.
    violations = []
    for label in (1, 0):
        train_drugs = set(train_data.filter(pl.col('y') == label)['source'].to_list())
        test_drugs = set(test_data.filter(pl.col('y') == label)['source'].to_list())
        unseen_drugs = test_drugs - train_drugs
        logger.info(f"Drug coverage (y={label}): {len(train_drugs)} train drugs, "
                    f"{len(test_drugs)} test drugs, {len(unseen_drugs)} unseen")
        if unseen_drugs:
            violations.append((label, sorted(unseen_drugs)))

    for label in (1, 0):
        overlap = (_pairs_to_set(train_data.filter(pl.col('y') == label))
                   & _pairs_to_set(test_data.filter(pl.col('y') == label)))
        if overlap:
            raise RuntimeError(
                f"y={label}: {len(overlap)} pair(s) appear in both train and "
                f"test, e.g. {sorted(overlap)[:5]}"
            )

    if violations:
        detail = '; '.join(
            f"y={label}: {len(drugs)} drugs e.g. {drugs[:5]}" for label, drugs in violations)
        raise RuntimeError(f"Test drugs with no training pair — reservation failed: {detail}")

    ## ── The RL validation set must be invisible to the reward model ──────
    ## Step 17 picks its ADAC checkpoint on these pairs, and the reward is the
    ## XGBoost model's predict_proba. If XGBoost had trained on them — or if
    ## they overlapped test — the selection would be measuring memorisation.
    if val_tp_ie.height:
        val_keys = _pairs_to_set(val_tp_ie)
        for split_name, split_df in (('train', train_data), ('test', test_data)):
            bad = val_keys & _pairs_to_set(split_df)
            if bad:
                raise RuntimeError(
                    f"{len(bad)} RL validation pair(s) also appear in the "
                    f"XGBoost {split_name} set, e.g. {sorted(bad)[:5]}"
                )
        unseen_val = {d for d, _ in val_keys} - set(train_data.filter(pl.col('y') == 1)['source'].to_list())
        if unseen_val:
            raise RuntimeError(
                f"{len(unseen_val)} RL validation drug(s) have no training "
                f"pair, e.g. {sorted(unseen_val)[:5]}"
            )
        logger.info(f"✓ RL validation set ({val_tp_ie.height} pairs) is absent from "
                    f"XGBoost train and test, and every val drug is seen in training")

    logger.info("✓ All test drugs appear in training set, and no pair is in both splits")

    ## ── Split expert paths for RL pipeline ───────────────────────────────
    if expert_rel_ent is not None and expert_paths is not None:
        rel_ent_np = expert_rel_ent[1].numpy()
        col_names = [str(i) for i in range(rel_ent_np.shape[1])]
        edf_idx = pl.DataFrame(rel_ent_np, schema=col_names).with_row_index('idx')

        expert_dir = os.path.join(args.output_folder, 'expert_path_files')
        os.makedirs(expert_dir, exist_ok=True)
        for split_name, split_pairs in [('train', train_tp_ie),
                                        ('val', val_tp_ie),
                                        ('test', test_tp_ie)]:
            if split_pairs.height > 0:
                split_expert = _filter_expert_paths(split_pairs, entity2id, edf_idx, expert_rel_ent)
                out_path = os.path.join(
                    expert_dir,
                    f'{split_name}_expert_demonstration_relation_entity_max{args.max_path}_filtered.pkl')
                with open(out_path, 'wb') as f:
                    pickle.dump(split_expert, f)
                logger.info(f"Saved {split_name} expert paths: {split_expert[1].shape[0]} entries → {out_path}")

        ## ── Also save RL-specific data ──────────────────────────────────
        rl_dir = os.path.join(args.output_folder, 'RL_model_train_val_test_data')
        os.makedirs(rl_dir, exist_ok=True)
        train_tp_ie.write_csv(os.path.join(rl_dir, 'train_pairs.txt'), separator='\t')
        val_tp_ie.write_csv(os.path.join(rl_dir, 'val_pairs.txt'), separator='\t')
        test_tp_ie.write_csv(os.path.join(rl_dir, 'test_pairs.txt'), separator='\t')
        ## all_pairs.txt is the filter set for ranked evaluation, so every known
        ## positive belongs in it — a val pair left out would be scored as an
        ## unknown negative and penalise the very model being selected.
        pl.concat([train_tp_ie, val_tp_ie, test_tp_ie]).write_csv(
            os.path.join(rl_dir, 'all_pairs.txt'), separator='\t')
        logger.info(f"RL pairs: train={train_tp_ie.height}, "
                    f"val={val_tp_ie.height}, test={test_tp_ie.height}")

    logger.info("Done. Split generation complete.")
