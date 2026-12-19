"""Validate the ExplainableDTD database for data quality issues.

Checks performed:
  1.  Row counts > 0 for PREDICTION_SCORE_TABLE and PATH_RESULT_TABLE
  2.  No NULL or empty-string CURIE IDs (drug_id, disease_id)
  3.  No NULL, empty-string, or literal 'None' names (drug_name, disease_name)
  4.  Every CURIE ID exists in the KG source (filtered_graph_nodes_info.txt)
  5.  Every name matches the KG source name
  6.  No duplicate (drug_id, disease_id) rows in PREDICTION_SCORE_TABLE
  7.  Score columns are within [0, 1] range
  8.  NODE/EDGE_MAPPING_TABLE row counts match JSONL line counts
  9.  Sample node attributes fully preserved in DB (first 50 + last)
  10. Sample edge attributes fully preserved in DB (first 50 + last)

Exit code 0 = all checks pass; exit code 1 = at least one check failed.
"""

import argparse
import csv
import json
import os
import sqlite3
import subprocess
import sys

pathlist = os.getcwd().split(os.path.sep)
ROOTindex = pathlist.index("xDTD_training_pipeline")
ROOTPath = os.path.sep.join([*pathlist[:(ROOTindex + 1)]])
sys.path.append(os.path.join(ROOTPath, "scripts"))
import utils


def load_kg_names(graph_nodes_path):
    """Load id→name mapping from filtered_graph_nodes_info.txt."""
    names = {}
    with open(graph_nodes_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            names[row["id"]] = row["name"]
    return names


def run_checks(db_path, kg_names, logger):
    """Run all validation checks. Returns (n_pass, n_fail, details)."""
    conn = sqlite3.connect(db_path)
    results = []
    n_pass = 0
    n_fail = 0

    def check(name, passed, detail=""):
        nonlocal n_pass, n_fail
        if passed:
            n_pass += 1
            logger.info(f"  ✅ PASS: {name}")
        else:
            n_fail += 1
            logger.error(f"  ❌ FAIL: {name} — {detail}")
        results.append((name, passed, detail))

    # ── Check 1: Row counts ─────────────────────────────────────────────
    logger.info("=== Check 1: Row counts ===")
    for table in ["PREDICTION_SCORE_TABLE", "PATH_RESULT_TABLE"]:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        check(f"{table} row count > 0", count > 0, f"count={count}")

    # ── Check 2: No NULL or empty CURIE IDs ─────────────────────────────
    logger.info("=== Check 2: CURIE ID completeness ===")
    for table in ["PREDICTION_SCORE_TABLE", "PATH_RESULT_TABLE"]:
        for col in ["drug_id", "disease_id"]:
            null_count = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {col} IS NULL OR {col} = ''"
            ).fetchone()[0]
            check(
                f"{table}.{col} has no NULL/empty",
                null_count == 0,
                f"{null_count} NULL/empty values",
            )

    # ── Check 3: No NULL, empty, or 'None' string in name columns ──────
    logger.info("=== Check 3: Name completeness (no NULL/empty/'None') ===")
    for table in ["PREDICTION_SCORE_TABLE", "PATH_RESULT_TABLE"]:
        for col in ["drug_name", "disease_name"]:
            bad_count = conn.execute(
                f"SELECT COUNT(*) FROM {table} "
                f"WHERE {col} IS NULL OR {col} = '' OR {col} = 'None'"
            ).fetchone()[0]
            check(
                f"{table}.{col} has no NULL/empty/'None'",
                bad_count == 0,
                f"{bad_count} bad values",
            )

    # ── Check 4: All CURIEs exist in KG source ─────────────────────────
    logger.info("=== Check 4: CURIEs exist in KG ===")
    for table in ["PREDICTION_SCORE_TABLE", "PATH_RESULT_TABLE"]:
        for col in ["drug_id", "disease_id"]:
            curies = {
                r[0]
                for r in conn.execute(
                    f"SELECT DISTINCT {col} FROM {table}"
                ).fetchall()
            }
            missing = curies - set(kg_names.keys())
            check(
                f"{table}.{col} all in KG ({len(curies)} unique)",
                len(missing) == 0,
                f"{len(missing)} missing: {list(missing)[:5]}",
            )

    # ── Check 5: Names match KG source ──────────────────────────────────
    logger.info("=== Check 5: Names match KG source ===")
    for table in ["PREDICTION_SCORE_TABLE", "PATH_RESULT_TABLE"]:
        for id_col, name_col in [("drug_id", "drug_name"), ("disease_id", "disease_name")]:
            pairs = conn.execute(
                f"SELECT DISTINCT {id_col}, {name_col} FROM {table}"
            ).fetchall()
            mismatches = []
            for curie, name in pairs:
                expected = kg_names.get(curie)
                if expected is not None and name != expected:
                    mismatches.append((curie, name, expected))
            check(
                f"{table}.{name_col} matches KG ({len(pairs)} pairs)",
                len(mismatches) == 0,
                f"{len(mismatches)} mismatches: {mismatches[:3]}",
            )

    # ── Check 6: No duplicate (drug_id, disease_id) in score table ─────
    logger.info("=== Check 6: No duplicate drug-disease pairs in score table ===")
    dup_count = conn.execute(
        "SELECT COUNT(*) FROM ("
        "  SELECT drug_id, disease_id, COUNT(*) AS c"
        "  FROM PREDICTION_SCORE_TABLE"
        "  GROUP BY drug_id, disease_id"
        "  HAVING c > 1"
        ")"
    ).fetchone()[0]
    check("No duplicate (drug_id, disease_id) in PREDICTION_SCORE_TABLE",
          dup_count == 0, f"{dup_count} duplicated pairs")

    # ── Check 7: Score columns in [0, 1] ───────────────────────────────
    logger.info("=== Check 7: Score values in valid range [0, 1] ===")
    for col in ["tn_score", "tp_score", "unknown_score"]:
        bad = conn.execute(
            f"SELECT COUNT(*) FROM PREDICTION_SCORE_TABLE "
            # NULL < 0 is NULL, not true, so a NULL score would slip past a
            # bare range test; it has to be named explicitly.
            f"WHERE {col} IS NULL OR {col} < 0 OR {col} > 1"
        ).fetchone()[0]
        check(f"PREDICTION_SCORE_TABLE.{col} in [0,1]", bad == 0,
              f"{bad} out-of-range values")

    conn.close()
    return n_pass, n_fail, results


SAMPLE_SIZE = 50


def _sample_jsonl_evenly(filepath, n_lines, n_sample=SAMPLE_SIZE):
    """Parse n_sample rows spread evenly over the file, first and last included.

    Sampling only the head of the file would miss attribute loss confined to
    one region of the KG, so the indices are spaced across the whole file.
    Returns [] when the line count is unknown.
    """
    if n_lines <= 0:
        return []
    n_sample = min(n_sample, n_lines)
    if n_sample == 1:
        targets = [0]
    else:
        targets = [round(i * (n_lines - 1) / (n_sample - 1))
                   for i in range(n_sample)]
    wanted = set(targets)
    last = targets[-1]
    parsed = {}
    with open(filepath) as f:
        for i, line in enumerate(f):
            if i in wanted:
                line = line.strip()
                if line:
                    parsed[i] = json.loads(line)
            if i >= last:
                break
    return [parsed[i] for i in sorted(parsed)]


def run_jsonl_checks(db_path, nodes_jsonl, edges_jsonl, logger):
    """Check that all KG JSONL attributes are stored in the DB.

    Returns (n_pass, n_fail, details).
    """
    conn = sqlite3.connect(db_path)
    results = []
    n_pass = 0
    n_fail = 0

    def check(name, passed, detail=""):
        nonlocal n_pass, n_fail
        if passed:
            n_pass += 1
            logger.info(f"  ✅ PASS: {name}")
        else:
            n_fail += 1
            logger.error(f"  ❌ FAIL: {name} — {detail}")
        results.append((name, passed, detail))

    # ── Check 8: Row counts match JSONL ─────────────────────────────────
    logger.info("=== Check 8: Mapping table counts match JSONL source ===")
    line_counts = {}
    for table, jsonl_path, label in [
        ("NODE_MAPPING_TABLE", nodes_jsonl, "nodes.jsonl"),
        ("EDGE_MAPPING_TABLE", edges_jsonl, "edges.jsonl"),
    ]:
        db_count = conn.execute(
            f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        logger.info(f"  {table}: {db_count:,} rows in DB")

        logger.info(f"  Counting lines in {label} ...")
        wc = subprocess.run(
            ['wc', '-l', jsonl_path],
            capture_output=True, text=True, timeout=300,
        )
        jsonl_count = int(wc.stdout.split()[0])
        line_counts[label] = jsonl_count
        logger.info(f"  {label}: {jsonl_count:,} lines")

        diff = abs(db_count - jsonl_count)
        check(
            f"{table} count matches {label} "
            f"({db_count:,} vs {jsonl_count:,})",
            diff <= 1,
            f"off by {diff} — some rows may be missing or duplicated",
        )

    # ── Check 9: Node attributes preserved ──────────────────────────────
    logger.info("=== Check 9: Node attributes preserved in DB ===")
    NODE_CORE_KEYS = frozenset({'id', 'name', 'category'})

    sample_nodes = _sample_jsonl_evenly(
        nodes_jsonl, line_counts.get("nodes.jsonl", 0))
    logger.info(f"  sampling {len(sample_nodes)} nodes spread evenly "
                f"across nodes.jsonl")

    missing_nodes = 0
    missing_attrs = []
    value_mismatches = []

    for node in sample_nodes:
        row = conn.execute(
            "SELECT id, name, category, extra_attributes "
            "FROM NODE_MAPPING_TABLE WHERE id = ?",
            (node['id'],),
        ).fetchone()

        if row is None:
            missing_nodes += 1
            continue

        db_id, db_name, db_cat_json, db_extra_json = row

        if db_name != node.get('name'):
            value_mismatches.append(
                (node['id'], 'name', db_name, node.get('name')))

        if db_cat_json:
            db_cat = json.loads(db_cat_json)
            jsonl_cat = node.get('category', [])
            if sorted(db_cat) != sorted(jsonl_cat):
                value_mismatches.append(
                    (node['id'], 'category', db_cat, jsonl_cat))

        db_extra = json.loads(db_extra_json) if db_extra_json else {}
        for key in node:
            if key in NODE_CORE_KEYS:
                continue
            if key not in db_extra:
                missing_attrs.append((node['id'], key))
            elif db_extra[key] != node[key]:
                value_mismatches.append(
                    (node['id'], key, db_extra[key], node[key]))

    check(f"All {len(sample_nodes)} sampled nodes found in DB",
          missing_nodes == 0,
          f"{missing_nodes} nodes not found")

    check(f"All node attributes present in extra_attributes "
          f"({len(sample_nodes)} nodes spread across nodes.jsonl)",
          len(missing_attrs) == 0,
          f"{len(missing_attrs)} missing: {missing_attrs[:5]}")

    check(f"Node attribute values match JSONL source",
          len(value_mismatches) == 0,
          f"{len(value_mismatches)} mismatches: "
          f"{[(m[0], m[1]) for m in value_mismatches[:5]]}")

    # ── Check 10: Edge attributes preserved ─────────────────────────────
    logger.info("=== Check 10: Edge attributes preserved in DB ===")
    EDGE_CORE_KEYS = frozenset(
        {'subject', 'predicate', 'object', 'id', 'category'})

    sample_edges = _sample_jsonl_evenly(
        edges_jsonl, line_counts.get("edges.jsonl", 0))
    logger.info(f"  sampling {len(sample_edges)} edges spread evenly "
                f"across edges.jsonl")

    missing_edges = 0
    missing_attrs = []
    value_mismatches = []

    for edge in sample_edges:
        rows = conn.execute(
            "SELECT subject, predicate, object, id, category, "
            "extra_attributes FROM EDGE_MAPPING_TABLE "
            "WHERE subject = ? AND predicate = ? AND object = ?",
            (edge['subject'], edge['predicate'], edge['object']),
        ).fetchall()

        edge_id = edge.get('id')
        matching = [r for r in rows if r[3] == edge_id]
        if not matching:
            missing_edges += 1
            continue

        row = matching[0]
        _, _, _, _, db_cat_json, db_extra_json = row

        if db_cat_json:
            db_cat = json.loads(db_cat_json)
            jsonl_cat = edge.get('category', [])
            if sorted(db_cat) != sorted(jsonl_cat):
                value_mismatches.append(
                    (edge_id, 'category', db_cat, jsonl_cat))

        db_extra = json.loads(db_extra_json) if db_extra_json else {}
        for key in edge:
            if key in EDGE_CORE_KEYS:
                continue
            if key not in db_extra:
                missing_attrs.append((edge_id, key))
            elif db_extra[key] != edge[key]:
                value_mismatches.append(
                    (edge_id, key, db_extra[key], edge[key]))

    check(f"All {len(sample_edges)} sampled edges found in DB",
          missing_edges == 0,
          f"{missing_edges} edges not found")

    check(f"All edge attributes present in extra_attributes "
          f"({len(sample_edges)} edges spread across edges.jsonl)",
          len(missing_attrs) == 0,
          f"{len(missing_attrs)} missing: {missing_attrs[:5]}")

    check(f"Edge attribute values match JSONL source",
          len(value_mismatches) == 0,
          f"{len(value_mismatches)} mismatches: "
          f"{[(m[0], m[1]) for m in value_mismatches[:5]]}")

    conn.close()
    return n_pass, n_fail, results


def main():
    parser = argparse.ArgumentParser(
        description="Validate the ExplainableDTD database for data quality",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--database", type=str, required=True,
                        help="Path to the SQLite database file")
    parser.add_argument("--graph_nodes", type=str, default=None,
                        help="Path to filtered_graph_nodes_info.txt "
                             "(default: data/filtered_graph_nodes_info.txt)")
    parser.add_argument("--nodes_jsonl", type=str, default=None,
                        help="Path to nodes.jsonl for attribute "
                             "completeness check")
    parser.add_argument("--edges_jsonl", type=str, default=None,
                        help="Path to edges.jsonl for attribute "
                             "completeness check")
    parser.add_argument("--log_dir", type=str,
                        default=os.path.join(ROOTPath, "log_folder"))
    parser.add_argument("--log_name", type=str,
                        default="validate_database.log")
    args = parser.parse_args()

    logger = utils.get_logger(os.path.join(args.log_dir, args.log_name))

    if args.graph_nodes is None:
        args.graph_nodes = os.path.join(ROOTPath, "data",
                                        "filtered_graph_nodes_info.txt")

    if not os.path.exists(args.database):
        logger.error(f"Database not found: {args.database}")
        sys.exit(1)
    if not os.path.exists(args.graph_nodes):
        logger.error(f"KG nodes file not found: {args.graph_nodes}")
        sys.exit(1)

    logger.info(f"Validating database: {args.database}")
    logger.info(f"KG nodes source:     {args.graph_nodes}")

    kg_names = load_kg_names(args.graph_nodes)
    logger.info(f"Loaded {len(kg_names)} KG node names")

    n_pass, n_fail, results = run_checks(args.database, kg_names, logger)

    # JSONL attribute completeness checks (optional)
    if args.nodes_jsonl and args.edges_jsonl:
        for path, label in [(args.nodes_jsonl, "nodes_jsonl"),
                            (args.edges_jsonl, "edges_jsonl")]:
            if not os.path.exists(path):
                logger.error(f"{label} not found: {path}")
                sys.exit(1)

        jp, jf, jr = run_jsonl_checks(
            args.database, args.nodes_jsonl, args.edges_jsonl, logger)
        n_pass += jp
        n_fail += jf
        results.extend(jr)
    else:
        logger.info("Skipping JSONL attribute checks "
                     "(--nodes_jsonl / --edges_jsonl not provided)")

    logger.info("=" * 60)
    logger.info(f"VALIDATION SUMMARY: {n_pass} passed, {n_fail} failed")
    if n_fail > 0:
        logger.error("DATABASE VALIDATION FAILED")
        for name, passed, detail in results:
            if not passed:
                logger.error(f"  FAILED: {name} — {detail}")
        sys.exit(1)
    else:
        logger.info("ALL CHECKS PASSED ✅")


if __name__ == "__main__":
    main()
