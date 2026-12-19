"""Coordinator: routes diseases to GPU or CPU workers based on complexity.

Reads disease_complexity.tsv to determine which diseases are heavy (many
candidate drugs) and routes them to GPU workers. Lighter diseases go to the
CPU pool.

Both GPU and CPU workers write to the same results directory and share
completed.txt, so whichever finishes first wins. They also share one KG cache,
which is built before any worker starts.

Exits non-zero if any disease is still unprocessed at the end. Running it again
processes only those diseases.
"""
import argparse, os, sys, subprocess, signal, time, logging

sys.path.insert(0, os.path.dirname(__file__))

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s  [%(levelname)s]  %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger('coordinator')


def load_completed(completed_file):
    if not os.path.exists(completed_file):
        return set()
    with open(completed_file) as f:
        return {line.strip() for line in f if line.strip()}


def load_done(out_dir, n_drugs):
    """Diseases with a result: listed in completed.txt, or with a prediction file.

    Same rule as run_xDTD_pool.py.
    """
    done = load_completed(os.path.join(out_dir, 'completed.txt'))
    pred_dir = os.path.join(out_dir, 'prediction_scores')
    prefix, suffix = f'top{n_drugs}drugs_', '.txt'
    if os.path.isdir(pred_dir):
        done |= {f[len(prefix):-len(suffix)] for f in os.listdir(pred_dir)
                 if f.startswith(prefix) and f.endswith(suffix)}
    return done


def load_complexity(complexity_file):
    """Returns dict: disease_id -> candidate_drug_count."""
    result = {}
    with open(complexity_file) as f:
        for line in f:
            if line.startswith('disease_id'):
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                result[parts[0]] = int(parts[1])
    return result


def load_all_diseases(disease_dir):
    diseases = set()
    for fname in sorted(os.listdir(disease_dir)):
        if not (fname.startswith('disease_set') and fname.endswith('.txt')):
            continue
        with open(os.path.join(disease_dir, fname)) as f:
            for line in f:
                parts = line.strip().split('\t')
                if parts[0] == 'id' or not parts[0]:
                    continue
                diseases.add(parts[0])
    return sorted(diseases)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--disease_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--data_path', required=True)
    p.add_argument('--model_path', required=True)
    p.add_argument('--complexity_file', required=True)
    p.add_argument('--N_drugs', type=int, default=150)
    p.add_argument('--N_paths', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=2000)
    p.add_argument('--max_path', type=int, default=3)
    p.add_argument('--bandwidth', type=int, default=3000)
    p.add_argument('--bucket_interval', type=int, default=50)
    p.add_argument('--state_history', type=int, default=2)
    p.add_argument('--threshold', type=float, default=0.3)
    p.add_argument('--cpu_workers', type=int, default=92)
    p.add_argument('--gpu_threshold', type=int, default=3000)
    p.add_argument('--gpu_ids', type=int, nargs='+', default=[0])
    p.add_argument('--gpu_batch_size', type=int, default=2000)
    p.add_argument('--log_name', default='step19_coordinator.log')
    args = p.parse_args()

    completed_file = os.path.join(args.out_dir, 'completed.txt')
    completed = load_done(args.out_dir, args.N_drugs)
    complexity = load_complexity(args.complexity_file)
    all_diseases = load_all_diseases(args.disease_dir)

    remaining = [d for d in all_diseases if d not in completed]
    gpu_diseases = [d for d in remaining
                    if complexity.get(d, 0) >= args.gpu_threshold]
    cpu_diseases = [d for d in remaining
                    if complexity.get(d, 0) < args.gpu_threshold]

    logger.info(f"Total diseases: {len(all_diseases)}")
    logger.info(f"Already completed: {len(completed)}")
    logger.info(f"Remaining: {len(remaining)}")
    logger.info(f"  GPU queue (>={args.gpu_threshold} candidates): {len(gpu_diseases)}")
    logger.info(f"  CPU queue (<{args.gpu_threshold} candidates): {len(cpu_diseases)}")

    if not remaining:
        logger.info("All diseases already completed!")
        return

    # Build the KG cache first: GPU workers read it as soon as they start
    logger.info("Building the KG cache if needed...")
    cache_log = os.path.join(args.out_dir, 'kg_cache_build.log')
    with open(cache_log, 'w') as log:
        ret = subprocess.call([
            'python', 'scripts/run_xDTD_pool.py', '--build_cache_only',
            '--disease_dir', args.disease_dir,
            '--out_dir', args.out_dir,
            '--data_path', args.data_path,
            '--model_path', args.model_path,
            '--log_name', args.log_name,
        ], stdout=log, stderr=subprocess.STDOUT)
    if ret != 0:
        logger.error(f"Building the KG cache failed (exit={ret}). See {cache_log}")
        sys.exit(1)

    processes = []
    failed_workers = []

    # Launch GPU workers with a shared dynamic queue
    if gpu_diseases:
        queue_file = os.path.join(args.out_dir, 'gpu_queue.txt')
        with open(queue_file, 'w') as f:
            f.write('\n'.join(gpu_diseases) + '\n')
        logger.info(f"Wrote {len(gpu_diseases)} diseases to GPU queue: {queue_file}")

        cache_dir = os.path.join(args.out_dir, '.kg_cache')
        for gpu_id in args.gpu_ids:
            log_file = os.path.join(args.out_dir, f'gpu{gpu_id}_coordinator.log')
            cmd = [
                'env', f'CUDA_VISIBLE_DEVICES={gpu_id}',
                'python', 'scripts/gpu_rescue.py',
                '--gpu', '0',
                '--queue_file', queue_file,
                '--out_dir', args.out_dir,
                '--cache_dir', cache_dir,
                '--data_path', args.data_path,
                '--model_path', args.model_path,
                '--N_drugs', str(args.N_drugs),
                '--N_paths', str(args.N_paths),
                '--threshold', str(args.threshold),
            ]
            logger.info(f"Launching GPU {gpu_id} (dynamic queue mode)")
            proc = subprocess.Popen(
                cmd,
                stdout=open(log_file, 'w'),
                stderr=subprocess.STDOUT,
            )
            processes.append(('GPU', gpu_id, proc))

    # Launch CPU pool (handles all remaining diseases, skips completed)
    if cpu_diseases:
        cpu_log = os.path.join(args.out_dir, args.log_name)
        cmd = [
            'python', 'scripts/run_xDTD_pool.py',
            '--disease_dir', args.disease_dir,
            '--out_dir', args.out_dir,
            '--data_path', args.data_path,
            '--model_path', args.model_path,
            '--N_drugs', str(args.N_drugs),
            '--N_paths', str(args.N_paths),
            '--batch_size', str(args.batch_size),
            '--max_path', str(args.max_path),
            '--bandwidth', str(args.bandwidth),
            '--bucket_interval', str(args.bucket_interval),
            '--state_history', str(args.state_history),
            '--threshold', str(args.threshold),
            '--workers', str(args.cpu_workers),
            '--log_name', args.log_name,
        ]
        logger.info(f"Launching CPU pool: {args.cpu_workers} workers, "
                     f"{len(cpu_diseases)} diseases (+ {len(gpu_diseases)} "
                     f"will be skipped via completed.txt)")
        proc = subprocess.Popen(
            cmd,
            stdout=open(cpu_log + '.stdout', 'w'),
            stderr=subprocess.STDOUT,
        )
        processes.append(('CPU', 0, proc))

    # Monitor until all finish
    logger.info(f"Monitoring {len(processes)} processes...")
    try:
        while processes:
            for label, gpu_id, proc in list(processes):
                ret = proc.poll()
                if ret is not None:
                    status = 'OK' if ret == 0 else f'FAILED (exit={ret})'
                    if ret != 0:
                        failed_workers.append(f"{label} {gpu_id}")
                    logger.info(f"{label} {gpu_id}: finished — {status}")
                    processes.remove((label, gpu_id, proc))
            if processes:
                n_completed = len(load_completed(completed_file))
                logger.info(f"  {n_completed} diseases completed so far, "
                            f"{len(processes)} processes running")
                time.sleep(60)
    except KeyboardInterrupt:
        logger.info("Interrupted — sending SIGTERM to all processes")
        for _, _, proc in processes:
            proc.send_signal(signal.SIGTERM)
        for _, _, proc in processes:
            proc.wait(timeout=30)

    # Judge success by the results, not by worker exit codes: the CPU pool also
    # covers the GPU diseases, so a failed GPU worker may have lost nothing
    done = load_done(args.out_dir, args.N_drugs)
    missing = [d for d in all_diseases if d not in done]
    logger.info(f"All processes finished. {len(all_diseases) - len(missing)} of "
                f"{len(all_diseases)} diseases completed.")
    if failed_workers:
        logger.warning(f"Failed workers: {', '.join(failed_workers)}. See "
                       f"gpu*_coordinator.log and {args.log_name}.stdout in "
                       f"{args.out_dir}")

    missing_file = os.path.join(args.out_dir, 'incomplete_diseases.txt')
    if missing:
        with open(missing_file, 'w') as f:
            f.write('\n'.join(missing) + '\n')
        logger.error(f"{len(missing)} diseases have no result, listed in "
                     f"{missing_file}. Run this step again to process them.")
        sys.exit(1)
    if os.path.exists(missing_file):
        os.remove(missing_file)


if __name__ == '__main__':
    main()
