"""Simple job queue: run one worker per GPU, each takes the next unclaimed line of the jobs file.

usage: python src/run_queue.py JOBS_FILE GPU_ID
Each line holds the arguments for src/train_lora.py.
"""
import fcntl
import os
import shlex
import subprocess
import sys

jobs_file, gpu = sys.argv[1], sys.argv[2]
claimed_file = jobs_file + ".claimed"
os.makedirs("logs", exist_ok=True)


def claim():
    with open(claimed_file, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        done = {int(x) for x in f.read().split()}
        jobs = [l.strip() for l in open(jobs_file)]
        for i, j in enumerate(jobs):
            if j and not j.startswith("#") and i not in done:
                f.write(f"{i}\n")
                f.flush()
                return i, j
    return None, None


while True:
    i, job = claim()
    if job is None:
        break
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    base = os.path.splitext(os.path.basename(jobs_file))[0]
    with open(f"logs/{base}_{i:03d}.log", "w") as log:
        log.write(f"# gpu={gpu} job={job}\n")
        log.flush()
        rc = subprocess.call([sys.executable, "-I", "src/train_lora.py"] + shlex.split(job),
                             stdout=log, stderr=subprocess.STDOUT, env=env)
    print(f"gpu{gpu} job {i} rc={rc}: {job}", flush=True)
