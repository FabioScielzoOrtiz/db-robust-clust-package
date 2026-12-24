"""Create the two environments and repeat the whole benchmark.

Usage: python run_all.py [--jobs N] [--output folder]
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGES = {
    "old": ("robust_mixed_dist-0.2.0", "db_robust_clust-0.1.16"),
    "new": ("robust_mixed_dist-0.2.1", "db_robust_clust-0.1.17"),
}
SEEDS = (1, 2, 3, 4, 5)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
         "RAYON_NUM_THREADS", "POLARS_MAX_THREADS")
ENV = {**os.environ, **dict.fromkeys(THREAD_VARS, "1"), "PYTHONUTF8": "1"}  # one thread per fit


def python_of(version):
    base = ROOT / f"env_{version}"
    return base / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(*command):
    r = subprocess.run([str(x) for x in command], cwd=ROOT, env=ENV, capture_output=True, encoding="utf-8")
    if r.returncode:
        raise SystemExit(f"Failed: {command}:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def create_env(version):
    py = python_of(version)
    if not py.exists():
        run(sys.executable, "-m", "venv", ROOT / f"env_{version}")
    run(py, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", "requirements.txt")
    wheels = [ROOT / "packages" / f"{p}-py3-none-any.whl" for p in PACKAGES[version]]
    # --no-deps: scikit-learn-extra is a declared dependency, but this benchmark does not use it
    run(py, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", "--force-reinstall", *wheels)
    # local wheels are listed by name and version, without their path
    return [f"{d['name']}=={d['version']}" for d in json.loads(run(py, "-m", "pip", "list", "--format=json", "--disable-pip-version-check"))]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=1, help="seeds timed at once (1 = cleanest timings)")
    a.add_argument("--output", default="results/new_run")
    a = a.parse_args()
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Use Python 3.11: the pinned versions were checked with it.")
    output = ROOT / a.output
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} already has results; choose another folder with --output.")
    output.mkdir(parents=True, exist_ok=True)

    print("1/4 Creating the environments", flush=True)
    with ThreadPoolExecutor(2) as ex:
        installed = dict(zip(PACKAGES, ex.map(create_env, PACKAGES)))
    info = dict(date=time.strftime("%Y-%m-%d %H:%M"), system=platform.platform(), processor=platform.processor(),
                cores=os.cpu_count(), python=platform.python_version(), threads_per_fit=1,
                seeds_at_once=a.jobs, packages=installed)
    (output / "environment.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    print("2/4 Checking that both versions give the same results", flush=True)
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda v: run(python_of(v), "1_equivalence_fit.py", output / f"equivalence_{v}.pkl"), PACKAGES))
    print(run(python_of("new"), "2_equivalence_compare.py", output / "equivalence_old.pkl",
                   output / "equivalence_new.pkl", output / "equivalence.csv"), flush=True)

    print("3/4 Timing", flush=True)

    def run_seed(s):  # both versions back to back, in alternating order, so that they share conditions
        return "".join(run(python_of(v), "3_timing.py", v, s) for v in list(PACKAGES)[::1 if s % 2 else -1])

    with ThreadPoolExecutor(a.jobs) as ex:
        lines = list(ex.map(run_seed, SEEDS))
    (output / "timings.jsonl").write_text("".join(lines), encoding="utf-8")

    print("4/4 Summary", flush=True)
    print(run(python_of("new"), "4_timing_summary.py", output / "timings.jsonl", output / "summary.csv"))
    print("Results in", output)


if __name__ == "__main__":
    main()
