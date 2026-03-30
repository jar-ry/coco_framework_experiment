from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.config_loader import load_config
from utils.connection import get_session, configure_session


STEP_MAP = {
    "setup": ("01 Setup Infrastructure", "pipelines.01_setup_infrastructure"),
    "features": ("02 Feature Engineering", "pipelines.02_feature_engineering"),
    "train": ("03 Training Job (ML Jobs)", None),
    "promote": ("04 Model Promotion", "pipelines.04_model_promotion"),
    "infer": ("05 Batch Inference", "pipelines.05_batch_inference"),
    "explain": ("06 Explainability", "pipelines.06_explainability"),
    "monitor": ("07 Prediction Drift Monitoring", "pipelines.07_monitoring"),
}

ALL_STEPS = ["setup", "features", "train", "promote", "infer", "explain", "monitor"]


def run_training_job(session, cfg):
    from snowflake.ml.jobs import submit_directory

    db = cfg["snowflake"]["database"]
    model_schema = cfg["schemas"]["models"]
    cp = cfg["snowflake"]["compute_pool"]
    stage = f"{db}.{model_schema}.MODEL_ARTIFACTS"

    job_dir = str(Path(__file__).resolve().parent / "pipelines" / "03_training_job")

    session.sql(f"USE SCHEMA {db}.{model_schema}").collect()

    print(f"  Submitting training job to compute pool {cp} ...")
    print(f"  Directory: {job_dir}")
    print(f"  Stage: {stage}")

    job = submit_directory(
        directory=job_dir,
        entrypoint="train.py",
        stage_name=stage,
        compute_pool=cp,
        session=session,
    )
    print(f"  Job submitted: {job.id}")
    print(f"  Status: {job.status}")
    print("  Waiting for job to complete ...")

    job.wait()
    print(f"  Final status: {job.status}")

    if job.status == "DONE":
        print("\n  --- Job Logs ---")
        print(job.get_logs())
        return True
    else:
        print("\n  --- Job Logs (FAILED) ---")
        print(job.get_logs())
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Customer Monthly Value ML Pipeline Orchestrator"
    )
    parser.add_argument(
        "--step",
        type=str,
        default="all",
        help="Pipeline step(s) to run. Comma-separated or 'all'. "
             "Options: setup, features, train, promote, infer, explain, monitor",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to project_config.yaml (default: config/project_config.yaml)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    session = get_session()
    session = configure_session(session, cfg)

    if args.step == "all":
        steps = ALL_STEPS
    else:
        steps = [s.strip() for s in args.step.split(",")]

    for step in steps:
        if step not in STEP_MAP:
            print(f"Unknown step: {step}. Valid: {', '.join(STEP_MAP.keys())}")
            sys.exit(1)

    print("=" * 60)
    print("Customer Monthly Value Regression Pipeline (V2)")
    print(f"Steps: {', '.join(steps)}")
    print("=" * 60)

    results = {}
    for step in steps:
        label, module_path = STEP_MAP[step]
        print(f"\n{'='*60}")
        print(f"STEP: {label}")
        print(f"{'='*60}")
        start = time.time()

        try:
            if step == "train":
                success = run_training_job(session, cfg)
            else:
                import importlib
                mod = importlib.import_module(module_path)
                success = mod.run(session=session, cfg=cfg)
            elapsed = time.time() - start
            results[step] = ("PASS" if success else "FAIL", elapsed)
            print(f"\n  Result: {'PASS' if success else 'FAIL'} ({elapsed:.1f}s)")
        except Exception as e:
            elapsed = time.time() - start
            results[step] = ("ERROR", elapsed)
            print(f"\n  ERROR: {e}")
            print(f"  Elapsed: {elapsed:.1f}s")
            sys.exit(1)

    print(f"\n{'='*60}")
    print("PIPELINE SUMMARY")
    print(f"{'='*60}")
    for step in steps:
        label = STEP_MAP[step][0]
        status, elapsed = results[step]
        print(f"  {label:<40s} {status:>6s} ({elapsed:.1f}s)")
    print(f"{'='*60}")

    if any(s != "PASS" for s, _ in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
