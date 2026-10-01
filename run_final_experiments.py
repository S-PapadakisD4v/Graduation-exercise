"""Run the existing experiments with frozen inputs, then build thesis artifacts."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import psutil

from run_experiments import write_json
from src.config import load_config
from src.data_loader import load_documents, load_queries
from src.embeddings import model_spec
from src.preprocessing import chunk_documents, clean_text
from src.rag import validate_rag_item

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def processor_name():
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or "not measured"


def check_inputs(setup):
    for relative, expected in setup["input_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Frozen input changed: {relative}. Review the experimental setup before rerunning.")
    config = load_config(ROOT / "config.json")
    docs = load_documents(config.dataset_path)
    ids = {doc["id"] for doc in docs}
    queries = load_queries(config.queries_path, ids)
    if len(queries) != setup["question_count"]:
        raise ValueError("Unexpected question count.")
    normalized = [clean_text(item["query"]).casefold() for item in queries]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Duplicate question texts.")
    for item in queries:
        validate_rag_item(item, ids)
    if not set(setup["manual_question_ids"]) <= {item["id"] for item in queries}:
        raise ValueError("Unknown manual evaluation question IDs.")
    for alias in setup["models"]:
        if model_spec(config, alias) != setup["embedding_models"][alias]:
            raise ValueError(f"Frozen model specification changed: {alias}.")
    return docs, queries, chunk_documents(docs, config.chunk_size_words, config.chunk_overlap_words)


def execute(script, arguments, log_path, environment):
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, str(ROOT / script), *arguments],
                                   cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise RuntimeError(f"{script} failed; see {log_path}.")
        except BaseException:
            process.terminate()
            process.wait()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", type=Path, help="Rebuild artifacts from an existing raw run, without inference")
    args = parser.parse_args()
    run_dir = None
    metadata = None
    try:
        if args.report_only:
            run_dir = args.report_only.resolve()
            metadata = json.loads((run_dir / "setup.json").read_text(encoding="utf-8"))
        else:
            setup = json.loads((ROOT / "final_experiment.json").read_text(encoding="utf-8"))
            docs, queries, chunks = check_inputs(setup)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            run_dir = ROOT / "results" / "raw" / stamp
            run_dir.mkdir(parents=True, exist_ok=False)
            snapshot = run_dir / "inputs"
            snapshot.mkdir()
            for relative in setup["input_sha256"]:
                destination = snapshot / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, destination)
            code_files = [ROOT / name for name in ("run_experiments.py", "run_rag_experiments.py")]
            code_files.extend(sorted((ROOT / "src").glob("*.py")))
            # Preserve the exact experiment implementation, including future reporting changes.
            for path in [*code_files, ROOT / "run_final_experiments.py", ROOT / "final_experiment.json"]:
                destination = snapshot / path.relative_to(ROOT)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
            metadata = {
                "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "setup": setup, "document_count": len(docs), "chunk_count": len(chunks),
                "question_ids": [item["id"] for item in queries],
                "core_code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in code_files},
                "hardware": {"cpu": processor_name(), "logical_cpu_count": os.cpu_count(),
                             "ram_gib": psutil.virtual_memory().total / 1024**3,
                             "python": platform.python_version(), "platform": platform.platform(),
                             "device_used": "cpu", "gpu": "not used; not measured"},
            }
            write_json(run_dir / "setup.json", metadata)
            environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "42"}
            print(f"Raw run: {run_dir}", flush=True)
            execute("run_experiments.py", ["--models", *setup["models"], "--metrics", *setup["retrieval_metrics"],
                    "--top-k", "5", "--output-dir", str(run_dir / "retrieval")], run_dir / "retrieval.log", environment)
            execute("run_rag_experiments.py", ["--models", *setup["models"], "--metrics", setup["rag_metric"],
                    "--top-k", "3", "--output-dir", str(run_dir / "rag")], run_dir / "rag.log", environment)
            check_inputs(setup)
            for relative, expected in metadata["core_code_sha256"].items():
                if digest(ROOT / relative) != expected:
                    raise ValueError(f"Experiment code changed during execution: {relative}.")
        from src.final_reporting import build_report
        checks = build_report(run_dir, ROOT / "results")
        metadata["status"] = "completed_with_errors" if checks["rag_failures"] else "completed"
        timestamp_key = "report_generated_at_utc" if args.report_only else "completed_at_utc"
        metadata[timestamp_key] = datetime.now(timezone.utc).isoformat()
        write_json(run_dir / "setup.json", metadata)
        print(f"Final report: {ROOT / 'results' / 'experiment_report.md'}", flush=True)
        return 0
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        if metadata is not None and run_dir is not None:
            metadata.update(status="failed", error=str(error))
            write_json(run_dir / "setup.json", metadata)
        print(f"Final experiment error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if metadata is not None and run_dir is not None:
            metadata["status"] = "interrupted"
            write_json(run_dir / "setup.json", metadata)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
