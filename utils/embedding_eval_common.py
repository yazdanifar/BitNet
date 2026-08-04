#!/usr/bin/env python3
"""Shared helpers for BitNet / Harrier embedding MTEB reproduction."""

from __future__ import annotations

import json
import hashlib
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS_PATH = REPO_ROOT / "assets" / "mteb_v2_eval_prompts.json"

# Canonical teacher/student pairs matching the public model cards.
MODEL_PAIRS: Dict[str, Dict[str, str]] = {
    "0.6b": {
        "teacher_hf": "microsoft/harrier-oss-v1-0.6b",
        "student_hf": "microsoft/bitnet-embedding-0.6b",
        "teacher_role": "teacher",
        "student_role": "student",
        "size": "0.6b",
        "arch": "qwen3",
    },
    "270m": {
        "teacher_hf": "microsoft/harrier-oss-v1-270m",
        "student_hf": "microsoft/bitnet-embedding-270m",
        "teacher_role": "teacher",
        "student_role": "student",
        "size": "270m",
        "arch": "gemma3",
    },
}

# Published MTEB suite used for the main teacher/student quality comparison.
DEFAULT_BENCHMARK = "MTEB(Multilingual, v2)"

# Smoke-test subset for --quick (docs/bitnet-embeddings-i2s-guide.md §3.4).
# Prefer current MTEB *.v2 task IDs where they supersede older names; full-suite
# runs still use get_benchmark("MTEB(Multilingual, v2)") task IDs as published.
QUICK_TASKS: Tuple[str, ...] = (
    "BornholmBitextMining",
    "FinancialPhrasebankClassification.v2",
    "KorHateSpeechMLClassification",
    "KorSarcasmClassification.v2",
    "PoemSentimentClassification.v2",
    "SICK-R",
    "STS17",
    "STSBenchmark.v2",
)

# Category means from docs/bitembed/extra/multilingual_mmteb.tex (Multilingual MMTEB).
PUBLISHED_REFERENCE: Dict[str, Dict[str, Dict[str, float]]] = {
    "MTEB(Multilingual, v2)": {
        "microsoft/harrier-oss-v1-0.6b": {
            "BitextMining": 82.85,
            "Classification": 73.88,
            "Clustering": 54.00,
            "PairClassification": 82.07,
            "Reranking": 63.16,
            "Retrieval": 70.15,
            "STS": 77.09,
            "mean": 69.00,
        },
        "microsoft/bitnet-embedding-0.6b": {
            "BitextMining": 81.47,
            "Classification": 72.65,
            "Clustering": 53.06,
            "PairClassification": 80.47,
            "Reranking": 62.12,
            "Retrieval": 68.33,
            "STS": 74.97,
            "mean": 67.49,
        },
        "microsoft/harrier-oss-v1-270m": {
            "BitextMining": 81.54,
            "Classification": 71.84,
            "Clustering": 52.51,
            "PairClassification": 80.12,
            "Reranking": 61.90,
            "Retrieval": 66.38,
            "STS": 75.35,
            "mean": 66.55,
        },
        "microsoft/bitnet-embedding-270m": {
            "BitextMining": 80.47,
            "Classification": 71.09,
            "Clustering": 52.37,
            "PairClassification": 79.72,
            "Reranking": 60.50,
            "Retrieval": 66.71,
            "STS": 74.35,
            "mean": 66.26,
        },
    },
}


@dataclass
class EncodeStats:
    """Accumulated encode accounting for one evaluation run or task."""

    n_texts: int = 0
    n_tokens: int = 0
    encode_seconds: float = 0.0
    n_encode_calls: int = 0
    warm_up_done: bool = False

    def record(self, n_texts: int, n_tokens: int, seconds: float) -> None:
        self.n_texts += int(n_texts)
        self.n_tokens += int(n_tokens)
        self.encode_seconds += float(seconds)
        self.n_encode_calls += 1

    @property
    def texts_per_sec(self) -> Optional[float]:
        if self.encode_seconds <= 0:
            return None
        return self.n_texts / self.encode_seconds

    @property
    def tokens_per_sec(self) -> Optional[float]:
        if self.encode_seconds <= 0:
            return None
        return self.n_tokens / self.encode_seconds

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_texts": self.n_texts,
            "n_tokens": self.n_tokens,
            "encode_seconds": round(self.encode_seconds, 6),
            "n_encode_calls": self.n_encode_calls,
            "texts_per_sec": None if self.texts_per_sec is None else round(self.texts_per_sec, 4),
            "tokens_per_sec": None if self.tokens_per_sec is None else round(self.tokens_per_sec, 4),
        }


def package_versions(packages: Sequence[str]) -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for name in packages:
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[name] = None
    return versions


def git_commit(repo_root: Path = REPO_ROOT) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def file_sha256(path: Path | str) -> Optional[str]:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version,
        "cpu_count_logical": os.cpu_count(),
    }
    if hasattr(os, "sched_getaffinity"):
        try:
            info["cpu_affinity"] = sorted(os.sched_getaffinity(0))
        except OSError:
            pass
    try:
        import psutil

        info["cpu_count_physical"] = psutil.cpu_count(logical=False)
        info["ram_total_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
    return info


def memory_snapshot(device: Optional[str] = None) -> Dict[str, Any]:
    snap: Dict[str, Any] = {}
    try:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        divisor = 1024 if sys.platform.startswith("linux") else 1024**2
        snap["process_peak_rss_mb"] = round(peak_rss / divisor, 2)
    except Exception:
        pass
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        snap["rss_mb"] = round(proc.memory_info().rss / (1024**2), 2)
        snap["system_used_pct"] = psutil.virtual_memory().percent
    except Exception:
        pass
    try:
        import torch

        if device and str(device).startswith("cuda") and torch.cuda.is_available():
            idx = 0
            if ":" in str(device):
                idx = int(str(device).split(":")[1])
            snap["cuda_allocated_mb"] = round(torch.cuda.memory_allocated(idx) / (1024**2), 2)
            snap["cuda_max_allocated_mb"] = round(
                torch.cuda.max_memory_allocated(idx) / (1024**2), 2
            )
    except Exception:
        pass
    return snap


def build_run_manifest(
    *,
    role: str,
    model_id: str,
    backend: str,
    benchmark: str,
    device: str,
    batch_size: int,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "created_unix": time.time(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "role": role,
        "model_id": model_id,
        "backend": backend,
        "benchmark": benchmark,
        "device": device,
        "batch_size": batch_size,
        "repo_commit": git_commit(),
        "packages": package_versions(
            [
                "mteb",
                "sentence_transformers",
                "transformers",
                "torch",
                "numpy",
                "pandas",
                "datasets",
                "huggingface_hub",
            ]
        ),
        "hardware": cpu_info(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "torch_num_threads": None,
    }
    try:
        import torch

        manifest["torch_num_threads"] = torch.get_num_threads()
        manifest["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            manifest["cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    if extra:
        manifest.update(dict(extra))
    return manifest


def load_task_prompts(path: Path | str = DEFAULT_PROMPTS_PATH) -> Dict[str, str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Task prompt file not found: {path}. Expected assets/mteb_v2_eval_prompts.json "
            "from the BitNet / Harrier model cards."
        )
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Prompt file must be a JSON object: {path}")
    return {str(k): str(v) for k, v in data.items()}


def resolve_task_instruction(prompts: Mapping[str, str], task_name: Optional[str]) -> Optional[str]:
    if not task_name:
        return None
    candidates = [
        task_name,
        f"{task_name}-query",
        task_name.replace(".v2", ""),
        f"{task_name.replace('.v2', '')}-query",
    ]
    for key in candidates:
        if key in prompts:
            return prompts[key]
    # Soft fallback: case-insensitive match
    lower = {k.lower(): v for k, v in prompts.items()}
    for key in candidates:
        if key.lower() in lower:
            return lower[key.lower()]
    return None


def format_instruct_query(instruction: str, text: str) -> str:
    """Qwen3 / Harrier / BitNet query formatting."""
    instruction = instruction.strip()
    # Keep a space after 'Query:' to match Harrier sentence-transformers configs.
    return f"Instruct: {instruction}\nQuery: {text}"


def should_apply_query_instruction(
    *,
    prompt_type: Any = None,
    prompt_name: Optional[str] = None,
    is_query: Optional[bool] = None,
) -> bool:
    """Decide whether an encode call is query-side (instruction) vs document-side (raw)."""
    if is_query is not None:
        return bool(is_query)
    # mteb may pass PromptType enums or strings.
    pt = getattr(prompt_type, "value", prompt_type)
    if pt is not None:
        s = str(pt).lower()
        if "document" in s or "passage" in s or "corpus" in s:
            return False
        if "query" in s:
            return True
    if prompt_name:
        name = prompt_name.lower()
        if name in {"document", "passage", "corpus"} or name.endswith("-document"):
            return False
        if name == "query" or name.endswith("-query"):
            return True
    # Unknown inputs must not be assumed to be queries: doing so can silently
    # instruction-prefix retrieval corpora. Current MTEB passes prompt metadata.
    return False


def apply_prompts_to_texts(
    texts: Sequence[str],
    *,
    prompts: Mapping[str, str],
    task_name: Optional[str] = None,
    prompt_type: Any = None,
    prompt_name: Optional[str] = None,
    instruction_override: Optional[str] = None,
    is_query: Optional[bool] = None,
) -> List[str]:
    if should_apply_query_instruction(
        prompt_type=prompt_type, prompt_name=prompt_name, is_query=is_query
    ):
        instruction = instruction_override or resolve_task_instruction(prompts, task_name)
        if not instruction:
            raise KeyError(
                f"No official instruction found for query-side task {task_name!r}; "
                "add it to the prompt file instead of using a generic fallback."
            )
        return [format_instruct_query(instruction, t) for t in texts]

    # No prompt_type/prompt_name/is_query at all: mteb v2 always passes an
    # explicit PromptType.query/document for corpus/query tasks (Retrieval,
    # Reranking), so this means a symmetric task (Classification, Clustering,
    # STS, etc.) with no query/document split to violate. Apply the task's
    # instruction uniformly; unlike the query-side case, a missing
    # instruction here is not an error since most symmetric tasks lack one.
    if prompt_type is None and prompt_name is None and is_query is None:
        instruction = instruction_override or resolve_task_instruction(prompts, task_name)
        if instruction:
            return [format_instruct_query(instruction, t) for t in texts]

    return list(texts)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    try:
        import pandas as pd

        pd.DataFrame(list(rows)).to_csv(path, index=False)
    except Exception:
        keys = list(rows[0].keys())
        lines = [",".join(keys)]
        for row in rows:
            lines.append(",".join(json.dumps(row.get(k, "")) if isinstance(row.get(k), (dict, list)) else str(row.get(k, "")) for k in keys))
        path.write_text("\n".join(lines) + "\n")


def find_binary(name: str, build_dir: Path) -> Path:
    candidates = [
        build_dir / "bin" / name,
        build_dir / "bin" / "Release" / f"{name}.exe",
        build_dir / "bin" / f"{name}.exe",
        build_dir / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Binary '{name}' not found under {build_dir}. Build with:\n"
        "  cmake --build build --target llama-embedding llama-bench -j$(nproc)"
    )


def validate_gguf_pooling_metadata(gguf_path: Path) -> Dict[str, Any]:
    """Best-effort check that embedding GGUF has last-token pooling metadata."""
    info: Dict[str, Any] = {"path": str(gguf_path), "exists": gguf_path.exists()}
    if not gguf_path.exists():
        return info
    try:
        from gguf import GGUFReader

        reader = GGUFReader(str(gguf_path))
        kv = {k: reader.fields[k].parts[-1][0] if reader.fields[k].parts else None for k in reader.fields}
        # Field access differs across gguf versions; keep soft.
        info["n_tensors"] = len(reader.tensors)
        pooling = None
        for key in reader.fields:
            lk = str(key).lower()
            if "pooling" in lk:
                field = reader.fields[key]
                try:
                    pooling = field.parts[field.data[0]] if field.data else None
                except Exception:
                    pooling = str(field)
        info["pooling_field"] = pooling
        info["size_bytes"] = gguf_path.stat().st_size
    except Exception as exc:
        info["warning"] = f"Could not inspect GGUF metadata: {exc}"
        info["size_bytes"] = gguf_path.stat().st_size
    return info


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
