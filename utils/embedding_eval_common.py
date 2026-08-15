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


def paired_teacher_hub_id(model_id: Optional[str]) -> Optional[str]:
    """Map a student/teacher id or local dir name to the paired Harrier hub id."""
    if not model_id:
        return None
    raw = str(model_id)
    name = Path(raw).name
    for pair in MODEL_PAIRS.values():
        teacher = pair["teacher_hf"]
        student = pair["student_hf"]
        if raw in {teacher, student}:
            return teacher
        if name in {teacher.split("/")[-1], student.split("/")[-1]}:
            return teacher
    return None


def harrier_registry_settings(teacher_hub_id: Optional[str] = None) -> Dict[str, Any]:
    """Loader kwargs + max_tokens from the MTEB Harrier ModelMeta (`mteb run`)."""
    import mteb

    hub = teacher_hub_id or "microsoft/harrier-oss-v1-0.6b"
    meta = mteb.get_model_meta(hub)
    kwargs = dict(meta.loader_kwargs or {})
    return {
        "hub_id": meta.name,
        "prompts_dict": dict(kwargs.get("prompts_dict") or {}),
        "apply_instruction_to_passages": bool(
            kwargs.get("apply_instruction_to_passages", True)
        ),
        "instruction_template": kwargs.get("instruction_template"),
        "max_tokens": getattr(meta, "max_tokens", None),
    }


def mteb_harrier_get_instruction(
    task_metadata: Any,
    prompt_type: Any,
    prompts_dict: Mapping[str, str],
) -> Any:
    """Mirror ``AbsEncoder.get_instruction`` used by InstructSentenceTransformerModel."""
    prompt = getattr(task_metadata, "prompt", None)
    name = getattr(task_metadata, "name", None)
    task_type = getattr(task_metadata, "type", None)
    pt_value = getattr(prompt_type, "value", prompt_type) if prompt_type else None
    if prompts_dict and name in prompts_dict:
        prompt = prompts_dict[name]
    elif prompts_dict and task_type in prompts_dict:
        prompt = prompts_dict[task_type]
    elif prompts_dict and prompt_type and pt_value in prompts_dict:
        prompt = prompts_dict[pt_value]

    if isinstance(prompt, dict) and prompt_type:
        if prompt.get(pt_value):
            return prompt[pt_value]
        return ""
    if prompt:
        return prompt
    if not name:
        return ""
    from mteb.get_tasks import get_task

    return getattr(get_task(task_name=name), "abstask_prompt", "") or ""


def harrier_st_prompt(
    task_metadata: Any,
    prompt_type: Any,
    *,
    settings: Mapping[str, Any],
) -> Optional[str]:
    """The ``prompt=`` string Harrier's MTEB loader passes to SentenceTransformer.encode."""
    from mteb.types import PromptType

    if task_metadata is None:
        return None

    instruction = mteb_harrier_get_instruction(
        task_metadata,
        prompt_type,
        settings.get("prompts_dict") or {},
    )
    template = settings.get("instruction_template")
    if template and instruction:
        if isinstance(template, str):
            prefix = template.format(instruction=instruction)
        else:
            prefix = template(instruction, prompt_type)
    else:
        prefix = instruction

    apply_to_passages = bool(settings.get("apply_instruction_to_passages", True))
    if not apply_to_passages and prompt_type == PromptType.document:
        return None
    return prefix or None


def apply_harrier_st_prompt(
    texts: Sequence[str],
    task_metadata: Any,
    prompt_type: Any,
    *,
    settings: Mapping[str, Any],
) -> List[str]:
    """Prefix texts the same way ``SentenceTransformer.encode(prompt=...)`` does."""
    prefix = harrier_st_prompt(task_metadata, prompt_type, settings=settings)
    if not prefix:
        return list(texts)
    return [f"{prefix}{t}" for t in texts]


# Smoke-test subset for --quick (docs/bitnet-embeddings-i2s-guide.md §3.4).
# Prefer *.v2 task IDs when they exist; STSBenchmark has no .v2 alias in mteb
# 2.12.x (bitembed). Full-suite runs still use get_benchmark(...).
QUICK_TASKS: Tuple[str, ...] = (
    "BornholmBitextMining",
    "FinancialPhrasebankClassification.v2",
    "KorHateSpeechMLClassification",
    "KorSarcasmClassification.v2",
    "PoemSentimentClassification.v2",
    "SICK-R",
    "STS17",
    "STSBenchmark",
)

# Persian fas suite matching mteb-customized `mteb run -t ... -l fas`.
# Alias: --tasks fas (implies languages=fas when --languages is omitted).
FAS_EVAL_TASKS: Tuple[str, ...] = (
    "Farsick",
    "WikipediaRetrievalMultilingual",
    "MassiveIntentClassification",
    "MassiveScenarioClassification",
    "MultilingualSentimentClassification",
    "FarsTail",
    "MIRACLReranking",
    "WikipediaRerankingMultilingual",
    "MIRACLRetrievalHardNegatives",
    "NeuCLIR2023RetrievalHardNegatives",
)
FAS_EVAL_LANGUAGES: Tuple[str, ...] = ("fas",)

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


def format_instruct_query(instruction: str, text: str) -> str:
    """Qwen3 / Harrier / BitNet query formatting.

    Matches Harrier ``instruction_template`` + SentenceTransformer ``prompt=``
    concatenation: ``Instruct: …\\nQuery:`` with the text appended directly
    (no space after ``Query:``).
    """
    instruction = instruction.strip()
    return f"Instruct: {instruction}\nQuery:{text}"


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


def expand_task_names(tasks: Optional[Sequence[str]]) -> Optional[List[str]]:
    """Expand aliases such as ``fas`` into concrete MTEB task names."""
    if not tasks:
        return None
    expanded: List[str] = []
    for name in tasks:
        key = str(name).strip()
        if not key:
            continue
        if key.lower() == "fas":
            expanded.extend(FAS_EVAL_TASKS)
        else:
            expanded.append(key)
    return expanded or None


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


# llama.cpp / GGUF pooling_type enum (see llama.h LLAMA_POOLING_TYPE_*).
_POOLING_TYPE_NAMES: Dict[int, str] = {
    0: "none",
    1: "mean",
    2: "cls",
    3: "last",
    4: "rank",
}
EXPECTED_BITNET_POOLING = "last"
EXPECTED_BITNET_POOLING_ID = 3


def validate_gguf_pooling_metadata(gguf_path: Path) -> Dict[str, Any]:
    """Best-effort check that embedding GGUF has last-token pooling metadata.

    Public microsoft/bitnet-embedding-* I2_S GGUFs were historically published with
    MEAN (1) baked in; BitNet/Harrier quality eval must override to LAST (3).
    """
    info: Dict[str, Any] = {"path": str(gguf_path), "exists": gguf_path.exists()}
    if not gguf_path.exists():
        return info
    try:
        from gguf import GGUFReader

        reader = GGUFReader(str(gguf_path))
        info["n_tensors"] = len(reader.tensors)
        pooling_raw = None
        pooling_key = None
        context_length = None
        for key in reader.fields:
            lk = str(key).lower()
            if context_length is None and lk.endswith("context_length"):
                field = reader.fields[key]
                try:
                    raw = field.parts[field.data[0]] if field.data else None
                    context_length = int(raw[0]) if hasattr(raw, "__len__") else int(raw)
                except Exception:
                    context_length = None
            if "pooling" in lk and pooling_raw is None:
                field = reader.fields[key]
                pooling_key = str(key)
                try:
                    pooling_raw = field.parts[field.data[0]] if field.data else None
                except Exception:
                    pooling_raw = str(field)
        pooling_id: Optional[int] = None
        if pooling_raw is not None:
            try:
                pooling_id = int(pooling_raw[0]) if hasattr(pooling_raw, "__len__") else int(pooling_raw)
            except Exception:
                pooling_id = None
        info["pooling_field"] = pooling_raw
        info["pooling_key"] = pooling_key
        info["pooling_type_id"] = pooling_id
        info["pooling_type"] = _POOLING_TYPE_NAMES.get(pooling_id) if pooling_id is not None else None
        info["context_length"] = context_length
        info["size_bytes"] = gguf_path.stat().st_size
        if pooling_id is None:
            info["warning"] = (
                "GGUF has no pooling_type metadata; eval should pass --pooling last "
                "for BitNet/Harrier last-token embeddings."
            )
        elif pooling_id != EXPECTED_BITNET_POOLING_ID:
            info["warning"] = (
                f"GGUF pooling_type={info['pooling_type']} ({pooling_id}); "
                f"BitNet/Harrier expect last ({EXPECTED_BITNET_POOLING_ID}). "
                "Quality eval overrides with --pooling last."
            )
    except Exception as exc:
        info["warning"] = f"Could not inspect GGUF metadata: {exc}"
        info["size_bytes"] = gguf_path.stat().st_size
    return info


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
