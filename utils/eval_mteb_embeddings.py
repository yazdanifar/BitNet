#!/usr/bin/env python3
"""
Reproduce MTEB quality (+ per-task timing) for Harrier teachers and BitNet students.

Backends
--------
- hf / sentence-transformers: for microsoft/harrier-oss-v1-* (public safetensors)
- local-hf: for a local safetensors directory (teachers or private BitNet dumps)
- gguf: for microsoft/bitnet-embedding-* public I2_S GGUF via llama-embedding

Default benchmark is the published multilingual suite: MTEB(Multilingual, v2).
HF teachers load via mteb.get_model() (same path as `mteb run`). GGUF students use
the paired Harrier MTEB registry prompts, last-token pooling, and max_tokens cap.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "utils") not in sys.path:
    sys.path.insert(0, str(ROOT / "utils"))

from embedding_eval_common import (  # noqa: E402
    DEFAULT_BENCHMARK,
    FAS_EVAL_LANGUAGES,
    FAS_EVAL_TASKS,
    MODEL_PAIRS,
    PUBLISHED_REFERENCE,
    QUICK_TASKS,
    EncodeStats,
    apply_harrier_st_prompt,
    build_run_manifest,
    ensure_dir,
    expand_task_names,
    file_sha256,
    find_binary,
    format_instruct_query,
    harrier_registry_settings,
    memory_snapshot,
    paired_teacher_hub_id,
    should_apply_query_instruction,
    validate_gguf_pooling_metadata,
    write_csv,
    write_json,
)

logger = logging.getLogger("eval_mteb_embeddings")


def _np():
    import numpy as np

    return np


# ---------------------------------------------------------------------------
# Timed wrappers
# ---------------------------------------------------------------------------


class TimedEncoderBase:
    """Mixin-style encode accounting shared by HF and GGUF backends."""

    def __init__(self) -> None:
        self.stats = EncodeStats()
        self.task_stats: Dict[str, EncodeStats] = {}
        self._current_task: Optional[str] = None
        self._current_abstask_prompt: Optional[str] = None
        self.model_name: str = "unknown"
        self.load_seconds: float = 0.0
        self.token_count_method: str = "unknown"
        self.resolved_revision: Optional[str] = None

    def set_task(
        self,
        task_name: Optional[str],
        *,
        abstask_prompt: Optional[str] = None,
    ) -> None:
        self._current_task = task_name
        self._current_abstask_prompt = abstask_prompt
        if task_name and task_name not in self.task_stats:
            self.task_stats[task_name] = EncodeStats()

    def _record(self, n_texts: int, n_tokens: int, seconds: float) -> None:
        self.stats.record(n_texts, n_tokens, seconds)
        if self._current_task:
            self.task_stats.setdefault(self._current_task, EncodeStats()).record(
                n_texts, n_tokens, seconds
            )

    def warm_up(self, texts: Optional[Sequence[str]] = None) -> None:
        if self.stats.warm_up_done:
            return
        sample = list(texts) if texts else ["warm up embedding encode"]
        self.encode(sample[:1])
        # Reset counters after warm-up so timed eval starts clean.
        self.stats = EncodeStats(warm_up_done=True)
        self.task_stats = {}
        self._current_task = None
        self._current_abstask_prompt = None


def _hub_id_for_local_path(model_id: str) -> Optional[str]:
    """Map a local checkpoint dir to a registered MTEB hub id when possible."""
    path = Path(model_id)
    name = path.name if path.exists() else model_id
    for pair in MODEL_PAIRS.values():
        for key in ("teacher_hf", "student_hf"):
            hub = pair.get(key)
            if not hub:
                continue
            if model_id == hub or name == hub.split("/")[-1]:
                return hub
    return None


def _is_plain_text_sequence(inputs) -> bool:
    if isinstance(inputs, str):
        return True
    return isinstance(inputs, (list, tuple)) and (
        len(inputs) == 0 or isinstance(inputs[0], str)
    )


def load_mteb_inner_encoder(
    model_id: str,
    *,
    revision: Optional[str] = None,
    device: str = "cpu",
    model_kwargs: Optional[Dict[str, Any]] = None,
    max_seq_length: Optional[int] = None,
):
    """Load the same encoder object `mteb run -m <id>` would use."""
    import mteb

    extra: Dict[str, Any] = {}
    if model_kwargs:
        extra["model_kwargs"] = model_kwargs
    if max_seq_length is not None:
        extra["max_seq_length"] = max_seq_length

    path = Path(model_id)
    if path.exists():
        hub_id = _hub_id_for_local_path(model_id)
        if hub_id:
            meta = mteb.get_model_meta(hub_id)
            if meta.loader is None:
                raise SystemExit(f"MTEB registry entry {hub_id} has no loader")
            loader_kwargs = dict(meta.loader_kwargs or {})
            loader_kwargs.update(extra)
            loader_kwargs["device"] = device
            inner = meta.loader(
                str(path),
                revision=revision or meta.revision,
                **loader_kwargs,
            )
            inner.mteb_model_meta = meta
            return inner
    return mteb.get_model(model_id, revision, device=device, **extra)


class TimedMtebEncoder(TimedEncoderBase):
    """Timing wrapper around mteb.get_model() / InstructSentenceTransformerModel.

    Prompts, truncation, dtype, and attention stay on the inner MTEB encoder so
    HF eval matches `mteb run`. Do not re-prefix texts or tokenize the full
    corpus chunk here (that was the custom-HF VRAM/RAM divergence).
    """

    def __init__(self, inner, *, device: str, model_id: str) -> None:
        super().__init__()
        self.inner = inner
        self.device = device
        self.model_name = model_id
        self.model = getattr(inner, "model", inner)
        self.mteb_model_meta = getattr(inner, "mteb_model_meta", None)
        self.token_count_method = "not_counted_mteb_parity"
        meta = self.mteb_model_meta
        self.resolved_revision = getattr(meta, "revision", None) if meta is not None else None
        if self.resolved_revision is None:
            try:
                first_module = self.model._first_module()
                config = getattr(getattr(first_module, "auto_model", None), "config", None)
                self.resolved_revision = getattr(config, "_commit_hash", None)
            except Exception:
                pass

    def warm_up(self, texts: Optional[Sequence[str]] = None) -> None:
        if self.stats.warm_up_done:
            return
        sample = list(texts) if texts else ["warm up embedding encode"]
        st = getattr(self.inner, "model", None)
        if st is not None and hasattr(st, "encode"):
            st.encode(sample[:1], show_progress_bar=False)
        self.stats = EncodeStats(warm_up_done=True)
        self.task_stats = {}
        self._current_task = None
        self._current_abstask_prompt = None

    def similarity(self, embeddings1, embeddings2):
        if hasattr(self.inner, "similarity") and callable(self.inner.similarity):
            return self.inner.similarity(embeddings1, embeddings2)
        if hasattr(self.model, "similarity") and callable(self.model.similarity):
            return self.model.similarity(embeddings1, embeddings2)
        from sentence_transformers.util import cos_sim
        return cos_sim(embeddings1, embeddings2)

    def similarity_pairwise(self, embeddings1, embeddings2):
        if hasattr(self.inner, "similarity_pairwise") and callable(self.inner.similarity_pairwise):
            return self.inner.similarity_pairwise(embeddings1, embeddings2)
        if hasattr(self.model, "similarity_pairwise") and callable(self.model.similarity_pairwise):
            return self.model.similarity_pairwise(embeddings1, embeddings2)
        from sentence_transformers.util import pairwise_cos_sim
        return pairwise_cos_sim(embeddings1, embeddings2)

    def encode(
        self,
        inputs,
        *,
        task_metadata=None,
        hf_split=None,
        hf_subset=None,
        prompt_type=None,
        **kwargs,
    ):
        task_name = getattr(task_metadata, "name", None) if task_metadata is not None else None
        if not task_name:
            task_name = kwargs.get("task_name") or kwargs.get("task") or self._current_task
        if task_name:
            self.set_task(str(task_name), abstask_prompt=self._current_abstask_prompt)

        # Warm-up / ad-hoc callers pass a list of strings. MTEB passes a DataLoader;
        # do not iterate it (that would consume the corpus chunk).
        if _is_plain_text_sequence(inputs):
            texts = [inputs] if isinstance(inputs, str) else list(inputs)
            st = getattr(self.inner, "model", None)
            t0 = time.perf_counter()
            if st is not None and hasattr(st, "encode"):
                out = st.encode(texts, show_progress_bar=False)
            else:
                out = self.inner.encode(
                    [{"text": texts}],
                    task_metadata=task_metadata,
                    hf_split=hf_split,
                    hf_subset=hf_subset,
                    prompt_type=prompt_type,
                    **kwargs,
                )
            dt = time.perf_counter() - t0
            self._record(len(texts), 0, dt)
            return _np().asarray(out)

        t0 = time.perf_counter()
        out = self.inner.encode(
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )
        dt = time.perf_counter() - t0
        try:
            n_texts = len(out)
        except TypeError:
            n_texts = 0
        self._record(n_texts, 0, dt)
        return out


class GGUFEmbeddingModel(TimedEncoderBase):
    """CPU embedding encoder backed by llama-embedding."""

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        build_dir: str | Path,
        threads: int = 8,
        model_name: Optional[str] = None,
        embd_normalize: int = 2,
        pooling: str = "last",
        batch_size: int = 32,
        max_seq_length: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.gguf_path = Path(gguf_path)
        if not self.gguf_path.exists():
            raise FileNotFoundError(f"GGUF not found: {self.gguf_path}")
        self.threads = threads
        self.embd_normalize = embd_normalize
        # BitNet/Harrier use last-token (EOS) pooling. Public HF I2_S GGUFs may
        # incorrectly ship MEAN metadata; always pass an explicit --pooling.
        self.pooling = pooling
        self.batch_size = max(1, int(batch_size))
        self.model_name = model_name or self.gguf_path.name
        self.token_count_method = "whitespace_estimate"
        self.build_dir = Path(build_dir)
        self.harrier_settings = harrier_registry_settings(
            paired_teacher_hub_id(self.model_name)
        )
        t0 = time.perf_counter()
        self.binary = find_binary("llama-embedding", self.build_dir)
        self.gguf_meta = validate_gguf_pooling_metadata(self.gguf_path)
        self.load_seconds = time.perf_counter() - t0
        # llama-embedding rejects any input line whose token count exceeds
        # --batch-size (default 2048). MIRACL-style docs routinely exceed that,
        # so align -b/-c with the model context (or an explicit max_seq_length).
        # Cap at the paired Harrier max_tokens so student truncation matches
        # `mteb run` / teacher ST max_seq_length.
        gguf_ctx = int(self.gguf_meta.get("context_length") or 32768)
        teacher_max = self.harrier_settings.get("max_tokens")
        cap = gguf_ctx
        if teacher_max:
            cap = min(cap, int(teacher_max))
        if max_seq_length is None:
            self.ctx_size = max(1, cap)
        else:
            self.ctx_size = max(1, min(int(max_seq_length), cap))
        if self.gguf_meta.get("warning"):
            logger.warning("GGUF pooling metadata: %s", self.gguf_meta["warning"])
        logger.info(
            "Prepared GGUF backend %s via %s (pooling=%s, ctx=%s, batch_size=%s, "
            "harrier_prompts=%s, meta=%s)",
            self.gguf_path,
            self.binary,
            self.pooling,
            self.ctx_size,
            self.batch_size,
            self.harrier_settings.get("hub_id"),
            {
                k: self.gguf_meta.get(k)
                for k in ("size_bytes", "n_tensors", "pooling_type", "context_length", "warning")
            },
        )

        # Expose mteb_model_meta so mteb.evaluate()'s _sanitize_model() can read a
        # real name/revision from it instead of falling back to the generic
        # "no_model_name/available" placeholder used for plain objects without
        # this attribute (used for cache keys and result metadata, not for
        # skipping model loading -- mteb only calls ModelMeta.load_model() when
        # the object passed to evaluate() is itself a ModelMeta instance).
        from mteb.models.model_meta import ModelMeta

        self.mteb_model_meta = ModelMeta.create_empty(
            overwrites=dict(
                name=self.model_name,
                revision=None,
                loader=type(self),
            )
        )

    def _encode_batch(self, texts: Sequence[str]) -> Any:
        if not texts:
            np = _np()
            return np.zeros((0, 0), dtype=np.float32)
        try:
            return self._run_llama_embedding(texts)
        except subprocess.CalledProcessError as exc:
            # Negative returncode means the binary died on a signal (e.g. SIGSEGV
            # from llama.cpp allocating a vocab-sized logits buffer for every
            # token). Bisect the batch so long retrieval corpora can still finish
            # on an older llama-embedding build.
            if exc.returncode < 0 and len(texts) > 1:
                mid = max(1, len(texts) // 2)
                logger.warning(
                    "llama-embedding died with signal %s on %d texts; retrying as %d + %d",
                    -exc.returncode,
                    len(texts),
                    mid,
                    len(texts) - mid,
                )
                np = _np()
                return np.vstack(
                    [
                        self._encode_batch(texts[:mid]),
                        self._encode_batch(texts[mid:]),
                    ]
                )
            raise RuntimeError(
                "llama-embedding failed with exit "
                f"{exc.returncode} while encoding {len(texts)} texts "
                f"(ctx/batch tokens={self.ctx_size}).\n"
                f"stderr:\n{exc.stderr}\nstdout:\n{exc.stdout}"
            ) from exc

    def _run_llama_embedding(self, texts: Sequence[str]) -> Any:
        separator = "\n<|BITNET_EMBEDDING_SEPARATOR_7f3a|>\n"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
            handle.write(separator.join(texts))
            prompt_file = Path(handle.name)
        # -b/--batch-size is llama.cpp's max tokens per input line (not text count).
        # -c/--ctx-size must be at least as large for long documents.
        # Keep -ub at the llama.cpp default (512). BitNet is causal; passing
        # --attention causal stops llama-embedding from treating UNSPECIFIED as
        # non-causal and forcing n_ubatch = n_ctx.
        cmd = [
            str(self.binary),
            "-m",
            str(self.gguf_path),
            "-f",
            str(prompt_file),
            "--embd-separator",
            separator,
            "-t",
            str(self.threads),
            "--pooling",
            self.pooling,
            "--embd-normalize",
            str(self.embd_normalize),
            "--embd-output-format",
            "array",
            "-c",
            str(self.ctx_size),
            "-b",
            str(self.ctx_size),
            "-ub",
            "512",
            "--attention",
            "causal",
            "-ngl",
            "0",
        ]
        try:
            proc = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
            )
        finally:
            prompt_file.unlink(missing_ok=True)
        out = proc.stdout.strip()
        arr = None
        for line in reversed(out.splitlines()):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, list):
                arr = candidate
                break
        if arr is None:
            decoder = json.JSONDecoder()
            for index, char in enumerate(out):
                if char != "[":
                    continue
                try:
                    candidate, _ = decoder.raw_decode(out[index:])
                except json.JSONDecodeError:
                    continue
                if isinstance(candidate, list):
                    arr = candidate
        if arr is None:
            raise RuntimeError(
                f"llama-embedding produced no array output.\nstdout:\n{out}\nstderr:\n{proc.stderr}"
            )
        np = _np()
        vectors = np.asarray(arr, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise RuntimeError(
                "llama-embedding returned "
                f"{vectors.shape[0] if vectors.ndim else 0} embeddings for {len(texts)} texts"
            )
        return vectors

    def similarity(self, embeddings1, embeddings2):
        """Cosine similarity via numpy (GGUF backend is CPU-only)."""
        np = _np()
        e1 = np.asarray(embeddings1).astype(np.float32)
        e2 = np.asarray(embeddings2).astype(np.float32)
        # Normalize and compute dot product.
        e1 = e1 / (np.linalg.norm(e1, axis=-1, keepdims=True) + 1e-12)
        e2 = e2 / (np.linalg.norm(e2, axis=-1, keepdims=True) + 1e-12)
        return e1 @ e2.T

    def similarity_pairwise(self, embeddings1, embeddings2):
        """Pairwise cosine similarity via numpy (GGUF backend is CPU-only)."""
        np = _np()
        e1 = np.asarray(embeddings1).astype(np.float32)
        e2 = np.asarray(embeddings2).astype(np.float32)
        e1 = e1 / (np.linalg.norm(e1, axis=-1, keepdims=True) + 1e-12)
        e2 = e2 / (np.linalg.norm(e2, axis=-1, keepdims=True) + 1e-12)
        return np.sum(e1 * e2, axis=-1)

    def encode(
        self,
        inputs,
        *,
        task_metadata=None,
        hf_split=None,
        hf_subset=None,
        prompt_type=None,
        **kwargs,
    ):
        # ── MTEB v2 passes a DataLoader[BatchedInput]; extract raw texts ──
        try:
            texts = [text for batch in inputs for text in batch["text"]]
        except (TypeError, KeyError):
            # Fallback for legacy callers that still pass plain lists.
            texts = list(inputs)

        # ── Resolve task name from new-style TaskMetadata or legacy kwargs ──
        task_name = getattr(task_metadata, "name", None) if task_metadata is not None else None
        if not task_name:
            task_name = kwargs.pop("task_name", None) or kwargs.pop("task", None)
        task_name = task_name or self._current_task

        prompt_name = kwargs.pop("prompt_name", None)
        prompt = kwargs.pop("prompt", None)
        batch_size = int(kwargs.pop("batch_size", self.batch_size) or self.batch_size)
        batch_size = max(1, batch_size)
        kwargs.pop("show_progress_bar", None)
        kwargs.pop("normalize_embeddings", None)
        kwargs.pop("convert_to_numpy", None)

        if task_name:
            self.set_task(str(task_name), abstask_prompt=self._current_abstask_prompt)

        # Same instruction policy as Harrier `mteb run` / InstructSentenceTransformerModel:
        # registry prompts_dict → task metadata → abstask_prompt; documents unprefixed;
        # prefix is `Instruct: …\nQuery:` concatenated onto the raw text.
        if task_metadata is not None:
            texts = apply_harrier_st_prompt(
                texts,
                task_metadata,
                prompt_type,
                settings=self.harrier_settings,
            )
        elif prompt:
            explicit_side = should_apply_query_instruction(
                prompt_type=prompt_type, prompt_name=prompt_name
            )
            if prompt_type is None and prompt_name is None:
                explicit_side = True
            if explicit_side:
                prompt_text = str(prompt)
                if "{text}" in prompt_text:
                    texts = [prompt_text.format(text=t) for t in texts]
                elif prompt_text.lstrip().startswith("Instruct:") and "Query:" in prompt_text:
                    texts = [f"{prompt_text}{t}" for t in texts]
                else:
                    texts = [format_instruct_query(prompt_text, t) for t in texts]
        elif task_name:
            raise RuntimeError(
                f"MTEB supplied no query/document prompt metadata for task {task_name!r}; "
                "refusing to risk instruction-prefixing corpus documents."
            )

        n_tokens = sum(max(1, len(t.split())) for t in texts)
        t0 = time.perf_counter()
        np = _np()
        if len(texts) <= batch_size:
            vectors = self._encode_batch(texts)
        else:
            chunks = [
                self._encode_batch(texts[i : i + batch_size])
                for i in range(0, len(texts), batch_size)
            ]
            vectors = np.vstack(chunks)
        dt = time.perf_counter() - t0
        self._record(len(texts), n_tokens, dt)
        return vectors


# ---------------------------------------------------------------------------
# Task selection / result parsing
# ---------------------------------------------------------------------------


def _resolve_task_names(task_names: Sequence[str]) -> List[str]:
    """Map task IDs to names available in the installed mteb version.

    Newer suites use *.v2 aliases; older mteb (e.g. 2.12.x) may only expose the
    base name (STSBenchmark.v2 -> STSBenchmark).
    """
    import mteb

    resolved: List[str] = []
    for name in task_names:
        try:
            mteb.get_task(name)
            resolved.append(name)
            continue
        except KeyError:
            pass
        if name.endswith(".v2"):
            fallback = name[: -len(".v2")]
            try:
                mteb.get_task(fallback)
                logger.warning(
                    "Task %r not found in this mteb version; using %r instead",
                    name,
                    fallback,
                )
                resolved.append(fallback)
                continue
            except KeyError:
                pass
        raise KeyError(name)
    return resolved


def select_tasks(
    benchmark_name: str,
    tasks: Optional[Sequence[str]],
    quick: bool,
    languages: Optional[Sequence[str]] = None,
):
    import mteb

    lang_kwargs: Dict[str, Any] = {}
    if languages:
        lang_kwargs["languages"] = list(languages)

    if quick:
        names = _resolve_task_names(QUICK_TASKS)
        return mteb.get_tasks(tasks=names, **lang_kwargs)
    if tasks:
        names = _resolve_task_names(tasks)
        return mteb.get_tasks(tasks=names, **lang_kwargs)
    if languages:
        # Named benchmarks do not accept languages=; expand then filter.
        bench = mteb.get_benchmark(benchmark_name)
        bench_tasks = list(getattr(bench, "tasks", bench))
        names = []
        for task in bench_tasks:
            metadata = getattr(task, "metadata", None)
            name = getattr(metadata, "name", None)
            if name is None and isinstance(metadata, Mapping):
                name = metadata.get("name")
            if name:
                names.append(str(name))
        return mteb.get_tasks(tasks=names, **lang_kwargs)
    bench = mteb.get_benchmark(benchmark_name)
    return bench


def parse_languages_arg(raw: Optional[str]) -> Optional[List[str]]:
    if not raw:
        return None
    langs = [part.strip() for part in raw.split(",") if part.strip()]
    return langs or None


def _task_main_score(task_result: Any) -> Optional[float]:
    # mteb TaskResult shapes vary slightly across versions.
    try:
        scores = task_result.scores
        # scores: dict[split][subset] -> metrics
        if isinstance(scores, dict):
            for split in ("test", "validation", "dev", "train"):
                if split in scores:
                    split_scores = scores[split]
                    break
            else:
                split_scores = next(iter(scores.values()))
            if isinstance(split_scores, list):
                vals = []
                for item in split_scores:
                    if isinstance(item, dict) and "main_score" in item:
                        vals.append(float(item["main_score"]))
                    elif isinstance(item, dict):
                        # sometimes nested
                        for v in item.values():
                            if isinstance(v, dict) and "main_score" in v:
                                vals.append(float(v["main_score"]))
                if vals:
                    return float(sum(vals) / len(vals))
            if isinstance(split_scores, dict):
                if "main_score" in split_scores:
                    return float(split_scores["main_score"])
                vals = [
                    float(v["main_score"])
                    for v in split_scores.values()
                    if isinstance(v, dict) and "main_score" in v
                ]
                if vals:
                    return float(sum(vals) / len(vals))
    except Exception:
        pass
    try:
        return float(task_result.get_score())
    except Exception:
        return None


def _task_type(task_result: Any) -> str:
    for attr in ("task_type", "type"):
        if hasattr(task_result, attr):
            return str(getattr(task_result, attr))
    md = getattr(task_result, "task_metadata", None) or getattr(task_result, "metadata", None)
    if md is not None:
        for attr in ("type", "task_type"):
            if hasattr(md, attr):
                return str(getattr(md, attr))
            if isinstance(md, dict) and attr in md:
                return str(md[attr])
    return "unknown"


def _task_name(task_result: Any) -> str:
    for attr in ("task_name", "name"):
        if hasattr(task_result, attr):
            return str(getattr(task_result, attr))
    return "unknown"


def flatten_model_result(model_result: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    task_results = getattr(model_result, "task_results", None)
    if task_results is None and isinstance(model_result, (list, tuple)):
        task_results = model_result
    if task_results is None:
        return rows
    for tr in task_results:
        nested = getattr(tr, "task_results", None)
        if nested is not None:
            rows.extend(flatten_model_result(tr))
            continue
        score = _task_main_score(tr)
        score_pct = None if score is None else (score * 100.0 if abs(score) <= 1.0 else score)
        rows.append(
            {
                "task": _task_name(tr),
                "task_type": _task_type(tr),
                "main_score_raw": score,
                "main_score": score_pct,
            }
        )
    return rows


def summarize_by_type(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[float]] = {}
    for row in rows:
        score = row.get("main_score")
        if score is None:
            continue
        buckets.setdefault(str(row.get("task_type", "unknown")), []).append(float(score))
    out = []
    for task_type, vals in sorted(buckets.items()):
        mean_pct = sum(vals) / len(vals)
        out.append(
            {
                "task_type": task_type,
                "n_tasks": len(vals),
                "mean_score_raw": mean_pct / 100.0,
                "mean_score": mean_pct,
            }
        )
    if out:
        n_tasks = sum(r["n_tasks"] for r in out)
        overall = sum(r["mean_score"] * r["n_tasks"] for r in out) / n_tasks
        out.append(
            {
                "task_type": "mean_over_tasks",
                "n_tasks": n_tasks,
                "mean_score_raw": overall / 100.0,
                "mean_score": overall,
            }
        )
    return out


def attach_timing(
    rows: List[Dict[str, Any]],
    encoder: TimedEncoderBase,
    task_wall: Mapping[str, float],
) -> List[Dict[str, Any]]:
    enriched = []
    for row in rows:
        task = row["task"]
        stats = encoder.task_stats.get(task, EncodeStats())
        enriched.append(
            {
                **row,
                "wall_seconds": task_wall.get(task),
                **{f"encode_{k}": v for k, v in stats.to_dict().items()},
            }
        )
    return enriched


# ---------------------------------------------------------------------------
# Evaluation driver
# ---------------------------------------------------------------------------


def evaluate_model(
    encoder: TimedEncoderBase,
    tasks,
    *,
    output_dir: Path,
    batch_size: int,
    overwrite: bool,
    device: str,
) -> Dict[str, Any]:
    import mteb
    from mteb import ResultCache

    ensure_dir(output_dir)
    cache = ResultCache(cache_path=str(output_dir / "mteb_cache"))

    encoder.warm_up()
    mem_before = memory_snapshot(device)

    # Evaluate one task at a time so we can record per-task wall time cleanly.
    task_list = list(getattr(tasks, "tasks", tasks))
    task_wall: Dict[str, float] = {}
    task_memory: Dict[str, Dict[str, Any]] = {}
    all_results = []

    for task in task_list:
        metadata = getattr(task, "metadata", None)
        name = getattr(metadata, "name", None)
        if name is None and isinstance(metadata, Mapping):
            name = metadata.get("name")
        name = str(name or task)
        abstask_prompt = getattr(task, "abstask_prompt", None)
        encoder.set_task(
            name,
            abstask_prompt=str(abstask_prompt) if abstask_prompt else None,
        )
        logger.info("Evaluating task: %s", name)
        if str(device).startswith("cuda"):
            try:
                import torch

                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        t0 = time.perf_counter()
        result = mteb.evaluate(
            encoder,
            tasks=[task],
            encode_kwargs={"batch_size": batch_size, "show_progress_bar": True},
            cache=cache,
            overwrite_strategy="always" if overwrite else "only-missing",
            show_progress_bar=True,
        )
        task_wall[name] = time.perf_counter() - t0
        task_memory[name] = memory_snapshot(device)
        all_results.append(result)
        # Persist incremental timing so long runs are inspectable mid-flight.
        write_json(
            output_dir / "timing_partial.json",
            {
                "task_wall_seconds": task_wall,
                "task_non_encode_seconds": {
                    task_name: max(
                        0.0,
                        seconds
                        - encoder.task_stats.get(task_name, EncodeStats()).encode_seconds,
                    )
                    for task_name, seconds in task_wall.items()
                },
                "encode_stats": encoder.stats.to_dict(),
                "per_task_encode": {k: v.to_dict() for k, v in encoder.task_stats.items()},
                "per_task_memory": task_memory,
            },
        )

    mem_after = memory_snapshot(device)

    # Flatten / summarize
    flat_rows: List[Dict[str, Any]] = []
    for mr in all_results:
        flat_rows.extend(flatten_model_result(mr))
    if not flat_rows:
        raise RuntimeError(
            "MTEB returned no task scores; result shape is unsupported or evaluation failed."
        )
    timed_rows = attach_timing(flat_rows, encoder, task_wall)
    for row in timed_rows:
        encode_seconds = row.get("encode_encode_seconds") or 0.0
        wall_seconds = row.get("wall_seconds")
        row["non_encode_seconds"] = (
            None if wall_seconds is None else max(0.0, float(wall_seconds) - float(encode_seconds))
        )
    type_summary = summarize_by_type(timed_rows)

    write_csv(output_dir / "per_task_scores.csv", timed_rows)
    write_json(output_dir / "per_task_scores.json", timed_rows)
    write_csv(output_dir / "category_summary.csv", type_summary)
    write_json(output_dir / "category_summary.json", type_summary)
    write_json(
        output_dir / "timing.json",
        {
            "load_seconds": encoder.load_seconds,
            "task_wall_seconds": task_wall,
            "encode_stats_total": encoder.stats.to_dict(),
            "token_count_method": encoder.token_count_method,
            "per_task_encode": {k: v.to_dict() for k, v in encoder.task_stats.items()},
            "per_task_memory": task_memory,
            "memory_before": mem_before,
            "memory_after": mem_after,
        },
    )

    # Also dump raw mteb objects when possible.
    try:
        raw = []
        for mr in all_results:
            if hasattr(mr, "to_dict"):
                raw.append(mr.to_dict())
            elif hasattr(mr, "model_dump"):
                raw.append(mr.model_dump())
            else:
                raw.append(str(mr))
        write_json(output_dir / "raw_mteb_results.json", raw)
    except Exception as exc:
        logger.warning("Could not serialize raw mteb results: %s", exc)

    return {
        "per_task": timed_rows,
        "category_summary": type_summary,
        "timing": {
            "load_seconds": encoder.load_seconds,
            "encode_stats_total": encoder.stats.to_dict(),
        },
    }


def compare_to_published(
    model_id: str,
    benchmark: str,
    category_summary: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    ref = PUBLISHED_REFERENCE.get(benchmark, {}).get(model_id, {})
    if not ref:
        return {
            "model_id": model_id,
            "benchmark": benchmark,
            "note": "no published reference for this exact model and benchmark",
        }
    got = {r["task_type"]: r["mean_score"] for r in category_summary}
    deltas = {}
    for key, target in ref.items():
        # Map common aliases
        aliases = {
            "BitextMining": ["BitextMining", "Bitext"],
            "mean": ["mean_over_tasks", "mean"],
        }
        keys = aliases.get(key, [key])
        val = None
        for k in keys:
            if k in got:
                val = got[k]
                break
        if val is not None:
            deltas[key] = {"published": target, "reproduced": val, "delta": val - target}
    return {"model_id": model_id, "benchmark": benchmark, "deltas": deltas}


def build_encoder(args: argparse.Namespace) -> TimedEncoderBase:
    if args.backend in {"hf", "local-hf"}:
        model_kwargs: Dict[str, Any] = {}
        if args.dtype:
            import torch

            dtype_map = {
                "float16": torch.float16,
                "fp16": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            model_kwargs["torch_dtype"] = dtype_map[args.dtype]
        t0 = time.perf_counter()
        inner = load_mteb_inner_encoder(
            args.model,
            revision=args.revision,
            device=args.device,
            model_kwargs=model_kwargs or None,
            max_seq_length=args.max_seq_length,
        )
        encoder = TimedMtebEncoder(inner, device=args.device, model_id=args.model)
        encoder.load_seconds = time.perf_counter() - t0
        logger.info(
            "Loaded MTEB encoder %s in %.2fs on %s (meta=%s)",
            args.model,
            encoder.load_seconds,
            args.device,
            getattr(getattr(inner, "mteb_model_meta", None), "name", None),
        )
        return encoder
    if args.backend == "gguf":
        if not args.gguf:
            raise SystemExit("--gguf is required for backend=gguf")
        if not args.build_dir:
            raise SystemExit("--build-dir is required for backend=gguf")
        return GGUFEmbeddingModel(
            args.gguf,
            build_dir=args.build_dir,
            threads=args.threads,
            model_name=args.model,
            embd_normalize=args.embd_normalize,
            pooling=args.pooling,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
        )
    raise SystemExit(f"Unknown backend: {args.backend}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--model",
        default=None,
        help="HF model id, local HF directory, or logical name for GGUF runs",
    )
    p.add_argument(
        "--backend",
        choices=["hf", "local-hf", "gguf"],
        default="hf",
        help="hf/local-hf: mteb.get_model() (same as `mteb run`); gguf: llama-embedding",
    )
    p.add_argument("--role", choices=["teacher", "student", "other"], default="other")
    p.add_argument("--gguf", type=str, default=None, help="Path to GGUF file (backend=gguf)")
    p.add_argument("--build-dir", type=str, default=str(ROOT / "build"), help="BitNet build dir")
    p.add_argument("--benchmark", type=str, default=DEFAULT_BENCHMARK, help="Named MTEB benchmark")
    p.add_argument(
        "--tasks",
        type=str,
        default=None,
        help=(
            "Comma-separated task names override. Use 'fas' for the Persian suite "
            f"({len(FAS_EVAL_TASKS)} tasks)."
        ),
    )
    p.add_argument(
        "--languages",
        type=str,
        default=None,
        help=(
            "Comma-separated ISO-639-3 language codes passed to mteb.get_tasks "
            "(e.g. fas). When --tasks fas is used and this is omitted, defaults to fas."
        ),
    )
    p.add_argument("--quick", action="store_true", help="Run the small verification subset")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help=(
            "Optional max tokens per input. Omitted for HF so the MTEB loader keeps "
            "the model default (same as `mteb run`). GGUF uses the GGUF context if "
            "unset, or this value as llama-embedding -c/-b."
        ),
    )
    p.add_argument("--dtype", choices=["float16", "fp16", "bfloat16", "bf16", "float32", "fp32"], default=None)
    p.add_argument("--revision", type=str, default=None, help="Immutable HF model revision/commit")
    p.add_argument("--threads", type=int, default=8, help="CPU threads for GGUF backend")
    p.add_argument("--embd-normalize", type=int, default=2, help="llama-embedding --embd-normalize")
    p.add_argument(
        "--pooling",
        default="last",
        choices=["none", "mean", "cls", "last", "rank"],
        help="llama-embedding --pooling (default: last; required for BitNet/Harrier)",
    )
    p.add_argument("--overwrite", action="store_true", help="Recompute tasks even if cached")
    p.add_argument("--list-pairs", action="store_true", help="Print canonical teacher/student pairs and exit")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    if args.list_pairs:
        print(json.dumps(MODEL_PAIRS, indent=2))
        return 0
    if not args.model or not args.output_dir:
        raise SystemExit("--model and --output-dir are required unless --list-pairs is set")

    output_dir = ensure_dir(Path(args.output_dir))
    raw_task_names = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    used_fas_alias = bool(raw_task_names) and any(t.lower() == "fas" for t in raw_task_names)
    task_names = expand_task_names(raw_task_names)
    languages = parse_languages_arg(args.languages)
    if languages is None and used_fas_alias:
        languages = list(FAS_EVAL_LANGUAGES)
    tasks = select_tasks(args.benchmark, task_names, args.quick, languages=languages)

    encoder = build_encoder(args)
    manifest = build_run_manifest(
        role=args.role,
        model_id=args.model,
        backend=args.backend,
        benchmark="quick_subset" if args.quick else (args.tasks or args.benchmark),
        device=args.device if args.backend != "gguf" else f"cpu/{args.threads}threads",
        batch_size=args.batch_size,
        extra={
            "gguf": args.gguf,
            "build_dir": args.build_dir,
            "max_seq_length": args.max_seq_length,
            "dtype": args.dtype,
            "requested_model_revision": args.revision,
            "resolved_model_revision": encoder.resolved_revision,
            "hf_loader": "mteb.get_model" if args.backend in {"hf", "local-hf"} else None,
            "mteb_model_meta_name": getattr(
                getattr(encoder, "mteb_model_meta", None), "name", None
            ),
            "prompt_source": (
                getattr(encoder, "harrier_settings", {}) or {}
            ).get("hub_id")
            if args.backend == "gguf"
            else "mteb.get_model",
            "apply_instruction_to_passages": (
                (getattr(encoder, "harrier_settings", {}) or {}).get(
                    "apply_instruction_to_passages"
                )
                if args.backend == "gguf"
                else getattr(getattr(encoder, "inner", None), "apply_instruction_to_passages", None)
            ),
            "max_tokens": (
                (getattr(encoder, "harrier_settings", {}) or {}).get("max_tokens")
                if args.backend == "gguf"
                else getattr(getattr(encoder, "mteb_model_meta", None), "max_tokens", None)
            ),
            "gguf_sha256": file_sha256(args.gguf) if args.gguf else None,
            "pooling": args.pooling if args.backend == "gguf" else None,
            "gguf_pooling_meta": getattr(encoder, "gguf_meta", None) if args.backend == "gguf" else None,
            "quick": args.quick,
            "languages": languages,
            "fas_eval_tasks": list(FAS_EVAL_TASKS) if used_fas_alias else None,
            "model_pair_catalog": MODEL_PAIRS,
        },
    )
    write_json(output_dir / "manifest.json", manifest)

    results = evaluate_model(
        encoder,
        tasks,
        output_dir=output_dir,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        device=args.device,
    )
    comparison = compare_to_published(
        args.model,
        args.benchmark,
        results["category_summary"],
    )
    write_json(output_dir / "published_comparison.json", comparison)

    logger.info("Category summary:")
    for row in results["category_summary"]:
        logger.info("  %s: %.4f (%d tasks)", row["task_type"], row["mean_score"], row["n_tasks"])
    logger.info("Results written to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
