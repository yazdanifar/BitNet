#!/usr/bin/env python3
"""
Controlled CPU throughput benchmark for Harrier F16 vs BitNet I2_S GGUFs.

Uses llama-bench with the protocol from docs/bitnet-embeddings-i2s-guide.md:
  -t N -p 128,256,512,1024,2048,4096 -n 32,64 -r 3 -ngl 0

Reports tokens/second (mean/std when available) and student/teacher speedups.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "utils") not in sys.path:
    sys.path.insert(0, str(ROOT / "utils"))

from embedding_eval_common import (  # noqa: E402
    MODEL_PAIRS,
    build_run_manifest,
    cpu_info,
    ensure_dir,
    file_sha256,
    find_binary,
    git_commit,
    validate_gguf_pooling_metadata,
    write_csv,
    write_json,
)

logger = logging.getLogger("benchmark_embedding_speed")

DEFAULT_PROMPTS = "128,256,512,1024,2048,4096"
DEFAULT_N_GEN = "32,64"


def run_llama_bench(
    *,
    bench_bin: Path,
    model: Path,
    threads: int,
    prompts: str,
    n_gen: str,
    repetitions: int,
    extra_args: Optional[Sequence[str]] = None,
) -> str:
    cmd = [
        str(bench_bin),
        "-m",
        str(model),
        "-t",
        str(threads),
        "-p",
        prompts,
        "-n",
        n_gen,
        "-r",
        str(repetitions),
        "-ngl",
        "0",
    ]
    if extra_args:
        cmd.extend(list(extra_args))
    logger.info("Running: %s", " ".join(cmd))
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    # Releases differ on whether the result table is emitted on stdout or stderr.
    if proc.stderr.strip():
        logger.debug("llama-bench stderr:\n%s", proc.stderr)
    return "\n".join(part for part in (proc.stdout, proc.stderr) if part)


def parse_llama_bench_output(text: str) -> List[Dict[str, Any]]:
    """
    Parse llama-bench markdown/plain tables.

    Typical rows contain model, size, params, backend, ngl, test, t/s values.
    We key primarily on the `test` column (pp128, tg32, pp512+tg32, ...).
    """
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    rows: List[Dict[str, Any]] = []

    # Find header line containing 't/s' or 'test'
    header_idx = None
    headers: List[str] = []
    for i, ln in enumerate(lines):
        low = ln.lower()
        if "|" in ln and ("t/s" in low or "test" in low):
            parts = [p.strip() for p in ln.strip("|").split("|")]
            if any(h.lower() in {"test", "t/s", "tokens/s"} for h in parts):
                headers = [h.strip() for h in parts]
                header_idx = i
                break
    if header_idx is None:
        # Fallback: regex scan for pp/tg patterns
        for ln in lines:
            m = re.search(
                r"\b(pp\d+(?:\+tg\d+)?|tg\d+)\b.*?(\d+(?:\.\d+)?)\s*(?:±|\+/-|\\+/-)?\s*(\d+(?:\.\d+)?)?",
                ln,
            )
            if not m:
                continue
            test, mean, std = m.group(1), float(m.group(2)), m.group(3)
            rows.append(
                {
                    "test": test,
                    "tokens_per_sec_mean": mean,
                    "tokens_per_sec_std": float(std) if std else None,
                    "raw": ln,
                }
            )
        return rows

    # Skip separator lines after header
    for ln in lines[header_idx + 1 :]:
        if re.match(r"^\s*\|?\s*-+", ln):
            continue
        if "|" not in ln:
            continue
        parts = [p.strip() for p in ln.strip("|").split("|")]
        if len(parts) < len(headers):
            continue
        data = {headers[i]: parts[i] for i in range(len(headers))}
        test = data.get("test") or data.get("Test")
        ts = data.get("t/s") or data.get("tokens/s") or data.get("Tokens/s")
        if not test or not ts:
            continue
        mean = None
        std = None
        # Formats: "123.45" or "123.45 ± 1.23"
        m = re.match(r"([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-|\\+/-)?\s*([0-9]+(?:\.[0-9]+)?)?", ts)
        if m:
            mean = float(m.group(1))
            if m.group(2):
                std = float(m.group(2))
        rows.append(
            {
                "test": test,
                "tokens_per_sec_mean": mean,
                "tokens_per_sec_std": std,
                "model": data.get("model") or data.get("Model"),
                "size": data.get("size") or data.get("Size"),
                "params": data.get("params") or data.get("Params"),
                "backend": data.get("backend") or data.get("Backend"),
                "threads": data.get("threads") or data.get("Threads"),
                "raw_t_s": ts,
            }
        )
    return rows


def prefer_prefill_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Keep pure prefill rows (ppN) when present; otherwise keep all."""
    pref = [dict(r) for r in rows if str(r.get("test", "")).startswith("pp") and "+" not in str(r.get("test"))]
    return pref or [dict(r) for r in rows]


def compute_speedups(
    teacher_rows: Sequence[Mapping[str, Any]],
    student_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    for label, rows in (("teacher", teacher_rows), ("student", student_rows)):
        tests = [str(r["test"]) for r in rows if r.get("tokens_per_sec_mean") is not None]
        duplicates = sorted({test for test in tests if tests.count(test) > 1})
        if duplicates:
            raise ValueError(f"Duplicate {label} llama-bench rows: {duplicates}")
    tmap = {str(r["test"]): r for r in teacher_rows if r.get("tokens_per_sec_mean") is not None}
    smap = {str(r["test"]): r for r in student_rows if r.get("tokens_per_sec_mean") is not None}
    out = []
    for test in sorted(set(tmap) & set(smap), key=lambda x: (len(x), x)):
        t = float(tmap[test]["tokens_per_sec_mean"])
        s = float(smap[test]["tokens_per_sec_mean"])
        out.append(
            {
                "test": test,
                "teacher_tokens_per_sec": t,
                "student_tokens_per_sec": s,
                "speedup": (s / t) if t > 0 else None,
                "teacher_std": tmap[test].get("tokens_per_sec_std"),
                "student_std": smap[test].get("tokens_per_sec_std"),
            }
        )
    return out


def maybe_convert_models(args: argparse.Namespace) -> None:
    """Optional helper: convert HF dirs to GGUF if --convert is set."""
    if not args.convert:
        return
    converter = ROOT / "utils" / "convert-bitnet-embedding-to-gguf.py"
    if not converter.exists():
        raise SystemExit(f"Converter not found: {converter}")

    def _convert(src: Path, out: Path, outtype: str) -> None:
        if out.exists() and not args.overwrite_gguf:
            logger.info("Skipping conversion; exists: %s", out)
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(converter),
            str(src),
            "--outtype",
            outtype,
            "--outfile",
            str(out),
        ]
        logger.info("Converting %s -> %s (%s)", src, out, outtype)
        subprocess.run(cmd, check=True)

    if args.teacher_hf_dir and args.teacher_gguf:
        _convert(Path(args.teacher_hf_dir), Path(args.teacher_gguf), "f16")
    if args.student_hf_dir and args.student_gguf:
        _convert(Path(args.student_hf_dir), Path(args.student_gguf), "i2_s")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", choices=["0.6b", "270m", "custom"], default="0.6b")
    p.add_argument("--teacher-gguf", type=str, default=None, help="Harrier / teacher F16 GGUF")
    p.add_argument("--student-gguf", type=str, default=None, help="BitNet student I2_S GGUF")
    p.add_argument("--teacher-hf-dir", type=str, default=None, help="Optional local teacher HF dir for --convert")
    p.add_argument("--student-hf-dir", type=str, default=None, help="Optional local student HF dir for --convert")
    p.add_argument("--convert", action="store_true", help="Convert HF dirs to GGUF before bench")
    p.add_argument("--overwrite-gguf", action="store_true")
    p.add_argument("--build-dir", type=str, default=str(ROOT / "build"))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--prompts", type=str, default=DEFAULT_PROMPTS)
    p.add_argument("--n-gen", type=str, default=DEFAULT_N_GEN)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--extra-bench-arg", action="append", default=[], help="Extra arg passed to llama-bench")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    output_dir = ensure_dir(Path(args.output_dir))

    maybe_convert_models(args)

    if not args.teacher_gguf or not args.student_gguf:
        raise SystemExit("Both --teacher-gguf and --student-gguf are required (after optional --convert).")

    teacher_gguf = Path(args.teacher_gguf)
    student_gguf = Path(args.student_gguf)
    for path, label in [(teacher_gguf, "teacher"), (student_gguf, "student")]:
        if not path.exists():
            raise SystemExit(f"{label} GGUF not found: {path}")

    bench_bin = find_binary("llama-bench", Path(args.build_dir))
    teacher_meta = validate_gguf_pooling_metadata(teacher_gguf)
    student_meta = validate_gguf_pooling_metadata(student_gguf)

    manifest = build_run_manifest(
        role="speed",
        model_id=f"{teacher_gguf.name} vs {student_gguf.name}",
        backend="llama-bench",
        benchmark="controlled_cpu_throughput",
        device=f"cpu/{args.threads}threads",
        batch_size=1,
        extra={
            "pair": args.pair,
            "pair_catalog": MODEL_PAIRS.get(args.pair),
            "teacher_gguf": str(teacher_gguf),
            "student_gguf": str(student_gguf),
            "teacher_gguf_sha256": file_sha256(teacher_gguf),
            "student_gguf_sha256": file_sha256(student_gguf),
            "teacher_meta": teacher_meta,
            "student_meta": student_meta,
            "prompts": args.prompts,
            "n_gen": args.n_gen,
            "repetitions": args.repetitions,
            "bench_bin": str(bench_bin),
            "bench_bin_sha256": file_sha256(bench_bin),
            "llama_cpp_commit": git_commit(ROOT / "3rdparty" / "llama.cpp"),
            "cmake_cache_sha256": file_sha256(Path(args.build_dir) / "CMakeCache.txt"),
            "extra_bench_args": args.extra_bench_arg,
            "repo_commit": git_commit(),
            "hardware": cpu_info(),
        },
    )
    write_json(output_dir / "manifest.json", manifest)

    t0 = time.perf_counter()
    teacher_out = run_llama_bench(
        bench_bin=bench_bin,
        model=teacher_gguf,
        threads=args.threads,
        prompts=args.prompts,
        n_gen=args.n_gen,
        repetitions=args.repetitions,
        extra_args=args.extra_bench_arg,
    )
    (output_dir / "teacher_llama_bench.txt").write_text(teacher_out)
    student_out = run_llama_bench(
        bench_bin=bench_bin,
        model=student_gguf,
        threads=args.threads,
        prompts=args.prompts,
        n_gen=args.n_gen,
        repetitions=args.repetitions,
        extra_args=args.extra_bench_arg,
    )
    (output_dir / "student_llama_bench.txt").write_text(student_out)
    elapsed = time.perf_counter() - t0

    teacher_rows = prefer_prefill_rows(parse_llama_bench_output(teacher_out))
    student_rows = prefer_prefill_rows(parse_llama_bench_output(student_out))
    for r in teacher_rows:
        r["role"] = "teacher"
    for r in student_rows:
        r["role"] = "student"

    speedups = compute_speedups(teacher_rows, student_rows)
    write_csv(output_dir / "teacher_throughput.csv", teacher_rows)
    write_csv(output_dir / "student_throughput.csv", student_rows)
    write_csv(output_dir / "speedup.csv", speedups)
    write_json(
        output_dir / "summary.json",
        {
            "elapsed_seconds": elapsed,
            "threads": args.threads,
            "teacher_rows": teacher_rows,
            "student_rows": student_rows,
            "speedups": speedups,
        },
    )

    if not speedups:
        logger.warning(
            "No paired speedup rows parsed. Inspect teacher_llama_bench.txt / student_llama_bench.txt"
        )
    else:
        logger.info("Speedups (student / teacher):")
        for row in speedups:
            logger.info(
                "  %s: teacher=%.2f student=%.2f speedup=%.2fx",
                row["test"],
                row["teacher_tokens_per_sec"],
                row["student_tokens_per_sec"],
                row["speedup"] or float("nan"),
            )
    logger.info("Results written to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
