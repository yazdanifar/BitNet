#!/usr/bin/env python3
"""Consolidate teacher/student MTEB quality + speed outputs into a single report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "utils") not in sys.path:
    sys.path.insert(0, str(ROOT / "utils"))

from embedding_eval_common import MODEL_PAIRS, write_csv, write_json  # noqa: E402


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _index_by_task(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    return {str(r.get("task")): r for r in rows if r.get("task")}


def _score_percent(value: Any) -> Optional[float]:
    if value is None:
        return None
    score = float(value)
    return score * 100.0 if abs(score) <= 1.0 else score


def merge_quality(run_dir: Path) -> Dict[str, Any]:
    teacher = _load_json(run_dir / "quality_teacher" / "per_task_scores.json") or []
    student = _load_json(run_dir / "quality_student" / "per_task_scores.json") or []
    teacher_cat = _load_json(run_dir / "quality_teacher" / "category_summary.json") or []
    student_cat = _load_json(run_dir / "quality_student" / "category_summary.json") or []
    teacher_timing = _load_json(run_dir / "quality_teacher" / "timing.json") or {}
    student_timing = _load_json(run_dir / "quality_student" / "timing.json") or {}
    teacher_manifest = _load_json(run_dir / "quality_teacher" / "manifest.json") or {}
    student_manifest = _load_json(run_dir / "quality_student" / "manifest.json") or {}

    t_idx = _index_by_task(teacher)
    s_idx = _index_by_task(student)
    tasks = sorted(set(t_idx) | set(s_idx))
    per_task = []
    for task in tasks:
        t = t_idx.get(task, {})
        s = s_idx.get(task, {})
        t_score = _score_percent(t.get("main_score"))
        s_score = _score_percent(s.get("main_score"))
        delta = None
        if t_score is not None and s_score is not None:
            delta = float(s_score) - float(t_score)
        per_task.append(
            {
                "task": task,
                "task_type": s.get("task_type") or t.get("task_type"),
                "teacher_score": t_score,
                "student_score": s_score,
                "score_delta_student_minus_teacher": delta,
                "teacher_wall_seconds": t.get("wall_seconds"),
                "student_wall_seconds": s.get("wall_seconds"),
                "teacher_encode_tokens_per_sec": t.get("encode_tokens_per_sec"),
                "student_encode_tokens_per_sec": s.get("encode_tokens_per_sec"),
                "teacher_encode_texts_per_sec": t.get("encode_texts_per_sec"),
                "student_encode_texts_per_sec": s.get("encode_texts_per_sec"),
            }
        )

    def cat_map(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        return {
            str(r["task_type"]): _score_percent(r["mean_score"])
            for r in rows
            if "task_type" in r and "mean_score" in r
        }

    tc, sc = cat_map(teacher_cat), cat_map(student_cat)
    categories = []
    for key in sorted(set(tc) | set(sc)):
        categories.append(
            {
                "task_type": key,
                "teacher_mean": tc.get(key),
                "student_mean": sc.get(key),
                "delta_student_minus_teacher": (
                    None
                    if tc.get(key) is None or sc.get(key) is None
                    else sc[key] - tc[key]
                ),
            }
        )

    return {
        "per_task": per_task,
        "categories": categories,
        "teacher_timing": teacher_timing,
        "student_timing": student_timing,
        "teacher_manifest": teacher_manifest,
        "student_manifest": student_manifest,
    }


def merge_speed(run_dir: Path) -> Any:
    return _load_json(run_dir / "speed" / "summary.json")


def render_markdown(report: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Teacher vs Student Embedding Benchmark Report")
    lines.append("")
    lines.append(f"- Pair: `{report.get('pair')}`")
    lines.append(f"- Run dir: `{report.get('run_dir')}`")
    catalog = report.get("pair_catalog") or {}
    if catalog:
        lines.append(f"- Teacher: `{catalog.get('teacher_hf')}`")
        lines.append(f"- Student: `{catalog.get('student_hf')}`")
    lines.append("")
    lines.append("## Metric interpretation")
    lines.append("")
    lines.append("- **MTEB quality scores**: task accuracy / main metrics from MTEB.")
    lines.append(
        "- **Task wall time**: full task runtime (data loading + encode + scoring/search)."
    )
    lines.append(
        "- **Encode texts/s & tokens/s**: adapter-measured embedding generation only."
    )
    lines.append(
        "- **llama-bench tokens/s**: controlled synthetic CPU prefill throughput (not MTEB)."
    )
    lines.append("")

    quality = report.get("quality") or {}
    teacher_backend = (quality.get("teacher_manifest") or {}).get("backend")
    student_backend = (quality.get("student_manifest") or {}).get("backend")
    if teacher_backend and student_backend and teacher_backend != student_backend:
        lines.append(
            f"- **Quality backend warning**: teacher uses `{teacher_backend}` while student uses "
            f"`{student_backend}`; score deltas include backend and quantization differences."
        )
    teacher_token_method = (quality.get("teacher_timing") or {}).get("token_count_method")
    student_token_method = (quality.get("student_timing") or {}).get("token_count_method")
    if teacher_token_method and student_token_method and teacher_token_method != student_token_method:
        lines.append(
            "- **Encode token-rate warning**: teacher/student token counts use different methods; "
            "compare controlled `llama-bench` throughput instead."
        )
    if teacher_backend or teacher_token_method:
        lines.append("")
    cats = quality.get("categories") or []
    if cats:
        lines.append("## Category quality summary")
        lines.append("")
        lines.append("| Task type | Teacher | Student | Delta (S-T) |")
        lines.append("|---|---:|---:|---:|")
        for row in cats:
            lines.append(
                "| {task_type} | {teacher_mean} | {student_mean} | {delta_student_minus_teacher} |".format(
                    task_type=row.get("task_type"),
                    teacher_mean=_fmt(row.get("teacher_mean")),
                    student_mean=_fmt(row.get("student_mean")),
                    delta_student_minus_teacher=_fmt(row.get("delta_student_minus_teacher")),
                )
            )
        lines.append("")

    per_task = quality.get("per_task") or []
    if per_task:
        lines.append("## Per-task quality and timing (scores in percent)")
        lines.append("")
        lines.append(
            "| Task | Type | Teacher | Student | Δ | Teacher wall-s | Student wall-s | Teacher tok/s | Student tok/s |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in per_task:
            lines.append(
                "| {task} | {task_type} | {teacher_score} | {student_score} | {delta} | {tw} | {sw} | {tt} | {st} |".format(
                    task=row.get("task"),
                    task_type=row.get("task_type"),
                    teacher_score=_fmt(row.get("teacher_score")),
                    student_score=_fmt(row.get("student_score")),
                    delta=_fmt(row.get("score_delta_student_minus_teacher")),
                    tw=_fmt(row.get("teacher_wall_seconds")),
                    sw=_fmt(row.get("student_wall_seconds")),
                    tt=_fmt(row.get("teacher_encode_tokens_per_sec")),
                    st=_fmt(row.get("student_encode_tokens_per_sec")),
                )
            )
        lines.append("")

    speed = report.get("speed") or {}
    speedups = speed.get("speedups") or []
    if speedups:
        lines.append("## Controlled CPU throughput (llama-bench)")
        lines.append("")
        lines.append("| Test | Teacher tok/s | Student tok/s | Speedup |")
        lines.append("|---|---:|---:|---:|")
        for row in speedups:
            lines.append(
                "| {test} | {teacher_tokens_per_sec} | {student_tokens_per_sec} | {speedup} |".format(
                    test=row.get("test"),
                    teacher_tokens_per_sec=_fmt(row.get("teacher_tokens_per_sec")),
                    student_tokens_per_sec=_fmt(row.get("student_tokens_per_sec")),
                    speedup=_fmt(row.get("speedup")),
                )
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--pair", type=str, default="0.6b")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir)
    report = {
        "pair": args.pair,
        "pair_catalog": MODEL_PAIRS.get(args.pair),
        "run_dir": str(run_dir),
        "quality": merge_quality(run_dir),
        "speed": merge_speed(run_dir),
    }
    write_json(run_dir / "consolidated_report.json", report)
    if report["quality"].get("per_task"):
        write_csv(run_dir / "consolidated_per_task.csv", report["quality"]["per_task"])
    if report["quality"].get("categories"):
        write_csv(run_dir / "consolidated_categories.csv", report["quality"]["categories"])
    md = render_markdown(report)
    (run_dir / "REPORT.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
