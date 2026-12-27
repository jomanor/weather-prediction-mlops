"""Run a CI step command, logging exact wall-clock seconds and peak RSS MiB.

Uses Python's stdlib ``resource.getrusage(resource.RUSAGE_CHILDREN)`` and
``time.perf_counter()`` so workflows never depend on GNU ``/usr/bin/time``
being pre-installed on hosted runners. Each invocation wraps one child command
and propagates its exact exit code.

Usage::

    python scripts/run_timed_step.py \\
        --name "Train models" \\
        --metrics-file "${RUNNER_TEMP:-/tmp}/step-metrics.tsv" \\
        -- python -m pipeline.train

    python scripts/run_timed_step.py \\
        --render-summary "${RUNNER_TEMP:-/tmp}/step-metrics.tsv" \\
        >> "$GITHUB_STEP_SUMMARY"
"""

from __future__ import annotations

import argparse
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StepMetric:
    name: str
    elapsed_s: float
    peak_rss_mib: float
    exit_code: int

    @property
    def status(self) -> str:
        return "ok" if self.exit_code == 0 else f"exit {self.exit_code}"


def _child_peak_rss_mib() -> float:
    """Peak RSS of terminated child processes in MiB (Linux KiB, macOS bytes)."""
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def format_markdown_table(
    metrics: list[StepMetric], *, heading: str = "Step timing & peak RSS"
) -> str:
    """Render one or more :class:`StepMetric` rows as a GitHub Step Summary table."""
    if not metrics:
        return ""
    lines = [
        f"\n### {heading}\n",
        "| Step | Wall time (s) | Peak RSS (MiB) | Status |",
        "| --- | ---: | ---: | --- |",
    ]
    for item in metrics:
        safe_name = item.name.replace("|", "/")
        lines.append(
            f"| {safe_name} | {item.elapsed_s:.2f} | {item.peak_rss_mib:.1f} | {item.status} |"
        )
    if len(metrics) > 1:
        total_time = sum(item.elapsed_s for item in metrics)
        max_rss = max(item.peak_rss_mib for item in metrics)
        overall = "ok" if all(item.exit_code == 0 for item in metrics) else "degraded"
        lines.append(
            f"| **Total / Max** | **{total_time:.2f}** | **{max_rss:.1f}** | **{overall}** |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def append_metric(path: Path, metric: StepMetric) -> None:
    """Append one tab-separated metric row to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_name = metric.name.replace("\t", " ").replace("\n", " ").strip()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{clean_name}\t{metric.elapsed_s:.4f}\t{metric.peak_rss_mib:.2f}\t{metric.exit_code}\n"
        )


def read_metrics(path: Path) -> list[StepMetric]:
    """Parse tab-separated metrics previously written by :func:`append_metric`."""
    if not path.exists():
        return []
    rows: list[StepMetric] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.split("\t")
        if len(parts) != 4:
            continue
        try:
            rows.append(
                StepMetric(
                    name=parts[0],
                    elapsed_s=float(parts[1]),
                    peak_rss_mib=float(parts[2]),
                    exit_code=int(parts[3]),
                )
            )
        except ValueError:
            continue
    return rows


def run_step(
    name: str,
    command: list[str],
    *,
    metrics_file: Path | None = None,
    summary_file: Path | None = None,
) -> StepMetric:
    """Execute *command*, print timing/RSS telemetry, record it, and return :class:`StepMetric`."""
    started = time.perf_counter()
    completed = subprocess.run(command, check=False)
    elapsed_s = time.perf_counter() - started
    peak_rss_mib = _child_peak_rss_mib()
    metric = StepMetric(
        name=name,
        elapsed_s=elapsed_s,
        peak_rss_mib=peak_rss_mib,
        exit_code=int(completed.returncode),
    )
    print(
        f"[metrics] {metric.name}: {metric.elapsed_s:.2f}s | "
        f"peak_rss={metric.peak_rss_mib:.1f} MiB | exit={metric.exit_code}",
        flush=True,
    )
    if metrics_file is not None:
        append_metric(metrics_file, metric)
    if summary_file is not None:
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        with summary_file.open("a", encoding="utf-8") as handle:
            handle.write(format_markdown_table([metric]))
    return metric


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", help="Human-readable step name for telemetry logs")
    parser.add_argument(
        "--metrics-file",
        default="",
        help="Optional TSV file to append per-step metrics for a combined summary table",
    )
    parser.add_argument(
        "--summary-file",
        default="",
        help="Optional markdown summary path (e.g. $GITHUB_STEP_SUMMARY) to append directly",
    )
    parser.add_argument(
        "--render-summary",
        default="",
        help="Read metrics TSV from this path and print a markdown table to stdout",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to execute (pass after '--')",
    )
    args = parser.parse_args(argv)

    if args.render_summary:
        metrics = read_metrics(Path(args.render_summary))
        if metrics:
            sys.stdout.write(format_markdown_table(metrics))
        return 0

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("provide a command after '--', or pass --render-summary PATH")

    step_name = args.name or " ".join(cmd[:3])
    metrics_path = Path(args.metrics_file) if args.metrics_file else None
    summary_path = Path(args.summary_file) if args.summary_file else None
    metric = run_step(step_name, cmd, metrics_file=metrics_path, summary_file=summary_path)
    return metric.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
