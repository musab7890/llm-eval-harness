#!/usr/bin/env python3
"""
LLM Eval Harness CLI

Subcommands:
  run       — evaluate a JSONL dataset and produce a scored report
  compare   — regression diff between two saved result files
  metrics   — list available metrics

Examples:
  python eval.py run --dataset datasets/telecom_rag_eval.jsonl
  python eval.py run --dataset datasets/telecom_rag_eval.jsonl \\
      --metrics faithfulness,answer_relevancy \\
      --threshold 0.7 --output results/run_001.json --limit 5
  python eval.py compare results/run_a.json results/run_b.json
  python eval.py metrics
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)


# ── Subcommand handlers ────────────────────────────────────────────────────────

def cmd_metrics(_args: argparse.Namespace) -> int:
    from eval_harness.metrics import ALL_METRICS, REGISTRY
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="Available Metrics", show_lines=True)
    table.add_column("Name", style="bold cyan")
    table.add_column("Requires Reference")
    table.add_column("Description")

    descriptions = {
        "faithfulness": "Claim decomposition: supported_claims / total_claims",
        "answer_relevancy": "Question reverse-engineering: mean similarity of regenerated questions",
        "context_precision": "Per-chunk usefulness: useful_chunks / total_chunks",
        "context_recall": "Fact attribution against reference: attributed_facts / total_facts",
    }

    for name in ALL_METRICS:
        cls = REGISTRY[name]
        table.add_row(
            name,
            "yes" if cls.requires_reference else "no",
            descriptions.get(name, ""),
        )
    console.print(table)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from eval_harness.metrics import ALL_METRICS, get_metrics
    from eval_harness.runner import evaluate
    from eval_harness.reporter import render_report, save_report
    from eval_harness.schema import EvalSample
    from rich.console import Console

    console = Console()

    # Load dataset
    dataset_path = args.dataset
    if not Path(dataset_path).exists():
        console.print(f"[red]Dataset not found: {dataset_path}[/red]")
        return 2

    samples = []
    with open(dataset_path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(EvalSample.model_validate(json.loads(line)))
            except Exception as exc:
                console.print(f"[red]Line {lineno}: invalid sample — {exc}[/red]")
                return 2

    if not samples:
        console.print("[red]Dataset is empty.[/red]")
        return 2

    if args.limit:
        samples = samples[: args.limit]

    # Resolve metrics
    metric_names = (
        [m.strip() for m in args.metrics.split(",")]
        if args.metrics
        else ALL_METRICS
    )
    try:
        metrics = get_metrics(metric_names)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return 2

    # Filter out reference-requiring metrics if no samples have references
    has_any_reference = any(s.reference for s in samples)
    if not has_any_reference:
        skipped = [m.name for m in metrics if m.requires_reference]
        if skipped:
            console.print(
                f"[yellow]No samples have 'reference' — skipping: {skipped}[/yellow]"
            )
            metrics = [m for m in metrics if not m.requires_reference]

    if not metrics:
        console.print("[red]No metrics to run.[/red]")
        return 2

    console.print(
        f"\n[bold]Running {len(metrics)} metric(s) on {len(samples)} sample(s)[/bold]"
        f" — model: [cyan]{args.model or 'default'}[/cyan]\n"
    )

    # Override model if specified
    if args.model:
        from eval_harness import config
        config.settings.judge_model = args.model  # type: ignore[attr-defined]

    report = asyncio.run(
        evaluate(
            samples=samples,
            metrics=metrics,
            concurrency=args.concurrency,
            dataset_path=dataset_path,
            threshold=args.threshold,
        )
    )

    render_report(report, threshold=args.threshold)

    if args.output:
        save_report(report, args.output)

    failed = report.failed_threshold()
    if failed:
        return 1  # CI-friendly: exit 1 signals threshold breach
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from eval_harness.reporter import load_report, render_comparison
    from rich.console import Console

    console = Console()

    for path in [args.run_a, args.run_b]:
        if not Path(path).exists():
            console.print(f"[red]File not found: {path}[/red]")
            return 2

    report_a = load_report(args.run_a)
    report_b = load_report(args.run_b)

    no_regression = render_comparison(report_a, report_b, threshold=args.threshold)
    return 0 if no_regression else 1


# ── CLI definition ─────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval",
        description="LLM Eval Harness — stack-agnostic RAG evaluation",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    run_p = sub.add_parser("run", help="Evaluate a JSONL dataset")
    run_p.add_argument("--dataset", required=True, help="Path to eval JSONL file")
    run_p.add_argument(
        "--metrics",
        default=None,
        help="Comma-separated metric names (default: all). "
             "Options: faithfulness,answer_relevancy,context_precision,context_recall",
    )
    run_p.add_argument("--threshold", type=float, default=None,
                       help="Minimum acceptable mean score (exit 1 if breached)")
    run_p.add_argument("--output", default=None,
                       help="Save JSON report to this path (e.g. results/run_001.json)")
    run_p.add_argument("--concurrency", type=int, default=None,
                       help="Max concurrent LLM judge calls (default: from config)")
    run_p.add_argument("--model", default=None,
                       help="Override judge model (default: from config)")
    run_p.add_argument("--limit", type=int, default=None,
                       help="Only evaluate the first N samples (useful for smoke-testing)")

    # compare
    cmp_p = sub.add_parser("compare", help="Regression diff between two result files")
    cmp_p.add_argument("run_a", help="Baseline result JSON")
    cmp_p.add_argument("run_b", help="New result JSON to compare against baseline")
    cmp_p.add_argument("--threshold", type=float, default=None,
                       help="Threshold below which a metric drop is a regression")

    # metrics
    sub.add_parser("metrics", help="List available metrics")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    handlers = {
        "run": cmd_run,
        "compare": cmd_compare,
        "metrics": cmd_metrics,
    }
    exit_code = handlers[args.command](args)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
