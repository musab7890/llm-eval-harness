"""Rich terminal reporting and JSON export for eval results."""

import json
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from .schema import AggregateStats, EvalReport

console = Console()

_PASS_COLOR = "bold green"
_WARN_COLOR = "bold yellow"
_FAIL_COLOR = "bold red"

_DEFAULT_THRESHOLD = 0.7
_WARN_THRESHOLD = 0.5


def _score_color(score: float, threshold: float) -> str:
    if score >= threshold:
        return _PASS_COLOR
    if score >= _WARN_THRESHOLD:
        return _WARN_COLOR
    return _FAIL_COLOR


def render_report(report: EvalReport, threshold: Optional[float] = None) -> None:
    """Print a Rich-formatted summary table to the terminal."""
    t = threshold or report.threshold or _DEFAULT_THRESHOLD

    table = Table(
        title=f"[bold]Eval Report[/bold]  run={report.run_id}  n={report.n_samples}  model={report.model}",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Mean", justify="right")
    table.add_column("Std", justify="right")
    table.add_column("Min", justify="right")
    table.add_column("Max", justify="right")
    table.add_column(f"Pass Rate (≥{t:.2f})", justify="right")
    table.add_column("Errors", justify="right")

    for metric, stats in report.aggregate.items():
        color = _score_color(stats.mean, t)
        table.add_row(
            metric,
            f"[{color}]{stats.mean:.3f}[/{color}]",
            f"{stats.std:.3f}",
            f"{stats.minimum:.3f}",
            f"{stats.maximum:.3f}",
            f"[{color}]{stats.pass_rate(t):.0%}[/{color}]",
            f"[{'red' if stats.error_count else 'dim'}]{stats.error_count}[/{'red' if stats.error_count else 'dim'}]",
        )

    console.print()
    console.print(table)

    failed = report.failed_threshold()
    if failed:
        console.print(
            Panel(
                f"[bold red]THRESHOLD BREACH[/bold red]: {', '.join(failed)} below {t:.2f}",
                style="red",
                expand=False,
            )
        )
    else:
        console.print(
            Panel(
                f"[bold green]All metrics above threshold ({t:.2f})[/bold green]",
                style="green",
                expand=False,
            )
        )
    console.print()


def render_comparison(report_a: EvalReport, report_b: EvalReport, threshold: Optional[float] = None) -> bool:
    """
    Print a regression diff table comparing two eval runs.
    Returns True if no regressions detected (all deltas >= 0).
    """
    t = threshold or _DEFAULT_THRESHOLD
    all_metrics = sorted(set(report_a.aggregate) | set(report_b.aggregate))

    table = Table(
        title=f"[bold]Regression Report[/bold]  A={report_a.run_id}  B={report_b.run_id}",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
    )
    table.add_column("Metric", style="bold")
    table.add_column(f"Run A ({report_a.run_id})", justify="right")
    table.add_column(f"Run B ({report_b.run_id})", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Status", justify="center")

    regressions = []
    for metric in all_metrics:
        a_stats: Optional[AggregateStats] = report_a.aggregate.get(metric)
        b_stats: Optional[AggregateStats] = report_b.aggregate.get(metric)

        a_mean = a_stats.mean if a_stats else None
        b_mean = b_stats.mean if b_stats else None

        if a_mean is None or b_mean is None:
            table.add_row(metric, str(a_mean), str(b_mean), "—", "[dim]N/A[/dim]")
            continue

        delta = b_mean - a_mean
        delta_str = f"{'▲' if delta >= 0 else '▼'} {abs(delta):.3f}"
        if delta >= 0:
            status = "[green]OK[/green]"
        elif b_mean >= t:
            status = "[yellow]WARN[/yellow]"
        else:
            status = "[red]REGRESSED[/red]"
            regressions.append(metric)

        color = "green" if delta >= 0 else ("yellow" if b_mean >= t else "red")
        table.add_row(
            metric,
            f"{a_mean:.3f}",
            f"[{color}]{b_mean:.3f}[/{color}]",
            f"[{color}]{delta_str}[/{color}]",
            status,
        )

    console.print()
    console.print(table)

    if regressions:
        console.print(
            Panel(
                f"[bold red]REGRESSIONS DETECTED[/bold red]: {', '.join(regressions)}",
                style="red",
                expand=False,
            )
        )
        return False

    console.print(Panel("[bold green]No regressions detected[/bold green]", style="green", expand=False))
    return True


def save_report(report: EvalReport, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2))
    console.print(f"[dim]Report saved → {path}[/dim]")


def load_report(path: str) -> EvalReport:
    data = json.loads(Path(path).read_text())
    return EvalReport.model_validate(data)
