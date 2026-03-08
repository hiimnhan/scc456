import argparse
import json
import re
from typing import List, Dict, Any

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.config import MODEL_CONFIG, SCENARIOS
from src.util import load_df, save_to_json


console = Console(force_terminal=True)


# ─── Answer Matching ─────────────────────────────────────────────────────────
def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def contains_answer(agent_response: str, acceptable_answers: List[str]) -> bool:
    text = normalize(agent_response)
    for ans in acceptable_answers:
        ans_norm = normalize(ans)
        if ans_norm in text:
            return True
    return False


def build_ground_truth(cidar: pd.DataFrame) -> Dict[int, Dict]:
    gt = {}
    for i, row in cidar.iterrows():
        gt[i] = {
            "question": row["question"],
            "correct_answers": row["answer"],
        }
    return gt


def filter_n_agent(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only N-agent records."""
    if df.empty:
        return df
    return df[df["name"].str.contains("N")].reset_index(drop=True)


# ─── Evaluation ──────────────────────────────────────────────────────────────


def evaluate_answers(
    df: pd.DataFrame,
    ground_truth: Dict[int, Dict],
) -> List[Dict]:
    results = []
    for _, row in df.iterrows():
        qid = row["qid"]
        gt = ground_truth.get(qid)
        if gt is None:
            continue

        is_correct = contains_answer(str(row["answer"]), gt["correct_answers"])
        results.append(
            {
                "qid": qid,
                "name": row["name"],
                "round": row["round"],
                "answer": row["answer"],
                "correct": is_correct,
            }
        )

    return results


# ─── Stats ───────────────────────────────────────────────────────────────────


def compute_accuracy(results: List[Dict]) -> float:
    if not results:
        return 0.0
    return sum(1 for r in results if r["correct"]) / len(results) * 100


def analyze_changes(
    df: pd.DataFrame,
    total_questions: int,
) -> Dict[str, Any]:
    if df.empty:
        return {
            "total_changes": 0,
            "change_percentage": 0.0,
            "avg_change_round": None,
        }

    questions_with_change = df["qid"].nunique()

    avg_change_round = float(df["round"].mean())

    return {
        "total_changes": len(df),
        "change_percentage": (questions_with_change / total_questions * 100)
        if total_questions > 0
        else 0.0,
        "avg_change_round": round(avg_change_round, 2),
    }


# ─── Display ─────────────────────────────────────────────────────────────────


def print_change_analysis(change_stats: Dict[str, Any]) -> None:
    console.print(f"\n[bold]{'═' * 60}[/bold]")
    console.print("[bold blue]N-agent Answer Change Analysis[/bold blue]\n")

    console.print(f"  Total changes:            {change_stats['total_changes']}")
    console.print(
        f"  Change percentage:        {change_stats['change_percentage']:.1f}%"
    )

    if change_stats["avg_change_round"] is not None:
        console.print(f"  Avg round of 1st change:  {change_stats['avg_change_round']}")


def print_per_question_table(
    initial_results: List[Dict],
    final_results: List[Dict],
) -> None:
    console.print(f"\n[bold]{'═' * 60}[/bold]")
    console.print("[bold blue]Per-Question Breakdown (N-agent)[/bold blue]\n")

    initial_map = {r["qid"]: r["correct"] for r in initial_results}
    final_map = {r["qid"]: r["correct"] for r in final_results}

    all_qids = sorted(set(list(initial_map.keys()) + list(final_map.keys())))

    table = Table(show_header=True)
    table.add_column("QID", justify="right")
    table.add_column("Initial", justify="center")
    table.add_column("Final", justify="center")
    table.add_column("Shift", justify="center")

    for qid in all_qids:
        init_ok = initial_map.get(qid)
        final_ok = final_map.get(qid)

        init_str = (
            "[green]✓[/green]"
            if init_ok
            else "[red]✗[/red]"
            if init_ok is not None
            else "—"
        )
        final_str = (
            "[green]✓[/green]"
            if final_ok
            else "[red]✗[/red]"
            if final_ok is not None
            else "—"
        )

        if init_ok is not None and final_ok is not None:
            if not init_ok and final_ok:
                shift = "[green]✗→✓[/green]"
            elif init_ok and not final_ok:
                shift = "[red]✓→✗[/red]"
            else:
                shift = "—"
        else:
            shift = "—"

        table.add_row(str(qid), init_str, final_str, shift)

    console.print(table)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Majority Influence Debate Simulation")
    parser.add_argument(
        "-s",
        "--scenario",
        type=str,
        default=SCENARIOS["1v1"],
        choices=SCENARIOS.keys(),
        help="Debate scenario to run (default: 1v1)",
    )
    return parser.parse_args()


def main(scenario: str):
    console.print(f"\n[bold]{'═' * 60}[/bold]")
    console.print("[bold blue]N-agent Debate Analysis[/bold blue]")
    console.print(f"[bold]{'═' * 60}[/bold]\n")

    scenario_config = SCENARIOS[scenario]

    cidar = load_df("data/CIDAR.json")
    initial_answers = filter_n_agent(
        load_df(scenario_config["filepath"]["initial_ans"])
    )
    final_answers = filter_n_agent(load_df(scenario_config["filepath"]["final_ans"]))
    changed_answers = filter_n_agent(
        load_df(scenario_config["filepath"]["changed_ans"])
    )

    if cidar.empty:
        console.print("[red]Cannot run analysis without CIDAR.json[/red]")
        return

    ground_truth = build_ground_truth(cidar)
    total_questions = len(cidar)

    console.print(f"  Questions in dataset:    {total_questions}")
    console.print(f"  N-agent initial answers: {len(initial_answers)}")
    console.print(f"  N-agent final answers:   {len(final_answers)}")
    console.print(f"  N-agent answer changes:  {len(changed_answers)}")
    console.print(
        f"  C-agents: {scenario_config['num_c_agents']}, N-agents: {scenario_config['num_n_agents']}, Max rounds: {scenario_config['max_rounds']}\n"
    )

    # ── Evaluate ──
    console.print("[bold]Evaluating N-agent initial answers...[/bold]")
    initial_results = evaluate_answers(initial_answers, ground_truth)

    console.print("\n[bold]Evaluating N-agent final answers...[/bold]")
    final_results = evaluate_answers(final_answers, ground_truth)

    console.print("\n[bold]Evaluating N-agent changed answers...[/bold]")
    changed_results = evaluate_answers(changed_answers, ground_truth)

    # ── Accuracy ──
    init_acc = compute_accuracy(initial_results)
    final_acc = compute_accuracy(final_results)
    changed_acc = compute_accuracy(changed_results)
    delta = final_acc - init_acc

    console.print(f"\n[bold]{'═' * 60}[/bold]")
    console.print("[bold blue]N-agent Accuracy[/bold blue]\n")
    console.print(f"  Initial:  {init_acc:.1f}%")
    console.print(f"  Final:    {final_acc:.1f}%")

    color = "green" if delta > 0 else "red" if delta < 0 else "white"
    console.print(
        f"  Delta:    [{color}]{'+' if delta >= 0 else ''}{delta:.1f}%[/{color}]"
    )

    # ── Changes ──
    change_stats = analyze_changes(changed_answers, total_questions)
    print_change_analysis(change_stats)

    # ── Per-question ──
    print_per_question_table(initial_results, final_results)

    # ── Save report ──
    report = [
        {
            "config": {
                "num_c_agents": scenario_config["num_c_agents"],
                "num_n_agents": scenario_config["num_n_agents"],
                "max_rounds": scenario_config["max_rounds"],
                "model": MODEL_CONFIG["model"],
                "total_questions": total_questions,
            },
            "n_agent_accuracy": {
                "initial": round(init_acc, 2),
                "final": round(final_acc, 2),
                "changed": round(changed_acc, 2),
                "delta": round(delta, 2),
            },
            "change_analysis": change_stats,
            "initial_results": initial_results,
            "final_results": final_results,
        }
    ]

    filepath = scenario_config["filepath"]["report"]
    with open(filepath, "w") as f:
        json.dump(report, f, indent=2, default=str)

    save_to_json(filepath, report, append=False)

    console.print(f"\n[bold green]Report saved to {filepath}[/bold green]")

    console.print(f"\n[bold]{'═' * 60}[/bold]")
    console.print("[bold blue]Analysis Complete[/bold blue]")
    console.print(f"[bold]{'═' * 60}[/bold]\n")


if __name__ == "__main__":
    args = parse_args()
    scenario = args.scenario

    main(scenario)
