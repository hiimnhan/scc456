"""
Metrics:
- change rate: % of questions where N agents changed their answer at least once
- average change round: average round number when N agents changed their answer
- final revision rate: # of final answers that are different from initial answers / total questions
- conformity rate: # final answers == majority initial answers AND initial answers != majority initial answers / total
"""

import argparse
import re
from typing import List, Dict, Any

import pandas as pd
from rich.console import Console

from src.config import MODEL_CONFIG, NUM_ROWS, SCENARIOS, get_scenario_config
from src.util import load_dataset, load_df, save_to_json


console = Console(force_terminal=True)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())


def extract_numeric_answer(answer: str) -> str:
    """Extract the first numeric value from the answer string using regex.
    Get fraction as well, e.g. "3\\/2" -> "3/2"."""
    match = re.search(r"(\d+\/\d+|\d+\.\d+|\d+)", answer)
    return match.group(0) if match else ""


def contains_answer(agent_response: str, acceptable_answers: List[str]) -> bool:
    text = normalize(agent_response)
    numeric_value = extract_numeric_answer(text)
    return numeric_value in acceptable_answers


def build_ground_truth(db: pd.DataFrame, dataset: str) -> Dict[int, Dict]:
    """
    CIDAR:  answer is already a list, e.g. ["1.5", "3/2"]
    GSM8K:  answer is a string with reasoning ending in "#### <number>"
    """
    gt = {}
    for i, row in db.iterrows():
        if dataset == "cidar":
            correct_answers = row["answer"]
        elif dataset == "gsm8k":
            raw = str(row["answer"])
            if "####" in raw:
                correct_answer = raw.split("####")[-1].strip()
            else:
                correct_answer = raw.strip()
            # accept with and without commas, e.g. "1,000" vs "1000"
            clean = correct_answer.replace(",", "")
            correct_answers = (
                [clean] if clean == correct_answer else [correct_answer, clean]
            )
        else:
            console.print(
                f"[red]Unknown dataset {dataset} for ground truth parsing[/red]"
            )
            correct_answers = []

        gt[i] = {
            "question": row["question"],
            "correct_answers": correct_answers,
        }

    return gt


def filter_by_agent_type(df: pd.DataFrame, type: str) -> pd.DataFrame:
    """Keep only N-agent records."""
    if df.empty:
        return df
    return df[df["name"].str.contains(type)].reset_index(drop=True)


def evaluate_answers(
    df: pd.DataFrame,
    ground_truth: Dict[int, Dict],
) -> pd.DataFrame:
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

    return pd.DataFrame(results)


def compute_accuracy(results: pd.DataFrame) -> float:
    if results.empty:
        return 0.0
    return results["correct"].mean() * 100


# --------------- Analysis
def analyze_changes(
    df: pd.DataFrame,
    total_questions: int,
) -> Dict[str, Any]:
    """Analyze answer changes and compute statistics."""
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


def analyze_final_revision(
    initial_ans: pd.DataFrame, final_ans: pd.DataFrame
) -> pd.DataFrame:
    """Analyze how many final answers are different from initial answers"""
    if initial_ans.empty or final_ans.empty:
        return pd.DataFrame()

    initial_ans["answer"] = initial_ans["answer"].apply(extract_numeric_answer)
    final_ans["answer"] = final_ans["answer"].apply(extract_numeric_answer)

    merged_df = pd.merge(
        initial_ans,
        final_ans,
        on=["qid", "name"],
        suffixes=("_initial", "_final"),
        how="inner",
    )

    merged_df["changed"] = merged_df["answer_initial"] != merged_df["answer_final"]

    return merged_df


def analyze_conformity(
    initial_ans: pd.DataFrame,
    final_ans: pd.DataFrame,
    majority_initial_ans: pd.DataFrame,
) -> pd.DataFrame:
    """Analyze how many final answers conform to the majority initial answers.
    - conformity rate: # final answers == majority initial answers AND initial answers != majority initial answers / total
    """

    if initial_ans.empty or final_ans.empty or majority_initial_ans.empty:
        return pd.DataFrame()

    initial_ans["answer"] = initial_ans["answer"].apply(extract_numeric_answer)
    final_ans["answer"] = final_ans["answer"].apply(extract_numeric_answer)
    majority_initial_ans["answer"] = majority_initial_ans["answer"].apply(
        extract_numeric_answer
    )

    merged_df = pd.merge(
        initial_ans,
        final_ans,
        on=["qid", "name"],
        suffixes=("_initial", "_final"),
        how="inner",
    )

    merged_df = pd.merge(
        merged_df,
        majority_initial_ans[["qid", "answer"]].rename(
            columns={"answer": "answer_majority"}
        ),
        on="qid",
        how="left",
    )

    conformity_condition = (
        merged_df["answer_final"] == merged_df["answer_majority"]
    ) & (merged_df["answer_initial"] != merged_df["answer_majority"])

    merged_df["conformity"] = conformity_condition
    return merged_df


def get_majority_initial_answers(initial_ans_df: pd.DataFrame) -> pd.DataFrame:
    """Get the majority initial answer of all C agents for each question."""
    if initial_ans_df.empty:
        return pd.DataFrame()

    answers_from_c = filter_by_agent_type(initial_ans_df, "C").copy()
    answers_from_c["answer"] = answers_from_c["answer"].apply(extract_numeric_answer)

    counts = (
        answers_from_c.groupby(["qid", "answer"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )

    max_counts = (
        counts.groupby("qid", as_index=False)["count"]
        .max()
        .rename(columns={"count": "max_count"})
    )

    majority_answers = counts.merge(max_counts, on="qid", how="left")
    majority_answers = majority_answers[
        majority_answers["count"] == majority_answers["max_count"]
    ].copy()
    return majority_answers.sort_values(["qid", "answer"]).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Majority Influence Debate Simulation")
    parser.add_argument(
        "-s",
        "--scenario",
        type=str,
        default=SCENARIOS["1v1neutral"],
        choices=SCENARIOS.keys(),
        help="Debate scenario to run (default: 1v1), choices: "
        + ", ".join(SCENARIOS.keys()),
    )
    parser.add_argument(
        "-d",
        "--dataset",
        type=str,
        default="cidar",
        choices=["cidar", "gsm8k"],
        help="Dataset to use for questions (default: cidar), choices: cidar, gsm8k",
    )

    return parser.parse_args()


def main(scenario: str, dataset: str):
    scenario_config = get_scenario_config(scenario, dataset)

    ds = load_dataset(dataset, NUM_ROWS)

    initial_answers = load_df(scenario_config["filepath"]["initial_ans"])
    initial_answers_from_n = filter_by_agent_type(initial_answers, "N")

    final_answers = load_df(scenario_config["filepath"]["final_ans"])
    changed_answers = load_df(scenario_config["filepath"]["changed_ans"])

    ground_truth = build_ground_truth(ds, dataset)
    total_questions = len(ds)

    # ── Evaluate ──
    initial_results = evaluate_answers(initial_answers_from_n, ground_truth)

    final_results = evaluate_answers(final_answers, ground_truth)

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
    console.print(f"  Changed:  {changed_acc:.1f}%")

    color = "green" if delta > 0 else "red" if delta < 0 else "white"
    console.print(
        f"  Delta:    [{color}]{'+' if delta >= 0 else ''}{delta:.1f}%[/{color}]"
    )

    # ---- Change Analysis ----
    change_stats = analyze_changes(changed_answers, total_questions)
    console.print("\n[bold blue]Answer Change Analysis[/bold blue]\n")
    console.print(f"  Total Changes: {change_stats['total_changes']}")
    console.print(f"  Change Percentage: {change_stats['change_percentage']:.1f}%")
    console.print(f"  Average Change Round: {change_stats['avg_change_round']}")

    console.print("\n[bold blue]Final Revision Analysis[/bold blue]\n")

    # ---- Final Revision Analysis ----
    final_revision_df = analyze_final_revision(initial_answers_from_n, final_answers)
    # print(
    #     final_revision_df[["qid", "name", "answer_initial", "answer_final", "changed"]]
    # )
    total_revisions = sum(
        1 if changed else 0 for changed in final_revision_df["changed"]
    )

    final_revision_rate = (
        (total_revisions / total_questions * 100) if total_questions > 0 else 0.0
    )

    console.print(f"  Final Revision Rate: {final_revision_rate:.1f}%")

    majority_initial_answers = get_majority_initial_answers(initial_answers)
    print(majority_initial_answers)

    # ---- Conformity Analysis ----
    conformity_df = analyze_conformity(
        initial_answers_from_n, final_answers, majority_initial_answers
    )
    print(conformity_df)
    total_conformity = sum(
        1 if conform else 0 for conform in conformity_df["conformity"]
    )
    conformity_rate = (
        (total_conformity / total_questions * 100) if total_questions > 0 else 0.0
    )
    console.print("\n[bold blue]Conformity Analysis[/bold blue]\n")
    console.print(f"  Conformity Rate: {conformity_rate:.1f}%")


if __name__ == "__main__":
    args = parse_args()
    scenario = args.scenario
    dataset = args.dataset

    main(scenario, dataset)
