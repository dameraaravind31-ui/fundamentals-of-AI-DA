"""
Lab 3 - Descriptive Statistics, Probability & Correlation (CO3)

Uses a student-performance dataset to compute descriptive statistics, simple
and conditional probabilities, and Pearson correlations between variables.
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_CSV = BASE / "student_performance.csv"
CORRELATION_CSV = BASE / "correlation_matrix.csv"
KEY_VARIABLES = ["study_hours", "previous_score", "final_score"]


def load_dataset(path=DATA_CSV):
    df = pd.read_csv(path)
    print("=== 1. Dataset ===")
    print("Shape:", df.shape)
    print(df.head().to_string(index=False))
    print("\nMissing values:", int(df.isna().sum().sum()))
    return df


def descriptive_statistics(df):
    print("\n=== 2. Descriptive statistics ===")
    print(f"{'Variable':<18}{'Mean':>9}{'Median':>9}  {'Mode':<18}{'Variance':>11}{'Std Dev':>10}")
    for col in KEY_VARIABLES:
        values = df[col]
        modes = values.mode().tolist()
        mode_text = ", ".join(str(m) for m in modes[:3])
        if len(modes) > 3:
            mode_text += "..."
        print(
            f"{col:<18}{values.mean():>9.2f}{values.median():>9.2f}  "
            f"{mode_text:<18}{values.var():>11.2f}{values.std():>10.2f}"
        )
    print("\n(Modes may have more than one value when several occur equally often.)")


def probabilities(df):
    print("\n=== 3. Probability ===")
    n = len(df)
    passed = df["passed"].eq("Yes")

    p_pass = passed.sum() / n
    print(f"P(pass)                       = {p_pass:.3f}  ({passed.sum()} of {n})")

    for threshold in (6, 8):
        condition = df["study_hours"] > threshold
        group = df[condition]
        if len(group):
            p = group["passed"].eq("Yes").mean()
            print(
                f"P(pass | study hours > {threshold}) = {p:.3f}"
                f"  ({group['passed'].eq('Yes').sum()} of {len(group)})"
            )

    attendance_condition = df["attendance"] > 85
    group = df[attendance_condition]
    p = group["passed"].eq("Yes").mean()
    print(
        f"P(pass | attendance > 85)    = {p:.3f}"
        f"  ({group['passed'].eq('Yes').sum()} of {len(group)})"
    )


def correlation(df):
    print("\n=== 4. Correlation ===")
    numeric = df[KEY_VARIABLES + ["attendance"]]
    matrix = numeric.corr()
    print(matrix.round(3).to_string())

    with_final = matrix["final_score"].drop("final_score")
    strongest = with_final.abs().idxmax()
    print(
        f"\nStrongest correlation with final_score: {strongest} "
        f"(r = {matrix.loc[strongest, 'final_score']:.3f})"
    )
    matrix.to_csv(CORRELATION_CSV)
    print("Saved correlation matrix to:", CORRELATION_CSV.name)


def main():
    df = load_dataset()
    descriptive_statistics(df)
    probabilities(df)
    correlation(df)


if __name__ == "__main__":
    main()
