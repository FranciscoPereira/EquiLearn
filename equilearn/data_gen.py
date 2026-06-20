"""Synthetic student data generation for EquiLearn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

SCHOOLS = [
    "Riverside Academy",
    "Northgate High",
    "Eastside Community College",
    "Westview University",
    "Central Tech Institute",
]

SCHOOL_PROFILES = [
    # (attendance_mean, quiz_mean, completion_mean, login_mean, forum_mean, risk_rate)
    (0.75, 65, 0.70, 3.5, 5, 0.28),   # Riverside – moderate risk
    (0.85, 75, 0.82, 4.5, 8, 0.18),   # Northgate – lower risk
    (0.60, 55, 0.58, 2.5, 3, 0.40),   # Eastside – higher risk (commuter)
    (0.80, 70, 0.76, 4.0, 6, 0.22),   # Westview – moderate-low
    (0.65, 60, 0.62, 3.0, 4, 0.35),   # Central – moderate-high
]


def generate_school_data(
    school_idx: int,
    n_samples: int = 700,
    seed: int | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed if seed is not None else school_idx * 42)
    att_m, quiz_m, comp_m, login_m, forum_m, risk_rate = SCHOOL_PROFILES[school_idx]

    attendance = np.clip(rng.normal(att_m, 0.12, n_samples), 0, 1)
    avg_quiz = np.clip(rng.normal(quiz_m, 12, n_samples), 0, 100)
    completion = np.clip(rng.normal(comp_m, 0.14, n_samples), 0, 1)
    login_freq = np.clip(rng.normal(login_m, 1.2, n_samples), 0, 7)
    forum_posts = np.clip(rng.poisson(forum_m, n_samples), 0, 20).astype(float)

    # Risk score: weighted combination of features (higher = more at-risk)
    risk_score = (
        0.30 * (1 - attendance)
        + 0.25 * (1 - avg_quiz / 100)
        + 0.20 * (1 - completion)
        + 0.15 * (1 - login_freq / 7)
        + 0.10 * (1 - forum_posts / 20)
    )

    # Shift so target risk_rate is roughly achieved, add noise
    threshold = np.quantile(risk_score, 1 - risk_rate)
    noise = rng.normal(0, 0.04, n_samples)
    at_risk = ((risk_score + noise) >= threshold).astype(int)

    df = pd.DataFrame(
        {
            "student_id": [f"S{school_idx}{i:04d}" for i in range(n_samples)],
            "school": SCHOOLS[school_idx],
            "attendance_rate": attendance.round(4),
            "avg_quiz_score": avg_quiz.round(2),
            "assignment_completion_rate": completion.round(4),
            "login_frequency_per_week": login_freq.round(2),
            "forum_posts_per_week": forum_posts.round(1),
            "at_risk": at_risk,
        }
    )
    return df


def generate_all_schools(output_dir: str = "data", n_samples: int = 700) -> None:
    out = Path(output_dir)
    out.mkdir(exist_ok=True)
    for i, school in enumerate(SCHOOLS):
        df = generate_school_data(i, n_samples=n_samples, seed=i * 100)
        slug = school.lower().replace(" ", "_")
        path = out / f"{slug}.csv"
        df.to_csv(path, index=False)
        print(f"[data_gen] {school}: {len(df)} students → {path}")
    print(f"[data_gen] Done. {len(SCHOOLS)} school datasets saved to '{output_dir}/'")


if __name__ == "__main__":
    generate_all_schools()
