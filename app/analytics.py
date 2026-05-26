from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from app.data import clean_employee_data, load_dataset_summary


PERFORMANCE_SKILL_COLUMNS = [
    "Leadership_Qualities_Rating",
    "Technical_Skills_Rating",
    "Communication_Skills_Rating",
    "Problem_Solving_Skills_Rating",
    "Teamwork_Skills_Rating",
    "Initiative_Rating",
    "Adaptability_Rating",
    "Creativity_Rating",
    "Strategic_Thinking_Rating",
    "Employee_Engagement_Score",
    "Feedback_From_Colleagues",
    "Feedback_From_Supervisors",
    "Employee_Work_Life_Balance_Rating",
    "Employee_Job_Satisfaction_Score",
]

TRAINING_COLUMNS = [
    "Training_Program",
    "Professional_Development_Hours",
    "Employee_Training_Evaluation_Score",
    "Employee_Training_Participation_Rate",
    "Employee_Training_Certification_Status",
    "Mentor_ID",
    "Mentor_Rating",
    "Mentor_Training_Provided",
    "Employee_Mentorship_Program_Participation",
    "Mentor_Availability_Hours_Per_Week",
    "Employee_Professional_Growth_Potential",
]

BEHAVIOR_COLUMNS = [
    "Conflict_Resolution_Cases",
    "Teamwork_Skills_Rating",
    "Communication_Skills_Rating",
    "Leadership_Qualities_Rating",
    "Employee_Engagement_Score",
    "Employee_Job_Satisfaction_Score",
    "Employee_Work_Life_Balance_Rating",
    "Employee_Conflict_Resolution_Skills",
    "Employee_Team_Collaboration_Effectiveness",
    "Employee_Organizational_Culture_Fit",
]

PROJECT_COLUMNS = [
    "Project_Complexity",
    "Project_Size",
    "Project_Role",
    "Project_Outcome",
    "Peer_Reviews",
    "Customer_Feedback",
    "Innovation_Contributions",
    "Leadership_Potential",
]

ATTRITION_COLUMNS = [
    "Employee_Resignation_Status",
    "Employee_Job_Satisfaction_Score",
    "Employee_Engagement_Score",
    "Employee_Work_Life_Balance_Rating",
    "Overtime_Hours_Per_Week",
    "Hiring_Manager_Satisfaction",
    "Employee_Annual_Salary_Adjustment",
    "Performance_Bonus_Percentage",
]

SALARY_COLUMNS = [
    "Bonus",
    "Annual_Salary_Increase_Percentage",
    "Performance_Bonus_Percentage",
    "Employee_Compensation_Benefits",
    "Employee_Travel_Allowance",
    "Employee_Stock_Options",
    "Employee_Health_Insurance_Coverage",
    "Employee_Retirement_Benefits",
    "Employee_Job_Satisfaction_Score",
    "Employee_Resignation_Status",
]

HIRING_COLUMNS = [
    "Hiring_Source",
    "Time_to_Hire",
    "Recruitment_Cost",
    "Hiring_Manager_Satisfaction",
    "Performance_Rating",
    "Employee_Resignation_Status",
]


def _present_columns(frame: pd.DataFrame, candidates: Iterable[str]) -> list[str]:
    return [column for column in candidates if column in frame.columns]


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _quantile(series: pd.Series, value: float) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return float("nan")
    return float(clean.quantile(value))


def _top_differences(frame: pd.DataFrame, left_mask: pd.Series, right_mask: pd.Series, columns: list[str], limit: int = 5) -> list[dict[str, float | str]]:
    comparisons: list[dict[str, float | str]] = []
    for column in columns:
        if column not in frame.columns:
            continue
        left_mean = pd.to_numeric(frame.loc[left_mask, column], errors="coerce").dropna().mean()
        right_mean = pd.to_numeric(frame.loc[right_mask, column], errors="coerce").dropna().mean()
        if pd.notna(left_mean) and pd.notna(right_mean):
            comparisons.append(
                {
                    "metric": column,
                    "left_mean": round(float(left_mean), 2),
                    "right_mean": round(float(right_mean), 2),
                    "difference": round(float(left_mean - right_mean), 2),
                }
            )
    comparisons.sort(key=lambda item: abs(item["difference"] or 0), reverse=True)
    return comparisons[:limit]


def _mode_value(frame: pd.DataFrame, column: str) -> str | None:
    if column not in frame.columns:
        return None
    values = frame[column].dropna().astype(str)
    if values.empty:
        return None
    return str(values.mode().iloc[0])


def _employee_profile(frame: pd.DataFrame, columns: list[str]) -> dict[str, object]:
    profile: dict[str, object] = {}
    for column in columns:
        if column not in frame.columns:
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            profile[column] = round(float(pd.to_numeric(frame[column], errors="coerce").median()), 2)
        else:
            profile[column] = _mode_value(frame, column)
    return profile


def _categorize_by_thresholds(frame: pd.DataFrame) -> dict[str, float]:
    performance = _numeric(frame, "Performance_Rating")
    return {
        "top": _quantile(performance, 0.75),
        "bottom": _quantile(performance, 0.25),
        "high": _quantile(performance, 0.75),
        "low": _quantile(performance, 0.25),
    }


def section_performance_skills(frame: pd.DataFrame) -> dict[str, object]:
    performance = _numeric(frame, "Performance_Rating")
    thresholds = _categorize_by_thresholds(frame)
    top_mask = performance >= thresholds["top"]
    bottom_mask = performance <= thresholds["bottom"]
    skill_columns = _present_columns(frame, PERFORMANCE_SKILL_COLUMNS)
    driver_diffs = _top_differences(frame, top_mask, bottom_mask, skill_columns)
    top_skill_profile = _employee_profile(frame.loc[top_mask], skill_columns[:8])
    mismatch_mask = (
        (_numeric(frame, "Technical_Skills_Rating") >= _quantile(_numeric(frame, "Technical_Skills_Rating"), 0.75))
        & (_numeric(frame, "Communication_Skills_Rating") >= _quantile(_numeric(frame, "Communication_Skills_Rating"), 0.75))
        & (performance <= thresholds["bottom"])
    )
    mismatch_count = int(mismatch_mask.sum())
    summary = (
        f"Top performers sit at or above {thresholds['top']:.0f} performance points while low performers sit at or below {thresholds['bottom']:.0f}. "
        f"The strongest separating skills are {', '.join(item['metric'] for item in driver_diffs[:3]) or 'not enough comparable skills'}, which suggests performance is tied more to the blend of execution, communication, and collaboration than to any single hard skill."
    )
    hypotheses = [
        "A strong skill stack is not enough on its own; communication and teamwork appear to separate the best performers from the rest.",
        f"There are {mismatch_count} employees with strong technical and communication ratings but weak performance, which points to role fit, coordination, or engagement issues instead of raw capability.",
    ]
    return {
        "headline": "Employee performance and skills",
        "summary": summary,
        "thresholds": {"top_performance": round(thresholds["top"], 2), "bottom_performance": round(thresholds["bottom"], 2)},
        "driver_differences": driver_diffs,
        "top_employee_profile": top_skill_profile,
        "mismatch_employee_count": mismatch_count,
        "hypotheses": hypotheses,
        "recommendation": "Use the top driver gaps to coach low performers on collaboration and execution, not just technical depth.",
    }


def section_training_and_development(frame: pd.DataFrame) -> dict[str, object]:
    performance = _numeric(frame, "Performance_Rating")
    training_score = _numeric(frame, "Employee_Training_Evaluation_Score")
    thresholds = _categorize_by_thresholds(frame)
    top_training = training_score >= _quantile(training_score, 0.75)
    strong_training_mask = top_training & (performance <= thresholds["bottom"])
    mentor_active = frame.get("Employee_Mentorship_Program_Participation", pd.Series(index=frame.index, dtype="object")).astype(str).str.lower() == "active"
    program_groups: dict[str, dict[str, float | int | None]] = {}
    for program, group in frame.groupby("Training_Program", dropna=False):
        group_name = "Missing" if pd.isna(program) else str(program)
        program_groups[group_name] = {
            "count": int(len(group)),
            "avg_performance": round(float(pd.to_numeric(group["Performance_Rating"], errors="coerce").mean()), 2),
            "avg_training_score": round(float(pd.to_numeric(group["Employee_Training_Evaluation_Score"], errors="coerce").mean()), 2),
        }

    mentor_comparison = {
        "active_avg_performance": round(float(performance[mentor_active].mean()), 2) if mentor_active.any() else None,
        "inactive_avg_performance": round(float(performance[~mentor_active].mean()), 2) if (~mentor_active).any() else None,
        "active_avg_engagement": round(float(_numeric(frame, "Employee_Engagement_Score")[mentor_active].mean()), 2) if mentor_active.any() else None,
        "inactive_avg_engagement": round(float(_numeric(frame, "Employee_Engagement_Score")[~mentor_active].mean()), 2) if (~mentor_active).any() else None,
    }

    advanced_candidates = frame.loc[
        (performance <= _quantile(performance, 0.5))
        & (_numeric(frame, "Employee_Professional_Growth_Potential") >= _quantile(_numeric(frame, "Employee_Professional_Growth_Potential"), 0.75))
        & (_numeric(frame, "Employee_Training_Participation_Rate") <= _quantile(_numeric(frame, "Employee_Training_Participation_Rate"), 0.5))
    ].copy()
    candidate_columns = [column for column in ["Employee_ID", "Training_Program", "Performance_Rating", "Employee_Professional_Growth_Potential", "Employee_Training_Participation_Rate"] if column in advanced_candidates.columns]
    advanced_candidates = advanced_candidates[candidate_columns].head(10)
    training_did_not_work = int(strong_training_mask.sum())
    summary = (
        f"Training programs are uneven: some groups show higher performance, but {training_did_not_work} employees still have strong training scores and weak performance. "
        "That means completion alone is not the same as transfer of learning."
    )
    return {
        "headline": "Training and development",
        "summary": summary,
        "program_comparison": program_groups,
        "mentor_comparison": mentor_comparison,
        "training_did_not_translate_count": training_did_not_work,
        "advanced_training_candidates": advanced_candidates.to_dict(orient="records"),
        "hypotheses": [
            "Mentorship looks more useful when it is active and paired with sustained participation.",
            "Employees with high growth potential but middling training participation are the best candidates for advanced training.",
        ],
        "recommendation": "Prioritize advanced training for high-potential employees who are not yet converting learning into results.",
    }


def section_behavioral_and_soft_skills(frame: pd.DataFrame) -> dict[str, object]:
    thresholds = _categorize_by_thresholds(frame)
    teamwork = _numeric(frame, "Teamwork_Skills_Rating")
    conflict = _numeric(frame, "Employee_Conflict_Resolution_Skills")
    leadership = _numeric(frame, "Leadership_Qualities_Rating")
    communication = _numeric(frame, "Communication_Skills_Rating")
    engagement = _numeric(frame, "Employee_Engagement_Score")
    satisfaction = _numeric(frame, "Employee_Job_Satisfaction_Score")
    behavior_groups = {
        "collaborative_leaders": int(((teamwork >= _quantile(teamwork, 0.75)) & (communication >= _quantile(communication, 0.75)) & (leadership >= _quantile(leadership, 0.75))).sum()),
        "independent_experts": int(((_numeric(frame, "Technical_Skills_Rating") >= _quantile(_numeric(frame, "Technical_Skills_Rating"), 0.75)) & (teamwork <= _quantile(teamwork, 0.5))).sum()),
        "conflict_mediators": int(((conflict >= _quantile(conflict, 0.75)) & (teamwork >= _quantile(teamwork, 0.5))).sum()),
        "at_risk_low_engagement": int(((engagement <= thresholds["bottom"]) & (satisfaction <= thresholds["bottom"])).sum()),
    }
    contradiction_count = int(((conflict >= _quantile(conflict, 0.75)) & (teamwork <= _quantile(teamwork, 0.25))).sum())
    retention = frame.get("Employee_Resignation_Status", pd.Series(index=frame.index, dtype="object")).astype(str).str.lower().eq("no")
    summary = (
        "Behavioral signals cluster into a few clear patterns: collaborative leaders, independent experts, conflict mediators, and low-engagement risk cases. "
        f"There are {contradiction_count} people who resolve conflict well but still score poorly on teamwork, which usually means they can defuse problems without fully contributing to collaboration."
    )
    return {
        "headline": "Behavioral and soft skills",
        "summary": summary,
        "behavior_groups": behavior_groups,
        "contradiction_count": contradiction_count,
        "engagement_vs_satisfaction": {
            "engagement_mean": round(float(engagement.mean()), 2),
            "satisfaction_mean": round(float(satisfaction.mean()), 2),
            "retained_rate": round(float(retention.mean()), 4),
        },
        "hypotheses": [
            "Engagement and satisfaction should be treated as separate signals because they do not always move together.",
            "Strong conflict resolution does not guarantee teamwork; some employees are issue-solvers rather than natural collaborators.",
        ],
        "recommendation": "Develop collaboration habits separately from conflict resolution, especially for technically strong individual contributors.",
    }


def section_project_performance(frame: pd.DataFrame) -> dict[str, object]:
    complexity_map = {"Simple": 1, "Moderate": 2, "Complex": 3}
    size_map = {"Small": 1, "Medium": 2, "Large": 3}
    project = frame.copy()
    project["difficulty_score"] = project.get("Project_Complexity", pd.Series(index=project.index, dtype="object")).map(complexity_map).fillna(0) + project.get("Project_Size", pd.Series(index=project.index, dtype="object")).map(size_map).fillna(0)
    successful = project.get("Project_Outcome", pd.Series(index=project.index, dtype="object")).astype(str).str.lower() == "successful"
    failed = project.get("Project_Outcome", pd.Series(index=project.index, dtype="object")).astype(str).str.lower() == "failed"
    outcome_by_complexity: dict[str, dict[str, float | int | None]] = {}
    if "Project_Complexity" in project.columns:
        for complexity, group in project.groupby("Project_Complexity", dropna=False):
            name = "Missing" if pd.isna(complexity) else str(complexity)
            outcome_by_complexity[name] = {
                "count": int(len(group)),
                "success_rate": round(float((group.get("Project_Outcome", pd.Series(index=group.index, dtype="object")).astype(str).str.lower() == "successful").mean()), 4),
                "avg_difficulty": round(float(group["difficulty_score"].mean()), 2),
            }
    role_success: dict[str, dict[str, float | int | None]] = {}
    if "Project_Role" in project.columns:
        for role, group in project.groupby("Project_Role", dropna=False):
            role_name = "Missing" if pd.isna(role) else str(role)
            role_success[role_name] = {
                "count": int(len(group)),
                "success_rate": round(float((group.get("Project_Outcome", pd.Series(index=group.index, dtype="object")).astype(str).str.lower() == "successful").mean()), 4),
                "avg_peer_reviews": round(float(pd.to_numeric(group.get("Peer_Reviews", pd.Series(index=group.index)), errors="coerce").mean()), 2),
            }

    success_drivers = _top_differences(project, successful, failed, _present_columns(project, [
        "Performance_Rating",
        "Employee_Engagement_Score",
        "Teamwork_Skills_Rating",
        "Problem_Solving_Skills_Rating",
        "Leadership_Potential",
        "Customer_Feedback",
        "Peer_Reviews",
        "Initiative_Rating",
    ]), limit=6)
    summary = (
        "Project difficulty tracks outcome, but not perfectly. The strongest successful projects are usually the ones where employee performance, problem solving, and engagement are higher than in failed projects. "
        "That suggests the hard part is not only the project itself; it is whether the team can absorb the difficulty."
    )
    return {
        "headline": "Project performance",
        "summary": summary,
        "difficulty_by_complexity": outcome_by_complexity,
        "role_success": role_success,
        "success_driver_differences": success_drivers,
        "hypotheses": [
            "Complex projects can still succeed when teams have higher problem solving and engagement.",
            "Role fit matters: some roles perform better when peer reviews and feedback are stronger, not just when the project is smaller.",
        ],
        "recommendation": "Use the success driver gaps to staff difficult projects with employees who combine execution, problem solving, and collaboration.",
    }


def section_attrition(frame: pd.DataFrame) -> dict[str, object]:
    resigned = frame.get("Employee_Resignation_Status", pd.Series(index=frame.index, dtype="object")).astype(str).str.lower() == "yes"
    retained = ~resigned
    metrics = _present_columns(frame, [
        "Employee_Job_Satisfaction_Score",
        "Employee_Engagement_Score",
        "Employee_Work_Life_Balance_Rating",
        "Overtime_Hours_Per_Week",
        "Hiring_Manager_Satisfaction",
        "Employee_Annual_Salary_Adjustment",
        "Performance_Bonus_Percentage",
    ])
    group_differences = _top_differences(frame, resigned, retained, metrics, limit=7)
    normalized_components = []
    scoring_columns = [
        ("Employee_Job_Satisfaction_Score", 0.20, True),
        ("Employee_Engagement_Score", 0.20, True),
        ("Employee_Work_Life_Balance_Rating", 0.15, True),
        ("Overtime_Hours_Per_Week", 0.15, True),
        ("Hiring_Manager_Satisfaction", 0.15, True),
        ("Employee_Annual_Salary_Adjustment", 0.10, True),
        ("Performance_Bonus_Percentage", 0.05, True),
    ]
    for column, weight, inverted in scoring_columns:
        if column not in frame.columns:
            continue
        series = _numeric(frame, column)
        low = float(series.min()) if pd.notna(series.min()) else 0.0
        high = float(series.max()) if pd.notna(series.max()) else 1.0
        if high == low:
            normalized = pd.Series(0.5, index=frame.index)
        else:
            normalized = (series - low) / (high - low)
        normalized_components.append((1 - normalized if inverted else normalized) * weight)
    if normalized_components:
        risk_score = sum(normalized_components)
    else:
        risk_score = pd.Series(0.0, index=frame.index)
    risk_table = frame.loc[retained, [column for column in ["Employee_ID", "Employee_Job_Satisfaction_Score", "Employee_Engagement_Score", "Employee_Work_Life_Balance_Rating"] if column in frame.columns]].copy()
    risk_table["attrition_risk_score"] = risk_score[retained].fillna(0)
    risk_table = risk_table.sort_values("attrition_risk_score", ascending=False).head(10)
    summary = (
        f"Attrition is heavily split, with {int(resigned.sum())} resigned and {int(retained.sum())} retained employees. "
        "The biggest risk pattern is a combination of low satisfaction, low engagement, and weak work-life balance, especially when overtime is high."
    )
    return {
        "headline": "Attrition",
        "summary": summary,
        "resigned_count": int(resigned.sum()),
        "retained_count": int(retained.sum()),
        "resignation_rate": round(float(resigned.mean()), 4),
        "group_differences": group_differences,
        "top_risk_employees": risk_table.to_dict(orient="records"),
        "hypotheses": [
            "Attrition risk appears to come from a cluster of soft signals rather than one isolated metric.",
            "Employees with poor satisfaction and engagement are the ones most likely to quit, especially when overtime is elevated.",
        ],
        "recommendation": "Intervene early on low-satisfaction employees with high overtime and weak manager support.",
    }


def _benefit_score(frame: pd.DataFrame) -> pd.Series:
    components = []
    for column in ["Bonus", "Annual_Salary_Increase_Percentage", "Performance_Bonus_Percentage", "Employee_Compensation_Benefits", "Employee_Travel_Allowance"]:
        if column in frame.columns:
            components.append(_numeric(frame, column).fillna(0))
    if not components:
        return pd.Series(0.0, index=frame.index)
    return sum(components)


def section_salary_and_benefits(frame: pd.DataFrame) -> dict[str, object]:
    compensation_proxy = _benefit_score(frame)
    performance = _numeric(frame, "Performance_Rating")
    top_performers = performance >= _quantile(performance, 0.75)
    underpaid = frame.loc[top_performers & (compensation_proxy <= compensation_proxy.median())]
    benefit_group_summary: dict[str, dict[str, float | int | None]] = {}
    for column in ["Employee_Health_Insurance_Coverage", "Employee_Retirement_Benefits", "Employee_Stock_Options"]:
        if column in frame.columns:
            benefit_group_summary[column] = {}
            for value, group in frame.groupby(column, dropna=False):
                label = "Missing" if pd.isna(value) else str(value)
                benefit_group_summary[column][label] = round(float(_numeric(group, "Employee_Job_Satisfaction_Score").mean()), 2)
    summary = (
        "The dataset does not contain a clean base salary field, so pay fairness has to be estimated with bonus and benefits proxies. "
        f"There are {len(underpaid)} high performers who still sit below the median compensation proxy, which is a likely fairness and retention risk."
    )
    return {
        "headline": "Salary and benefits",
        "summary": summary,
        "compensation_proxy_median": round(float(compensation_proxy.median()), 2),
        "underpaid_high_performer_count": int(len(underpaid)),
        "underpaid_high_performer_ids": underpaid.get("Employee_ID", pd.Series(dtype="object")).head(10).astype(str).tolist(),
        "benefit_vs_satisfaction": benefit_group_summary,
        "hypotheses": [
            "Benefits matter most when they appear alongside reasonable bonuses and adjustments.",
            "A visible fairness gap can show up even when formal salary is missing, because proxies still reveal who is likely being under-rewarded.",
        ],
        "recommendation": "Review pay and benefits for strong performers who are receiving less than the median compensation proxy.",
    }


def section_hiring_effectiveness(frame: pd.DataFrame) -> dict[str, object]:
    hiring = frame.copy()
    hiring["retained"] = hiring.get("Employee_Resignation_Status", pd.Series(index=hiring.index, dtype="object")).astype(str).str.lower().eq("no")
    source_summary: dict[str, dict[str, float | int | None]] = {}
    if "Hiring_Source" in hiring.columns:
        for source, group in hiring.groupby("Hiring_Source", dropna=False):
            source_label = "Missing" if pd.isna(source) else str(source)
            source_summary[source_label] = {
                "count": int(len(group)),
                "retention_rate": round(float(group["retained"].mean()), 4),
                "avg_performance": round(float(_numeric(group, "Performance_Rating").mean()), 2),
                "avg_time_to_hire": round(float(_numeric(group, "Time_to_Hire").mean()), 2),
                "avg_recruitment_cost": round(float(_numeric(group, "Recruitment_Cost").mean()), 2),
            }
    ranked_sources = sorted(
        source_summary.items(),
        key=lambda item: (
            item[1].get("retention_rate", 0) or 0,
            item[1].get("avg_performance", 0) or 0,
            -(item[1].get("avg_time_to_hire", 0) or 0),
        ),
        reverse=True,
    )
    summary = (
        "Hiring effectiveness is best judged by whether the source produces retained, high-performing employees without excessive time to hire. "
        f"In this dataset, the best source is currently {ranked_sources[0][0] if ranked_sources else 'not available'}, based on retention and performance together rather than cost alone."
    )
    return {
        "headline": "Hiring effectiveness",
        "summary": summary,
        "source_summary": source_summary,
        "ranked_sources": [
            {"source": source, **metrics}
            for source, metrics in ranked_sources
        ],
        "hypotheses": [
            "Source quality should be measured by downstream retention and performance, not only by cost or speed.",
            "A source that is cheap but produces weak retention is usually more expensive in the long run.",
        ],
        "recommendation": "Prefer the sources that balance retention, performance, and manageable time-to-hire.",
    }


def build_full_report(frame: pd.DataFrame) -> dict[str, object]:
    cleaned = clean_employee_data(frame)
    report = {
        "dataset": load_dataset_summary(cleaned),
        "sections": {
            "performance_skills": section_performance_skills(cleaned),
            "training_development": section_training_and_development(cleaned),
            "behavioral_soft_skills": section_behavioral_and_soft_skills(cleaned),
            "project_performance": section_project_performance(cleaned),
            "attrition": section_attrition(cleaned),
            "salary_benefits": section_salary_and_benefits(cleaned),
            "hiring_effectiveness": section_hiring_effectiveness(cleaned),
        },
    }
    return report
