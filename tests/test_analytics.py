from __future__ import annotations

from app.analytics import build_full_report, section_attrition
from app.data import clean_employee_data


def test_clean_employee_data_drops_unnamed_columns(sample_employee_frame):
    sample_employee_frame["Unnamed: 105"] = None
    cleaned = clean_employee_data(sample_employee_frame)
    assert "Unnamed: 105" not in cleaned.columns


def test_build_full_report_returns_all_sections(sample_employee_frame):
    report = build_full_report(sample_employee_frame)
    assert report["dataset"]["row_count"] == 4
    assert set(report["sections"].keys()) == {
        "performance_skills",
        "training_development",
        "behavioral_soft_skills",
        "project_performance",
        "attrition",
        "salary_benefits",
        "hiring_effectiveness",
    }


def test_attrition_risk_prioritizes_low_satisfaction_employee(sample_employee_frame):
    report = section_attrition(sample_employee_frame)
    top_risk_ids = [item["Employee_ID"] for item in report["top_risk_employees"]]
    assert top_risk_ids[0] == "E-002"
