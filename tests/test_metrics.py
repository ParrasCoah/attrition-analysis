from pathlib import Path

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


@pytest.fixture
def sample_df():
    """Six employees small enough to check every number by hand.

    Leavers are employees 1, 2 and 5 (3 of 6 = 50%).
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "IT"],
            "overtime": ["Yes", "Yes", "No", "No", "Yes", "No"],
            "job_satisfaction": [1, 2, 2, 3, 3, 4],
            "monthly_income": [4000, 5000, 6000, 7000, 3000, 8000],
            "attrition": ["Yes", "Yes", "No", "No", "Yes", "No"],
        }
    )


# ---------- attrition_rate ----------

def test_attrition_rate_returns_expected_percent(sample_df):
    assert attrition_rate(sample_df) == 50.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_is_zero_when_nobody_leaves(sample_df):
    assert attrition_rate(sample_df.assign(attrition="No")) == 0.0


def test_attrition_rate_is_100_when_everybody_leaves(sample_df):
    assert attrition_rate(sample_df.assign(attrition="Yes")) == 100.0


# ---------- attrition_by_department ----------

def test_attrition_by_department_returns_expected_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values_and_order(sample_df):
    result = attrition_by_department(sample_df)
    # Highest attrition rate first: Sales 2/3, HR 1/2, IT 0/1
    assert result["department"].tolist() == ["Sales", "HR", "IT"]
    assert result["employees"].tolist() == [3, 2, 1]
    assert result["leavers"].tolist() == [2, 1, 0]
    assert result["attrition_rate"].tolist() == [66.67, 50.0, 0.0]


# ---------- attrition_by_overtime ----------

def test_attrition_by_overtime_values(sample_df):
    result = attrition_by_overtime(sample_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]
    by_group = result.set_index("overtime")
    assert by_group.loc["Yes", "employees"] == 3
    assert by_group.loc["Yes", "leavers"] == 3
    assert by_group.loc["Yes", "attrition_rate"] == 100.0
    assert by_group.loc["No", "employees"] == 3
    assert by_group.loc["No", "leavers"] == 0
    assert by_group.loc["No", "attrition_rate"] == 0.0


# ---------- average_income_by_attrition ----------

def test_average_income_by_attrition_values(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    by_group = result.set_index("attrition")["avg_monthly_income"]
    assert by_group["Yes"] == 4000.0  # (4000 + 5000 + 3000) / 3
    assert by_group["No"] == 7000.0   # (6000 + 7000 + 8000) / 3


# ---------- satisfaction_summary ----------

def test_satisfaction_summary_returns_expected_columns(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result.columns) == [
        "job_satisfaction",
        "total_employees",
        "leavers",
        "attrition_rate",
    ]


def test_satisfaction_rate_is_leavers_divided_by_group_size(sample_df):
    """Regression test: the rate must use each level's own headcount,
    not the company-wide number of leavers."""
    result = satisfaction_summary(sample_df)
    assert result["job_satisfaction"].tolist() == [1, 2, 3, 4]  # sorted ascending
    assert result["total_employees"].tolist() == [1, 2, 2, 1]
    assert result["leavers"].tolist() == [1, 1, 1, 0]
    assert result["attrition_rate"].tolist() == [100.0, 50.0, 50.0, 0.0]


def test_satisfaction_rate_is_zero_when_nobody_leaves(sample_df):
    result = satisfaction_summary(sample_df.assign(attrition="No"))
    assert result["attrition_rate"].tolist() == [0.0, 0.0, 0.0, 0.0]


# ---------- consistency checks across all metrics ----------

def test_group_tables_account_for_every_employee(sample_df):
    total_leavers = (sample_df["attrition"] == "Yes").sum()
    for table in (attrition_by_department(sample_df), attrition_by_overtime(sample_df)):
        assert table["employees"].sum() == len(sample_df)
        assert table["leavers"].sum() == total_leavers

    satisfaction = satisfaction_summary(sample_df)
    assert satisfaction["total_employees"].sum() == len(sample_df)
    assert satisfaction["leavers"].sum() == total_leavers


def test_rates_stay_between_0_and_100(sample_df):
    tables = [
        attrition_by_department(sample_df),
        attrition_by_overtime(sample_df),
        satisfaction_summary(sample_df),
    ]
    for table in tables:
        assert table["attrition_rate"].between(0, 100).all()


def test_metrics_do_not_change_the_input_data(sample_df):
    before = sample_df.copy()
    attrition_rate(sample_df)
    attrition_by_department(sample_df)
    attrition_by_overtime(sample_df)
    average_income_by_attrition(sample_df)
    satisfaction_summary(sample_df)
    pd.testing.assert_frame_equal(sample_df, before)


# ---------- real dataset ----------

def test_metrics_on_real_employee_data():
    """Known results for data/employees.csv (30 employees, 13 leavers)."""
    df = clean_employee_data(load_employee_data(str(DATA_PATH)))

    assert attrition_rate(df) == 43.33

    overtime = attrition_by_overtime(df).set_index("overtime")
    assert overtime.loc["Yes", "attrition_rate"] == 100.0
    assert overtime.loc["No", "attrition_rate"] == 0.0

    satisfaction = satisfaction_summary(df)
    assert satisfaction["attrition_rate"].tolist() == [100.0, 100.0, 0.0, 0.0]
