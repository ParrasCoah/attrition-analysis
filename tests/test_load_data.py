import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data


def make_df(**overrides):
    """Two valid employees; pass column=[...] to override any column."""
    data = {
        "employee_id": [1, 2],
        "department": ["Sales", "HR"],
        "age": [30, 40],
        "monthly_income": [4000, 6000],
        "job_satisfaction": [2, 4],
        "overtime": ["Yes", "No"],
        "travel_frequency": ["Frequent", "Rarely"],
        "years_at_company": [2, 8],
        "attrition": ["Yes", "No"],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_missing_required_column_raises_clear_error():
    df = make_df().drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_every_required_column_is_checked():
    for column in REQUIRED_COLUMNS:
        with pytest.raises(ValueError, match=column):
            clean_employee_data(make_df().drop(columns=[column]))


def test_missing_text_values_get_defaults():
    df = make_df(
        department=[None, "HR"],
        overtime=[None, "No"],
        travel_frequency=[None, "Rarely"],
    )
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Unknown"
    assert cleaned.loc[0, "overtime"] == "No"
    assert cleaned.loc[0, "travel_frequency"] == "Rarely"


def test_missing_job_satisfaction_defaults_to_3():
    cleaned = clean_employee_data(make_df(job_satisfaction=[None, 4]))
    assert cleaned.loc[0, "job_satisfaction"] == 3


def test_missing_income_is_filled_with_the_median():
    df = make_df(
        employee_id=[1, 2, 3],
        department=["Sales", "HR", "IT"],
        age=[30, 40, 50],
        monthly_income=[4000, None, 8000],
        job_satisfaction=[2, 3, 4],
        overtime=["Yes", "No", "No"],
        travel_frequency=["Frequent", "Rarely", "Rarely"],
        years_at_company=[2, 5, 8],
        attrition=["Yes", "No", "No"],
    )
    cleaned = clean_employee_data(df)
    assert cleaned.loc[1, "monthly_income"] == 6000  # median of 4000 and 8000


def test_extra_spaces_are_removed_from_text_columns():
    df = make_df(department=[" Sales ", "HR "], overtime=[" Yes", "No "])
    cleaned = clean_employee_data(df)
    assert cleaned["department"].tolist() == ["Sales", "HR"]
    assert cleaned["overtime"].tolist() == ["Yes", "No"]


def test_attrition_text_is_standardized_to_yes_or_no():
    cleaned = clean_employee_data(make_df(attrition=[" yes ", "NO"]))
    assert cleaned["attrition"].tolist() == ["Yes", "No"]


def test_cleaning_does_not_change_the_original_dataframe():
    df = make_df(department=[None, "HR"], attrition=["yes", "no"])
    before = df.copy()
    clean_employee_data(df)
    pd.testing.assert_frame_equal(df, before)
