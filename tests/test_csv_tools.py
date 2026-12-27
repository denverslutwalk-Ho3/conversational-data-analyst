import pytest

from csv_tools import (
    describe_columns_data,
    filter_rows_data,
    group_by_aggregate_data,
    load_csv_data,
)

CSV_TEXT = """name,team,score
alice,red,10
bob,blue,20
carol,red,30
dave,blue,
erin,red,not-a-number
"""


def test_load_csv_shape():
    result = load_csv_data(CSV_TEXT)
    assert result["row_count"] == 5
    assert result["columns"] == ["name", "team", "score"]
    assert result["sample_rows"][0] == {"name": "alice", "team": "red", "score": "10"}


def test_load_csv_empty():
    with pytest.raises(ValueError, match="empty"):
        load_csv_data("   ")


def test_describe_columns_types_and_missing():
    result = describe_columns_data(CSV_TEXT)
    by_name = {c["column"]: c for c in result["columns"]}
    assert by_name["score"]["inferred_type"] == "text"
    assert by_name["score"]["missing_count"] == 1
    assert by_name["team"]["inferred_type"] == "text"
    assert by_name["team"]["distinct_count"] == 2


def test_describe_columns_numeric():
    result = describe_columns_data("a,b\n1,x\n2,y\n")
    by_name = {c["column"]: c for c in result["columns"]}
    assert by_name["a"]["inferred_type"] == "number"
    assert by_name["b"]["inferred_type"] == "text"


def test_filter_numeric_comparison():
    result = filter_rows_data(CSV_TEXT, "score", "gt", "15")
    assert result["match_count"] == 2
    assert {r["name"] for r in result["rows"]} == {"bob", "carol"}


def test_filter_eq_numeric_normalizes_formats():
    result = filter_rows_data("a\n1\n1.0\n2\n", "a", "eq", "1")
    assert result["match_count"] == 2


def test_filter_contains_case_insensitive():
    result = filter_rows_data(CSV_TEXT, "name", "contains", "AL")
    assert result["match_count"] == 1
    assert result["rows"][0]["name"] == "alice"


def test_filter_zero_matches():
    result = filter_rows_data(CSV_TEXT, "team", "eq", "green")
    assert result["match_count"] == 0
    assert result["rows"] == []


def test_filter_unknown_column():
    with pytest.raises(ValueError, match="not found"):
        filter_rows_data(CSV_TEXT, "planet", "eq", "mars")


def test_filter_bad_operator():
    with pytest.raises(ValueError, match="Unsupported operator"):
        filter_rows_data(CSV_TEXT, "team", "approx", "red")


def test_group_by_count():
    result = group_by_aggregate_data(CSV_TEXT, "team", "score", "count")
    assert result["group_count"] == 2
    counts = {g["group"]: g["count"] for g in result["groups"]}
    assert counts == {"red": 3, "blue": 2}


def test_group_by_sum_skips_non_numeric():
    result = group_by_aggregate_data(CSV_TEXT, "team", "score", "sum")
    sums = {g["group"]: g["sum"] for g in result["groups"]}
    assert sums == {"red": 40.0, "blue": 20.0}
    red = next(g for g in result["groups"] if g["group"] == "red")
    assert red["skipped_non_numeric"] == 1


def test_group_by_avg():
    result = group_by_aggregate_data(CSV_TEXT, "team", "score", "avg")
    avgs = {g["group"]: g["avg"] for g in result["groups"]}
    assert avgs == {"red": 20.0, "blue": 20.0}


def test_group_by_min_max():
    result = group_by_aggregate_data(CSV_TEXT, "team", "score", "max")
    maxes = {g["group"]: g["max"] for g in result["groups"]}
    assert maxes == {"red": 30.0, "blue": 20.0}


def test_group_by_no_numeric_values():
    result = group_by_aggregate_data(CSV_TEXT, "team", "name", "sum")
    assert all("error" in g for g in result["groups"])


def test_group_by_unknown_column():
    with pytest.raises(ValueError, match="not found"):
        group_by_aggregate_data(CSV_TEXT, "team", "planet", "sum")


def test_group_by_bad_aggregate():
    with pytest.raises(ValueError, match="Unsupported aggregate"):
        group_by_aggregate_data(CSV_TEXT, "team", "score", "median")
