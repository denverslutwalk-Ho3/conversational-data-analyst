import csv
import io

from mistralai import agents

FILTER_OPERATORS = {"eq", "neq", "gt", "gte", "lt", "lte", "contains"}
AGGREGATES = {"count", "sum", "avg", "min", "max"}
MAX_SAMPLE_ROWS = 20
MAX_RETURNED_ROWS = 100
MAX_GROUPS = 200


def _parse_csv(csv_text: str) -> tuple[list[str], list[dict[str, str]]]:
    if not csv_text or not csv_text.strip():
        raise ValueError("CSV text is empty")
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        raise ValueError("CSV has no header row")
    return list(reader.fieldnames), list(reader)


def _as_number(value: str):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_csv_data(csv_text: str) -> dict:
    columns, rows = _parse_csv(csv_text)
    return {
        "row_count": len(rows),
        "columns": columns,
        "sample_rows": rows[:MAX_SAMPLE_ROWS],
        "sample_note": (
            f"Showing first {min(MAX_SAMPLE_ROWS, len(rows))} of {len(rows)} rows"
            if rows
            else "No data rows"
        ),
    }


def describe_columns_data(csv_text: str) -> dict:
    columns, rows = _parse_csv(csv_text)
    description = []
    for col in columns:
        values = [row.get(col, "") for row in rows]
        non_empty = [v for v in values if v not in (None, "")]
        numeric = [v for v in non_empty if _as_number(v) is not None]
        description.append(
            {
                "column": col,
                "inferred_type": (
                    "number" if non_empty and len(numeric) == len(non_empty) else "text"
                ),
                "missing_count": len(values) - len(non_empty),
                "distinct_count": len(set(non_empty)),
                "examples": non_empty[:3],
            }
        )
    return {"row_count": len(rows), "columns": description}


def _compare(field_value: str, operator: str, target: str) -> bool:
    if operator == "contains":
        return target.lower() in (field_value or "").lower()
    field_num, target_num = _as_number(field_value), _as_number(target)
    if field_num is not None and target_num is not None:
        left, right = field_num, target_num
    elif field_num is None and target_num is None:
        left, right = (field_value or ""), target
    else:
        if operator == "eq":
            return (field_value or "") == target
        if operator == "neq":
            return (field_value or "") != target
        return False
    if operator == "eq":
        return left == right
    if operator == "neq":
        return left != right
    if operator == "gt":
        return left > right
    if operator == "gte":
        return left >= right
    if operator == "lt":
        return left < right
    return left <= right


def filter_rows_data(csv_text: str, column: str, operator: str, value: str) -> dict:
    if operator not in FILTER_OPERATORS:
        raise ValueError(
            f"Unsupported operator '{operator}'. Use one of: {sorted(FILTER_OPERATORS)}"
        )
    columns, rows = _parse_csv(csv_text)
    if column not in columns:
        raise ValueError(f"Column '{column}' not found. Available columns: {columns}")
    matched = [row for row in rows if _compare(row.get(column) or "", operator, value)]
    return {
        "match_count": len(matched),
        "total_rows": len(rows),
        "rows": matched[:MAX_RETURNED_ROWS],
        "truncated": len(matched) > MAX_RETURNED_ROWS,
    }


def group_by_aggregate_data(
    csv_text: str, group_column: str, agg_column: str, agg_function: str
) -> dict:
    if agg_function not in AGGREGATES:
        raise ValueError(
            f"Unsupported aggregate '{agg_function}'. Use one of: {sorted(AGGREGATES)}"
        )
    columns, rows = _parse_csv(csv_text)
    for col in (group_column, agg_column):
        if col not in columns:
            raise ValueError(f"Column '{col}' not found. Available columns: {columns}")
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row.get(group_column) or "", []).append(row)
    results = []
    for key, group_rows in groups.items():
        if agg_function == "count":
            results.append({"group": key, "count": len(group_rows)})
            continue
        numbers = [_as_number(row.get(agg_column) or "") for row in group_rows]
        numbers = [n for n in numbers if n is not None]
        skipped = len(group_rows) - len(numbers)
        if not numbers:
            results.append(
                {
                    "group": key,
                    "error": f"No numeric values in '{agg_column}'",
                    "skipped_non_numeric": skipped,
                }
            )
            continue
        aggregated = {
            "sum": sum(numbers),
            "avg": sum(numbers) / len(numbers),
            "min": min(numbers),
            "max": max(numbers),
        }[agg_function]
        results.append(
            {
                "group": key,
                agg_function: aggregated,
                "count": len(group_rows),
                "skipped_non_numeric": skipped,
            }
        )
    results.sort(key=lambda r: r["group"])
    return {
        "group_count": len(results),
        "groups": results[:MAX_GROUPS],
        "truncated": len(results) > MAX_GROUPS,
    }


@agents.tool
def load_csv(csv_text: str) -> dict:
    """Load the full text of a CSV file and return its shape: row count, column names, and a sample of rows. Pass the exact CSV text received from Google Drive."""
    return load_csv_data(csv_text)


@agents.tool
def describe_columns(csv_text: str) -> dict:
    """Describe each column of a CSV: inferred type (number or text), missing values, distinct value count, and example values. Pass the exact CSV text."""
    return describe_columns_data(csv_text)


@agents.tool
def filter_rows(csv_text: str, column: str, operator: str, value: str) -> dict:
    """Filter CSV rows where `column` <operator> `value`. Operators: eq, neq, gt, gte, lt, lte (numeric comparison when both sides are numbers, otherwise text), contains (case-insensitive text). Returns match count and matching rows (at most 100)."""
    return filter_rows_data(csv_text, column, operator, value)


@agents.tool
def group_by_aggregate(
    csv_text: str, group_column: str, agg_column: str, agg_function: str
) -> dict:
    """Group CSV rows by `group_column` and aggregate `agg_column` per group using count, sum, avg, min, or max. Non-numeric values are skipped and reported. Returns one result per group."""
    return group_by_aggregate_data(csv_text, group_column, agg_column, agg_function)
