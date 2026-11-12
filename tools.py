import ast
import csv
import json
import operator
from collections import defaultdict


def evaluate_math_expression(expression: str) -> str:
    """Safely evaluates mathematical expressions (e.g., '12 + 45 * 3')."""
    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def _eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            return allowed_operators[type(node.op)](_eval(node.left), _eval(node.right))
        elif isinstance(node, ast.UnaryOp):
            return allowed_operators[type(node.op)](_eval(node.operand))
        raise TypeError(f"Unsupported operation: {node}")

    try:
        tree = ast.parse(expression, mode="eval")
        return json.dumps({"expression": expression, "result": _eval(tree.body)})
    except Exception as e:
        return json.dumps({"error": str(e)})


def get_sales_aggregation(
    metric: str = "most_sold",
    sales_file: str = "resources/sales.csv",
    products_file: str = "resources/products.csv",
) -> str:
    """Computes exact sales totals per product from CSV files."""
    sales_counts = defaultdict(int)
    product_names = {}
    try:
        with open(products_file, mode="r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            reader.fieldnames = [col.strip() for col in (reader.fieldnames or [])]
            for row in reader:
                product_names[row["product_id"].strip()] = row["product_name"].strip()

        with open(sales_file, mode="r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            reader.fieldnames = [col.strip() for col in (reader.fieldnames or [])]
            for row in reader:
                pid = row.get("product_id", "").strip()
                cnt = row.get("count", "0").strip()
                if pid and cnt.isdigit():
                    sales_counts[pid] += int(cnt)

        leaderboard = [
            {
                "product_id": pid,
                "product_name": product_names.get(pid, "Unknown"),
                "total_units_sold": total,
            }
            for pid, total in sorted(sales_counts.items(), key=lambda x: x[1], reverse=True)
        ]

        if metric == "most_sold" and leaderboard:
            return json.dumps({"most_sold": leaderboard[0], "all_totals": leaderboard})
        elif metric == "least_sold" and leaderboard:
            return json.dumps({"least_sold": leaderboard[-1], "all_totals": leaderboard})
        return json.dumps({"all_totals": leaderboard})
    except Exception as e:
        return json.dumps({"error": str(e)})


AVAILABLE_FUNCTIONS = {
    "evaluate_math_expression": evaluate_math_expression,
    "get_sales_aggregation": get_sales_aggregation,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "evaluate_math_expression",
            "description": "Perform exact arithmetic or sum lists of numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression to evaluate, e.g. '15 + 23 + 44'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sales_aggregation",
            "description": "Aggregates and counts total product units sold across the sales dataset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {
                        "type": "string",
                        "enum": ["most_sold", "least_sold", "all"],
                        "description": "The aggregation metric to retrieve.",
                    }
                },
                "required": ["metric"],
            },
        },
    },
]


def execute_tool_call(fn_name: str, fn_args_raw: str) -> str:
    """Parses JSON arguments and runs the matching local Python tool."""
    try:
        fn_args = json.loads(fn_args_raw) if fn_args_raw else {}
    except json.JSONDecodeError:
        fn_args = {}

    if fn_name in AVAILABLE_FUNCTIONS:
        return AVAILABLE_FUNCTIONS[fn_name](**fn_args)
    return json.dumps({"error": f"Unknown tool: {fn_name}"})