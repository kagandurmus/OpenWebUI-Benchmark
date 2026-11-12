import csv
from collections import defaultdict

CSV_FILES = ["resources/products.csv", "resources/sales.csv"]


def eval_q1(response_text: str) -> dict:
    text = response_text.lower()
    return {"passed": "water bottle" in text and "19.99" in text}


def eval_q2(response_text: str) -> dict:
    text = response_text.lower()
    return {"passed": "road bike" in text and "1219.99" in text}


def eval_q3(
    response_text: str,
    sales_file: str = "resources/sales.csv",
    products_file: str = "resources/products.csv",
) -> dict:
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

        if not sales_counts:
            return {"passed": False, "error": "No sales data found"}

        winner_id = max(sales_counts, key=sales_counts.get)
        winner_name = product_names.get(winner_id, winner_id)
        winner_count = sales_counts[winner_id]

        text_lower = response_text.lower()
        is_pass = (winner_name.lower() in text_lower) and (str(winner_count) in text_lower)
        return {
            "passed": is_pass,
            "calculated_max_item": f"{winner_name} with {winner_count} total sales",
        }
    except Exception as e:
        print(f"\n[eval_q3 Debug] Calculation failed with error: {e}")
        return {"passed": False}


def eval_q4(response_text: str) -> dict:
    text = response_text.lower()
    return {"passed": ("p007" in text or "bike lock" in text) and "5" in text}


TEST_SUITE = [
    {
        "id": 1,
        "cat": "Least Expensive Product",
        "prompt": "What is the least expensive product?",
        "expected": "Water Bottle with a price of $19.99.",
        "eval": lambda t: eval_q1(t)["passed"],
    },
    {
        "id": 2,
        "cat": "Most Expensive Product",
        "prompt": "What is the most expensive product?",
        "expected": "Road Bike with a price of $1219.99.",
        "eval": lambda t: eval_q2(t)["passed"],
    },
    {
        "id": 3,
        "cat": "Most Sold Product",
        "prompt": "What is the most sold product and how many units were sold? Show your steps.",
        "expected": "Gloves (P004) with 444 total sales",
        "eval": lambda t: eval_q3(t)["passed"],
    },
    {
        "id": 4,
        "cat": "First Product Sold",
        "prompt": "What is the first sold product and how many units were sold?",
        "expected": "5 units of Bike Lock (P007) were sold first.",
        "eval": lambda t: eval_q4(t)["passed"],
    },
]