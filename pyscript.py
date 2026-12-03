import csv
import statistics
import time
import uuid
from openai import OpenAI
from accuracy_benchmark_tests import TEST_SUITE

def load_api_key(filepath="secrets.txt"):
    with open(filepath, "r") as file:
        for line in file:
            if line.strip().startswith("API_KEY"):
                return line.split("=", 1)[1].strip().strip("\"'")
    raise ValueError("API_KEY not found")


def load_base_url(filepath="secrets.txt"):
    with open(filepath, "r") as file:
        for line in file:
            if line.strip().startswith("BASE_URL"):
                return line.split("=", 1)[1].strip().strip("\"'")
    raise ValueError("BASE_URL not found")


BASE_URL = load_base_url()
API_KEY = load_api_key()
MODEL = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8"         # Qwen/Qwen3.8-27B openai/gpt-oss-120b || "ibm-granite/granite-4.2-8b" || "Qwen3/Qwen3" || "google/gemma-4-26B-A4B-it"
CSV_OUTPUT_FILE = "benchmark_eval_results.csv"

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# =========================================================================
# PROGRAMMATIC EVALUATORS

ttft_valid = []
valid_tps_list = []
total_tokens_generated = 0
total_generation_time = 0
passed_count = 0
csv_rows = []

print(f"Starting Performance Benchmark for: {MODEL}\n")

for item in TEST_SUITE:
    start_time = time.perf_counter()
    first_token_time = None
    token_count = 0
    full_response = ""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": item["prompt"]}],
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=2500,
            temperature=0.1,
            # Bypasses reverse-proxy / gateway caches without altering prompt text
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                # Alternative parameter depending on server:
                # "thinking": {"type": "disabled"}
            },
            extra_headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "X-Request-Id": str(uuid.uuid4()),
            },
            # Bypasses per-user inference caching across OpenAI-compatible servers
            user=f"bench-{uuid.uuid4()}",
        )

        for chunk in response:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta.content or ""
                if first_token_time is None and delta:
                    first_token_time = time.perf_counter()
                full_response += delta

            if getattr(chunk, "usage", None) and chunk.usage:
                token_count = chunk.usage.completion_tokens
            elif chunk.choices and chunk.choices[0].delta.content:
                token_count += 1

        end_time = time.perf_counter()

    except Exception as e:
        print(f"[{item['id']:02d}/36] {item['cat']:<36} | ERROR: {e}")
        csv_rows.append(
            {
                "Index": item["id"],
                "Category": item["cat"],
                "Status": "ERROR",
                "Expected Answer": item["expected"],
                "Raw Output": str(e),
            }
        )
        continue

    is_pass = item["eval"](full_response)
    if is_pass:
        passed_count += 1
        status = "PASS"
        # Passing items keep expected and output blank while leaving index visible
        csv_rows.append(
            {
                "Index": item["id"],
                "Category": item["cat"],
                "Status": "PASS",
                "Expected Answer": "",
                "Raw Output": "",
            }
        )
    else:
        status = "FAIL"
        # Failed items log the expected criteria and the full raw generation
        csv_rows.append(
            {
                "Index": item["id"],
                "Category": item["cat"],
                "Status": "FAIL",
                "Expected Answer": item["expected"],
                "Raw Output": full_response,
            }
        )

    if first_token_time:
        ttft = first_token_time - start_time
        gen_time = end_time - first_token_time
        ttft_valid.append(ttft)

        if token_count >= 15 and gen_time >= 0.1:
            tps = (token_count - 1) / gen_time
            valid_tps_list.append(tps)
            total_tokens_generated += token_count - 1
            total_generation_time += gen_time
            print(
                f"[{item['id']:02d}/36] {item['cat']:<36} | {status} | TTFT: {ttft:.3f}s | {tps:6.2f} tok/s ({token_count} tok)"
            )
        else:
            print(
                f"[{item['id']:02d}/36] {item['cat']:<36} | {status} | TTFT: {ttft:.3f}s | [Short Burst: {token_count} tok]"
            )
    else:
        print(
            f"[{item['id']:02d}/36] {item['cat']:<36} | {status} | TTFT: FAILED  | 0.00 tok/s"
        )

# =========================================================================
# WRITE CSV RESULTS
# =========================================================================

with open(
    CSV_OUTPUT_FILE, mode="w", newline="", encoding="utf-8"
) as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=[
            "Index",
            "Category",
            "Status",
            "Expected Answer",
            "Raw Output",
        ],
    )
    writer.writeheader()
    writer.writerows(csv_rows)

print(f"\nEvaluations exported to: {CSV_OUTPUT_FILE}")

# Aggregate calculations
aggregate_tps = (
    total_tokens_generated / total_generation_time
    if total_generation_time > 0
    else 0
)
median_ttft = statistics.median(ttft_valid) if ttft_valid else 0

print("\n" + "=" * 60)
print(f"STATS REPORT: {MODEL}")
print("=" * 60)
print(
    f"Accuracy Score:        {passed_count}/{len(TEST_SUITE)} ({passed_count/len(TEST_SUITE)*100:.1f}%)"
)
print(f"Median TTFT (P50):     {median_ttft:.3f}s")
print(f"Aggregate Decode Rate: {aggregate_tps:.2f} tok/s")
print("=" * 60)