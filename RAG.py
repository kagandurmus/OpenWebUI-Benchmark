import csv
import statistics
import time
import uuid
from openai import OpenAI

from rag_tests import CSV_FILES, TEST_SUITE
from tools import TOOLS_SCHEMA, execute_tool_call


def load_secret(key_name: str, filepath: str = "secrets.txt") -> str:
    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip().startswith(key_name):
                return line.split("=", 1)[1].strip().strip("\"'")
    raise ValueError(f"{key_name} not found in {filepath}")


def load_csv_context(file_paths: list[str]) -> str:
    context_data = ""
    for path in file_paths:
        try:
            with open(path, "r", encoding="utf-8") as file:
                context_data += f"\n--- Data from {path} ---\n{file.read()}\n"
        except FileNotFoundError:
            print(f"Warning: Could not find {path}. Skipping.")
    return context_data


def stream_with_tools(client: OpenAI, model: str, messages: list, tools: list, max_turns: int = 3):
    first_token_time = None
    total_tokens = 0
    full_response = ""
    tools_used = []

    for _ in range(max_turns):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=2500,
            temperature=0.1,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": True, "enable_rag": True},
            },
            extra_headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "X-Request-Id": str(uuid.uuid4()),
            },
            user=f"bench-{uuid.uuid4()}",
        )

        turn_content = ""
        tool_calls_buffer = {}
        turn_tokens = 0

        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta

                if delta.content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    turn_content += delta.content

                if delta.tool_calls:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    for tc_chunk in delta.tool_calls:
                        idx = tc_chunk.index
                        if idx not in tool_calls_buffer:
                            tool_calls_buffer[idx] = {
                                "id": tc_chunk.id or f"call_{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        if tc_chunk.id:
                            tool_calls_buffer[idx]["id"] = tc_chunk.id
                        if tc_chunk.function:
                            if tc_chunk.function.name:
                                tool_calls_buffer[idx]["function"]["name"] += tc_chunk.function.name
                            if tc_chunk.function.arguments:
                                tool_calls_buffer[idx]["function"]["arguments"] += tc_chunk.function.arguments

            if getattr(chunk, "usage", None) and chunk.usage:
                turn_tokens = chunk.usage.completion_tokens
            elif chunk.choices and (
                chunk.choices[0].delta.content or chunk.choices[0].delta.tool_calls
            ):
                turn_tokens += 1

        total_tokens += turn_tokens
        full_response += turn_content

        if not tool_calls_buffer:
            break

        reconstructed_calls = [tool_calls_buffer[i] for i in sorted(tool_calls_buffer.keys())]
        messages.append(
            {
                "role": "assistant",
                "content": turn_content or None,
                "tool_calls": reconstructed_calls,
            }
        )

        for tc in reconstructed_calls:
            fn_name = tc["function"]["name"]
            tools_used.append(fn_name)
            tool_output = execute_tool_call(fn_name, tc["function"]["arguments"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": tool_output,
                }
            )

    return full_response, first_token_time, total_tokens, tools_used


def main():
    base_url = load_secret("BASE_URL")
    api_key = load_secret("API_KEY")
    model = "meta-models/Muse-Glimmer-30B"  # Qwen/Qwen3.8-27B 
    csv_output_file = "RAG_eval_results.csv"

    rag_context = load_csv_context(CSV_FILES)
    client = OpenAI(base_url=base_url, api_key=api_key)

    total_tests = len(TEST_SUITE)
    ttft_valid, valid_tps_list, csv_rows = [], [], []
    passed_count = 0

    print(f"Starting Performance Benchmark for: {model}\n")

    for item in TEST_SUITE:
        start_time = time.perf_counter()
        system_prompt = (
            "You are a data assistant. Answer concisely based strictly on the CSV context. "
            "For simple lookups, answer directly. For counting, summing, or arithmetic, use tools.\n"
            f"{rag_context}"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["prompt"]},
        ]

        try:
            full_response, first_token_time, token_count, tools_used = stream_with_tools(
                client, model, messages, TOOLS_SCHEMA
            )
            end_time = time.perf_counter()
        except Exception as e:
            print(f"[{item['id']:02d}/{total_tests}] {item['cat']:<28} | ERROR: {e}")
            csv_rows.append(
                {
                    "Index": item["id"],
                    "Category": item["cat"],
                    "Status": "ERROR",
                    "Tools Used": "None",
                    "Expected Answer": item["expected"],
                    "Raw Output": str(e),
                }
            )
            continue

        is_pass = item["eval"](full_response)
        passed_count += int(is_pass)
        status = "PASS" if is_pass else "FAIL"
        tools_str = ", ".join(tools_used) if tools_used else "None"

        csv_rows.append(
            {
                "Index": item["id"],
                "Category": item["cat"],
                "Status": status,
                "Tools Used": tools_str,
                "Expected Answer": "" if is_pass else item["expected"],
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
                print(
                    f"[{item['id']:02d}/{total_tests}] {item['cat']:<28} | {status} | "
                    f"Tools: {tools_str:<22} | TTFT: {ttft:.3f}s | {tps:6.2f} tok/s ({token_count} tok)"
                )
            else:
                print(
                    f"[{item['id']:02d}/{total_tests}] {item['cat']:<28} | {status} | "
                    f"Tools: {tools_str:<22} | TTFT: {ttft:.3f}s | [Short Burst: {token_count} tok]"
                )
        else:
            print(
                f"[{item['id']:02d}/{total_tests}] {item['cat']:<28} | {status} | "
                f"Tools: {tools_str:<22} | TTFT: FAILED  | 0.00 tok/s"
            )

    with open(csv_output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Index", "Category", "Status", "Tools Used", "Expected Answer", "Raw Output"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n" + "=" * 55)
    print(" BENCHMARK & RAG EVALUATION SUMMARY")
    print("=" * 55)
    print(f"Total Tests Run: {total_tests}")
    print(f"Tests Passed:    {passed_count} ({passed_count/total_tests*100:.1f}%)")
    if ttft_valid:
        print(f"Average TTFT:    {statistics.mean(ttft_valid):.3f}s")
    if valid_tps_list:
        print(f"Average TPS:     {statistics.mean(valid_tps_list):.2f} tokens/s")
    print(f"\nDetailed evaluation logs saved to: {csv_output_file}")


if __name__ == "__main__":
    main()