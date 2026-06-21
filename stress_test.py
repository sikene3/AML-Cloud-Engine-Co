import time
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

URL = "http://localhost:8000/predict"
API_KEY = "AML_Super_Secret_Key_2026"
CONCURRENT_REQUESTS = 5000
REQUEST_TIMEOUT = 10

HEADERS = {
    "Content-Type": "application/json",
    "X-API-Key": API_KEY,
}

TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]


def build_payload():
    tx_type = random.choice(TRANSACTION_TYPES)
    amount = round(random.uniform(1.0, 500_000.0), 2)
    oldbalanceOrg = round(random.uniform(0.0, 1_000_000.0), 2)
    newbalanceOrig = round(max(oldbalanceOrg - amount, 0.0), 2)
    oldbalanceDest = round(random.uniform(0.0, 1_000_000.0), 2)
    newbalanceDest = round(oldbalanceDest + amount, 2)
    return {
        "step": random.randint(1, 744),
        "type": tx_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
    }


def send_request():
    payload = build_payload()
    try:
        resp = requests.post(URL, json=payload, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        return ("http", resp.status_code, resp.elapsed.total_seconds())
    except requests.ConnectionError:
        return ("connection_error", None, None)
    except requests.Timeout:
        return ("timeout", None, None)
    except requests.RequestException as e:
        return ("request_error", str(e), None)


def percentile(sorted_values, p):
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * p / 100.0
    f = int(k)
    c = k - f
    if f + 1 < len(sorted_values):
        return sorted_values[f] + c * (sorted_values[f + 1] - sorted_values[f])
    return sorted_values[f]


def main():
    print(f"Target: {URL}")
    print(f"Concurrent requests: {CONCURRENT_REQUESTS}")
    print(f"Request timeout: {REQUEST_TIMEOUT}s")
    print("=" * 60)

    start = time.monotonic()

    latencies = []
    failure_counts = defaultdict(int)

    with ThreadPoolExecutor(max_workers=CONCURRENT_REQUESTS) as executor:
        futures = [executor.submit(send_request) for _ in range(CONCURRENT_REQUESTS)]
        for future in as_completed(futures):
            category, detail, latency = future.result()
            if category == "http" and detail == 200:
                latencies.append(latency)
            elif category == "http":
                failure_counts[f"HTTP {detail}"] += 1
            elif category == "connection_error":
                failure_counts["Connection Error"] += 1
            elif category == "timeout":
                failure_counts["Timeout"] += 1
            else:
                failure_counts[f"Request Error ({detail})"] += 1

    elapsed = time.monotonic() - start

    success = len(latencies)
    total_failed = CONCURRENT_REQUESTS - success

    print(f"\n{'─' * 60}")
    print(f"  Total time:        {elapsed:.2f} seconds")
    print(f"  Requests sent:     {CONCURRENT_REQUESTS}")
    print(f"  Throughput:        {CONCURRENT_REQUESTS / elapsed:.2f} req/s")
    print(f"{'─' * 60}")

    print(f"\n  Results Breakdown:")
    print(f"  {'─' * 40}")
    print(f"  Successful (200 OK):  {success:>5}  ({success / CONCURRENT_REQUESTS * 100:.1f}%)")
    print(f"  Failed:               {total_failed:>5}  ({total_failed / CONCURRENT_REQUESTS * 100:.1f}%)")
    print(f"  {'─' * 40}")

    if failure_counts:
        print(f"\n  Failure Categories:")
        for reason, count in sorted(failure_counts.items(), key=lambda x: -x[1]):
            print(f"    {reason:<30} {count:>5}")

    if latencies:
        latencies.sort()
        avg = sum(latencies) / len(latencies)
        print(f"\n  Latency — Successful Requests Only (seconds):")
        print(f"  {'─' * 45}")
        print(f"    Min:  {latencies[0]:.4f}")
        print(f"    Max:  {latencies[-1]:.4f}")
        print(f"    Avg:  {avg:.4f}")
        print(f"    P50:  {percentile(latencies, 50):.4f}")
        print(f"    P95:  {percentile(latencies, 95):.4f}")
        print(f"    P99:  {percentile(latencies, 99):.4f}")

    print(f"\n{'=' * 60}")


if __name__ == "__main__":
    main()
