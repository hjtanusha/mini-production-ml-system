
import time
import statistics
import requests


API_URL = "http://127.0.0.1:8000/predict"
TOTAL_REQUESTS = 100


sample_customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
}


def run_benchmark():
    latencies = []

    print(f"Running {TOTAL_REQUESTS} API requests...")

    for request_number in range(TOTAL_REQUESTS):
        start_time = time.perf_counter()

        response = requests.post(
            API_URL,
            json=sample_customer
        )

        end_time = time.perf_counter()

        if response.status_code == 200:
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
        else:
            print(
                f"Request {request_number + 1} failed: "
                f"{response.status_code}"
            )

    if not latencies:
        print("Benchmark failed: no successful requests.")
        return

    print("\n--- API Latency Results ---")
    print(f"Successful requests: {len(latencies)}")
    print(f"p50 latency: {statistics.median(latencies):.2f} ms")
    print(f"p95 latency: {sorted(latencies)[int(0.95 * len(latencies)) - 1]:.2f} ms")
    print(f"p99 latency: {sorted(latencies)[int(0.99 * len(latencies)) - 1]:.2f} ms")


if __name__ == "__main__":
    run_benchmark()
