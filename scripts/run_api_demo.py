"""Demonstrate valid and invalid requests using the requests HTTP client."""

from __future__ import annotations

import os

import requests


BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
REQUESTS = [
    {
        "forecast_irradiance": 800,
        "cloud_cover": 20,
        "module_temperature": 35,
        "soiling_index": 4,
        "inverter_efficiency": 97,
        "available_capacity": 350,
        "shading_fraction": 5,
        "rain_expected": 0,
    },
    {
        "forecast_irradiance": 500,
        "cloud_cover": 70,
        "module_temperature": 55,
        "soiling_index": 12,
        "inverter_efficiency": 90,
        "available_capacity": 200,
        "shading_fraction": 22,
        "rain_expected": 1,
    },
]


def main() -> None:
    health = requests.get(f"{BASE_URL}/health", timeout=10)
    health.raise_for_status()
    print(f"Health: {health.json()}")

    for index, payload in enumerate(REQUESTS, start=1):
        response = requests.post(f"{BASE_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        print(f"Valid prediction {index}: {response.json()}")

    invalid_payload = {**REQUESTS[0], "forecast_irradiance": -1}
    invalid_response = requests.post(f"{BASE_URL}/predict", json=invalid_payload, timeout=10)
    if invalid_response.status_code != 422:
        raise RuntimeError(f"Expected invalid input HTTP 422, got {invalid_response.status_code}.")
    print(f"Invalid prediction rejected: HTTP {invalid_response.status_code}")


if __name__ == "__main__":
    main()