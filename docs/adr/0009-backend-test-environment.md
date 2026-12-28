# Backend test environment

The backend test conftest loads missing values from `.env.example` into the process environment before importing test helpers or application modules. Settings is instantiated at import time, so the required values must exist by then. Using `setdefault` keeps an existing developer or CI environment authoritative while allowing a clean checkout without a `.env` file to run the tests.
