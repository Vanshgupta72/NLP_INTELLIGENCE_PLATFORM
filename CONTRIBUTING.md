# Contributing

Contributions that improve correctness, reliability, documentation, or test coverage are welcome.

## Development checks

1. Create and activate a Python virtual environment.
2. Install dependencies with `python -m pip install -r requirements.txt`.
3. Install the NLTK resources required by the project (see README).
4. Run tests with `python -m pytest -q`.

## Pull requests

- Keep changes focused and explain the motivation.
- Add tests for new or changed behaviour.
- Do not commit datasets, trained model artifacts, credentials, or local environment files.
- Update the README if supported tasks, API contracts, or setup steps change.
- State any external data or model prerequisites that were not exercised locally.

Please do not describe planned intent classification or FAQ matching as implemented functionality unless those modules are completed and tested.
