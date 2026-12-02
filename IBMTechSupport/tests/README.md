# IBMTechSupport tests

Run from the repository root with the existing project virtual environment.

```powershell
python -m pip install -r requirements-test.txt
python -m pytest --collect-only -q
python -m pytest -q
```

Run a group: `python -m pytest -q IBMTechSupport/tests/rag`.
Groups: retrieval, rag, judge, agent, evaluate, deployment.
Test modules are separate from runtime scripts and model evaluation results.
