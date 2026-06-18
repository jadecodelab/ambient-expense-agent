install:
	uv pip install -e .
	agents-cli install

playground:
	agents-cli playground

run:
	uv run uvicorn expense_agent.agent_runtime_app:app --host 127.0.0.1 --port 8080

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	uv run python tests/eval/run_grade.py eval grade --traces artifacts/traces/generated_traces.json --config tests/eval/eval_config.yaml
