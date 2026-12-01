# Qwen3-8B Q3 side experiment

This directory preserves the original six-module q3_three_layer package from commit 1503e39ae260a4b9759f90ce0be970920ea2c322, the retained audited_client dependency, and the experiment's side adapter. The publication_provenance.json file records original and published source hashes. The adapter's default checkpoint is configured with CONFAGENT_MODEL_PATH, falling back to models/Qwen3-8B at the repository root.

For an external OpenAI-compatible inference service, install requirements-side.txt and provide the local checkpoint files and an 8192-token Qwen3-8B service.

~~~bash
export CONFAGENT_MODEL_PATH="/path/to/Qwen3-8B"
python side_qwen8b_compare.py --output /path/to/new-local-run --base-url http://127.0.0.1:18000/v1 --run
~~~

The retained generic package also has optional Hugging Face and LoRA code paths. Their original training dependency pins are in requirements-q3-optional.txt. The Qwen3-8B side comparison uses the external inference service and ridge selection.

The audit_published.py script checks the released normalized predictions, memory construction, fitted policy, held-out execution histories, and reported per-condition token costs. Run it after the accompanying result files are present.

~~~bash
python audit_published.py
~~~

The public audit verifies the joined predictions and the environment replay. Original request-payload hashes and original source hashes remain provenance records for the privately retained raw run. The publication substitutes a portable checkpoint default and omits machine metadata and raw request/response logs.
