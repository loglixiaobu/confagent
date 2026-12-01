# Q2 verification pilot

The source directory contains the Q2 runtime from commit 4951409459275b15a7fa387636d715fe6d0d8108, its frozen Q1 calibrator, and the API-Bank adapter used to prepare the cohorts. File hashes are listed in source/publication_provenance.json.

Install source/requirements.txt. Put the original API-Bank test-data/level-3.json and training-data/lv3-response-train.json under the main repository's data/api-bank. Cohort selection also uses the published Q1 outputs/confidence_minimal_v1/validation_protocol.json. The original corpus must match its frozen checksum.

Run the following from this experiment directory. Q2_ENDPOINTS accepts host and port, with multiple identically configured endpoints separated by commas. The compatible Qwen3-8B service uses the Hermes tool parser and an 8192-token context. Q2_THERMAL_HEALTH identifies a local JSON status file with a Unix updated_at and boolean can_submit.

~~~bash
Q2_SOURCE="$(realpath source)"
PUBLIC_SOURCE="$(realpath ../..)"
PILOT="$(mktemp -d)"
Q2_PYTHON="$(command -v python3)"
export Q2_ENDPOINTS="127.0.0.1:18000"
export Q2_THERMAL_HEALTH="/path/to/local-monitor.json"

cp prepare_cohorts.py run_gated_q2.py run_cohort.sh run_interleaved.sh summarize_pilot.py REPRODUCE.md "$PILOT/"
"$Q2_PYTHON" prepare_cohorts.py "$PILOT" "$Q2_SOURCE" "$PUBLIC_SOURCE"
bash run_cohort.sh "$Q2_SOURCE" "$PILOT" development "$Q2_PYTHON" "$Q2_ENDPOINTS"
bash run_interleaved.sh "$Q2_SOURCE" "$PILOT" heldout "$Q2_PYTHON" "$Q2_ENDPOINTS"
"$Q2_PYTHON" summarize_pilot.py "$PILOT" "$PILOT/shareable" "$Q2_SOURCE"
~~~

The runner preserves completed trajectories when resuming an interrupted batch. It writes raw model requests, local runtime metadata, and diagnostic logs into the selected local run directory. Review those files before sharing a new run.

The published case aggregates support the reported task and policy counts. The original raw model responses remain outside the public evidence bundle.
