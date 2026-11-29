# jisa_v2_code — ReCon-HID JISA v2 analysis code

- `vendor/n10_03_code/src`: byte-identical N10 canonical source (see `vendor/README.md`).
- `transfer/runner.py`: unified RF/XGB/MLP transfer runner (Phase A1).
- `run_env.sh`: environment (CPU only, no bytecode, vendor on PYTHONPATH, 4 threads).
- `requirements.lock`: `pip freeze` of `/home/js/venv` (Python 3.10.12).

Outputs go only to `/home/js/reconhid_claude_workspace/working/outputs/JISA_V2_20261130/<phase>/`
(lab-server policy: home first, `/data` only if home lacks space; runner refuses to start below 20 GB free).
Every run receipt records this repository's commit and the runner sha256.
