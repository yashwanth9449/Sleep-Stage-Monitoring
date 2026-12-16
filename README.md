# Sleep Stage Scorer â€” Milestone 3 (Flask application)

Automatic sleep staging from single-channel EEG (Fpz-Cz) with a two-branch 1D CNN trained on Sleep-EDF Expanded (Sleep Cassette).
Upload an `.edf` recording and get a stage (Wake, N1, N2, N3, REM) and a confidence for every 30-second epoch, a hypnogram and stage percentages.

> **Educational prototype â€” not a diagnostic or medical device.** Trained on healthy adults, Fpz-Cz channel only. N1 is the least reliable stage.

Author: Yeshwanth Puchaakayala (A00098136)

## Repository layout
```
app.py             Flask routes (/, /predict, /health), validation, rendering
inference.py       EDF -> preprocessing -> model -> stages/probabilities
model.py           SleepCNN architecture (identical to the notebook)
templates/         index.html (upload form + result page)
export/            sleep_cnn.pt, config.json, labels.json, parity_reference.npz  (produced by the notebook)
notebook/          export_cell.py (final notebook cell that writes export/)
tests/             parity_check.py, test_invalid_inputs.py, run_unseen.py, benchmark_cpu.py
docs/              architecture diagram
```

## How to run it (exact commands)
```bash
git clone <YOUR-REPO-URL> sleep-stage-app
cd Sleep-Stage-Monitoring

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python app.py                        # then open http://127.0.0.1:5000
```
The `export/` folder must contain the four files produced by the notebook (see below).

## Producing `export/` from the notebook
Paste `notebook/export_cell.py` as the last cell of the training notebook (Colab), run it, unzip the downloaded `export.zip` into `export/`.

## Tests
```bash
python tests/parity_check.py                                   # notebook vs app probabilities (3 inputs)
python tests/test_invalid_inputs.py                            # wrong type / empty / corrupted files -> message, no crash
python tests/run_unseen.py a.edf b.edf c.edf [--channel NAME]  # unseen recordings
python tests/benchmark_cpu.py [recording.edf]                  # CPU timing
```

## API
`POST /predict?format=json` with form field `file` (and optional `channel`) returns JSON: per-epoch stages, probabilities, confidence, summary, timing, warnings. Errors return `{"error": "..."}` with HTTP 400.

## Limitations
Single channel (Fpz-Cz), healthy adults, 100 Hz after resampling; no sequence context between epochs; N1 and stage transitions are the weakest; other electrode positions give a warning and are less reliable.
