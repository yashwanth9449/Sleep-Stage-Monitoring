"""Flask application: browser -> /predict route -> inference module -> model."""
import base64
import io
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, jsonify, render_template, request

from inference import InvalidInput, SleepScorer

MAX_MB = 200
EDF_MAGIC = b"0       "          # every EDF/EDF+ header starts with the version field "0" padded to 8 bytes
PURPOSE = ("Educational prototype. It estimates sleep stages (Wake, N1, N2, N3, REM) for each 30-second epoch of a "
           "single-channel EEG recording. It was trained on healthy adults (Sleep-EDF Cassette, Fpz-Cz channel) and is "
           "NOT a diagnostic or medical device. N1 is the least reliable stage; recordings from other electrodes, "
           "devices or patient groups may give poor results.")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
_scorer = None


def get_scorer():
    """Load the model once, on first use."""
    global _scorer
    if _scorer is None:
        _scorer = SleepScorer()
    return _scorer


def wants_json():
    return request.args.get("format") == "json" or request.accept_mimetypes.best == "application/json"


def fail(message, code=400):
    if wants_json():
        return jsonify(error=message), code
    return render_template("index.html", error=message, purpose=PURPOSE, max_mb=MAX_MB), code


def hypnogram_png(stages, class_names):
    level = {0: 4, 1: 2, 2: 1, 3: 0, 4: 3}                     # Wake top, then REM, N1, N2, N3
    y = [level[s] for s in stages]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.step(np.arange(len(y)) * 30 / 3600, y, where="post", color="black", lw=1)
    ax.set_yticks(range(5)); ax.set_yticklabels(["N3", "N2", "N1", "REM", "Wake"])
    ax.set_xlabel("Time (hours)"); ax.set_title("Predicted hypnogram")
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", purpose=PURPOSE, max_mb=MAX_MB)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(status="ok")


@app.route("/predict", methods=["POST"])
def predict():
    f = request.files.get("file")
    if f is None or not f.filename:
        return fail("No file was selected. Please choose an .edf recording.")
    if not f.filename.lower().endswith(".edf"):
        ext = os.path.splitext(f.filename)[1] or "(none)"
        return fail(f"Unsupported file type '{ext}'. Please upload an .edf recording.")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "upload.edf")
        f.save(path)
        size = os.path.getsize(path)
        if size == 0:
            return fail("The uploaded file is empty.")
        with open(path, "rb") as fh:
            if fh.read(8) != EDF_MAGIC:
                return fail("This does not look like a valid EDF file (wrong header). "
                            "Please upload a genuine .edf recording, not a renamed file.")
        try:
            result = get_scorer().score_file(path, channel=(request.form.get("channel") or "").strip() or None)
        except InvalidInput as e:
            return fail(str(e))
        except Exception:
            app.logger.exception("Unexpected error while scoring")
            return fail("Something went wrong while analysing this file. Please try another recording.", 500)

    result["filename"] = f.filename
    result["purpose"] = PURPOSE
    if wants_json():
        return jsonify(result)
    plot = hypnogram_png(result["stages"], get_scorer().classes)
    return render_template("index.html", result=result, plot=plot, purpose=PURPOSE, max_mb=MAX_MB)


@app.errorhandler(413)
def too_large(_):
    return fail(f"File too large (limit {MAX_MB} MB).", 413)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
