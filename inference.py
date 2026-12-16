"""Inference module: EDF file -> per-epoch sleep stages + probabilities.

Mirrors the preprocessing used in the training notebook:
  channel Fpz-Cz -> 100 Hz -> band-pass 0.3-35 Hz -> 30-s epochs -> z-score with the TRAINING mean/std -> clip +-10.
Heavy libraries (torch, mne) are imported lazily so the Flask validation layer can be tested without them.
"""
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EXPORT_DIR = os.path.join(HERE, "export")


class InvalidInput(Exception):
    """The user supplied something we cannot score. The message is safe to show to the user."""


class SleepScorer:
    def __init__(self, export_dir=DEFAULT_EXPORT_DIR):
        import torch
        from model import SleepCNN

        with open(os.path.join(export_dir, "config.json")) as fh:
            self.cfg = json.load(fh)
        self.torch = torch
        self.classes = self.cfg["class_names"]
        self.model = SleepCNN(dropout=self.cfg["dropout"], n_classes=len(self.classes))
        state = torch.load(os.path.join(export_dir, "sleep_cnn.pt"), map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()                                   # disables dropout, freezes BatchNorm stats

    # ------------------------------------------------------------------ model side
    def preprocess_epochs(self, X_uV):
        """X_uV: (n, 3000) band-passed epochs in microvolts -> (n, 1, 3000) scaled float32."""
        z = (np.asarray(X_uV, dtype=np.float32) - self.cfg["scaler_mean"]) / self.cfg["scaler_std"]
        z = np.clip(z, -self.cfg["clip"], self.cfg["clip"]).astype(np.float32)
        return z[:, None, :]

    def predict_epochs(self, X_uV, batch_size=256):
        """Return softmax probabilities, shape (n, 5). This is the function the parity check uses."""
        x = self.torch.from_numpy(self.preprocess_epochs(X_uV))
        out = []
        with self.torch.no_grad():
            for i in range(0, len(x), batch_size):
                out.append(self.torch.softmax(self.model(x[i:i + batch_size]), dim=1))
        return self.torch.cat(out).numpy()

    # ------------------------------------------------------------------ file side
    def load_edf(self, path, channel=None):
        import mne
        mne.set_log_level("ERROR")
        fs, ep_len = self.cfg["fs"], self.cfg["epoch_len"]
        warnings = []
        try:
            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
        except Exception:
            raise InvalidInput("This file could not be read as an EDF recording. "
                               "It may be corrupted or not a polysomnography/EEG EDF file.")

        names = raw.ch_names
        if channel:
            if channel not in names:
                raise InvalidInput(f"Channel '{channel}' was not found. Available channels: {', '.join(names)}.")
            ch = channel
        elif self.cfg["channel"] in names:
            ch = self.cfg["channel"]
        else:
            eeg = [n for n, t in zip(names, raw.get_channel_types()) if t == "eeg"]
            if not eeg:
                raise InvalidInput(f"No EEG channel found (expected '{self.cfg['channel']}'). "
                                   f"Available channels: {', '.join(names)}. Type one in the channel box.")
            ch = eeg[0]
        if ch != self.cfg["channel"]:
            warnings.append(f"Channel '{ch}' was used instead of the training channel '{self.cfg['channel']}'. "
                            "Results are less reliable for other electrode positions.")
        raw.pick([ch])

        sf = raw.info["sfreq"]
        if sf < 70:
            raise InvalidInput(f"Sampling rate {sf:g} Hz is too low (need at least 70 Hz for the 0.3-35 Hz filter).")
        if int(round(sf)) != fs:
            raw.resample(fs)
            warnings.append(f"Signal resampled from {sf:g} Hz to {fs} Hz.")
        raw.filter(self.cfg["bandpass"][0], self.cfg["bandpass"][1], fir_design="firwin", verbose="ERROR")

        data = raw.get_data()[0] * 1e6                       # volts -> microvolts
        if not np.isfinite(data).all():
            raise InvalidInput("The signal contains missing or non-finite values.")
        n = len(data) // (fs * ep_len)
        if n < 1:
            raise InvalidInput("The recording is shorter than one 30-second epoch.")
        if data.std() < 0.1:
            raise InvalidInput("The selected channel looks flat (no signal).")
        X = data[: n * fs * ep_len].reshape(n, fs * ep_len)
        return X, ch, warnings

    def score_file(self, path, channel=None):
        t0 = time.perf_counter()
        X, ch, warnings = self.load_edf(path, channel)
        t1 = time.perf_counter()
        probs = self.predict_epochs(X)
        t2 = time.perf_counter()
        stages = probs.argmax(1)
        conf = probs.max(1)
        n = len(stages)
        summary = []
        for k, name in enumerate(self.classes):
            m = stages == k
            summary.append(dict(stage=name, epochs=int(m.sum()), percent=round(100 * m.mean(), 1),
                                mean_confidence=round(float(conf[m].mean()), 3) if m.any() else None))
        return dict(n_epochs=int(n), hours=round(n * self.cfg["epoch_len"] / 3600, 2), channel=ch,
                    stages=stages.tolist(), stage_names=[self.classes[i] for i in stages],
                    confidence=[round(float(c), 4) for c in conf], probabilities=probs.round(4).tolist(),
                    summary=summary, mean_confidence=round(float(conf.mean()), 3),
                    low_confidence_epochs=int((conf < 0.6).sum()), warnings=warnings,
                    timing=dict(read_and_preprocess_s=round(t1 - t0, 3), model_s=round(t2 - t1, 3),
                                total_s=round(t2 - t0, 3)))
