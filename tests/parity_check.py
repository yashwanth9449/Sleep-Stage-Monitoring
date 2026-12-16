"""Parity check: the notebook and the application give the same probabilities for the same 3 inputs.
Run from the repo root:  python tests/parity_check.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from inference import SleepScorer

ref = np.load(os.path.join("export", "parity_reference.npz"))
scorer = SleepScorer()
app_probs = scorer.predict_epochs(ref["epochs_uV"])          # same function the Flask route uses
nb_probs = ref["probs"]
names = scorer.classes

print(f"{'input':<8}{'source':<10}" + "".join(f"{n:>8}" for n in names))
for i in range(len(nb_probs)):
    print(f"{i+1:<8}{'notebook':<10}" + "".join(f"{p:8.3f}" for p in nb_probs[i]))
    print(f"{'':<8}{'app':<10}" + "".join(f"{p:8.3f}" for p in app_probs[i]))
diff = np.abs(app_probs - nb_probs).max()
print(f"\nMax absolute difference: {diff:.2e}")
ok = np.allclose(app_probs, nb_probs, atol=5e-4) and (app_probs.argmax(1) == nb_probs.argmax(1)).all()
print("PARITY", "PASSED (identical to 3 decimal places)" if ok else "FAILED")
sys.exit(0 if ok else 1)
