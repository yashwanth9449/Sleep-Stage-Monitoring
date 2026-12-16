# =====================================================================================
# 9. EXPORT FOR DEPLOYMENT  -- paste as the LAST cell of the Milestone 2 notebook and run it
#    (needs variables from the notebook: runs, best_name, mu, sd, Xva, yva, res_cnn, SleepCNN, ...)
# =====================================================================================
import shutil, zipfile
from google.colab import files

EXPORT_DIR = "export"
os.makedirs(EXPORT_DIR, exist_ok=True)
best_run = runs[best_name]
cfg_best = best_run["cfg"]

# 1) WEIGHTS - the best checkpoint (selected on validation kappa), state_dict only
shutil.copy(best_run["ckpt"], os.path.join(EXPORT_DIR, "sleep_cnn.pt"))

# 2) CONFIGURATION - everything the app needs to rebuild the model and repeat the preprocessing
config = dict(
    model_version="1.0",
    architecture="SleepCNN (two-branch 1D CNN)",
    dropout=cfg_best["dropout"],
    input_shape=[1, FS * EPOCH_LEN],
    channel="EEG Fpz-Cz", fs=FS, epoch_len=EPOCH_LEN,
    bandpass=[0.3, 35.0],
    scaler_mean=float(mu), scaler_std=float(sd), clip=10.0,      # TRAIN-only statistics (section 3)
    class_names=STAGE_NAMES,
    training_config=cfg_best, seed=SEED, n_subjects=N_SUBJECTS,
    validation_metrics={k: float(v) for k, v in res_cnn.items()},
)
with open(os.path.join(EXPORT_DIR, "config.json"), "w") as fh:
    json.dump(config, fh, indent=2)

# 3) LABELS - index -> stage name (also inside config.json)
with open(os.path.join(EXPORT_DIR, "labels.json"), "w") as fh:
    json.dump({str(i): n for i, n in enumerate(STAGE_NAMES)}, fh, indent=2)

# 4) PARITY REFERENCE - three validation epochs (N2, N3, REM) and the notebook's probabilities for them
model_cpu = SleepCNN(dropout=cfg_best["dropout"]).cpu()
model_cpu.load_state_dict(torch.load(best_run["ckpt"], map_location="cpu"))
model_cpu.eval()
not_clipped = np.abs(Xva).max(axis=1) < 9.9
idx = [int(np.where((yva == c) & not_clipped)[0][0]) for c in (2, 3, 4)]
epochs_uV = (Xva[idx] * sd + mu).astype(np.float32)               # undo scaling -> raw band-passed microvolts
with torch.no_grad():
    probs_nb = torch.softmax(model_cpu(torch.tensor(Xva[idx][:, None, :])), dim=1).numpy()
np.savez(os.path.join(EXPORT_DIR, "parity_reference.npz"),
         epochs_uV=epochs_uV, probs=probs_nb, labels=yva[idx], val_indices=np.array(idx))
print("Notebook probabilities for the 3 parity epochs:\n", np.round(probs_nb, 3))

# 5) download everything as one zip (unzip into the repo's  export/  folder)
with zipfile.ZipFile("export.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for fn in os.listdir(EXPORT_DIR):
        z.write(os.path.join(EXPORT_DIR, fn), fn)
print("Exported:", os.listdir(EXPORT_DIR))
files.download("export.zip")
