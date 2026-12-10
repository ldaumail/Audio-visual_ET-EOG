import numpy as np
import pandas as pd
import os.path as op
import sys

current_dir = op.dirname(op.abspath(__file__))
sys.path.append(current_dir)
import utils.cnn_xpos_helpers as ch

#-------------------------------
#Prepare all participants data
#-------------------------------
data_dir = op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'data', 'v05')

participants = {'sub-04', 'sub-06', 'sub-07', 'sub-08', 'sub-09', 'sub-10'}
all_X = []
all_x_pos = []
all_x_dir = []
all_x_speed = []
all_subjects = []
for participant in participants:
    filepath = op.join(data_dir, f"{participant}_v05", f"{participant}_model_data_filt_audio_visual_motion_v05_1.mat")
    X, x_pos, x_dir, x_speed = ch.load_mat_data(filepath)

    all_X.append(X) #EOG data + event codes of blinks, saccades, pursuits
    all_x_pos.append(x_pos) #Eyelink eye position data = target training data
    all_x_dir.append(x_dir)
    all_x_speed.append(x_speed) #target dot drifting speed (not eye speed)

    # 👇 critical for LOSO
    all_subjects.append(np.array([participant] * len(X)))

all_X = np.concatenate(all_X, axis=0)
all_x_pos = np.concatenate(all_x_pos, axis=0)
all_x_dir = np.concatenate(all_x_dir, axis=0)
all_x_speed = np.concatenate(all_x_speed, axis=0)
all_subjects = np.concatenate(all_subjects, axis=0)


#====================================================
# Train, and then test the model after each iteration
#====================================================
fs = 125

sequence_lengths = {
    0.5: int(0.5 * fs),
    1.0: int(1.0 * fs),
    1.5: int(1.5 * fs),
    2.0: int(2.0 * fs),
}
# ---------- feature builders (per eye e; channel layout: 0-1 EOG, 2-3 blink, 4-5 sacc, 6-7 pursuit) ----------
def feat_eog(X, e):
    return X[:, e, :][..., None]                                   # (N, T, 1)

def feat_gated(X, e):                                              # same gating as EOGNet
    eog = X[:, e, :]
    return np.stack([eog * X[:, 2 + e, :],
                     eog * X[:, 4 + e, :],
                     eog * X[:, 6 + e, :]], axis=-1)               # (N, T, 3)

def lagged_features(F, lags=12):
    """F: (N, T, C) -> (N, T, C*(2*lags+1)), zero-padded at the edges like the CNN."""
    N, T, C = F.shape
    Fp = np.pad(F, ((0, 0), (lags, lags), (0, 0)))
    return np.concatenate([Fp[:, k:k + T, :] for k in range(2 * lags + 1)], axis=-1)

def feat_gated_lagged(X, e, lags=12):
    eog = X[:, e, :]
    G = np.stack([eog * X[:, 2 + e, :], eog * X[:, 4 + e, :], eog * X[:, 6 + e, :]], axis=-1)
    return lagged_features(G, lags)

FEATURES = {"lr_eog": feat_eog, "lr_gated": feat_gated, "lr_lagged": feat_gated_lagged} #"lr_eog": feat_eog, 

def evaluate(pred, true_norm, true_deg, speed, test_mask, xpos_mean, xpos_std):
    valid = ~test_mask
    p = np.where(valid, pred, np.nan)            # masked COPIES, originals untouched
    t = np.where(valid, true_norm, np.nan)
    overall = ch.get_pos_performance(p, t)
    per_speed = ch.get_pos_performance_per_speed(p, t, speed, valid=valid, scale=xpos_std)
    summ = ch.per_speed_summary(dict(pred_pos=p, true_pos=t, true_speed=speed), xpos_std)
    bins = ch.rmse_by_position_bin(pred, true_deg, speed, valid, xpos_mean, xpos_std)
    return overall, per_speed, summ, bins

# ---------- setup ----------
participants = sorted(participants)
MODELS = ["cnn", *FEATURES.keys()]
n_subj, n_cvit = len(participants), 5
n_samples = int(2.0 * fs)

offsets_ms = [0, 120, 180, 250, 500]
offsets = sorted({int(round(ms * fs / 1000)) for ms in offsets_ms})   # in samples
max_off = max(offsets)
L = n_samples - max_off                                               # common window length
print("offsets (samples):", offsets, "= ms:", [o / fs * 1000 for o in offsets])

offset_rows = []     # one row per offset x model x iteration x participant x speed
offset_bin_rows = []

for off in offsets:
    print(f"\n===== offset {off} samples ({off / fs * 1000:.0f} ms) =====")
    for it in range(n_cvit):
        for t, test_participant in enumerate(participants):
            train_idx = all_subjects != test_participant
            test_idx  = all_subjects == test_participant

            Xtr_c, ptr_c = ch.crop_sequences(all_X[train_idx], all_x_pos[train_idx], n_samples)
            Xte_c, pte_c = ch.crop_sequences(all_X[test_idx],  all_x_pos[test_idx],  n_samples)
            x_speed_train, x_speed_test = all_x_speed[train_idx], all_x_speed[test_idx]

            def align(Xc, pc, n):
                X_in  = Xc[:, :, :L].copy()                      # EOG + codes at time i
                pos_t = pc[:, :, n:n + L].copy()                 # Eyelink position at time i + n
                bad = ((Xc[:, 2:4, :L] > 0) | (Xc[:, 2:4, n:n + L] > 0) #EOG blinks + Target (Eye position) blinks
                       | (np.abs(pos_t) > 30))
                return X_in, pos_t, bad

            X_train, x_pos_train, train_mask = align(Xtr_c, ptr_c, off)
            X_test,  x_pos_test,  test_mask  = align(Xte_c, pte_c, off)

            # normalization from valid training samples only
            eog_mean = X_train[:, :2, :][~train_mask].mean()
            eog_std  = X_train[:, :2, :][~train_mask].std()
            xpos_mean = x_pos_train[~train_mask].mean()
            xpos_std  = x_pos_train[~train_mask].std()

            X_train[:, :2, :] = (X_train[:, :2, :] - eog_mean) / (eog_std + 1e-8)
            X_test[:,  :2, :] = (X_test[:,  :2, :] - eog_mean) / (eog_std + 1e-8)
            y_train_norm = (x_pos_train - xpos_mean) / (xpos_std + 1e-8)
            y_test_norm  = (x_pos_test  - xpos_mean) / (xpos_std + 1e-8)

            # train_model builds its loss mask from input blinks and |x_pos| > 30.
            # Flag every invalid target sample through x_pos (value only used for the mask);
            # y_train_norm stays finite so gradients are not affected.
            x_pos_train_for_mask = np.where(train_mask, 999.0, x_pos_train)

            train_ds = ch.EOGDataset(X_train, y_train_norm, x_pos_train_for_mask, x_speed_train)
            test_ds  = ch.EOGDataset(X_test,  y_test_norm,  x_pos_test,           x_speed_test)
            model, history = ch.train_model(train_ds)
            pred_cnn, _, _ = ch.get_network_output(model, test_ds)

            pred_by_model = {"cnn": pred_cnn}
            for name, fn in FEATURES.items():
                if name in ("lr_gated", "lr_eog"):
                    pred_by_model[name] = ch.fit_predict_lr(fn, X_train, y_train_norm, ~train_mask, X_test)
                elif name == "lr_lagged":
                    pred_by_model[name] = ch.fit_predict_ridge(fn, X_train, y_train_norm, ~train_mask, X_test)

            for name, pred in pred_by_model.items():
                overall, per_sp, summ, bins = evaluate(
                    pred, y_test_norm, x_pos_test, x_speed_test, test_mask, xpos_mean, xpos_std)
                offset_rows.append(dict(offset_samples=off, offset_ms=off / fs * 1000,
                                        model=name, iteration=it, participant=test_participant,
                                        speed=np.nan, rmse_deg=overall * xpos_std))
                for speed, metrics in summ.items():
                    offset_rows.append(dict(offset_samples=off, offset_ms=off / fs * 1000,
                                            model=name, iteration=it, participant=test_participant,
                                            speed=speed, rmse_deg=metrics["rmse_deg"]))
                for r in bins:
                    offset_bin_rows.append(
                        dict(offset_samples=off, offset_ms=off / fs * 1000,
                            model=name, iteration=it, participant=test_participant, **r,))

offset_df = pd.DataFrame(offset_rows)
offset_bin_df = pd.DataFrame(offset_bin_rows)


# all_true_pos = np.concatenate(all_true_pos)
# all_pred_pos = np.concatenate(all_pred_pos)
# all_fold_ids = np.concatenate(all_fold_ids)
# all_cv_ids = np.concatenate(all_cv_ids)

#===================================================================================================================================
# Figures
#===================================================================================================================================
import matplotlib.pyplot as plt
import os

def plot_offset_rmse(offset_df, speed=None, save_path=None, filename="rmse_by_offset.png"):
    d = offset_df[offset_df["speed"].isna()] if speed is None else offset_df[offset_df["speed"] == speed]
    part = d.groupby(["model", "offset_ms", "participant"], as_index=False)["rmse_deg"].mean()
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, g in part.groupby("model"):
        st = g.groupby("offset_ms")["rmse_deg"].agg(["mean", "std", "count"])
        ax.errorbar(st.index, st["mean"], yerr=st["std"] / np.sqrt(st["count"]),
                    fmt="-o", capsize=3, label=m)
    ax.set_xlabel("Target offset (ms): position at t + offset predicted from EOG up to t")
    ax.set_ylabel("RMSE (deg)")
    ax.grid(alpha=0.3); ax.legend(frameon=False)
    plt.tight_layout()
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(op.join(save_path, filename), dpi=300, bbox_inches="tight")
    plt.show()

save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots')
plot_offset_rmse(offset_df, save_path=save_path)

## Binned

# def rmse_by_offset_position_bin(
#     pred_norm,
#     true_deg,
#     speed,
#     valid,
#     xpos_mean,
#     xpos_std,
#     offset_ms=0.0,
#     bins=np.arange(-20, 25, 5),
#     min_n=50,
# ):
#   """
#     Compute RMSE in degrees per speed x 5-deg position bin for a single target offset.
#     pred_norm : (N, 2, T) normalized predictions
#     true_deg  : (N, 2, T) raw eye position in degrees (aligned to target offset)
#     speed     : (N,) target speed per trial
#     valid     : (N, 2, T) True = usable sample (~test_mask)
#     """
#   pred_deg = pred_norm * xpos_std + xpos_mean
#   centers = (bins[:-1] + bins[1:]) / 2
#   rows = []
#   for s in np.unique(speed):
#     m = (speed[:, None, None] == s) & valid
#     for b in range(len(bins) - 1):
#       mb = m & (true_deg >= bins[b]) & (true_deg < bins[b + 1])
#       n_valid = int(mb.sum())
#       if n_valid >= min_n:
#         rmse = float(np.sqrt(np.mean((pred_deg[mb] - true_deg[mb]) ** 2)))
#         rows.append(
#             dict(
#                 offset_ms=offset_ms,
#                 speed=s,
#                 bin=centers[b],
#                 n=n_valid,
#                 rmse_deg=rmse,
#             )
#         )
#   return rows
import os
import os.path as op
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


def _pool_within_unit(df, group_cols, metric="rmse_deg"):
  """
    Collapse rows within each (model, offset_ms, bin, unit) group.
    Uses sample-weighted MSE when 'n' is available; otherwise simple mean.
    """
  if "n" in df.columns and df["n"].notna().all():
    w = df["n"].to_numpy(dtype=float)
    mse = (df[metric].to_numpy(dtype=float)) ** 2
    tmp = df[group_cols].copy()
    tmp["_w_mse"] = w * mse
    tmp["_w"] = w
    agg = tmp.groupby(group_cols, as_index=False)[["_w_mse", "_w"]].sum()
    agg[metric] = np.sqrt(agg["_w_mse"] / agg["_w"].replace(0, np.nan))
    return agg[group_cols + [metric]]

  return df.groupby(group_cols, as_index=False)[metric].mean()


def plot_offset_bin_rmse(
    offset_bin_df,
    models=None,
    offsets=None,
    speed=None,
    unit="participant",
    cmap="viridis",
    min_units=3,
    show_dots=False,
    save_path=None,
    filename=None,
    ylim=None,
):
  """
    Plot one subplot per model: x = 5-deg position bin center (deg), one line per offset_ms.
    Line = mean across units, shaded band = SEM across units.

    models : None (all models in filtered data) or sequence of model names in subplot order.
    speed  : None (pool across all speeds in offset_bin_df), scalar speed, or iterable of speeds.
    unit   : "participant" or "iteration".
    """
  metric = "rmse_deg"

  if speed is None:
    d = offset_bin_df.copy()
    speed_tag = "all speeds"
  elif np.ndim(speed) == 0:
    d = offset_bin_df[offset_bin_df["speed"] == speed].copy()
    speed_tag = f"speed = {speed:g} deg/s"
  else:
    speed_list = list(speed)
    d = offset_bin_df[offset_bin_df["speed"].isin(speed_list)].copy()
    speed_tag = f"speeds = {speed_list}"

  if d.empty:
    raise ValueError("No rows matched the requested speed filter in offset_bin_df.")

  if models is None:
    model_list = sorted(d["model"].dropna().unique())
  else:
    model_list = list(models)

  if not model_list:
    raise ValueError("No models to plot.")

  d = d[d["model"].isin(model_list)]

  if offsets is None:
    offset_list = sorted(d["offset_ms"].dropna().unique())
  else:
    offset_list = list(offsets)

  if not offset_list:
    raise ValueError("No target offsets found in filtered data.")

  d = d[d["offset_ms"].isin(offset_list)]
  norm = Normalize(vmin=min(offset_list), vmax=max(offset_list))
  cm = plt.get_cmap(cmap)

  # Collapse across speeds and/or iterations within each (model, offset_ms, bin, unit)
  group_cols = ["model", "offset_ms", "bin", unit]
  df = _pool_within_unit(d, group_cols=group_cols, metric=metric)

  fig, axes = plt.subplots(
      len(model_list),
      1,
      sharex=True,
      sharey=True,
      squeeze=False,
      figsize=(10, 3.8 * len(model_list)),
  )
  axes = axes.flatten()

  for ax, mod in zip(axes, model_list):
    dm = df[df["model"] == mod]
    for off in offset_list:
      do = dm[dm["offset_ms"] == off]
      stats = do.groupby("bin")[metric].agg(["mean", "std", "count"])
      stats = stats[stats["count"] >= min_units]
      if stats.empty:
        continue

      sem = stats["std"] / np.sqrt(stats["count"])
      c = cm(norm(off))
      ax.plot(
          stats.index,
          stats["mean"],
          "-o",
          color=c,
          linewidth=1.8,
          markersize=4,
          label=f"{off:g} ms",
      )
      ax.fill_between(
          stats.index,
          stats["mean"] - sem,
          stats["mean"] + sem,
          color=c,
          alpha=0.15,
          linewidth=0,
      )
      if show_dots:
        ax.scatter(do["bin"], do[metric], s=10, color=c, alpha=0.4)

    ax.set_title(f"Model = {mod}", fontsize=15, fontweight="bold")
    ax.set_ylabel("RMSE (deg)", fontsize=13)
    ax.grid(alpha=0.3)
    if ylim is not None:
      ax.set_ylim(ylim)

  axes[-1].set_xlabel("Eye position bin center (5° bins, deg)", fontsize=13)
  fig.suptitle(
      f"5° Binned RMSE by target offset ({speed_tag}, mean ± SEM, units ="
      f" {unit}s)",
      fontsize=16,
      fontweight="bold",
  )
  plt.tight_layout(rect=[0, 0, 0.92, 0.96])
  cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cm), ax=axes, pad=0.02)
  cbar.set_label("Target offset (ms)", fontsize=13)

  if save_path is not None:
    os.makedirs(save_path, exist_ok=True)
    safe_tag = speed_tag.replace(" ", "_").replace("=", "").replace("/", "")
    out_file = filename or f"bin_rmse_offset_all_models_{unit}_{safe_tag}.png"
    plt.savefig(op.join(save_path, out_file), dpi=300, bbox_inches="tight")
  plt.show()

save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots')
plot_offset_bin_rmse(offset_bin_df, save_path=save_path)

plot_offset_bin_rmse(offset_bin_df, models = ["cnn"], offsets=None, speed= 20, filename = 'bin_rmse_offset_cnn_fast',save_path=save_path)
#=====================================================
#Saccades, smooth pursuit, velocity gain
#=====================================================
df_ps = ch.pursuit_saccade_by_position(all_X, all_x_pos, all_x_speed, all_subjects,
                                    n_samples=int(2.0 * fs))
ch.plot_pursuit_saccade_by_position(df_ps, save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'))


sp, b_lo, b_hi = 10, -20, -15
T = all_x_pos.shape[-1]; s0 = max(0, int(np.floor(T/2 - n_samples/2)))
pos = all_x_pos[:, 0, s0:s0+n_samples]
spd = np.asarray(all_x_speed).reshape(len(pos), -1)[:, 0]
inb = (pos >= b_lo) & (pos < b_hi) & (spd[:, None] == sp)
for part in np.unique(all_subjects):
    m = inb[all_subjects == part]
    print(part, "samples:", m.sum(), "trials:", m.any(axis=1).sum())

