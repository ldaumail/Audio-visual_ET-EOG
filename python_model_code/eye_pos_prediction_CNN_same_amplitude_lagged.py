import numpy as np
import pandas as pd
import os.path as op
import sys

current_dir = op.dirname(op.abspath(__file__))
sys.path.append(current_dir)
import utils.cnn_xpos_helpers_padded as ch

#-------------------------------
#Prepare all participants data
#-------------------------------
data_dir = op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'data', 'v05')

participants = {'sub-04', 'sub-06', 'sub-07', 'sub-08', 'sub-09', 'sub-10'}
fs = 125
all_X = []
all_x_pos = []
all_x_dir = []
all_x_speed = []
all_subjects = []
all_num_samples_speed = []
for participant in participants:
    filepath = op.join(data_dir, f"{participant}_v05", f"{participant}_model_data_filt_audio_visual_motion_v05_1.mat")
    slowest_speed = 5 #deg/s
    amplitude = 40
    Tmax = int((amplitude/slowest_speed)*fs)
    X, x_pos, x_dir, x_speed, num_samples_speed = ch.load_mat_data_padded(filepath, Tmax)

    all_X.append(X) #EOG data + event codes of blinks, saccades, pursuits
    all_x_pos.append(x_pos) #Eyelink eye position data = target training data
    all_x_dir.append(x_dir)
    all_x_speed.append(x_speed) #target dot drifting speed (not eye speed)
    all_num_samples_speed.append(num_samples_speed) # each trial samples = True, rest is padded (False in this boolean array)

    # 👇 critical for LOSO
    all_subjects.append(np.array([participant] * len(X)))

all_X = np.concatenate(all_X, axis=0)
all_x_pos = np.concatenate(all_x_pos, axis=0)
all_x_dir = np.concatenate(all_x_dir, axis=0)
all_x_speed = np.concatenate(all_x_speed, axis=0)
all_num_samples_speed = np.concatenate(all_num_samples_speed, axis=0)
all_subjects = np.concatenate(all_subjects, axis=0)


#====================================================
# Check data and conditions
#====================================================

# save_path = op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots')
# save_name = op.join('eyelink_traces_noblink.png')
# ch.plot_traces(all_x_pos, all_x_dir,
#     all_x_speed, all_subjects, save_path,
#     save_name,
#     channel_idx=0,
#     ylim = [-40, 40],
#     time=None,
#     alpha_trials=0.4,
#     alpha_subject=0.8
# )

# # Proportion of invalid data (>< 30 deg)
# fs = 125

# sequence_lengths = {
#     0.5: int(0.5 * fs),
#     1.0: int(1.0 * fs),
#     1.5: int(1.5 * fs),
#     2.0: int(2.0 * fs),
# }
# ch.plot_invalid_values_subj(all_x_pos, all_x_speed, all_subjects, sequence_lengths,
#                     save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'))

#====================================================
# Train, and then test the model after each iteration
#====================================================


# sequence_lengths = {
#     0.5: int(0.5 * fs),
#     1.0: int(1.0 * fs),
#     1.5: int(1.5 * fs),
#     2.0: int(2.0 * fs),
# 
def align(Xc, pc, vc, n):
    """
    Xc: (N, 8, T) EOG+codes, pc: (N, 2, T) Eyelink, vc: (N, T) True = real (non-padded) sample.
    Input at time i is paired with the target at time i + n.
    """
    T = Xc.shape[-1]
    j0, L, i0 = n, T - n, 0

    X_in  = Xc[:, :, i0:i0 + L].copy() #EOG + blink/saccs/pursuit info
    pos_t = pc[:, :, j0:j0 + L].copy() #Eyelink data
    v = vc[:, i0:i0 + L] & vc[:, j0:j0 + L]                  # input and target both real
    bad = ((Xc[:, 2:4, i0:i0 + L] > 0) | (Xc[:, 2:4, j0:j0 + L] > 0)   # blink at input or target
           | np.isnan(pos_t) | (np.abs(pos_t) > 30)
           | ~np.isfinite(X_in[:, :2, :])
           | ~v[:, None, :])
    return X_in, pos_t, bad

def lagged_features(F, lags=12):
    N, T, C = F.shape
    Fp = np.pad(F, ((0, 0), (lags, lags), (0, 0)))
    return np.concatenate([Fp[:, k:k + T, :] for k in range(2 * lags + 1)], axis=-1)

def feat_gated_lagged(X, e, lags=12):
    eog = X[:, e, :]
    G = np.stack([eog * X[:, 2 + e, :], eog * X[:, 4 + e, :], eog * X[:, 6 + e, :]], axis=-1)
    return lagged_features(G, lags)

FEATURES = {"lr_fir": feat_gated_lagged}

def evaluate(pred, true_norm, true_deg, speed, dir, test_mask, xpos_mean, xpos_std):
    valid = ~test_mask
    p = np.where(valid, pred, np.nan)
    t = np.where(valid, true_norm, np.nan)
    overall = ch.get_pos_performance(p, t)
    per_speed = ch.get_pos_performance_per_speed(p, t, speed, valid=valid, scale=xpos_std)
    summ = ch.per_speed_summary(dict(pred_pos=p, true_pos=t, true_speed=speed), xpos_std)
    bins = ch.rmse_by_position_bin(pred, true_deg, speed, valid, xpos_mean, xpos_std)
    me_bins = ch.me_by_position_bin(pred, true_deg, speed, dir, valid, xpos_mean, xpos_std)
    return overall, per_speed, summ, bins, me_bins

# ---------- setup ----------
participants = sorted(participants)
offsets_ms = [0, 500]
offsets = [int(round(ms * fs / 1000)) for ms in offsets_ms]
n_max = max(offsets)
n_cvit = 5

summary_rows, bin_rmse_rows, bin_me_rows, pred_bin_rows, abl_rows = [], [], [], [], []
preds = {}                      # preds[(offset_ms, model)] -> list of predictions

for offset_ms, offset in zip(offsets_ms, offsets):
    print(f"\n===== lag {offset_ms} ms ({offset} samples) =====")
    for it in range(n_cvit):
        for t, test_participant in enumerate(participants):
            print(f"Testing on {test_participant} (it {it}, lag {offset_ms} ms)")
            train_idx = all_subjects != test_participant
            test_idx  = all_subjects == test_participant

            dir_test = all_x_dir[test_idx]
            x_speed_train, x_speed_test = all_x_speed[train_idx], all_x_speed[test_idx]

            X_train, x_pos_train, train_mask = align(
                all_X[train_idx], all_x_pos[train_idx], all_num_samples_speed[train_idx],
                offset)
            X_test, x_pos_test, test_mask = align(
                all_X[test_idx], all_x_pos[test_idx], all_num_samples_speed[test_idx],
                offset)

            # normalization stats from valid training samples only (NaNs are all inside the mask)
            eog_mean = X_train[:, :2, :][~train_mask].mean()
            eog_std  = X_train[:, :2, :][~train_mask].std()
            xpos_mean = x_pos_train[~train_mask].mean()
            xpos_std  = x_pos_train[~train_mask].std()

            X_train[:, :2, :] = (X_train[:, :2, :] - eog_mean) / (eog_std + 1e-8)
            X_test[:,  :2, :] = (X_test[:,  :2, :] - eog_mean) / (eog_std + 1e-8)
            y_train_norm = (x_pos_train - xpos_mean) / (xpos_std + 1e-8)
            y_test_norm  = (x_pos_test  - xpos_mean) / (xpos_std + 1e-8)

            # now remove NaNs (their samples are masked everywhere)
            X_train, X_test = np.nan_to_num(X_train), np.nan_to_num(X_test)
            y_train_norm, y_test_norm = np.nan_to_num(y_train_norm), np.nan_to_num(y_test_norm)
            x_pos_train, x_pos_test = np.nan_to_num(x_pos_train), np.nan_to_num(x_pos_test)

            w_train = ch.speed_fair_weights(~train_mask, x_speed_train)
            w_test  = ch.speed_fair_weights(~test_mask,  x_speed_test)

            # flag every invalid target sample for any mask rule inside train_model
            x_pos_train_for_mask = np.where(train_mask, 999.0, x_pos_train)

            train_ds = ch.EOGDataset(X_train, y_train_norm, x_pos_train_for_mask, x_speed_train, w_train)
            test_ds  = ch.EOGDataset(X_test,  y_test_norm,  x_pos_test,           x_speed_test,  w_test)
            model, history = ch.train_model(train_ds)
            pred_cnn, _, _ = ch.get_network_output(model, test_ds)

            abl_rmse = ch.ablate_rmse(model, test_ds, scale=xpos_std)
            for (stream, s), r in abl_rmse.items():
                abl_rows.append(dict(offset_ms=offset_ms, model="cnn", iteration=it,
                                     participant=test_participant, stream=stream or "none",
                                     speed=float(s), rmse=r))

            pred_by_model = {"cnn": pred_cnn}
            for name, fn in FEATURES.items():
                if name == "lr_fir":
                    pred_by_model[name] = ch.fit_predict_ridge(fn, X_train, y_train_norm,
                                                               ~train_mask, X_test)

            for name, pred in pred_by_model.items():
                overall, per_sp, summ, bins, me_bins = evaluate(
                    pred, y_test_norm, x_pos_test, x_speed_test, dir_test,
                    test_mask, xpos_mean, xpos_std)
                base = dict(offset_ms=offset_ms, model=name, iteration=it,
                            participant=test_participant)
                for speed, metrics in summ.items():
                    summary_rows.append(dict(**base, speed=speed, xpos_std=xpos_std, **metrics))
                for r in bins:
                    bin_rmse_rows.append(dict(**base, **r))
                for m in me_bins:
                    bin_me_rows.append(dict(**base, **m))
                for pb in ch.pred_by_position_bin(pred, x_pos_test, x_speed_test, dir_test,
                                                  ~test_mask, xpos_mean, xpos_std):
                    pred_bin_rows.append(dict(**base, **pb))
                preds.setdefault((offset_ms, name), []).append(pred.copy())

summary_df  = pd.DataFrame(summary_rows)
bin_rmse_df = pd.DataFrame(bin_rmse_rows)
bin_me_df   = pd.DataFrame(bin_me_rows)
bin_pred_df = pd.DataFrame(pred_bin_rows)
abl_df      = pd.DataFrame(abl_rows)


#===================================================================================================================================
# Figures
#===================================================================================================================================

#===================
# Compare lags - binned RMSE per speed across cross-validations/participants
#===================
import matplotlib.pyplot as plt
def plot_bin_rmse_by_lag(bin_rmse_df, model="cnn", speeds=None, min_units=3,
                         save_path=None, filename="bin_rmse_by_lag.png"):
    d = bin_rmse_df[bin_rmse_df["model"] == model]
    if speeds is not None:
        d = d[d["speed"].isin(speeds)]
    # one value per participant x lag x bin (avg over iterations and speeds)
    part = d.groupby(["offset_ms", "participant", "bin"], as_index=False)["rmse_deg"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for lag, g in part.groupby("offset_ms"):
        st = g.groupby("bin")["rmse_deg"].agg(["mean", "std", "count"])
        st = st[st["count"] >= min_units]
        axes[0].errorbar(st.index, st["mean"], yerr=st["std"] / np.sqrt(st["count"]),
                         fmt="-o", capsize=3, label=f"{lag} ms")
    axes[0].set_xlabel("Eye position bin center (deg)"); axes[0].set_ylabel("RMSE (deg)")
    axes[0].legend(frameon=False); axes[0].grid(alpha=0.3)

    # paired difference per participant: lag - 0 ms
    w = part.pivot_table(index=["participant", "bin"], columns="offset_ms", values="rmse_deg")
    lags = [c for c in w.columns if c != 0]
    for lag in lags:
        diff = (w[lag] - w[0]).dropna().reset_index(name="diff")
        st = diff.groupby("bin")["diff"].agg(["mean", "std", "count"])
        st = st[st["count"] >= min_units]
        axes[1].errorbar(st.index, st["mean"], yerr=st["std"] / np.sqrt(st["count"]),
                         fmt="-o", capsize=3, label=f"{lag} ms − 0 ms")
    axes[1].axhline(0, color="gray", linestyle="--")
    axes[1].set_xlabel("Eye position bin center (deg)"); axes[1].set_ylabel("ΔRMSE (deg)")
    axes[1].legend(frameon=False); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(op.join(save_path, filename), dpi=300, bbox_inches="tight")
    plt.show()

plot_bin_rmse_by_lag(bin_rmse_df,
                    save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'),
                    filename="bin_rmse_by_cnn2_raweog_lag.png"
                    )


#============================
# Predicted eye position
#============================
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import os, os.path as op
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

def plot_bin_pred_pos(
    pred_bin_df,
    model="cnn",
    speeds=range(5, 21),
    unit="participant",
    cmap="viridis",
    min_units=3,
    show_dots=False,
    show_identity=True,
    dir_labels=None,
    offsets=None,
    sharey=True,
    ylim=None,
    save_path=None,
    filename=None,
):
    """
    Grid of subplots: one row per offset_ms, one column per direction.
    x = true position bin center (deg), one line per speed.
    y = predicted eye position (deg). Line = mean across units, band = SEM.
    """
    dir_labels = dir_labels or {0: "Leftward", 1: "Rightward"}
    speeds = list(speeds)
    norm = Normalize(vmin=min(speeds), vmax=max(speeds))
    cm = plt.get_cmap(cmap)

    d0 = pred_bin_df[(pred_bin_df["model"] == model) &
                     (pred_bin_df["speed"].isin(speeds))]
    df = d0.groupby(["offset_ms", "dir", "speed", "bin", unit],
                    as_index=False)["pred_deg"].mean()

    offs = sorted(df["offset_ms"].unique()) if offsets is None else list(offsets)
    dirs = sorted(df["dir"].dropna().unique())
    fig, axes = plt.subplots(len(offs), len(dirs), sharex=True, sharey=sharey,
                             squeeze=False,
                             figsize=(7 * len(dirs), 4.5 * len(offs)))

    bin_vals = np.sort(df["bin"].dropna().unique())

    for i, off in enumerate(offs):
        for j, dr in enumerate(dirs):
            ax = axes[i, j]
            dd = df[(df["offset_ms"] == off) & (df["dir"] == dr)]
            for sp in speeds:
                ds = dd[dd["speed"] == sp]
                if ds.empty:
                    continue
                st = ds.groupby("bin")["pred_deg"].agg(["mean", "std", "count"])
                st = st[st["count"] >= min_units]
                if st.empty:
                    continue
                sem = st["std"] / np.sqrt(st["count"])
                c = cm(norm(sp))
                ax.plot(st.index, st["mean"], "-o", color=c,
                        linewidth=1.8, markersize=4)
                ax.fill_between(st.index, st["mean"] - sem, st["mean"] + sem,
                                color=c, alpha=0.15, linewidth=0)
                if show_dots:
                    ax.scatter(ds["bin"], ds["pred_deg"], s=10, color=c, alpha=0.4)

            if show_identity and len(bin_vals) > 0:
                ax.plot(bin_vals, bin_vals, "--", color="gray", linewidth=1.1)

            ax.set_title(f"{dir_labels.get(dr, f'dir {dr}')} | lag {off:g} ms",
                         fontsize=14, fontweight="bold")
            ax.grid(alpha=0.3)
            if ylim is not None:
                ax.set_ylim(ylim)
            if i == len(offs) - 1:
                ax.set_xlabel("True eye position bin center (deg)", fontsize=12)
            if j == 0:
                ax.set_ylabel("Predicted eye position (deg)", fontsize=12)

    fig.suptitle(f"Predicted eye position by position bin ({model}; "
                 f"mean ± SEM, units = {unit}s)", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 0.92, 0.96])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cm), ax=axes, pad=0.02)
    cbar.set_label("Target speed (deg/s)", fontsize=12)

    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(op.join(save_path, filename or f"bin_pred_pos_{model}_{unit}.png"),
                    dpi=300, bbox_inches="tight")
    plt.show()

save_path= op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots')
plot_bin_pred_pos(
    bin_pred_df,
    model="cnn",
    save_path=save_path,
    filename="bin_pred_pos_weighted_participants_amplitude_cnn2_raweog_lag.png",
)

# #===========================
# #Direction-specific mean error
# #===========================
# import os, os.path as op
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.cm import ScalarMappable
# from matplotlib.colors import Normalize

# def plot_bin_me(me_df, model="cnn", speeds=range(5, 21), unit="participant",
#                 cmap="viridis", min_units=3, show_dots=False,
#                 dir_labels=None, sharey=True, ylim=None,
#                 save_path=None, filename=None):
#     """
#     One subplot per direction. x = position bin center (deg), one line per speed.
#     y = mean error (pred - true, deg). Line = mean across units, band = SEM.

#     unit="participant": each participant averaged over CV iterations first.
#     unit="iteration":   each iteration averaged over participants first.
#     min_units: a bin is drawn only if at least this many units contribute.
#     """
#     dir_labels = dir_labels or {0: "Leftward", 1: "Rightward"}
#     speeds = list(speeds)
#     norm = Normalize(vmin=min(speeds), vmax=max(speeds))
#     cm = plt.get_cmap(cmap)

#     d0 = me_df[(me_df["model"] == model) & me_df["speed"].isin(speeds)]
#     # average within unit first, so each unit counts once per (dir, speed, bin)
#     df = (d0.groupby(["dir", "speed", "bin", unit], as_index=False)["me_deg"].mean())

#     dirs = sorted(df["dir"].unique())
#     fig, axes = plt.subplots(1, len(dirs), sharex=True, sharey=sharey,
#                              squeeze=False, figsize=(7 * len(dirs), 5))
#     axes = axes.flatten()

#     for ax, dr in zip(axes, dirs):
#         dd = df[df["dir"] == dr]
#         for sp in speeds:
#             ds = dd[dd["speed"] == sp]
#             if ds.empty:
#                 continue
#             st = ds.groupby("bin")["me_deg"].agg(["mean", "std", "count"])
#             st = st[st["count"] >= min_units]
#             if st.empty:
#                 continue
#             sem = st["std"] / np.sqrt(st["count"])
#             c = cm(norm(sp))
#             ax.plot(st.index, st["mean"], "-o", color=c, linewidth=1.8, markersize=4)
#             ax.fill_between(st.index, st["mean"] - sem, st["mean"] + sem,
#                             color=c, alpha=0.15, linewidth=0)
#             if show_dots:
#                 ax.scatter(ds["bin"], ds["me_deg"], s=10, color=c, alpha=0.4)

#         ax.axhline(0, color="gray", linestyle="--", linewidth=1)   # no bias
#         ax.set_title(dir_labels.get(dr, f"dir {dr}"), fontsize=15, fontweight="bold")
#         ax.set_xlabel("Eye position bin center (deg)", fontsize=12)
#         ax.grid(alpha=0.3)
#         if ylim is not None:
#             ax.set_ylim(ylim)

#     axes[0].set_ylabel("Mean error: pred − true (deg)", fontsize=12)
#     fig.suptitle(f"Signed prediction error by position bin ({model}; mean ± SEM, "
#                  f"units = {unit}s)", fontsize=16, fontweight="bold")
#     plt.tight_layout(rect=[0, 0, 0.92, 0.95])
#     cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cm), ax=axes, pad=0.02)
#     cbar.set_label("Target speed (deg/s)", fontsize=12)

#     if save_path is not None:
#         os.makedirs(save_path, exist_ok=True)
#         plt.savefig(op.join(save_path, filename or f"bin_me_{model}_{unit}.png"),
#                     dpi=300, bbox_inches="tight")
#     plt.show()

# plot_bin_me(bin_me_df, model="lr_fir", save_path= op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'),
#              filename= "bin_me_weighted_participants_amplitude_fir.png")
# #============================
# # Predicted eye position
# #============================
# save_path= op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots')
# ch.plot_bin_pred_pos(
#     bin_pred_df,
#     model="lr_fir",
#     save_path=save_path,
#     filename="bin_pred_pos_weighted_participants_amplitude_lr_fir.png",
# )

# #=====================================================
# #Saccades, smooth pursuit, velocity gain
# #=====================================================
# df_ps = ch.pursuit_saccade_by_position(all_X, all_x_pos, all_x_speed, all_subjects,
#                                     n_samples=int(2.0 * fs))
# ch.plot_pursuit_saccade_by_position(df_ps, save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'))



# abl_df = pd.DataFrame(abl_rows)
# baseline = abl_df[abl_df.stream == "none"]
# ablated  = abl_df[abl_df.stream != "none"]
# save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots')
# fig, axes, abl_summary = ch.plot_ablation(ablated, baseline, title="CNN stream ablation", save_path = save_path, save_name = "channel_ablation_baseline_comparisons_cnn.png")
# fig, axes, _ = ch.plot_ablation(ablated, baseline, relative=True, save_path = save_path, save_name = "channel_ablation_baseline_comparisons_cnn_relative.png")    # % change version
# #### Plot training data ! here we need to check if normalization impacted some trials.

# # ------------------------------------------------------------
# # Determine durations
# # ------------------------------------------------------------

# durations = sorted(training_data.keys())

# # ------------------------------------------------------------
# # Determine speeds
# # ------------------------------------------------------------

# n_speeds = np.unique(training_data[durations[0]]["training_speed"]).shape[0]
# speeds = np.arange(n_speeds) + 5
# speeds = list(speeds)

# # ------------------------------------------------------------
# # Split speeds into groups of 16
# # ------------------------------------------------------------
# speed_groups = [
#     speeds[i:i + 16]
#     for i in range(0, len(speeds), 16)
# ]

# # ------------------------------------------------------------
# # One figure per duration × speed group
# # ------------------------------------------------------------
# for duration in durations:

#     for group_idx, speed_group in enumerate(speed_groups):

#         n_speeds_group = len(speed_group)

#         # ----------------------------------------------------
#         # Create 4x4 figure
#         # ----------------------------------------------------
#         fig, axes = plt.subplots(
#             4,
#             4,
#             figsize=(16, 16),
#             squeeze=False
#         )

#         axes = axes.flatten()

#         # ----------------------------------------------------
#         # Plot each speed
#         # ----------------------------------------------------
#         for s, speed in enumerate(speed_group):

#             ax = axes[s]

#             # ------------------------------------------------
#             # Select trials with this speed
#             # ------------------------------------------------
#             speed_mask = (
#                 training_data[duration]["training_speed"] == speed
#             )

#             time = np.arange(training_data[duration]["training_x_pos"].shape[2])
#             x_pos = training_data[duration]["training_x_pos"][speed_mask]
            
#             channel_idx = 0
#             # Handle (trials, channels, time)
#             if x_pos.ndim == 3:
#                 x_pos = x_pos[:, channel_idx, :]
                

#             n_trials = x_pos.shape[0]

#             x_pos = x_pos[:n_trials]

#             # ------------------------------------------------
#             # Colors: one color per trial
#             # ------------------------------------------------
#             trial_colors = plt.cm.turbo(
#                 np.linspace(0, 1, n_trials)
#             )

#             all_true = []
#             # ------------------------------------------------
#             # Plot each trial
#             # ------------------------------------------------
#             for trial in range(n_trials):

#                 true_values = x_pos[trial].reshape(-1)

#                 valid = (
#                     np.isfinite(true_values)
#                 )
#                 true_values = true_values[valid]

#                 if len(true_values) == 0:
#                     continue

#                 all_true.append(true_values)
#                 point_size=5
#                 ax.scatter(
#                     time,
#                     true_values,
#                     s=point_size,
#                     alpha=0.15,
#                     color=trial_colors[trial],
#                     rasterized=True
#                 )

#             # ------------------------------------------------
#             # Overall statistics
#             # ------------------------------------------------
#             if len(all_true) > 0:

#                 true_all = np.concatenate(all_true)

#             # ------------------------------------------------
#             # Formatting
#             # ------------------------------------------------
#             ax.set_title(
#                 f"{speed}°/s",
#                 fontsize=14,
#                 fontweight="bold"
#             )

#             ax.set_xlabel(
#                 "Time",
#                 fontsize=10
#             )

#             ax.set_ylabel(
#                 " x position",
#                 fontsize=10
#             )

#             # if xlim is not None:
#             #     ax.set_xlim(xlim)

#             # if ylim is not None:
#             ax.set_ylim(-3,3)

#             ax.set_aspect("equal", adjustable="box")

#         # ----------------------------------------------------
#         # Hide unused panels
#         # ----------------------------------------------------
#         for s in range(n_speeds_group, 16):
#             axes[s].axis("off")

#         # ----------------------------------------------------
#         # Figure title
#         # ----------------------------------------------------
#         first_speed = speed_group[0]
#         last_speed = speed_group[-1]

#         fig.suptitle(
#             f"Duration = {duration:.1f} s | "
#             f"Speeds {first_speed}–{last_speed}°/s",
#             fontsize=20,
#             fontweight="bold"
#         )

#         plt.tight_layout(
#             rect=[0, 0, 1, 0.96]
#         )

#         # ----------------------------------------------------
#         # Save
#         # ----------------------------------------------------
#         if save_path is not None:

#             os.makedirs(save_path, exist_ok=True)

#             # filename_group = (
#             #     f"{filename}_duration_{duration:.1f}"
#             #     f"_speeds_{first_speed}_{last_speed}.png"
#             # )

#             # plt.savefig(
#             #     op.join(save_path, filename_group),
#             #     dpi=300,
#             #     bbox_inches="tight"
#             # )

#         plt.show()

#================================
#Check EOG/Eyelink data alignment
#================================

import numpy as np
import matplotlib.pyplot as plt


def plot_eog_gaze_alignment(
    all_X,
    all_x_pos,
    train_idx,
    n_trials=6,
    fs=None,
    eog_channels=(0, 1),
    gaze_axis=0,
    normalize_overlay=True,
    seed=41,
):
    """Plot ~5-10 trials of EOG and gaze position side-by-side/stacked to verify alignment.

    Handles common shapes:
      - all_X: (N, C, T) or (N, T, C)
      - all_x_pos: (N, T) or (N, 2, T) or (N, T, 2)
    """
    X_sub = np.asarray(all_X)[train_idx]
    y_sub = np.asarray(all_x_pos)[train_idx]

    # X_sub = (N, C, T)
    n_trials_avail, n_ch, n_samples = X_sub.shape

    # Standardize y_sub to (N, T) for the chosen gaze axis
    y_1d = y_sub[:, gaze_axis, :]

    rng = np.random.default_rng(seed)
    
    pick = np.sort(rng.choice(n_trials_avail, size=n_trials, replace=False))

    t = np.arange(n_samples) if fs is None else np.arange(n_samples) / fs
    xlabel = "Sample" if fs is None else "Time (s)"

    fig, axes = plt.subplots(n_trials, 1, figsize=(11, 2.2 * n_trials), sharex=True)

    for ax, idx_local in zip(axes, pick):
        gaze = y_1d[idx_local].astype(float)
        gaze_plot = (gaze - np.nanmean(gaze)) / (np.nanstd(gaze) + 1e-8) if normalize_overlay else gaze

        ax_twin = ax.twinx()
        l_gaze, = ax.plot(t, gaze_plot, color="tab:blue", lw=1.8, label="Gaze pos")

        ch_lines = []
        colors = ["tab:orange", "tab:green", "tab:red"]
        for c_i, ch in enumerate(eog_channels):
            if ch >= n_ch:
                continue
            eog = X_sub[idx_local, ch].astype(float)
            eog_plot = (eog - np.nanmean(eog)) / (np.nanstd(eog) + 1e-8) if normalize_overlay else eog
            line, = ax_twin.plot(
                t, eog_plot, color=colors[c_i % len(colors)], lw=1.2, alpha=0.85,
                label=f"EOG ch {ch}"
            )
            ch_lines.append(line)

        trial_id = np.asarray(train_idx)[idx_local]
        ax.set_ylabel(f"Trial {trial_id}\nGaze", color="tab:blue", fontsize=9)
        ax_twin.set_ylabel("EOG", color="tab:orange", fontsize=9)
        ax.grid(True, alpha=0.25)

        if ax is axes[0]:
            handles = [l_gaze] + ch_lines
            ax.legend(handles=handles, loc="upper right", ncol=len(handles), fontsize=8)

    axes[-1].set_xlabel(xlabel)
    mode_str = "z-scored overlay" if normalize_overlay else "raw units"
    fig.suptitle(f"EOG vs. Gaze Alignment ({n_trials} trials, {mode_str})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig, axes

# fig, axes = plot_eog_gaze_alignment(
#     X_train,
#     x_pos_train,
#     train_idx,
#     n_trials=6,
#     fs=None,
#     eog_channels=(0, 1),
#     gaze_axis=0,
#     normalize_overlay=True,
# )
# plt.show()

# Example usage (set fs=250 or your actual sampling rate in Hz):
fig, axes = plot_eog_gaze_alignment(
    all_X,
    all_x_pos,
    train_idx,
    n_trials=6,
    fs=None,
    eog_channels=(0, 1),
    gaze_axis=0,
    normalize_overlay=True,
)
plt.show()

