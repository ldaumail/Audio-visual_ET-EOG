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
    all_num_samples_speed.append(num_samples_speed)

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
# }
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

FEATURES = {"lr_eog": feat_eog, "lr_gated": feat_gated, "lr_fir": feat_gated_lagged} #"lr_eog": feat_eog, 

def evaluate(pred, true_norm, true_deg, speed, dir, test_mask, xpos_mean, xpos_std):
    valid = ~test_mask
    p = np.where(valid, pred, np.nan)            # masked COPIES, originals untouched
    t = np.where(valid, true_norm, np.nan)
    overall = ch.get_pos_performance(p, t)
    per_speed = ch.get_pos_performance_per_speed(p, t, speed, valid=valid, scale=xpos_std)
    summ = ch.per_speed_summary(dict(pred_pos=p, true_pos=t, true_speed=speed), xpos_std)
    bins = ch.rmse_by_position_bin(pred, true_deg, speed, valid, xpos_mean, xpos_std)
    me_bins = ch.me_by_position_bin(pred, true_deg, speed, dir, valid, xpos_mean, xpos_std)
    return overall, per_speed, summ, bins, me_bins

# ---------- setup ----------
participants = sorted(participants)              # fixed order
MODELS = ["cnn", *FEATURES.keys()]
n_subj, n_cvit, n_speeds = len(participants), 5, 16

summary_rows, bin_rmse_rows, bin_me_rows, pred_bin_rows, abl_rows = [], [], [], [], []
perf_overall = {}          # perf_overall[duration][model] -> (n_subj, n_cvit)
perf_speed = {}            # perf_speed[duration][model]   -> (n_subj, n_speeds, n_cvit)
preds = {}                 # preds[duration][model] -> list of unmasked predictions
training_loss = {}

# for duration, n_samples in sequence_lengths.items():
#     print(f"\n=== Training with {duration:.1f} s sequences ===")

perf_overall = {m: np.full((n_subj, n_cvit), np.nan) for m in MODELS}
perf_speed   = {m: np.full((n_subj, n_speeds, n_cvit), np.nan) for m in MODELS}
preds        = {m: [] for m in MODELS}
true_list, speed_list, mask_list = [], [], []
training_loss = np.zeros((n_subj, n_cvit))

for it in range(n_cvit):
    for t, test_participant in enumerate(participants):
        print(f"Testing on {test_participant} (it {it})")
        train_idx = all_subjects != test_participant
        test_idx  = all_subjects == test_participant

        X_train, x_pos_train = [all_X[train_idx], all_x_pos[train_idx]] #crop to duration desired
        X_test,  x_pos_test  = [all_X[test_idx],  all_x_pos[test_idx]]
        dir_train, dir_test = [all_x_dir[train_idx], all_x_dir[test_idx]]
        x_speed_train, x_speed_test = all_x_speed[train_idx], all_x_speed[test_idx]
        X_train, X_test = X_train.copy(), X_test.copy()      # crop returns views

        # masks (blinks or |pos| > 30 deg), shape (N, 2, T)
        valid_train, valid_test = all_num_samples_speed[train_idx], all_num_samples_speed[test_idx]
        train_mask = (X_train[:, 2:4, :] > 0) | (np.abs(x_pos_train) > 30) | np.isnan(x_pos_train) | ~valid_train[:, None, :]
        test_mask  = (X_test[:, 2:4, :] > 0)  | (np.abs(x_pos_test)  > 30) | np.isnan(x_pos_test)  | ~valid_test[:, None, :]
        x_pos_train = np.nan_to_num(x_pos_train)
        x_pos_test = np.nan_to_num(x_pos_test)
        # train_mask = (X_train[:, 2:4, :] > 0) | (np.abs(x_pos_train) > 30)
        # test_mask  = (X_test[:, 2:4, :] > 0)  | (np.abs(x_pos_test)  > 30)

        # normalization stats from valid training samples only
        eog_mean = X_train[:, :2, :][~train_mask].mean()
        eog_std  = X_train[:, :2, :][~train_mask].std()
        xpos_mean = x_pos_train[~train_mask].mean()
        xpos_std  = x_pos_train[~train_mask].std()

        X_train[:, :2, :] = (X_train[:, :2, :] - eog_mean) / (eog_std + 1e-8)
        X_test[:,  :2, :] = (X_test[:,  :2, :] - eog_mean) / (eog_std + 1e-8)
        y_train_norm = (x_pos_train - xpos_mean) / (xpos_std + 1e-8)
        y_test_norm  = (x_pos_test  - xpos_mean) / (xpos_std + 1e-8)

        #create weights to weigh different speeds differently and apply them to the masks
        w_train = ch.speed_fair_weights(~train_mask, x_speed_train)
        w_test = ch.speed_fair_weights(~test_mask, x_speed_test)
        # ---------- predictions from every model ----------
        
        train_ds = ch.EOGDataset(X_train, y_train_norm, x_pos_train, x_speed_train, w_train)
        test_ds  = ch.EOGDataset(X_test,  y_test_norm,  x_pos_test,  x_speed_test, w_test)
        model, history = ch.train_model(train_ds)
        pred_cnn, _, _ = ch.get_network_output(model, test_ds)
        training_loss[t, it] = history["train_loss"][-1]
        #test ablation effect
        abl_rmse = ch.ablate_rmse(model, test_ds, scale=xpos_std)   # RMSE in degrees
        for (stream, s), r in abl_rmse.items():
            abl_rows.append(dict(model="cnn", iteration=it, participant=test_participant,
                                stream=stream or "none",            # None = no ablation (baseline)
                                speed=float(s), rmse=r))
            
        pred_by_model = {"cnn": pred_cnn}
        for name, fn in FEATURES.items():
            if name in ("lr_gated", "lr_eog"):
                pred_by_model[name] = ch.fit_predict_lr(fn, X_train, y_train_norm, ~train_mask, X_test)
                                            
            elif name in ("lr_fir"):
                pred_by_model[name] = ch.fit_predict_ridge(fn, X_train, y_train_norm, ~train_mask, X_test)

        # ---------- evaluation (same data, same mask, same metrics for all) ----------
        for name, pred in pred_by_model.items():
            overall, per_sp, summ, bins, me_bins = evaluate(pred, y_test_norm, x_pos_test, x_speed_test, dir_test, test_mask, xpos_mean, xpos_std)
            perf_overall[name][t, it] = overall
            perf_speed[name][t, :, it] = per_sp
            for speed, metrics in summ.items():
                summary_rows.append(dict(model=name, iteration=it,
                                            participant=test_participant, speed=speed,
                                            xpos_std=xpos_std, **metrics))
            for r in bins:
                bin_rmse_rows.append(dict(model=name, iteration=it,
                                            participant=test_participant, **r))
            for m in me_bins:
                bin_me_rows.append(dict(model=name, iteration=it,
                            participant=test_participant, **m))
            # Inside: for name, pred in pred_by_model.items():
            pred_bins = ch.pred_by_position_bin(
                pred,
                x_pos_test,
                x_speed_test,
                dir_test,
                ~test_mask,
                xpos_mean,
                xpos_std,
            )
            for pb in pred_bins:
                pred_bin_rows.append(
                    dict(
                        model=name,
                        iteration=it,
                        participant=test_participant,
                        **pb,
                    )
                )
            preds[name].append(pred.copy())

        true_list.append(y_test_norm); speed_list.append(x_speed_test); mask_list.append(test_mask)

preds["true_pos"]   = np.concatenate(true_list)
preds["true_speed"] = np.concatenate(speed_list)
preds["test_mask"]  = np.concatenate(mask_list)

summary_df = pd.DataFrame(summary_rows)
bin_pred_df = pd.DataFrame(pred_bin_rows)
bin_rmse_df = pd.DataFrame(bin_rmse_rows)
bin_me_df = pd.DataFrame(bin_me_rows)
abl_df = pd.DataFrame(abl_rows)

# part = (summary_df.groupby(["model", "participant", "speed"], as_index=False)
#         [["rmse_deg", "r2", "r", "slope"]].mean())

# wide = part.pivot_table(index=["participant", "speed"],
#                         columns="model", values="rmse_deg")
# wide["cnn_minus_lr"] = wide["cnn"] - wide["lr_gated"]      # negative = CNN better
# print(wide.groupby(["speed"])["cnn_minus_lr"].agg(["mean", "sem"]))

# all_true_pos = np.concatenate(all_true_pos)
# all_pred_pos = np.concatenate(all_pred_pos)
# all_fold_ids = np.concatenate(all_fold_ids)
# all_cv_ids = np.concatenate(all_cv_ids)

#===================================================================================================================================
# Figures
#===================================================================================================================================
# ==================
# Plot RMSE per speed across cross-validations
# ================== 

import matplotlib.pyplot as plt
import os.path as op

# save_path = op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots')
# n_participants = 6
# colors = plt.cm.tab10(np.linspace(0, 1, n_participants))
# participant_colors = {i: colors[i] for i in range(n_participants)}
# ch.plot_speed_rmse_duration_comparison(results, participant_colors,
#                                    save_path=save_path,
#                                    filename="speed_specific_prediction_rmse_by_duration.png")

# ==================
# Plot binned RMSE per speed across cross-validations/participants
# ================== 

import pandas as pd
# one figure per metric

ch.plot_bin_rmse_mods(bin_rmse_df, unit="participant",
                    save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'),
                    filename= "bin_rmse_weighted_participants_amplitude_all_models_cnn1.png") #


ch.plot_bin_rmse_diff(bin_rmse_df, model_a="cnn", model_b="lr_fir", metric="rmse_deg",
    speeds=range(5, 21), unit="participant", cmap="viridis", min_units=3, show_dots=False,
    save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'),
    filename="bin_rmse_weighted_diff_participants_amplitude_all_models.png",
    ylim=None,
)
#===========================
#Direction-specific mean error
#===========================
import os, os.path as op
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

def plot_bin_me(me_df, model="cnn", speeds=range(5, 21), unit="participant",
                cmap="viridis", min_units=3, show_dots=False,
                dir_labels=None, sharey=True, ylim=None,
                save_path=None, filename=None):
    """
    One subplot per direction. x = position bin center (deg), one line per speed.
    y = mean error (pred - true, deg). Line = mean across units, band = SEM.

    unit="participant": each participant averaged over CV iterations first.
    unit="iteration":   each iteration averaged over participants first.
    min_units: a bin is drawn only if at least this many units contribute.
    """
    dir_labels = dir_labels or {0: "Leftward", 1: "Rightward"}
    speeds = list(speeds)
    norm = Normalize(vmin=min(speeds), vmax=max(speeds))
    cm = plt.get_cmap(cmap)

    d0 = me_df[(me_df["model"] == model) & me_df["speed"].isin(speeds)]
    # average within unit first, so each unit counts once per (dir, speed, bin)
    df = (d0.groupby(["dir", "speed", "bin", unit], as_index=False)["me_deg"].mean())

    dirs = sorted(df["dir"].unique())
    fig, axes = plt.subplots(1, len(dirs), sharex=True, sharey=sharey,
                             squeeze=False, figsize=(7 * len(dirs), 5))
    axes = axes.flatten()

    for ax, dr in zip(axes, dirs):
        dd = df[df["dir"] == dr]
        for sp in speeds:
            ds = dd[dd["speed"] == sp]
            if ds.empty:
                continue
            st = ds.groupby("bin")["me_deg"].agg(["mean", "std", "count"])
            st = st[st["count"] >= min_units]
            if st.empty:
                continue
            sem = st["std"] / np.sqrt(st["count"])
            c = cm(norm(sp))
            ax.plot(st.index, st["mean"], "-o", color=c, linewidth=1.8, markersize=4)
            ax.fill_between(st.index, st["mean"] - sem, st["mean"] + sem,
                            color=c, alpha=0.15, linewidth=0)
            if show_dots:
                ax.scatter(ds["bin"], ds["me_deg"], s=10, color=c, alpha=0.4)

        ax.axhline(0, color="gray", linestyle="--", linewidth=1)   # no bias
        ax.set_title(dir_labels.get(dr, f"dir {dr}"), fontsize=15, fontweight="bold")
        ax.set_xlabel("Eye position bin center (deg)", fontsize=12)
        ax.grid(alpha=0.3)
        if ylim is not None:
            ax.set_ylim(ylim)

    axes[0].set_ylabel("Mean error: pred − true (deg)", fontsize=12)
    fig.suptitle(f"Signed prediction error by position bin ({model}; mean ± SEM, "
                 f"units = {unit}s)", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 0.92, 0.95])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cm), ax=axes, pad=0.02)
    cbar.set_label("Target speed (deg/s)", fontsize=12)

    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(op.join(save_path, filename or f"bin_me_{model}_{unit}.png"),
                    dpi=300, bbox_inches="tight")
    plt.show()

plot_bin_me(bin_me_df, model="lr_fir", save_path= op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'),
             filename= "bin_me_weighted_participants_amplitude_fir.png")
#============================
# Predicted eye position
#============================
save_path= op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots')
ch.plot_bin_pred_pos(
    bin_pred_df,
    model="lr_fir",
    save_path=save_path,
    filename="bin_pred_pos_weighted_participants_amplitude_lr_fir.png",
)

#=====================================================
#Saccades, smooth pursuit, velocity gain
#=====================================================
df_ps = ch.pursuit_saccade_by_position(all_X, all_x_pos, all_x_speed, all_subjects,
                                    n_samples=int(2.0 * fs))
ch.plot_pursuit_saccade_by_position(df_ps, save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'))



abl_df = pd.DataFrame(abl_rows)
baseline = abl_df[abl_df.stream == "none"]
ablated  = abl_df[abl_df.stream != "none"]
save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots')
fig, axes, abl_summary = ch.plot_ablation(ablated, baseline, title="CNN stream ablation", save_path = save_path, save_name = "channel_ablation_baseline_comparisons_cnn.png")
fig, axes, _ = ch.plot_ablation(ablated, baseline, relative=True, save_path = save_path, save_name = "channel_ablation_baseline_comparisons_cnn_relative.png")    # % change version
#### Plot training data ! here we need to check if normalization impacted some trials.

# ------------------------------------------------------------
# Determine durations
# ------------------------------------------------------------

durations = sorted(training_data.keys())

# ------------------------------------------------------------
# Determine speeds
# ------------------------------------------------------------

n_speeds = np.unique(training_data[durations[0]]["training_speed"]).shape[0]
speeds = np.arange(n_speeds) + 5
speeds = list(speeds)

# ------------------------------------------------------------
# Split speeds into groups of 16
# ------------------------------------------------------------
speed_groups = [
    speeds[i:i + 16]
    for i in range(0, len(speeds), 16)
]

# ------------------------------------------------------------
# One figure per duration × speed group
# ------------------------------------------------------------
for duration in durations:

    for group_idx, speed_group in enumerate(speed_groups):

        n_speeds_group = len(speed_group)

        # ----------------------------------------------------
        # Create 4x4 figure
        # ----------------------------------------------------
        fig, axes = plt.subplots(
            4,
            4,
            figsize=(16, 16),
            squeeze=False
        )

        axes = axes.flatten()

        # ----------------------------------------------------
        # Plot each speed
        # ----------------------------------------------------
        for s, speed in enumerate(speed_group):

            ax = axes[s]

            # ------------------------------------------------
            # Select trials with this speed
            # ------------------------------------------------
            speed_mask = (
                training_data[duration]["training_speed"] == speed
            )

            time = np.arange(training_data[duration]["training_x_pos"].shape[2])
            x_pos = training_data[duration]["training_x_pos"][speed_mask]
            
            channel_idx = 0
            # Handle (trials, channels, time)
            if x_pos.ndim == 3:
                x_pos = x_pos[:, channel_idx, :]
                

            n_trials = x_pos.shape[0]

            x_pos = x_pos[:n_trials]

            # ------------------------------------------------
            # Colors: one color per trial
            # ------------------------------------------------
            trial_colors = plt.cm.turbo(
                np.linspace(0, 1, n_trials)
            )

            all_true = []
            # ------------------------------------------------
            # Plot each trial
            # ------------------------------------------------
            for trial in range(n_trials):

                true_values = x_pos[trial].reshape(-1)

                valid = (
                    np.isfinite(true_values)
                )
                true_values = true_values[valid]

                if len(true_values) == 0:
                    continue

                all_true.append(true_values)
                point_size=5
                ax.scatter(
                    time,
                    true_values,
                    s=point_size,
                    alpha=0.15,
                    color=trial_colors[trial],
                    rasterized=True
                )

            # ------------------------------------------------
            # Overall statistics
            # ------------------------------------------------
            if len(all_true) > 0:

                true_all = np.concatenate(all_true)

            # ------------------------------------------------
            # Formatting
            # ------------------------------------------------
            ax.set_title(
                f"{speed}°/s",
                fontsize=14,
                fontweight="bold"
            )

            ax.set_xlabel(
                "Time",
                fontsize=10
            )

            ax.set_ylabel(
                " x position",
                fontsize=10
            )

            # if xlim is not None:
            #     ax.set_xlim(xlim)

            # if ylim is not None:
            ax.set_ylim(-3,3)

            ax.set_aspect("equal", adjustable="box")

        # ----------------------------------------------------
        # Hide unused panels
        # ----------------------------------------------------
        for s in range(n_speeds_group, 16):
            axes[s].axis("off")

        # ----------------------------------------------------
        # Figure title
        # ----------------------------------------------------
        first_speed = speed_group[0]
        last_speed = speed_group[-1]

        fig.suptitle(
            f"Duration = {duration:.1f} s | "
            f"Speeds {first_speed}–{last_speed}°/s",
            fontsize=20,
            fontweight="bold"
        )

        plt.tight_layout(
            rect=[0, 0, 1, 0.96]
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------
        if save_path is not None:

            os.makedirs(save_path, exist_ok=True)

            # filename_group = (
            #     f"{filename}_duration_{duration:.1f}"
            #     f"_speeds_{first_speed}_{last_speed}.png"
            # )

            # plt.savefig(
            #     op.join(save_path, filename_group),
            #     dpi=300,
            #     bbox_inches="tight"
            # )

        plt.show()