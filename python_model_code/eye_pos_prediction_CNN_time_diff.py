import numpy as np
import pandas as pd
import os.path as op
import sys

current_dir = op.dirname(op.abspath(__file__))
sys.path.append(current_dir)
import utils.cnn_xpos_helpers_xAI as ch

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
participants = sorted(participants)              # fixed order
MODELS = ["cnn", *FEATURES.keys()]
n_subj, n_cvit, n_speeds = len(participants), 5, 16

summary_rows, bin_rmse_rows = [], []
perf_overall = {}          # perf_overall[duration][model] -> (n_subj, n_cvit)
perf_speed = {}            # perf_speed[duration][model]   -> (n_subj, n_speeds, n_cvit)
preds = {}                 # preds[duration][model] -> list of unmasked predictions
training_loss = {}


n_samples = int(2.0 * fs)
perf_overall = {m: np.full((n_subj, n_cvit), np.nan) for m in MODELS}
perf_speed  = {m: np.full((n_subj, n_speeds, n_cvit), np.nan) for m in MODELS}
preds       = {m: [] for m in MODELS}
true_list, speed_list, mask_list = [], [], []
training_loss = np.zeros((n_subj, n_cvit))
attr_store = {0: {}, 1: {}}          # attr_store[eye][participant]

for it in range(n_cvit):
    for t, test_participant in enumerate(participants):
        print(f"Testing on {test_participant} (it {it})")
        train_idx = all_subjects != test_participant
        test_idx  = all_subjects == test_participant

        X_train, x_pos_train = ch.crop_sequences(all_X[train_idx], all_x_pos[train_idx], n_samples) #crop to duration desired
        X_test,  x_pos_test  = ch.crop_sequences(all_X[test_idx],  all_x_pos[test_idx],  n_samples)
        x_speed_train, x_speed_test = all_x_speed[train_idx], all_x_speed[test_idx]
        X_train, X_test = X_train.copy(), X_test.copy()      # crop returns views

        # masks (blinks or |pos| > 30 deg), shape (N, 2, T)
        train_mask = (X_train[:, 2:4, :] > 0) | (np.abs(x_pos_train) > 30)
        test_mask  = (X_test[:, 2:4, :] > 0)  | (np.abs(x_pos_test)  > 30)

        # normalization stats from valid training samples only
        eog_mean = X_train[:, :2, :][~train_mask].mean()
        eog_std  = X_train[:, :2, :][~train_mask].std()
        xpos_mean = x_pos_train[~train_mask].mean()
        xpos_std  = x_pos_train[~train_mask].std()

        X_train[:, :2, :] = (X_train[:, :2, :] - eog_mean) / (eog_std + 1e-8)
        X_test[:,  :2, :] = (X_test[:,  :2, :] - eog_mean) / (eog_std + 1e-8)
        y_train_norm = (x_pos_train - xpos_mean) / (xpos_std + 1e-8)
        y_test_norm  = (x_pos_test  - xpos_mean) / (xpos_std + 1e-8)

        # ---------- predictions from every model ----------
        train_ds = ch.EOGDataset(X_train, y_train_norm, x_pos_train, x_speed_train)
        test_ds  = ch.EOGDataset(X_test,  y_test_norm,  x_pos_test,  x_speed_test)
        model, history = ch.train_model(train_ds)
        pred_cnn, _, _ = ch.get_network_output(model, test_ds)
        training_loss[t, it] = history["train_loss"][-1]

        pred_by_model = {"cnn": pred_cnn}
        for name, fn in FEATURES.items():
            if name in ("lr_gated", "lr_eog"):
                pred_by_model[name] = ch.fit_predict_lr(fn, X_train, y_train_norm, ~train_mask, X_test)
            elif name in ("lr_lagged"):
                pred_by_model[name] = ch.fit_predict_ridge(fn, X_train, y_train_norm, ~train_mask, X_test)

        # ---------- evaluation (same data, same mask, same metrics for all) ----------
        for name, pred in pred_by_model.items():
            overall, per_sp, summ, bins = evaluate(
                pred, y_test_norm, x_pos_test, x_speed_test, test_mask, xpos_mean, xpos_std)
            perf_overall[name][t, it] = overall
            perf_speed[name][t, :, it] = per_sp
            for speed, metrics in summ.items():
                summary_rows.append(dict( model=name, iteration=it,
                                            participant=test_participant, speed=speed,
                                            xpos_std=xpos_std, **metrics))
            for r in bins:
                bin_rmse_rows.append(dict( model=name, iteration=it,
                                            participant=test_participant, **r))
            preds[name].append(pred.copy())

        # XAI (first repetition only, to save compute)
        if it == 0:
            T_ = X_test.shape[-1]
            t0 = T_ // 2
            for eye in (0, 1):
                attr, delta, total = ch.attribute_fold(model, X_test, eye=eye, t0=t0)
                attr_store[eye][test_participant] = dict(
                    attr=attr, delta=delta, total=total, t0=t0,
                    speed=x_speed_test.copy(),
                    # only trials whose centre samples are valid (no blink, |pos| <= 30)
                    center_valid=~test_mask[:, eye, t0 - 2:t0 + 3].any(axis=1))

        true_list.append(y_test_norm); speed_list.append(x_speed_test); mask_list.append(test_mask)

preds["true_pos"]   = np.concatenate(true_list)
preds["true_speed"] = np.concatenate(speed_list)
preds["test_mask"]  = np.concatenate(mask_list)

summary_df = pd.DataFrame(summary_rows)
bin_rmse_df = pd.DataFrame(bin_rmse_rows)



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
mod = 'lr_gated'#'lr_eog' #'lr_gated'#'cnn'
df = summary_df[summary_df["model"] == mod]
for m in ["rmse_deg", "r2", "target_sd", "slope", "r"]:
    ch.plot_summary_metric(df, m, mod, unit="participant",
                        save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'))

import pandas as pd
# one figure per metric
df = bin_rmse_df[bin_rmse_df["model"] == mod]
ch.plot_bin_rmse(df, mod, unit="participant",
                    save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'))


import pandas as pd
# one figure per model

ch.plot_bin_rmse_mods(bin_rmse_df, unit="participant",
                    save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'))


ch.plot_bin_rmse_diff(bin_rmse_df, model_a="cnn", model_b="lr_gated", metric="rmse_deg", duration=2.0,
    speeds=range(5, 21), unit="participant", cmap="viridis", min_units=3, show_dots=False,
    save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots'),
    filename=None,
    ylim=None,
)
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

#---------------------
# Plot Attributions
#---------------------
import os, os.path as op
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

def summarize_attr(store, half_window=14):
    offs = np.arange(-half_window, half_window + 1)
    code_ch = {"blink": [2, 3], "saccade": [4, 5], "pursuit": [6, 7]}
    prof_rows, share_rows, delta_rows = [], [], []
    for part, d in store.items():
        t0 = d["t0"]
        A = np.abs(d["attr"])[:, :, t0 - half_window:t0 + half_window + 1]   # (B,8,2h+1)
        spd = np.asarray(d["speed"]).reshape(len(A), -1)[:, 0]
        ok = d["center_valid"]
        delta_rows.append(dict(participant=part,
                               abs_delta=np.abs(d["delta"]).mean(),
                               rel_delta=np.abs(d["delta"]).mean() / (np.abs(d["total"]).mean() + 1e-12)))
        for sp in np.unique(spd):
            m = (spd == sp) & ok
            if not m.any():
                continue
            prof = A[m].sum(axis=1).mean(axis=0)           # all channels, mean over trials
            for o, v in zip(offs, prof):
                prof_rows.append(dict(participant=part, speed=sp, offset=o, attr=v))
            tot = {s: A[m][:, ch, :].sum() for s, ch in code_ch.items()}
            z = sum(tot.values()) + 1e-12
            for s, v in tot.items():
                share_rows.append(dict(participant=part, speed=sp, stream=s, share=v / z))
    return pd.DataFrame(prof_rows), pd.DataFrame(share_rows), pd.DataFrame(delta_rows)


def plot_attributions(store, speeds=range(5, 21), half_window=14, fs=125,
                      cmap="viridis", save_path=None, filename="attributions.png"):
    prof_df, share_df, delta_df = summarize_attr(store, half_window)
    print(delta_df.round(4).to_string(index=False))
    print("Mean relative delta:", delta_df["rel_delta"].mean().round(4))

    speeds = list(speeds)
    norm = Normalize(min(speeds), max(speeds)); cm = plt.get_cmap(cmap)
    fig, axes = plt.subplots(2, 1, figsize=(9, 10))

    # top: temporal profile of |attribution| around the explained output sample
    ax = axes[0]
    for sp in speeds:
        d = prof_df[prof_df["speed"] == sp]
        if d.empty:
            continue
        st = d.groupby("offset")["attr"].agg(["mean", "std", "count"])
        sem = st["std"] / np.sqrt(st["count"])
        t_ms = st.index.values / fs * 1000
        c = cm(norm(sp))
        ax.plot(t_ms, st["mean"], "-", color=c, linewidth=1.8)
        ax.fill_between(t_ms, st["mean"] - sem, st["mean"] + sem, color=c, alpha=0.15, linewidth=0)
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Input time relative to explained output (ms)")
    ax.set_ylabel("|attribution| (sum over channels)")
    ax.set_title("Which inputs drive the prediction (mean ± SEM across participants)")
    ax.grid(alpha=0.3)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cm), ax=ax, pad=0.02).set_label("Target speed (deg/s)")

    # bottom: share of attribution on blink / saccade / pursuit streams, by speed
    ax = axes[1]
    colors = {"blink": "tab:gray", "saccade": "tab:red", "pursuit": "tab:blue"}
    for s in ["blink", "saccade", "pursuit"]:
        st = share_df[share_df["stream"] == s].groupby("speed")["share"].agg(["mean", "std", "count"])
        sem = st["std"] / np.sqrt(st["count"])
        ax.errorbar(st.index, st["mean"], yerr=sem, fmt="-o", color=colors[s],
                    capsize=3, linewidth=1.8, label=s)
    ax.set_xlabel("Target speed (deg/s)"); ax.set_ylabel("Share of stream attribution")
    ax.set_title("Reliance on each event stream"); ax.grid(alpha=0.3); ax.legend(frameon=False)

    plt.tight_layout()
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(op.join(save_path, filename), dpi=300, bbox_inches="tight")
    plt.show()

# after the loops
save_path=op.join('/Users', 'ldaumail3', 'Documents', 'research', 'eyetracking_EOG', 'Audio_Visual_EOG-main', 'analysis_plots')
plot_attributions(attr_store[0], save_path=save_path, filename="attr_eye0.png")



import os, os.path as op
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def delta_table(store):
    """One row per trial: participant, speed, delta, total (= f(x) - f(baseline)), attr_sum."""
    rows = []
    for part, d in store.items():
        spd = np.asarray(d["speed"]).reshape(len(d["delta"]), -1)[:, 0]
        attr_sum = d["attr"].sum(axis=(1, 2))
        for i in range(len(d["delta"])):
            rows.append(dict(participant=part, speed=spd[i],
                             delta=d["delta"][i], total=d["total"][i],
                             attr_sum=attr_sum[i]))
    return pd.DataFrame(rows)


def plot_delta(store, thresh=0.05, save_path=None, filename="ig_delta_check.png"):
    """
    store : attr_store[eye] (dict participant -> dict with attr, delta, total, speed).
    Panels:
      1. relative delta per participant: mean|delta| / mean|total|  (dashed = thresh)
      2. completeness check: sum(attr) vs f(x)-f(baseline), identity line = perfect
      3. relative delta by target speed (mean ± SEM across participants)
    """
    df = delta_table(store)
    df["abs_delta"] = df["delta"].abs()
    df["abs_total"] = df["total"].abs()

    # per participant (ratio of means is stable when some totals are near 0)
    pp = df.groupby("participant").agg(abs_delta=("abs_delta", "mean"),
                                       abs_total=("abs_total", "mean")).reset_index()
    pp["rel"] = pp["abs_delta"] / (pp["abs_total"] + 1e-12)

    # per participant x speed
    ps = df.groupby(["participant", "speed"]).agg(abs_delta=("abs_delta", "mean"),
                                                  abs_total=("abs_total", "mean")).reset_index()
    ps["rel"] = ps["abs_delta"] / (ps["abs_total"] + 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    # 1. relative delta per participant
    ax = axes[0]
    ax.bar(pp["participant"], pp["rel"], color="lightgray", edgecolor="black")
    ax.axhline(thresh, color="red", linestyle="--", linewidth=1.2, label=f"{thresh:.0%}")
    ax.set_ylabel("mean|delta| / mean|f(x) - f(baseline)|")
    ax.set_title("Relative convergence error", fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)

    # 2. completeness scatter
    ax = axes[1]
    for part, g in df.groupby("participant"):
        ax.scatter(g["total"], g["attr_sum"], s=8, alpha=0.4, label=part)
    lim = [min(df["total"].min(), df["attr_sum"].min()),
           max(df["total"].max(), df["attr_sum"].max())]
    ax.plot(lim, lim, "k--", linewidth=1)
    ax.set_xlabel("f(x) - f(baseline)")
    ax.set_ylabel("sum of attributions")
    ax.set_title("Completeness (points on the line = exact)", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, markerscale=2)
    ax.grid(alpha=0.3)

    # 3. by speed
    ax = axes[2]
    st = ps.groupby("speed")["rel"].agg(["mean", "std", "count"])
    sem = st["std"] / np.sqrt(st["count"])
    ax.errorbar(st.index, st["mean"], yerr=sem, fmt="-o", color="tab:blue",
                capsize=3, linewidth=1.8)
    ax.axhline(thresh, color="red", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Target speed (deg/s)")
    ax.set_ylabel("Relative delta")
    ax.set_title("Relative error by speed (mean ± SEM)", fontweight="bold")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(op.join(save_path, filename), dpi=300, bbox_inches="tight")
    plt.show()

    print(pp.round(4).to_string(index=False))
    print(f"Overall relative delta: {pp['abs_delta'].mean() / pp['abs_total'].mean():.4f}")
    return df


# usage, after the loops
delta_df = plot_delta(attr_store[0], save_path=save_path,
                      filename="ig_delta_eye0.png")