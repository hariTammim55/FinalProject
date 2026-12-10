"""Regenerate every figure in report_images/ from the final MyHand_Reorient run.

Usage: pixi run python scripts/make_report_charts.py [run_dir]   (default FinalModel)
Each figure is saved twice: <name>.png (transparent, for slides) and
<name>_putih.png (white background).
"""
import glob
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = sys.argv[1] if len(sys.argv) > 1 else "FinalModel"
OUT = "report_images"
NUM_ENVS, STEPS = 5632, 40
NAVY, TITLE, LIGHT, TEXT, MUTED = "#0b3a5c", "#0f5a8c", "#1f9bcf", "#222222", "#555555"
C = {"yaw": "#0f5a8c", "pitch": "#2a9d8f", "roll": "#e07b20"}
PITCH_AT, ROLL_AT = 1112, 1919

plt.rcParams.update({
  "font.size": 13, "axes.edgecolor": NAVY, "axes.labelcolor": NAVY,
  "xtick.color": NAVY, "ytick.color": NAVY, "axes.grid": True, "grid.color": "#e6e6e6",
  "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
  "axes.titlesize": 16, "axes.titlecolor": TITLE, "legend.frameon": False, "lines.linewidth": 2.2,
})


def save(fig, name):
  fig.savefig(f"{OUT}/{name}.png", dpi=150, transparent=True)
  fig.savefig(f"{OUT}/{name}_putih.png", dpi=150, facecolor="white")
  plt.close(fig)


ea = EventAccumulator(sorted(glob.glob(RUN + "/events*"))[-1], size_guidance={"scalars": 0})
ea.Reload()


def s(tag):
  v = ea.Scalars(tag)
  return np.array([p.step for p in v]), np.array([p.value for p in v])


def ema(y, a=0.03):
  out, m = np.empty_like(y), y[0]
  for i, x in enumerate(y):
    m = a * x + (1 - a) * m
    out[i] = m
  return out


def stage_marks(ax, ytop):
  for x, name, dx, ha in ((PITCH_AT, "pitch dibuka", -60, "right"), (ROLL_AT, "roll dibuka", 60, "left")):
    ax.axvline(x, color="#888888", lw=1, ls=":", zorder=0)
    ax.text(x + dx, ytop, name, color=MUTED, fontsize=11, va="top", ha=ha)


# ---- 1. alur_training ------------------------------------------------------
boxes = [
  ("Inisialisasi Environment", f"Reset {NUM_ENVS} environment paralel (tangan + kubus) dan\ntentukan goal orientasi pertama."),
  ("Observation", "Policy menerima posisi joint, posisi kubus, error orientasi terhadap goal,\ndan aksi sebelumnya."),
  ("Action", "Policy (actor) memilih target posisi untuk 11 servo jari dan jempol."),
  ("Reward dan Observation Baru", "MuJoCo menjalankan aksi (0,05 detik), lalu environment menghitung reward,\nobservasi baru, dan status episode (reset otomatis jika gagal)."),
  ("Update Policy (PPO)", f"Setelah {STEPS} step terkumpul dari semua environment, policy diperbarui\nagar reward di masa depan lebih besar."),
]
fig, ax = plt.subplots(figsize=(13.1, 6.0))
ax.set_xlim(0, 13.1); ax.set_ylim(0, 6.0); ax.axis("off")
bx, bw, bh, gap = 1.17, 7.3, 0.86, 0.28
ys = [6.0 - 0.22 - bh - i * (bh + gap) for i in range(5)]
for i, ((title, body), y) in enumerate(zip(boxes, ys)):
  ax.add_patch(FancyBboxPatch((bx, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.1", fc="white", ec=NAVY, lw=2.5))
  ax.add_patch(Circle((0.8, y + bh / 2), 0.22, fc=LIGHT, ec=NAVY, lw=2))
  ax.text(0.8, y + bh / 2, str(i + 1), ha="center", va="center", color="white", fontsize=20, fontweight="bold")
  ax.text(bx + bw / 2, y + bh - 0.2, title, ha="center", va="center", color=TITLE, fontsize=19, fontweight="bold")
  ax.text(bx + bw / 2, y + 0.3, body, ha="center", va="center", color=TEXT, fontsize=12, linespacing=1.4)
  if i < 4:
    ax.annotate("", (bx + bw / 2, ys[i + 1] + bh + 0.02), (bx + bw / 2, y), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.5, mutation_scale=18))
ax.text(bx + bw / 2 + 0.15, ys[4] + bh + gap / 2, f"setelah {STEPS} step", color=C["roll"], fontsize=13, fontweight="bold", va="center")
right = bx + bw
ax.plot([right, right + 0.66, right + 0.66], [ys[3] + bh / 2, ys[3] + bh / 2, ys[1] + 0.24], color=C["roll"], lw=3.5)
ax.annotate("", (right + 0.05, ys[1] + 0.24), (right + 0.66, ys[1] + 0.24), arrowprops=dict(arrowstyle="-|>", color=C["roll"], lw=3.5, mutation_scale=22))
ax.text(right + 0.8, (ys[1] + ys[3]) / 2 + 0.55, f"Ulangi\n{STEPS} step\n(rollout)", color=C["roll"], fontsize=13, fontweight="bold", va="center", linespacing=1.5)
ax.plot([right, right + 2.25, right + 2.25], [ys[4] + bh / 2, ys[4] + bh / 2, ys[1] + 0.62], color=LIGHT, lw=3.5)
ax.annotate("", (right + 0.05, ys[1] + 0.62), (right + 2.25, ys[1] + 0.62), arrowprops=dict(arrowstyle="-|>", color=LIGHT, lw=3.5, mutation_scale=22))
ax.text(right + 2.4, (ys[1] + ys[4]) / 2 + 0.7, f"Iterasi berikutnya\n(1 iterasi = {STEPS} step\n× {NUM_ENVS} environment,\nlalu 1 kali update)", color=TITLE, fontsize=13, fontweight="bold", va="center", linespacing=1.5)
fig.subplots_adjust(0, 0, 1, 1)
save(fig, "alur_training")

# ---- 2. hasil_kurva --------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
x, y = s("Train/mean_reward")
a1.plot(x, y, color=C["yaw"], alpha=0.15, lw=1)
a1.plot(x, ema(y), color=C["yaw"])
a1.set_title("Mean reward per iterasi"); a1.set_xlabel("Iterasi"); a1.set_ylabel("Mean reward")
stage_marks(a1, a1.get_ylim()[1] * 0.97)
for axis in ("yaw", "pitch", "roll"):
  for sign, ls, sym in (("pos", "-", "+"), ("neg", "--", "−")):
    x, y = s(f"Metrics/reorient_command/curr_rate_{axis}_{sign}")
    a2.plot(x, 100 * y, color=C[axis], ls=ls, label=f"{axis} {sym}90°")
a2.set_ylim(0, 102)
a2.set_title("Tingkat sukses per arah putaran"); a2.set_xlabel("Iterasi"); a2.set_ylabel("Tingkat sukses (%)")
stage_marks(a2, 101)
a2.legend(ncol=3, loc="lower right", fontsize=11, bbox_to_anchor=(1.0, 0.18))
fig.text(0.06, 0.015, f"Training dari nol, {NUM_ENVS} environment, PPO. Curriculum bertahap yaw → pitch → roll "
         "(sumbu berikutnya dibuka jika kedua arah ≥ 80%).\nReward turun sesaat setiap sumbu baru dibuka karena putaran baru belum dikuasai.",
         color=MUTED, fontsize=11, linespacing=1.5)
fig.tight_layout(rect=(0, 0.09, 1, 1))
save(fig, "hasil_kurva")

# ---- 3. hasil_sukses -------------------------------------------------------
labels, vals, cols = [], [], []
for axis in ("yaw", "pitch", "roll"):
  for sign, sym in (("pos", "+"), ("neg", "−")):
    x, y = s(f"Metrics/reorient_command/curr_rate_{axis}_{sign}")
    labels.append(f"{axis.capitalize()}\n{sym}90°"); vals.append(100 * y[x >= x[-1] - 100].mean()); cols.append(C[axis])
fig, ax = plt.subplots(figsize=(9.4, 5.1))
bars = ax.bar(range(6), vals, width=0.62, color=cols, edgecolor=NAVY, lw=1.8, zorder=2)
for b, v in zip(bars, vals):
  ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", va="bottom", color=NAVY, fontsize=15, fontweight="bold")
ax.set_xticks(range(6), labels); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(axis="x", visible=False)
ax.set_ylabel("Tingkat sukses (%)")
ax.set_title("Tingkat sukses akhir training (rata-rata 100 iterasi terakhir)", loc="center")
fig.tight_layout()
save(fig, "hasil_sukses")
print("final success:", [round(v, 1) for v in vals])
