"""Draw the main model's learning curves from an existing console log.

No dataset, training or PyTorch required.
Default: the user's five-epoch pilot log. For a different run, supply --log.
Supply the actual hyperparameters of that run before using a figure in a report.
"""
import argparse
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PILOT_LOG = """Training Model 1 (Bottleneck = 32)
Epoch 1/5 | Train Loss: 0.085230 | Validation Loss: 0.083739
Epoch 2/5 | Train Loss: 0.083485 | Validation Loss: 0.083479
Epoch 3/5 | Train Loss: 0.083338 | Validation Loss: 0.083397
Epoch 4/5 | Train Loss: 0.083256 | Validation Loss: 0.083332
Epoch 5/5 | Train Loss: 0.083134 | Validation Loss: 0.083200
Best Epoch: 5
Best Validation Loss: 0.083200
"""

def parse_log(log):
    main = re.search(r"Training Model 1\s*\(\s*Bottleneck\s*=\s*32\s*\)", log)
    if main:
        log = log[main.end():]
    log = re.split(r"Training Model 2\b", log, maxsplit=1)[0]
    number = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)"
    rows = re.findall(r"Epoch\s+(\d+)/(\d+)\s*\|\s*Train Loss:\s*" + number +
                      r"\s*\|\s*Validation Loss:\s*" + number, log)
    if not rows:
        raise ValueError("No matching Model 1 training log found.")
    n = int(rows[0][1])
    if len(rows) != n or any(int(r[0]) != i or int(r[1]) != n for i,r in enumerate(rows,1)):
        raise ValueError("Provide the complete, ordered epoch history of Model 1.")
    epochs = [int(r[0]) for r in rows]
    train = [float(r[2]) for r in rows]
    val = [float(r[3]) for r in rows]
    best_line = re.search(r"Best Epoch:\s*(\d+)", log)
    minima = [i+1 for i,v in enumerate(val) if v == min(val)]
    if not best_line and len(minima) != 1:
        raise ValueError("Rounded validation minima are tied; include Best Epoch in the log.")
    best = int(best_line[1]) if best_line else minima[0]
    if best not in minima:
        raise ValueError("Reported best epoch does not match the minimum printed validation loss.")
    return epochs, train, val, best

def draw(epochs, train, val, best, batch, lr, optimizer, out, pilot=False):
    fig, ax = plt.subplots(figsize=(9,5.6))
    ax.plot(epochs, train, "-o", label="Training MSE", color="#2563a6", lw=2, ms=5)
    ax.plot(epochs, val, "-s", label="Validation MSE", color="#d97706", lw=2, ms=5)
    ax.axvline(best, color="#64748b", linestyle="--", linewidth=1.1)
    ax.scatter(best, val[best-1], s=110, color="#d97706", edgecolors="white", zorder=5)
    ax.set(title="Main convolutional autoencoder — Bottleneck = 32",
           xlabel="Epoch", ylabel="Mean squared reconstruction error (MSE)")
    ax.legend(loc="upper right")
    ax.grid(alpha=.22)
    if len(epochs) <= 15:
        ax.set_xticks(epochs)
    ax.margins(x=.08,y=.16)
    ax.annotate(f"Best epoch: {best}\nValidation MSE: {val[best-1]:.6f}",
                (best,val[best-1]), xytext=(.48,.29), textcoords="axes fraction",
                ha="left", va="center", arrowprops={"arrowstyle":"->","color":"#9a5706"},
                fontsize=10, color="#9a5706",
                bbox={"boxstyle":"round,pad=.35","fc":"white","ec":"#e7c796"})
    fig.text(.5,.041,
             f"Epochs: {len(epochs)}  |  Batch size: {batch or 'unconfirmed'}  |  "
             f"Learning rate: {lr or 'unconfirmed'}  |  Optimizer: {optimizer or 'unconfirmed'}",
             ha="center", fontsize=9.5)
    if pilot:
        fig.text(.5,.012,"Pilot run: 2,100 training / 450 validation images; not full assignment split.",
                 ha="center", color="#64748b", fontsize=9)
    fig.tight_layout(rect=(0,.08,1,1))
    fig.savefig(out, dpi=300)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--optimizer")
    parser.add_argument("--out", type=Path, default=Path("learning_curve_from_log.png"))
    args = parser.parse_args()
    log = args.log.read_text(encoding="utf-8-sig") if args.log else PILOT_LOG
    epochs, train, val, best = parse_log(log)
    draw(epochs, train, val, best, args.batch_size, args.lr, args.optimizer, args.out,
         pilot=args.log is None)
    print(f"Best epoch = {best}, validation MSE = {val[best-1]:.6f}")
    print(f"Saved to {args.out.resolve()}")
    if not all((args.batch_size,args.lr,args.optimizer)):
        print("Hyperparameters are unconfirmed. Verify them in main.py before submission.")

if __name__ == "__main__":
    main()
