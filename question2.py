"""Question 2.1 / 2.2 — learning curves of the main Fashion-MNIST autoencoder.

Put this file beside model.py, preprocessing.py and training.py.
Run: python question2.py
Or reuse original training console output: python question2.py --log training.log
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

# Exactly the settings used for Model 1 in the team's main.py.
SEED = 42
LATENT_DIM = 32
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.001
OPTIMIZER = "Adam"
LOSS = "MSE"
TAIL_EPOCHS = 5


def check_history(train_losses, validation_losses, best_epoch=None, rounded=False):
    """Check completeness and find the minimum validation loss (1-based epoch)."""
    train = np.asarray(train_losses, dtype=float)
    val = np.asarray(validation_losses, dtype=float)
    if train.shape != (EPOCHS,) or val.shape != (EPOCHS,):
        raise ValueError(f"Expected {EPOCHS} training and validation losses.")
    if not np.isfinite(train).all() or not np.isfinite(val).all():
        raise ValueError("Loss history contains non-finite values.")
    if np.any(train < 0) or np.any(val < 0):
        raise ValueError("MSE cannot be negative.")

    first_min = int(np.argmin(val)) + 1
    if best_epoch is None:
        if rounded and np.count_nonzero(val == val.min()) > 1:
            raise ValueError(
                "Multiple epochs have the same rounded minimum. Include the "
                "original 'Best Epoch:' line in the log to select the exact epoch."
            )
        best_epoch = first_min
    if not 1 <= best_epoch <= EPOCHS:
        raise ValueError("Best epoch is outside the training range.")
    if val[best_epoch - 1] != val.min():
        raise ValueError("Best epoch does not match the minimum validation loss.")
    if not rounded and best_epoch != first_min:
        raise ValueError("Checkpoint selection uses the first minimum.")
    return train, val, best_epoch


def read_original_log(log_path):
    """Read the first/main model's 50 epoch lines from original training output."""
    raw = Path(log_path).read_bytes()
    # Windows PowerShell 5 may produce a UTF-16 log; modern shells use UTF-8.
    log = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")

    first = re.search(r"Training\s+Model\s+1\s*\(\s*Bottleneck\s*=\s*32\s*\)", log, re.I)
    if first:
        log = log[first.end():]
    second = re.search(r"Training\s+Model\s+2\b", log, re.I)
    if second:
        log = log[:second.start()]

    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    pattern = (
        r"Epoch\s+(\d+)\s*/\s*(\d+)\s*\|\s*Train Loss:\s*"
        + number
        + r"\s*\|\s*Validation Loss:\s*"
        + number
    )
    rows = re.findall(pattern, log, re.I)
    if len(rows) != EPOCHS or [int(row[0]) for row in rows] != list(range(1, EPOCHS + 1)):
        raise ValueError(
            "The main model log must contain all 50 epochs in order, exactly once. "
            "Use the 'Training Model 1 (Bottleneck = 32)' section."
        )
    if any(int(row[1]) != EPOCHS for row in rows):
        raise ValueError("Log does not match the original 50-epoch configuration.")

    best_lines = re.findall(r"Best Epoch:\s*(\d+)", log, re.I)
    if len(best_lines) > 1:
        raise ValueError("Multiple best epochs found; supply only Model 1's log.")
    best_epoch = int(best_lines[0]) if best_lines else None
    train, val, best_epoch = check_history(
        [float(row[2]) for row in rows],
        [float(row[3]) for row in rows],
        best_epoch=best_epoch,
        rounded=True,
    )
    best_val_lines = re.findall(r"Best Validation Loss:\s*" + number, log, re.I)
    if len(best_val_lines) == 1 and not np.isclose(
        float(best_val_lines[0]), val[best_epoch - 1], rtol=0, atol=1e-12
    ):
        raise ValueError("The reported best validation loss disagrees with the log.")
    return train, val, best_epoch


def plot_learning_curves(train, val, best_epoch, out_dir):
    """Question 2.1: both MSE curves and the best validation epoch in one figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(train) + 1)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.plot(epochs, train, color="#2563a6", lw=2, label="Training MSE")
    ax.plot(epochs, val, color="#d97706", lw=2, label="Validation MSE")
    ax.axvline(best_epoch, color="#64748b", ls="--", lw=1.2, alpha=0.8)
    ax.scatter(
        best_epoch, val[best_epoch - 1], s=85, marker="o",
        facecolor="#d97706", edgecolor="white", linewidth=1.4, zorder=5,
        label=f"Best epoch = {best_epoch} (val MSE = {val[best_epoch - 1]:.6f})",
    )
    ax.set(title="Learning curves — Main convolutional autoencoder (bottleneck = 32)",
           xlabel="Epoch", ylabel="Mean squared reconstruction error (MSE)")
    ax.set_xlim(0.5, len(train) + 0.5)
    # The dashed line marks the epoch across both curves.
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", frameon=True)
    fig.text(
        0.5, 0.035,
        f"Epochs: {EPOCHS}   |   Batch size: {BATCH_SIZE}   |   "
        f"Learning rate: {LEARNING_RATE:g}   |   Optimizer: {OPTIMIZER}",
        ha="center", fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(out_dir / "learning_curve.png", dpi=300)
    fig.savefig(out_dir / "learning_curve.pdf")
    plt.close(fig)


def pct_change(start, end):
    return 100 * (end - start) / max(abs(start), np.finfo(float).eps)


def direction(values):
    """Descriptive trend, not a statistical overfitting test.

    Require agreement between end-to-end change and fitted slope; a 1% band
    over the window treats very small changes as approximately stable.
    """
    change = pct_change(values[0], values[-1])
    slope = float(np.polyfit(np.arange(len(values)), values, 1)[0])
    fitted_change = 100 * slope * (len(values) - 1) / max(
        abs(values[0]), np.finfo(float).eps
    )
    if change <= -1 and fitted_change < 0:
        return "down"
    if change >= 1 and fitted_change > 0:
        return "up"
    if abs(change) < 1 and abs(fitted_change) < 1:
        return "flat"
    return "mixed"


def analyze_learning(train, val, best_epoch, source, rounded=False):
    """Question 2.2: generate evidence and a cautious Persian interpretation."""
    last = len(train)
    begin = last - TAIL_EPOCHS + 1
    t, v = train[-TAIL_EPOCHS:], val[-TAIL_EPOCHS:]
    train_dir, val_dir = direction(t), direction(v)
    best_val = val[best_epoch - 1]
    train_change = pct_change(t[0], t[-1])
    val_change = pct_change(v[0], v[-1])
    best_to_final_val = pct_change(best_val, val[-1])
    best_to_final_train = pct_change(train[best_epoch - 1], train[-1])
    divergences = int(np.sum((np.diff(t) < 0) & (np.diff(v) > 0)))
    names = {
        "down": "کاهشی",
        "up": "افزایشی",
        "flat": "تقریباً ثابت",
        "mixed": "نوسانی یا نامشخص",
    }

    if train_dir == "down" and val_dir == "up":
        diagnosis = (
            "در دوره‌های پایانی خطای آموزش کاهش یافته ولی خطای اعتبارسنجی افزایش یافته است. "
            "این واگرایی نشانه‌ای از احتمال بیش‌برازش است؛ ادامهٔ آموزش با همین تنظیمات "
            "ممکن است تعمیم مدل را بدتر کند."
        )
    elif val_dir == "down" and train_dir == "down":
        diagnosis = (
            "هر دو خطا در مجموع کاهش یافته‌اند؛ در این پنجره نشانهٔ روشنی از بیش‌برازش دیده نمی‌شود. "
            "آموزش تا این دوره‌ها به بهبود اعتبارسنجی کمک کرده است، اما مفید بودن دوره‌های بیشتر "
            "از روی این نمودار قطعی نیست."
        )
    elif val_dir == "flat" and train_dir == "down":
        diagnosis = (
            "با وجود کاهش خطای آموزش، خطای اعتبارسنجی تقریباً ثابت مانده است. "
            "سود تعمیم از ادامهٔ آموزش محدود به نظر می‌رسد؛ این وضعیت به‌تنهایی اثبات بیش‌برازش نیست. "
            "توقف زودهنگام با معیار اعتبارسنجی می‌تواند مفید باشد."
        )
    elif val_dir == "flat" and train_dir == "flat":
        diagnosis = (
            "هر دو منحنی در دوره‌های پایانی تقریباً ثابت شده‌اند. "
            "آموزش به ناحیهٔ اشباع نزدیک شده و سود دوره‌های بیشتر احتمالاً محدود است؛ "
            "نشانهٔ روشنی از بیش‌برازش در این پنجره دیده نمی‌شود."
        )
    elif val_dir == "up":
        diagnosis = (
            "خطای اعتبارسنجی در دوره‌های پایانی افزایش یافته است. "
            "چون خطای آموزش کاهش پایدار نشان نمی‌دهد، این الگو به‌تنهایی برای نسبت دادن "
            "افزایش خطا به بیش‌برازش کافی نیست. ادامهٔ آموزش بدون بررسی منحنی‌ها توصیه نمی‌شود."
        )
    else:
        diagnosis = (
            "روند پایانی دست‌کم یکی از منحنی‌ها نوسانی یا متفاوت است. "
            "از این چند دوره به‌تنهایی نمی‌توان دربارهٔ بیش‌برازش یا سود آموزش بیشتر حکم قطعی داد. "
            "ملاک انتخاب مدل همان کمینهٔ خطای اعتبارسنجی است؛ به روند کلی نمودار نیز توجه کنید."
        )

    gap_start = v[0] - t[0]
    gap_end = v[-1] - t[-1]
    lines = [
        "سؤال ۲.۱ و ۲.۲ — روند یادگیری مدل اصلی (گلوگاه ۳۲)",
        f"منبع مقادیر: {source}",
        f"تعداد دوره‌ها: {EPOCHS} | اندازهٔ دسته: {BATCH_SIZE} | نرخ یادگیری: "
        f"{LEARNING_RATE:g} | بهینه‌ساز: {OPTIMIZER} | تابع خطا: {LOSS} | seed: {SEED}",
        "",
        f"بهترین دوره بر اساس کمترین خطای اعتبارسنجی: {best_epoch}",
        f"خطای اعتبارسنجی در بهترین دوره: {best_val:.9f}",
        f"خطای آموزش در بهترین دوره: {train[best_epoch - 1]:.9f}",
        "",
        "مقادیر دوره‌های پایانی (دوره، خطای آموزش، خطای اعتبارسنجی):",
        "Epoch    Train MSE       Validation MSE",
    ]
    for epoch in range(begin, last + 1):
        lines.append(f"{epoch:>5}    {train[epoch - 1]:.9f}     {val[epoch - 1]:.9f}")
    lines += [
        "",
        f"بین دوره‌های {begin} و {last}، خطای آموزش {train_change:+.3f} درصد و "
        f"خطای اعتبارسنجی {val_change:+.3f} درصد تغییر کرده است "
        f"(علامت منفی یعنی کاهش). روند آموزش: {names[train_dir]}؛ "
        f"روند اعتبارسنجی: {names[val_dir]}.",
        f"اختلاف Validation MSE - Train MSE از {gap_start:.9f} در دورهٔ {begin} "
        f"به {gap_end:.9f} در دورهٔ {last} رسیده است.",
        f"در {divergences} مورد از {TAIL_EPOCHS - 1} انتقال بین دوره‌های پایانی، "
        "خطای آموزش کم و خطای اعتبارسنجی زیاد شده است.",
        "",
        diagnosis,
        "",
        f"در آخرین دوره، خطای اعتبارسنجی نسبت به بهترین دوره {best_to_final_val:+.3f} درصد "
        f"و خطای آموزش {best_to_final_train:+.3f} درصد تغییر کرده است.",
    ]
    if best_epoch == last:
        lines.append("کمینهٔ اعتبارسنجی در آخرین دوره است؛ افزایش تعداد دوره‌ها هنوز آزمایش نشده است.")
    elif best_to_final_val >= 1 and best_to_final_train <= -1:
        lines.append(
            "از بهترین دوره تا پایان نیز کاهش خطای آموزش با افزایش خطای اعتبارسنجی همراه بوده است؛ "
            "این شاهد دیگری برای احتمال بیش‌برازش پس از بهترین دوره است."
        )
    else:
        lines.append(
            "اگرچه آخرین دوره بهترین نیست، صرف این تفاوت برای اثبات بیش‌برازش کافی نیست."
        )
    lines += [
        "برای ارزیابی، وزن‌های بهترین دوره بر اساس Validation MSE انتخاب می‌شوند، "
        "نه لزوماً وزن‌های آخرین دوره.",
        "",
        "یادداشت: معیار یک درصد فقط برای توصیف تغییرات کوچک این پنجره است، نه آزمون آماری. "
        "خطای آموزش هنگام به‌روزرسانی وزن‌ها و خطای اعتبارسنجی بعد از هر دوره محاسبه شده‌اند؛ "
        "بزرگ‌تر بودن خطای اعتبارسنجی به‌تنهایی بیش‌برازش را ثابت نمی‌کند.",
    ]
    if rounded:
        lines.append("مقادیر از خروجی چاپی شش‌رقمی خوانده شده‌اند و دقت آن‌ها محدود به همان لاگ است.")
    if source.startswith("retrained"):
        lines.append(
            "این نتایج متعلق به آموزش مجدد مدل اصلی با تنظیمات و تقسیم‌بندی یکسان است؛ "
            "ممکن است دقیقاً با وزن‌های ذخیره‌شدهٔ قبلی گروه یکسان نباشد."
        )
    return "\n".join(lines) + "\n"


def save_question2_results(
    train_losses, validation_losses, output_dir=ROOT / "q2_outputs",
    *, best_epoch=None, source="original main.py training history", rounded=False,
    checkpoint=None, device=None, reference_checkpoint=None, checkpoint_matches=None
):
    """Save 2.1 and 2.2 directly from trainModel's returned loss lists.

    Also callable from the team's original main.py immediately after training Model 1.
    """
    train, val, best_epoch = check_history(
        train_losses, validation_losses, best_epoch, rounded
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "loss_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "validation_loss"])
        writer.writerows(
            (epoch, float(t), float(v))
            for epoch, (t, v) in enumerate(zip(train, val), start=1)
        )

    plot_learning_curves(train, val, best_epoch, out_dir)
    report = analyze_learning(train, val, best_epoch, source, rounded)
    if checkpoint_matches is True:
        report += "وزن‌های checkpoint جدید با مدل اصلی ذخیره‌شدهٔ گروه به‌صورت دقیق یکسان هستند.\n"
    elif checkpoint_matches is False:
        report += (
            "وزن‌های checkpoint جدید با checkpoint قبلی گروه یکسان نیستند. "
            "برای گزارش نهایی، یک checkpoint مشترک انتخاب کنید و نتایج وابسته به مدل اصلی "
            "را با همان checkpoint دوباره بسازید.\n"
        )
    (out_dir / "analysis_q2_2.txt").write_text(report, encoding="utf-8-sig")

    metadata = {
        "source": source, "rounded_console_log": rounded,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "optimizer": OPTIMIZER, "loss": LOSS, "seed": SEED, "bottleneck": LATENT_DIM,
        "train_samples": 4200, "validation_samples": 900, "threshold_samples": 900,
        "best_epoch": best_epoch, "best_validation_loss": float(val[best_epoch - 1]),
        "checkpoint": str(checkpoint) if checkpoint else None, "device": device,
        "reference_checkpoint": str(reference_checkpoint) if reference_checkpoint else None,
        "checkpoint_matches_original": checkpoint_matches,
    }
    (out_dir / "run_info.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Best epoch: {best_epoch} | Validation MSE: {val[best_epoch - 1]:.9f}")
    print(f"Question 2 outputs saved to: {out_dir.resolve()}")
    return metadata


def retrain_main_model(csv_path, out_dir, requested_device, reference_checkpoint):
    """Use exactly the original model, split, optimizer and trainModel function."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Training CSV not found: {csv_path}\n"
            "Place fashion-mnist_train.csv in the fashion_MNIST folder, "
            "or pass --train-csv PATH. The test CSV is not needed for Question 2."
        )

    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader
    from model import Autoencoder
    from preprocessing import prepareImages
    from training import trainModel

    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device auto or --device cpu.")
    device = torch.device(
        "cuda" if requested_device == "auto" and torch.cuda.is_available()
        else "cpu" if requested_device == "auto" else requested_device
    )
    print(f"Device: {device}")
    train_df = pd.read_csv(csv_path)
    if train_df.shape != (60000, 785) or "label" not in train_df.columns:
        raise ValueError("Expected the original Fashion-MNIST training CSV (60000 rows, label + 784 pixels).")
    trousers = train_df[train_df["label"] == 1]
    if len(trousers) != 6000:
        raise ValueError("Expected 6000 label-1 (Trouser) images in the training CSV.")

    # Identical two-stage split to main.py; no test/threshold image enters training.
    train_set, temp_set = train_test_split(trousers, test_size=0.3, random_state=SEED)
    validation_set, threshold_set = train_test_split(temp_set, test_size=0.5, random_state=SEED)
    assert (len(train_set), len(validation_set), len(threshold_set)) == (4200, 900, 900)
    assert not set(train_set.index) & set(validation_set.index)
    assert not set(train_set.index) & set(threshold_set.index)
    assert not set(validation_set.index) & set(threshold_set.index)

    train_pixels = train_set.drop(columns=["label"])
    val_pixels = validation_set.drop(columns=["label"])
    for pixels in (train_pixels, val_pixels):
        values = pixels.to_numpy()
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 255:
            raise ValueError("Pixel values must be finite and in [0, 255].")
    train_images = prepareImages(train_pixels / 255.0)
    validation_images = prepareImages(val_pixels / 255.0)

    train_loader = DataLoader(train_images, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(validation_images, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Train: {len(train_images)} | Validation: {len(validation_images)} | "
          f"Threshold held out: {len(threshold_set)}")

    torch.manual_seed(SEED)
    model = Autoencoder(latentDim=LATENT_DIM).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    out_dir.mkdir(parents=True, exist_ok=True)
    # A new checkpoint is used: never overwrite the existing group model.
    checkpoint = out_dir / "model32_q2.pth"

    print("Training Model 1 (Bottleneck = 32)")
    torch.manual_seed(SEED)   # Same reset as original main.py.
    train_losses, val_losses = trainModel(
        model, train_loader, val_loader, criterion, optimizer, device,
        EPOCHS, str(checkpoint)
    )

    # Check whether this run reproduced the exact weights used by Question 1.
    # This is optional and never modifies the original checkpoint.
    checkpoint_matches = None
    if reference_checkpoint is not None and Path(reference_checkpoint).is_file():
        try:
            old_state = torch.load(reference_checkpoint, map_location="cpu", weights_only=True)
            new_state = model.state_dict()  # trainModel restored the best weights.
            checkpoint_matches = set(old_state) == set(new_state) and all(
                torch.equal(old_state[key], new_state[key].detach().cpu()) for key in old_state
            )
            print("Exact checkpoint match with original:", checkpoint_matches)
            if not checkpoint_matches:
                print("WARNING: Use a common checkpoint across all project questions.")
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            print(f"WARNING: Could not compare original checkpoint: {error}")
    else:
        reference_checkpoint = None

    return save_question2_results(
        train_losses, val_losses, out_dir,
        source="retrained main model", checkpoint=checkpoint.name, device=str(device),
        reference_checkpoint=reference_checkpoint, checkpoint_matches=checkpoint_matches
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path,
                        default=ROOT / "fashion_MNIST" / "fashion-mnist_train.csv")
    parser.add_argument("--log", type=Path, help="Reuse complete original Model 1 training log; no training.")
    parser.add_argument("--out", type=Path, default=ROOT / "q2_outputs",
                        help="Folder for the loss CSV, chart, Persian analysis and separate checkpoint.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--reference-checkpoint", type=Path, default=ROOT / "model32.pth",
                        help="Optional original model32.pth for exact weight comparison.")
    args = parser.parse_args()
    try:
        if args.log:
            train, val, best = read_original_log(args.log)
            save_question2_results(
                train, val, args.out, best_epoch=best, rounded=True,
                source="original Model 1 console log"
            )
        else:
            retrain_main_model(args.train_csv, args.out, args.device, args.reference_checkpoint)
    except (ValueError, FileNotFoundError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
