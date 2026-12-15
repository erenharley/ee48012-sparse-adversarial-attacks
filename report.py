"""Generate the ASR table, mask comparisons and four-page experiment report."""

import csv
import textwrap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
BLUE = "#145968"


def page(number, title):
    f = plt.figure(figsize=(8.27, 11.69))
    f.text(
        0.075,
        0.94,
        "EE 48012    /    GRADED ASSIGNMENT 1                                      EREN SEAN HARLEY    /    36054",
        size=9,
        color=BLUE,
    )
    f.text(0.075, 0.875, title, size=21, weight="bold")
    f.text(
        0.075,
        0.042,
        "CIFAR-10     /     ResNet-18                                                         Sparse adversarial attacks     /     "
        + str(number),
        size=9,
        color=BLUE,
    )
    return f


def block(f, y, title, body):
    f.text(0.075, y, title, weight="bold", size=12, color=BLUE)
    f.text(0.075, y - 0.018, textwrap.fill(body, 88), va="top", size=10.2, linespacing=1.42)


def build(out, rows, examples, repo):
    """Calculate attack success rates over the clean-correct subset and render sample masks."""
    n = len(rows)
    keys = [m + str(k) for m in "UT" for k in (256, 512)]
    methods = ["R", "C", "LR", "LC"]
    counts = {key + a: sum(int(r[key + a]) for r in rows) for key in keys for a in methods}
    rate = {k: 100 * v / n for k, v in counts.items()}
    with (out / "asr.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["objective", "pixels", "method", "successes", "eligible", "percent"])
        for key in keys:
            for a in methods:
                w.writerow([key[0], key[1:], a, counts[key + a], n, rate[key + a]])
    with PdfPages(out / "report.pdf") as pdf:
        f = page(1, "Sparse adversarial attacks")
        block(
            f,
            0.81,
            "Evaluation protocol",
            f"The clean classifier correctly predicted {n:,} of 10,000 CIFAR-10 test labels ({n / 100:.2f}%). All 16 conditions use these same {n:,} images in evaluation mode. Untargeted success means any incorrect prediction. Targeted success requires the exact class t = (y + 1) mod 10. Each rate divides the corresponding success count by {n:,}.",
        )
        block(
            f,
            0.66,
            "A   /   Choosing the pixels",
            "The CIFAR stem uses a stride-one 3 x 3 convolution without max pooling. Layer4 produces 512 feature maps of size 4 x 4. For each channel I average the spatial gradients of a score with respect to that map, then sum the maps weighted by those averages. I apply ReLU, bilinearly resize to 32 x 32 and select the highest k positions. Random ranks break ties and provide a uniform control mask.",
        )
        block(
            f,
            0.49,
            "Why the two maps differ",
            "For untargeted attacks I use the true logit, so the mask highlights support for the correct class. For targeted attacks I use the true logit minus the target logit. This highlights features that favor the source over its competitor. Decreasing the margin can help the target, but another class can still win. The optimization therefore uses target cross-entropy directly.",
        )
        block(
            f,
            0.325,
            "Perturbation update",
            "Each image starts with the same uniform random perturbation across conditions, bounded by 2/255 per channel. Ten projected sign steps of 0.5/255 maximize true-label cross-entropy or minimize target cross-entropy. Each step bounds the perturbation and clips the masked RGB input to [0,1] before normalization. One binary mask covers all channels. Only the final prediction counts.",
        )
        block(
            f,
            0.16,
            "Reproducibility",
            "Seed 0. Course references include Week 3 on PGD and Self-Study 2, sections 4.1-4.2. Grad-CAM follows Selvaraju et al. (2017).",
        )
        f.text(0.075, 0.079, repo, size=9, color=BLUE)
        pdf.savefig(f)
        plt.close(f)
        f = page(2, "Mask learning and success rates")
        block(
            f,
            0.815,
            "B   /   Joint optimization",
            "I convert both initial maps to ranks from 0 to 1 to match their scale. Each forward pass selects the top k scores. In the backward pass I approximate the derivative of this selection by the identity. Each score therefore receives the sum over RGB of the clipped-input gradient times the current perturbation. I ascend by 0.15 times the score gradient divided by its per-image RMS (floor 1e-12).",
        )
        block(
            f,
            0.65,
            "Binary evaluation",
            "Scores and RGB perturbations update simultaneously for ten steps. Random initial RGB values allow unselected pixels to receive score gradients. After the last update I recompute the binary top-k mask and check both budgets. Clipping may leave some selected pixels unchanged.",
        )
        ax = f.add_axes([0.075, 0.395, 0.85, 0.15])
        ax.axis("off")
        labels = ["Untargeted 25%", "Untargeted 50%", "Targeted 25%", "Targeted 50%"]
        tab = ax.table(
            cellText=[
                [lab] + [f"{rate[key + a]:.2f}%" for a in methods]
                for lab, key in zip(labels, keys)
            ],
            colLabels=["ASR", "Random", "CAM", "Learn / random", "Learn / CAM"],
            colWidths=[0.24, 0.16, 0.14, 0.24, 0.22],
            bbox=[0, 0, 1, 1],
            cellLoc="center",
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(9)
        for (i, j), cell in tab.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor(BLUE if not i else ("#e4f0f1" if i % 2 else "#f3f7f7"))
            if not i:
                cell.get_text().set_color("white")

        def diff(a, b):
            return ", ".join(f"{rate[k + a] - rate[k + b]:+.2f}" for k in keys)

        block(
            f,
            0.355,
            "A   /   Differences in percentage points, in row order",
            f"CAM minus random gives {diff('C', 'R')}. Positive values favor CAM. Its coarse map can miss individual sensitive pixels. Raising the budget from 25% to 50% changes CAM ASR by {rate['U512C'] - rate['U256C']:+.2f} points untargeted and {rate['T512C'] - rate['T256C']:+.2f} targeted. A larger feasible set permits more changes, although finite-step optimization need not improve.",
        )
        block(
            f,
            0.19,
            "B   /   Does learning or initialization help?",
            f"Learned from CAM minus fixed CAM gives {diff('LC', 'C')}. Learned from random minus fixed CAM gives {diff('LR', 'C')}. Among learned masks, CAM initialization minus random gives {diff('LC', 'LR')}. Positive values favor the first method in each comparison. These differences describe one seed.",
        )
        pdf.savefig(f)
        plt.close(f)
        for number in (3, 4):
            part = number == 3
            f = page(number, "Grad-CAM maps and masks" if part else "Fixed and learned masks")
            samples = examples[: 5 if part else 3]
            headers = (
                ["Input", "U map", "U 25%", "U 50%", "T map", "T 25%", "T 50%"]
                if part
                else ["Input", "CAM 25%", "LR 25%", "LC 25%", "CAM 50%", "LR 50%", "LC 50%"]
            )
            block(
                f,
                0.815,
                "A   /   First five clean-correct examples"
                if part
                else "B   /   Same images, both objectives",
                "U denotes untargeted and T denotes targeted. Brighter colors indicate stronger positive evidence. White mask pixels are selected. Labels show source and target."
                if part
                else "For each image the upper row is untargeted and the lower row is targeted. LR starts from random ranks and LC starts from Grad-CAM ranks. White indicates selected pixels.",
            )
            for j, h in enumerate(headers):
                f.text(
                    0.13 + 0.123 * j, 0.705, h, ha="center", size=9, weight="bold", color=BLUE
                )
            for i, ex in enumerate(samples):
                y = ex["y"]
                top = 0.68 - i * (0.122 if part else 0.205)
                f.text(
                    0.076, top, f"#{ex['index']}    {NAMES[y]} to {NAMES[(y + 1) % 10]}", size=8
                )
                for b, m in enumerate("U" if part else "UT"):
                    cols = (
                        ["image", "U", "U256C", "U512C", "T", "T256C", "T512C"]
                        if part
                        else ["image"]
                        + [m + str(k) + a for k in (256, 512) for a in ("C", "LR", "LC")]
                    )
                    for j, key in enumerate(cols):
                        ax = f.add_axes(
                            [0.076 + j * 0.123, top - 0.087 - b * 0.084, 0.108, 0.077]
                        )
                        img = ex[key]
                        ax.imshow(
                            img.transpose(1, 2, 0) if j == 0 else img[0],
                            vmin=0,
                            vmax=1,
                            cmap="inferno" if len(key) == 1 else "gray",
                            interpolation="nearest",
                        )
                        ax.axis("off")
            f.savefig(out / f"figure{number - 2}.png", dpi=180)
            pdf.savefig(f)
            plt.close(f)
