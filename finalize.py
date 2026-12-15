"""Validate the recorded A100 results and append the paired analysis."""

import csv, sys, math
from pathlib import Path
import fitz


def finish(folder):
    """Verify the submitted run against per-image outcomes and generate the final PDF."""

    def read(name):
        with (folder / name).open(newline="") as f:
            return list(csv.DictReader(f))

    rows = read("outcomes.csv")
    summary = read("asr.csv")
    history = read("training.csv")
    assert [int(r["epoch"]) for r in history] == list(range(1, 101))
    n = len(rows)
    assert (
        n == 9497 and len({int(r["index"]) for r in rows if 0 <= int(r["index"]) < 10000}) == n
    )
    keys = ["U256", "U512", "T256", "T512"]
    counts = {}
    for a in summary:
        k = a["objective"] + a["pixels"] + a["method"]
        assert all(r[k] in ("0", "1") for r in rows)
        counts[k] = sum(int(r[k]) for r in rows)
        assert int(a["eligible"]) == n and counts[k] == int(a["successes"])
        assert math.isclose(100 * counts[k] / n, float(a["percent"]))
    assert len(summary) == 16 and [
        counts[k + m] for k in keys for m in ("R", "C", "LR", "LC")
    ] == [
        2065,
        3758,
        3413,
        4195,
        4981,
        6362,
        5646,
        6491,
        489,
        1129,
        1059,
        1481,
        2092,
        3038,
        2682,
        3307,
    ]
    doc = fitz.open(folder / "report.pdf")
    assert len(doc) == 4
    url = "https://github.com/erenharley/ee48012-sparse-adversarial-attacks"
    p = doc[0]
    for rect in p.search_for(url):
        p.insert_link({"kind": fitz.LINK_URI, "from": rect, "uri": url})
    p = doc.new_page(width=p.rect.width, height=p.rect.height)
    teal = (0.08, 0.35, 0.41)

    def line(x, y, s, size=10, bold=False, color=(0.08, 0.12, 0.16)):
        font = "hebo" if bold else "helv"
        assert x + fitz.get_text_length(s, fontname=font, fontsize=size) < 565, s
        p.insert_text((x, y), s, fontname=font, fontsize=size, color=color)

    def block(y, title, body):
        line(44, y, title, 13, True, teal)
        assert (
            p.insert_textbox(
                fitz.Rect(44, y + 11, 551, y + 105), body, fontsize=10.6, lineheight=1.38
            )
            >= 0
        )

    line(44, 50, "EE 48012    /    GRADED ASSIGNMENT 1", 9, False, teal)
    line(402, 50, "EREN SEAN HARLEY   /   36054", 9, False, teal)
    line(44, 101, "What changed when the mask learned?", 21, True)
    block(
        143,
        "Initialization mattered in all four comparisons",
        "Learning from Grad-CAM gave the highest ASR in every condition. Its advantage over learning from random ranks ranged from 4.44 to 8.90 percentage points. With random initialization, learning improved on the fixed random mask every time, yet still fell short of fixed Grad-CAM. The strongest result was 6,491 untargeted successes out of 9,497 images at the 50% budget.",
    )
    line(44, 252, "Paired outcomes for learned versus fixed Grad-CAM", 13, True, teal)
    xs = [52, 217, 302, 384, 462]
    for i, label in enumerate(["Condition", "Gained", "Lost", "Net gain", "ASR change"]):
        if not i:
            p.draw_rect(fitz.Rect(44, 268, 551, 294), fill=teal, color=None)
        line(xs[i], 285, label, 10, True, (1, 1, 1))
    for i, k in enumerate(keys):
        g = sum(r[k + "LC"] == "1" and r[k + "C"] == "0" for r in rows)
        l = sum(r[k + "LC"] == "0" and r[k + "C"] == "1" for r in rows)
        assert g - l == counts[k + "LC"] - counts[k + "C"]
        label = ("Untargeted" if i < 2 else "Targeted") + ("   50%" if i % 2 else "   25%")
        y = 294 + i * 27
        p.draw_rect(
            fitz.Rect(44, y, 551, y + 27),
            fill=(0.89, 0.94, 0.95) if i % 2 == 0 else (0.95, 0.97, 0.97),
            color=None,
        )
        print(k, g, l, g - l)
        for x, v in zip(
            xs, [label, str(g), str(l), f"+{g - l}", f"+{100 * (g - l) / n:.2f} pp"]
        ):
            line(x, y + 18, v, 10)
    line(
        44,
        420,
        "Gained counts images fooled only after learning. Lost counts images fooled only by the fixed mask.",
        9,
    )
    line(
        44,
        434,
        "Net gain is gained minus lost. Each percentage-point change uses the same 9,497 images.",
        9,
    )
    block(
        473,
        "Why the budget changed the result",
        "Doubling the budget raised ASR for all methods. For untargeted attacks, random masks gained 30.70 points while fixed Grad-CAM gained 27.42. A larger random selection is more likely to include sensitive pixels. For targeted attacks the Grad-CAM advantage over random selection grew from 6.74 to 9.96 points. Success requires one specific wrong class to win, which helps explain the lower targeted rates.",
    )
    block(
        590,
        "What the masks show",
        "On page 4, the learned masks retain scattered pixels outside the compact Grad-CAM regions. The coarse 4 x 4 map gives a useful starting region, while score updates can distinguish individual pixels within and beyond it. This interpretation is consistent with the observed gains. A single run cannot establish that the same ranking will hold across seeds or classifiers.",
    )
    block(
        703,
        "Clean model and training",
        "I trained ResNet-18 on 50,000 CIFAR-10 images for 100 epochs on an A100. SGD used batches of 128, momentum 0.9, weight decay 0.0005 and a one-epoch warm-up to 0.1 followed by cosine decay. Training used padded random crops and horizontal flips. Final training accuracy was 99.97% and clean test accuracy was 94.97%.",
    )
    line(44, 809, "CIFAR-10    /    ResNet-18", 9, False, teal)
    line(416, 809, "Sparse adversarial attacks   /   5", 9, False, teal)
    doc.save(folder / "EE48012_Eren_Sean_Harley.pdf", garbage=4, deflate=True)


if __name__ == "__main__":
    finish(Path(sys.argv[1]))
