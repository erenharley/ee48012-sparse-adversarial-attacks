"""Train a CIFAR-10 ResNet-18 and evaluate sparse adversarial attacks."""

import csv, math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets, transforms as T, models
from report import build
import time, zipfile, hashlib
from tqdm.auto import tqdm

REPO = "https://github.com/erenharley/ee48012-sparse-adversarial-attacks"


def save(obj, path):
    """Save a PyTorch checkpoint via a temporary file in the destination directory."""
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def recover(folder, prefix):
    """Load the most recent readable checkpoint, or return None if none exist."""
    paths = sorted(folder.glob(prefix + "-?.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in paths:
        try:
            return torch.load(p, weights_only=True, map_location="cpu")
        except Exception as e:
            print("Unreadable snapshot", p, e, flush=True)
    if paths:
        raise RuntimeError("No readable snapshot. Preserve files and retry Drive mount.")
    return None


def duration(sec):
    return f"{int(sec) // 60}m {int(sec) % 60:02d}s"


def log(folder, msg):
    line = time.strftime("%H:%M:%S UTC ", time.gmtime()) + msg
    print(line, flush=True)
    with (folder / "progress.log").open("a") as f:
        print(line, file=f)


EPS = 2 / 255
STEPS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Classifier(nn.Module):
    """ResNet-18 with a CIFAR-10 stem and channel-wise input normalization."""

    def __init__(self):
        super().__init__()
        self.net = models.resnet18(weights=None, num_classes=10)
        self.net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.net.maxpool = nn.Identity()
        for key, values in [
            ("mean", [0.4914, 0.4822, 0.4465]),
            ("std", [0.247, 0.2435, 0.2616]),
        ]:
            self.register_buffer(key, torch.tensor(values).view(1, 3, 1, 1))

    def forward(self, x):
        """Return class logits for a batch of RGB images in [0, 1]."""
        return self.net((x - self.mean) / self.std)


def loader(train):
    """Apply random crops and flips during training and preserve test-set order."""
    ops = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()] if train else []
    ds = datasets.CIFAR10(
        "data", train=train, download=True, transform=T.Compose(ops + [T.ToTensor()])
    )
    return torch.utils.data.DataLoader(
        ds,
        128 if train else 64,
        shuffle=train,
        num_workers=2,
        pin_memory=True,
        persistent_workers=False,
    )


def train_clean(model, path):
    """Train for 100 epochs with SGD, resuming from the last completed epoch."""
    if path.exists():
        raise FileExistsError(path)
    data = loader(True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0005)
    folder = path.parent
    state = recover(folder, "training")
    start, history = 0, []
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, history = state["epoch"], state["history"]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        del state
    model.train()
    log(folder, f"Training from {start}/100 completed epochs on {torch.cuda.get_device_name()}")
    clock = time.monotonic()
    for epoch in range(start, 100):
        torch.manual_seed(epoch)
        loss_sum = correct = total = 0
        bar = tqdm(total=len(data), desc=f"Epoch {epoch + 1}/100", leave=False, mininterval=1)

        for i, (x, y) in enumerate(data):
            t = epoch + i / len(data)
            opt.param_groups[0]["lr"] = 0.1 * (
                (i + 1) / len(data)
                if epoch == 0
                else 0.5 * (1 + math.cos(math.pi * (t - 1) / 99))
            )
            opt.zero_grad(set_to_none=True)
            y = y.to(DEVICE, non_blocking=True)
            logits = model(x.to(DEVICE, non_blocking=True))
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(y)
            correct += (logits.detach().argmax(1) == y).sum()
            total += len(y)
            bar.update()
            if i % 40 == 0 or i + 1 == len(data):
                avg = loss_sum.item() / total
                if not math.isfinite(avg):
                    raise FloatingPointError(
                        "Non-finite loss. Last completed snapshot preserved."
                    )
                bar.set_postfix(loss=f"{avg:.4f}", acc=f"{100 * correct.item() / total:.2f}%")
        bar.close()
        done = epoch + 1
        acc = 100 * correct.item() / total
        history.append([done, avg, acc, opt.param_groups[0]["lr"]])
        save(
            dict(
                epoch=done,
                history=history,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
            folder / f"training-{done % 2}.pt",
        )
        with (folder / "training.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "mean_loss", "train_accuracy_pct", "lr"])
            w.writerows(history)
        eta = (time.monotonic() - clock) * (100 - done) / (done - start)
        log(
            folder,
            f"Epoch {done:3}/100 | loss {avg:.4f} | train {acc:.2f}% | training ETA {duration(eta)} | saved",
        )
    save(model.net.state_dict(), path)


def restore(model, path):
    """Load ResNet-18 weights from a raw or nested state dictionary."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict", "model", "net"):
        if key in state:
            state = state[key]
            break
    prefix = next(
        k[: -len("conv1.weight")]
        for k in state
        if k.endswith("conv1.weight") and state[k].shape == (64, 3, 3, 3)
    )
    model.net.load_state_dict(
        {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    )


def maps(model, x, y):
    """Compute layer4 Grad-CAM maps for the true logit and the true-minus-target margin."""
    features = []
    hook = model.net.layer4.register_forward_hook(lambda m, a, b: features.append(b))
    try:
        z = model(x.detach().requires_grad_())
    finally:
        hook.remove()
    (a,) = features
    assert a.shape[-2:] == (4, 4)
    source = z.gather(1, y[:, None])
    target = z.gather(1, ((y + 1) % 10)[:, None])
    result = []
    for j, score in enumerate((source, source - target)):
        (g,) = torch.autograd.grad(score.sum(), a, retain_graph=(j == 0))
        heat = (g.mean((2, 3), keepdim=True) * a.detach()).sum(1, keepdim=True).relu()
        heat = F.interpolate(heat, (32, 32), mode="bilinear", align_corners=False)
        result.append(heat / heat.amax((2, 3), keepdim=True).clamp_min(1e-12))
    return result


def binary(scores, k):
    """Return a binary mask of shape (N, 1, H, W) with k selected pixels per image."""
    flat = scores.flatten(1)
    return torch.zeros_like(flat).scatter_(1, flat.topk(k, 1).indices, 1).view_as(scores)


def attack(model, x, y, targeted, k, start, initial, learn):
    """Optimize the RGB perturbation and optionally the mask scores. Return success flags and binary masks."""
    scores = start.clone()
    delta = initial.clone()
    label = (y + 1) % 10 if targeted else y
    for _ in range(STEPS):
        scores.requires_grad_(learn)
        delta.requires_grad_()
        hard = binary(scores, k)
        gate = hard + (scores - scores.detach()) if learn else hard
        adv = (x + gate * delta).clamp(0, 1)
        objective = F.cross_entropy(model(adv), label, reduction="sum") * (
            -1 if targeted else 1
        )
        grads = torch.autograd.grad(objective, (delta, scores) if learn else (delta,))
        delta = (delta.detach() + 0.25 * EPS * grads[0].sign()).clamp(-EPS, EPS)
        if learn:
            g = grads[1]
            scores = scores.detach() + 0.15 * g / g.square().mean(
                (2, 3), keepdim=True
            ).sqrt().clamp_min(1e-12)
    mask = binary(scores.detach(), k)
    adv = (x + mask * delta).clamp(0, 1)
    assert ((mask == 0) | (mask == 1)).all() and (mask.sum((1, 2, 3)) == k).all()
    assert (adv - x).abs().max() <= EPS + 1e-6 and ((adv != x).any(1).sum((1, 2)) <= k).all()
    pred = model(adv).argmax(1)
    return (pred == label if targeted else pred != y), mask


def evaluate(model, out, repo):
    """Evaluate all 16 conditions on the same correctly classified test images."""
    model.eval().requires_grad_(False)
    rows, examples = [], []
    seen = 0
    key_id = hashlib.sha256((out / "clean.pt").read_bytes()).hexdigest()
    state = recover(out, "evaluation")
    if state and state["model_id"] == key_id:
        seen, rows, examples = state["seen"], state["rows"], state["examples"]
        torch.cuda.set_rng_state(state["gpu"])
    start = seen
    log(out, f"Evaluation: {seen}/10000 images complete, 16 conditions per eligible image")
    data = loader(False)
    clock = time.monotonic()
    bar = tqdm(total=10000, initial=seen, desc="Evaluating all 16 conditions", unit="img")
    for idx, (X, Y) in enumerate(data):
        if idx * 64 < start:
            continue
        X, Y = X.to(DEVICE), Y.to(DEVICE)
        ok = model(X).argmax(1) == Y
        ids = ok.nonzero().flatten().tolist()
        x, y = X[ok], Y[ok]
        batch = [dict(index=seen + i, y=int(Y[i])) for i in ids]
        seen += len(Y)
        if not batch:
            continue
        n = min(5 - len(examples), len(batch))
        pictures = {"image": x[:n].cpu()}
        random = torch.rand_like(x[:, :1])
        initial = torch.empty_like(x).uniform_(-EPS, EPS)
        for mode, heat in zip("UT", maps(model, x, y)):
            pictures[mode] = heat[:n].cpu()
            # Random tie-breaking prevents flat Grad-CAM regions from favoring low pixel indices.
            order = random.flatten(1).argsort(1)
            rank = heat.flatten(1).gather(1, order).argsort(dim=1, stable=True)
            cam = order.gather(1, rank).argsort(1).view_as(heat).float() / 1023
            rnd = order.argsort(1).view_as(heat).float() / 1023
            for k in (256, 512):
                for name, s in [("R", rnd), ("C", cam), ("LR", rnd), ("LC", cam)]:
                    key = mode + str(k) + name
                    hit, m = attack(
                        model, x, y, mode == "T", k, s, initial, name.startswith("L")
                    )
                    pictures[key] = m[:n].cpu()
                    for row, h in zip(batch, hit.tolist()):
                        row[key] = int(h)
        examples.extend(
            [
                {
                    **{key: v[i].clone() for key, v in pictures.items()},
                    "index": batch[i]["index"],
                    "y": batch[i]["y"],
                }
                for i in range(n)
            ]
        )
        rows.extend(batch)
        bar.update(len(Y))
        if (idx + 1) % 5 == 0 or seen == 10000:
            save(
                dict(
                    model_id=key_id,
                    seen=seen,
                    rows=rows,
                    examples=examples,
                    gpu=torch.cuda.get_rng_state(),
                ),
                out / f"evaluation-{((idx + 1) // 5) % 2}.pt",
            )
            eta = (time.monotonic() - clock) * (10000 - seen) / (seen - start)
            log(
                out,
                f"Evaluation {seen}/10000 | clean accuracy {100 * len(rows) / seen:.2f}% | ETA {duration(eta)}",
            )
    bar.close()
    examples = [
        {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in ex.items()} for ex in examples
    ]
    assert seen == 10000 and len(examples) == 5
    with (out / "outcomes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    build(out, rows, examples, repo)


def run(folder):
    """Run the CIFAR-10 experiment and archive its metrics, figures and report."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime before running this notebook.")
    torch.manual_seed(0)
    net = Classifier().cuda()
    path = folder / "clean.pt"
    log(folder, "GPU self-test started")
    net.eval().requires_grad_(False)
    x = torch.rand(2, 3, 32, 32, device=DEVICE)
    y = net(x).argmax(1)
    for j, h in enumerate(maps(net, x, y)):
        for k in (256, 512):
            for learn in (False, True):
                attack(net, x, y, j, k, h, torch.empty_like(x).uniform_(-EPS, EPS), learn)
    net.requires_grad_(True)
    log(folder, "Self-test passed. Loading CIFAR-10 or restoring model.")
    if not path.exists():
        train_clean(net, path)
    restore(net, path)
    torch.manual_seed(0)
    evaluate(net, folder, REPO)
    names = [
        "report.pdf",
        "asr.csv",
        "outcomes.csv",
        "figure1.png",
        "figure2.png",
        "progress.log",
    ]
    if (folder / "training.csv").exists():
        names.append("training.csv")
    assert len(list(csv.DictReader((folder / "asr.csv").read_text().splitlines()))) == 16
    assert (folder / "report.pdf").read_bytes().startswith(b"%PDF")
    with zipfile.ZipFile(folder / "results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(folder / name, name)
    with zipfile.ZipFile(folder / "results.zip") as archive:
        assert archive.testzip() is None
    log(folder, "Finished. Results saved in " + str(folder))
    print((folder / "asr.csv").read_text())


if __name__ == "__main__":
    run("EE48012_run_v2")
