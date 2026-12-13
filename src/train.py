"""Tujuan: Menjalankan training, validasi, early stopping, dan evaluasi model untuk satu seed.

Fungsi utama:
- Mengoptimalkan rata-rata loss k submodel dengan optimizer `AdamW` dan gradient clipping `1.0`.
- Mendukung batch independen per submodel (`share_batches=False`) maupun bersama (`True`).
- Menerapkan early stopping pada skor validasi ensemble (`patience=16`), mengembalikan
  metrik test ensemble, rata-rata metrik submodel individu, durasi, dan jumlah parameter.
"""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .models import TabM, count_parameters
except ImportError:  # dukung pemanggilan langsung dari folder src
    from models import TabM, count_parameters

DEFAULT_CFG = dict(
    arch_type="tabm", k=32, n_blocks=3, d_block=512, dropout=0.1,
    lr=2e-3, weight_decay=3e-4, batch_size=256,
    patience=16, max_epochs=1000,
    share_batches=False,  # true memakai urutan batch yang sama untuk semua submodel
)


def _loss(pred, y, task):
    """hitung rata-rata loss untuk batch dan seluruh submodel."""
    if task == "regression":
        return F.mse_loss(pred.squeeze(-1), y)
    if task == "binary":
        return F.binary_cross_entropy_with_logits(pred.squeeze(-1), y)
    return F.cross_entropy(pred.flatten(0, 1), y.flatten())


@torch.no_grad()
def predict(model, X, task, average=True, batch_size=4096):
    """hasilkan prediksi ensemble atau prediksi setiap submodel."""
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        p = model(X[i:i + batch_size])
        if task == "regression":
            p = p.squeeze(-1)
        elif task == "binary":
            p = torch.sigmoid(p.squeeze(-1))
        else:
            p = p.softmax(-1)
        outs.append(p.mean(1) if average else p)
    return torch.cat(outs)


def _metric(pred, y, task, y_std=1.0):
    """hitung rmse pada skala asli atau accuracy."""
    if task == "regression":
        return ((pred - y) ** 2).mean().sqrt().item() * y_std
    if task == "binary":
        return ((pred > 0.5).long() == y.long()).float().mean().item()
    return (pred.argmax(-1) == y).float().mean().item()


def _higher_is_better(task):
    return task != "regression"


def train_one_run(data, task, n_classes=None, cfg=None, seed=0, device=None, verbose=False):
    """latih satu model dan kembalikan skor, durasi, serta jumlah parameter."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    (Xtr, ytr), (Xva, yva), (Xte, yte) = [[t.to(device) for t in data[s]] for s in ("train", "val", "test")]

    y_std = 1.0
    if task == "regression":  # standardisasi target memakai statistik train
        mu, y_std = ytr.mean(), ytr.std().item()
        ytr, yva, yte = (ytr - mu) / y_std, (yva - mu) / y_std, (yte - mu) / y_std

    d_out = n_classes if task == "multiclass" else 1
    model = TabM(Xtr.shape[1], d_out, k=cfg["k"], n_blocks=cfg["n_blocks"], d_block=cfg["d_block"],
                 dropout=cfg["dropout"], arch_type=cfg["arch_type"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    k, n, bs = model.k, len(Xtr), cfg["batch_size"]
    sign = 1.0 if _higher_is_better(task) else -1.0  # samakan arah perbandingan skor
    best_score, best_state, best_epoch, bad = -float("inf"), None, -1, 0
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for epoch in range(cfg["max_epochs"]):
        model.train()
        if cfg["share_batches"] or k == 1:
            batches = torch.randperm(n, device=device).split(bs)
        else:  # setiap kolom memakai urutan data berbeda
            batches = torch.rand(n, k, device=device).argsort(dim=0).split(bs)
        for idx in batches:
            xb, yb = Xtr[idx], ytr[idx]
            if yb.ndim == 1:
                yb = yb[:, None].expand(-1, k)
            loss = _loss(model(xb), yb, task)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        val = _metric(predict(model, Xva, task), yva, task, y_std)
        if sign * val > best_score:
            best_score, best_epoch, bad = sign * val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and epoch % 10 == 0:
            print(f"epoch {epoch:3d}  loss {loss.item():.4f}  val {val:.4f}")
        if bad >= cfg["patience"]:
            break

    model.load_state_dict(best_state)
    test = _metric(predict(model, Xte, task), yte, task, y_std)
    val = sign * best_score
    # bandingkan rata-rata submodel dengan prediksi ensemble
    members = predict(model, Xte, task, average=False)
    indiv = float(np.mean([_metric(members[:, j], yte, task, y_std) for j in range(k)]))
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return dict(val=val, test=test, test_individual_mean=indiv, best_epoch=best_epoch,
                epochs_run=epoch + 1, seconds=time.perf_counter() - t0,
                n_params=count_parameters(model))


def run_seeds(data, task, n_classes=None, cfg=None, seeds=range(15), device=None):
    """latih ulang dengan beberapa seed dan rangkum skor test."""
    runs = [train_one_run(data, task, n_classes, cfg, seed=s, device=device) for s in seeds]
    tests = np.array([r["test"] for r in runs])
    return dict(test_mean=tests.mean(), test_std=tests.std(),
                individual_mean=float(np.mean([r["test_individual_mean"] for r in runs])),
                seconds=sum(r["seconds"] for r in runs), runs=runs)


if __name__ == "__main__":
    # uji singkat pada data sintetis
    g = torch.Generator().manual_seed(0)

    def split(X, y):
        return {"train": (X[:1200], y[:1200]), "val": (X[1200:1500], y[1200:1500]), "test": (X[1500:], y[1500:])}

    X = torch.randn(2000, 12, generator=g)
    w = torch.randn(12, generator=g)
    z = X @ w + 0.5 * torch.sin(X[:, 0] * 3) + 0.3 * torch.randn(2000, generator=g)
    tasks = {
        "regression": (split(X, z), None),
        "binary": (split(X, (z > 0).float()), None),
        "multiclass": (split(X, torch.bucketize(z, torch.quantile(z, torch.tensor([.33, .66]))).long()), 3),
    }
    for task, (d, nc) in tasks.items():
        for arch in ("mlp", "tabm"):
            cfg = dict(arch_type=arch, k=8, d_block=128, n_blocks=2, batch_size=128, max_epochs=60, lr=2e-3)
            r = train_one_run(d, task, nc, cfg, seed=0, device="cpu")
            print(f"{task:10s} {arch:5s} test={r['test']:.4f}  individual={r['test_individual_mean']:.4f}  "
                  f"best_epoch={r['best_epoch']}  {r['seconds']:.1f}s")
    # uji konfigurasi batch berbeda untuk tiap submodel
    cfg = dict(arch_type="tabm", k=8, d_block=128, n_blocks=2, max_epochs=10, share_batches=False)
    print("non-shared batches:", round(train_one_run(tasks["binary"][0], "binary", None, cfg, device="cpu")["test"], 4))
