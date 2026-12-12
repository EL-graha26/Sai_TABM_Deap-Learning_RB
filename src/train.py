"""Training & evaluasi TabM sesuai protokol paper (Appendix D.2 dan D.3).

Protokol yang diikuti:
  - AdamW, tanpa LR scheduler, gradient clipping global 1.0, tanpa augmentasi
  - loss = rata-rata loss k submodel (tiap submodel dilatih pada targetnya sendiri)
  - early stopping pada skor validasi ENSEMBLE (bukan per submodel), patience = 16
  - prediksi = rata-rata k submodel (probabilitas untuk klasifikasi, nilai untuk regresi)
  - regresi: target distandardisasi saat training, RMSE dilaporkan pada skala asli
  - metrik: akurasi (klasifikasi), RMSE (regresi); skor akhir = mean +- std atas seed

Antarmuka data (dipasangkan dengan data.py kalian):
  data = {"train": (X, y), "val": (X, y), "test": (X, y)}
  X: torch.float32 (N, d) hasil preprocessing; y: float32 (regresi/binary) atau long (multiclass)
  task: "regression" | "binary" | "multiclass"
"""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .models import TabM, count_parameters
except ImportError:  # dijalankan sebagai skrip biasa
    from models import TabM, count_parameters

DEFAULT_CFG = dict(
    arch_type="tabm", k=32, n_blocks=3, d_block=512, dropout=0.1,
    lr=2e-3, weight_decay=3e-4, batch_size=256,
    patience=16, max_epochs=1000,
    share_batches=False,  # False = baris "TabM" di paper (batch beda per submodel); True = varian TabM♠, lebih cepat
)  # GANTI dengan hyperparameter per-dataset dari file TOML repo resmi


def _loss(pred, y, task):
    """pred: (B, k, d_out), y: (B, k). Rata-rata atas B dan k = rata-rata k loss individual."""
    if task == "regression":
        return F.mse_loss(pred.squeeze(-1), y)
    if task == "binary":
        return F.binary_cross_entropy_with_logits(pred.squeeze(-1), y)
    return F.cross_entropy(pred.flatten(0, 1), y.flatten())


@torch.no_grad()
def predict(model, X, task, average=True, batch_size=4096):
    """average=True -> prediksi ensemble (N, ...); average=False -> per submodel (N, k, ...)."""
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        p = model(X[i:i + batch_size])  # (b, k, d_out)
        if task == "regression":
            p = p.squeeze(-1)
        elif task == "binary":
            p = torch.sigmoid(p.squeeze(-1))
        else:
            p = p.softmax(-1)
        outs.append(p.mean(1) if average else p)
    return torch.cat(outs)


def _metric(pred, y, task, y_std=1.0):
    """RMSE (skala asli) untuk regresi, akurasi untuk klasifikasi."""
    if task == "regression":
        return ((pred - y) ** 2).mean().sqrt().item() * y_std
    if task == "binary":
        return ((pred > 0.5).long() == y.long()).float().mean().item()
    return (pred.argmax(-1) == y).float().mean().item()


def _higher_is_better(task):
    return task != "regression"


def train_one_run(data, task, n_classes=None, cfg=None, seed=0, device=None, verbose=False):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    (Xtr, ytr), (Xva, yva), (Xte, yte) = [[t.to(device) for t in data[s]] for s in ("train", "val", "test")]

    y_std = 1.0
    if task == "regression":  # standardisasi target dari statistik train
        mu, y_std = ytr.mean(), ytr.std().item()
        ytr, yva, yte = (ytr - mu) / y_std, (yva - mu) / y_std, (yte - mu) / y_std

    d_out = n_classes if task == "multiclass" else 1
    model = TabM(Xtr.shape[1], d_out, k=cfg["k"], n_blocks=cfg["n_blocks"], d_block=cfg["d_block"],
                 dropout=cfg["dropout"], arch_type=cfg["arch_type"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    k, n, bs = model.k, len(Xtr), cfg["batch_size"]
    sign = 1.0 if _higher_is_better(task) else -1.0  # agar "lebih besar = lebih baik"
    best_score, best_state, best_epoch, bad = -float("inf"), None, -1, 0
    t0 = time.time()

    for epoch in range(cfg["max_epochs"]):
        model.train()
        if cfg["share_batches"] or k == 1:
            batches = torch.randperm(n, device=device).split(bs)  # tiap elemen (b,)
        else:  # tiap submodel punya urutan data sendiri: kolom ke-j = permutasi ke-j
            batches = torch.rand(n, k, device=device).argsort(dim=0).split(bs)  # tiap elemen (b, k)
        for idx in batches:
            xb, yb = Xtr[idx], ytr[idx]  # (b,d),(b,)  atau  (b,k,d),(b,k)
            if yb.ndim == 1:
                yb = yb[:, None].expand(-1, k)
            loss = _loss(model(xb), yb, task)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        val = _metric(predict(model, Xva, task), yva, task, y_std)  # skor ENSEMBLE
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
    # analisis Sec 5.1: kualitas rata-rata submodel individual vs ensemble
    members = predict(model, Xte, task, average=False)
    indiv = float(np.mean([_metric(members[:, j], yte, task, y_std) for j in range(k)]))
    return dict(val=val, test=test, test_individual_mean=indiv, best_epoch=best_epoch,
                epochs_run=epoch + 1, seconds=time.time() - t0, n_params=count_parameters(model))


def run_seeds(data, task, n_classes=None, cfg=None, seeds=range(15), device=None):
    """Latih ulang dari nol dengan beberapa seed; laporkan mean +- std metrik test (cara paper)."""
    runs = [train_one_run(data, task, n_classes, cfg, seed=s, device=device) for s in seeds]
    tests = np.array([r["test"] for r in runs])
    return dict(test_mean=tests.mean(), test_std=tests.std(),
                individual_mean=float(np.mean([r["test_individual_mean"] for r in runs])),
                seconds=sum(r["seconds"] for r in runs), runs=runs)


if __name__ == "__main__":
    # Uji cepat dengan data sintetis -- hanya untuk memastikan seluruh pipeline berjalan.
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
    # Uji batch berbeda per submodel
    cfg = dict(arch_type="tabm", k=8, d_block=128, n_blocks=2, max_epochs=10, share_batches=False)
    print("non-shared batches:", round(train_one_run(tasks["binary"][0], "binary", None, cfg, device="cpu")["test"], 4))
