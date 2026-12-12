"""TabM (Gorishniy et al., ICLR 2025) -- reimplementasi dari nol di PyTorch.

Peta paper -> kode (ringkas, lengkapnya isi di PAPER_TO_CODE.md):
  Sec 3.2  BatchEnsemble   l_i(x) = s_i * (W (r_i * x)) + b_i   -> LinearBatchEnsemble
  Sec 3.3  TabM_packed     k MLP independen                     -> LinearEnsemble di semua layer
  Sec 3.3  TabM_naive      BatchEnsemble, R/S acak +-1          -> arch_type="tabm-naive"
  Sec 3.3  TabM_mini       hanya adapter R pertama              -> arch_type="tabm-mini"
  Sec 3.3  TabM            BatchEnsemble + init deterministik   -> arch_type="tabm"
  Fig 1    head prediksi tidak di-share (k head terpisah)       -> LinearEnsemble (self.head)
Bentuk tensor di dalam model selalu (B, k, d): B = batch, k = jumlah submodel.
"""
import math

import torch
import torch.nn as nn

ARCH_TYPES = ("mlp", "tabm", "tabm-mini", "tabm-naive", "tabm-packed")


class ScaleEnsemble(nn.Module):
    """Adapter multiplikatif non-shared (R atau S), bentuk (k, d)."""

    def __init__(self, k: int, d: int, init: str):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k, d))
        if init == "ones":  # tidak berpengaruh saat awal training
            nn.init.ones_(self.weight)
        elif init == "random-signs":  # +-1 acak, sumber diversitas antar-submodel
            with torch.no_grad():
                self.weight.copy_(torch.randint(0, 2, (k, d)).float() * 2 - 1)
        elif init == "normal":
            nn.init.normal_(self.weight)
        else:
            raise ValueError(init)

    def forward(self, x):  # x: (B, k, d)
        return x * self.weight


class LinearEnsemble(nn.Module):
    """k layer linear yang sepenuhnya independen (tanpa weight sharing).

    Dipakai untuk (a) head prediksi TabM dan (b) semua layer pada TabM-packed.
    """

    def __init__(self, d_in: int, d_out: int, k: int):
        super().__init__()
        bound = d_in ** -0.5  # sama dengan inisialisasi default nn.Linear
        self.weight = nn.Parameter(torch.empty(k, d_in, d_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(k, d_out).uniform_(-bound, bound))

    def forward(self, x):  # (B, k, d_in) -> (B, k, d_out)
        return torch.einsum("bki,kio->bko", x, self.weight) + self.bias


class LinearBatchEnsemble(nn.Module):
    """Layer BatchEnsemble: W di-share, adapter R, S, B milik tiap submodel.

    forward: ((x * R) @ W) * S + B   (persamaan di Sec 3.2 paper)
    """

    def __init__(self, d_in: int, d_out: int, k: int, r_init: str, s_init: str):
        super().__init__()
        self.shared = nn.Linear(d_in, d_out, bias=False)  # W (shared)
        self.r = ScaleEnsemble(k, d_in, r_init)
        self.s = ScaleEnsemble(k, d_out, s_init)
        bound = d_in ** -0.5
        self.bias = nn.Parameter(torch.empty(k, d_out).uniform_(-bound, bound))  # B

    def forward(self, x):  # (B, k, d_in) -> (B, k, d_out)
        return self.s(self.shared(self.r(x))) + self.bias


class TabM(nn.Module):
    def __init__(self, d_in: int, d_out: int, k: int = 32, n_blocks: int = 3,
                 d_block: int = 512, dropout: float = 0.1, arch_type: str = "tabm"):
        super().__init__()
        if arch_type not in ARCH_TYPES:
            raise ValueError(f"arch_type harus salah satu dari {ARCH_TYPES}")
        if arch_type == "mlp":
            k = 1  # baseline MLP biasa = ensemble berukuran 1 tanpa adapter
        self.k, self.arch_type = k, arch_type

        blocks = []
        for i in range(n_blocks):
            d = d_in if i == 0 else d_block
            blocks.append(nn.Sequential(self._linear(i, d, d_block), nn.ReLU(), nn.Dropout(dropout)))
        self.blocks = nn.Sequential(*blocks)
        self.head = LinearEnsemble(d_block, d_out, k)  # k head terpisah

    def _linear(self, i: int, d_in: int, d_out: int) -> nn.Module:
        k, a = self.k, self.arch_type
        if a == "mlp":
            return nn.Linear(d_in, d_out)
        if a == "tabm-packed":
            return LinearEnsemble(d_in, d_out, k)
        if a == "tabm-naive":  # BatchEnsemble asli: semua R dan S acak +-1
            return LinearBatchEnsemble(d_in, d_out, k, "random-signs", "random-signs")
        if a == "tabm":  # hanya R pertama yang acak, sisanya 1 (Sec 3.3)
            return LinearBatchEnsemble(d_in, d_out, k, "random-signs" if i == 0 else "ones", "ones")
        if a == "tabm-mini":  # hanya adapter R pertama; selebihnya layer biasa
            lin = nn.Linear(d_in, d_out)
            if i == 0:
                return nn.Sequential(ScaleEnsemble(k, d_in, "random-signs"), lin)
            return lin
        raise AssertionError(a)

    def forward(self, x):
        """x: (B, d_in) atau (B, k, d_in) bila tiap submodel memakai batch berbeda.
        Mengembalikan logit/prediksi per submodel: (B, k, d_out)."""
        if x.ndim == 2:
            x = x[:, None, :].expand(-1, self.k, -1)
        return self.head(self.blocks(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # --- Uji 1: LinearBatchEnsemble harus sama dengan W_i = W * (s_i r_i^T) (Sec 3.2) ---
    torch.manual_seed(0)
    k, d_in, d_out, B = 4, 6, 5, 3
    lay = LinearBatchEnsemble(d_in, d_out, k, "random-signs", "random-signs")
    nn.init.normal_(lay.s.weight)  # buat s_i non-trivial agar uji bermakna
    x = torch.randn(B, k, d_in)
    y = lay(x)
    W = lay.shared.weight  # (d_out, d_in)
    for i in range(k):
        Wi = W * (lay.s.weight[i][:, None] * lay.r.weight[i][None, :])
        ref = x[:, i] @ Wi.T + lay.bias[i]
        assert torch.allclose(y[:, i], ref, atol=1e-5), f"member {i} berbeda"
    print("OK  BatchEnsemble == W_i = W * (s_i r_i^T)")

    # --- Uji 2: bentuk output & jumlah parameter tiap varian ---
    for a in ARCH_TYPES:
        m = TabM(d_in=20, d_out=3, k=32, n_blocks=3, d_block=256, arch_type=a)
        out = m(torch.randn(8, 20))
        assert out.shape == (8, m.k, 3)
        print(f"OK  {a:12s} out={tuple(out.shape)}  params={count_parameters(m):,}")

    # --- Uji 3: batch berbeda per submodel (B, k, d) ---
    m = TabM(20, 1, k=8, arch_type="tabm")
    assert m(torch.randn(5, 8, 20)).shape == (5, 8, 1)
    print("OK  input (B, k, d) diterima")
