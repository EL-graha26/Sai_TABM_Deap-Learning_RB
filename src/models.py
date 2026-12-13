"""Tujuan: Mendefinisikan arsitektur baseline MLP dan varian TabM berbasis BatchEnsemble.

Fungsi utama:
- `ScaleEnsemble` & `LinearBatchEnsemble`: lapisan bobot bersama dengan adapter rank-1 per submodel.
- `LinearEnsemble`: lapisan linear independen untuk head prediksi dan varian `tabm-packed`.
- `TabM`: menyusun arsitektur `mlp`, `tabm`, `tabm-mini`, `tabm-naive`, dan `tabm-packed`.
"""
import math

import torch
import torch.nn as nn

ARCH_TYPES = ("mlp", "tabm", "tabm-mini", "tabm-naive", "tabm-packed")


class ScaleEnsemble(nn.Module):
    """adapter multiplikatif per submodel dengan bentuk (k, d)."""

    def __init__(self, k: int, d: int, init: str):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k, d))
        if init == "ones":  # memakai skala awal netral
            nn.init.ones_(self.weight)
        elif init == "random-signs":  # tanda acak memberi variasi antar-submodel
            with torch.no_grad():
                self.weight.copy_(torch.randint(0, 2, (k, d)).float() * 2 - 1)
        elif init == "normal":
            nn.init.normal_(self.weight)
        else:
            raise ValueError(init)

    def forward(self, x):  # x berbentuk (batch, submodel, fitur)
        return x * self.weight


class LinearEnsemble(nn.Module):
    """lapisan linear independen untuk setiap submodel.

    digunakan pada head prediksi dan varian tabm-packed.
    """

    def __init__(self, d_in: int, d_out: int, k: int):
        super().__init__()
        bound = d_in ** -0.5  # mengikuti inisialisasi bawaan nn.linear
        self.weight = nn.Parameter(torch.empty(k, d_in, d_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(k, d_out).uniform_(-bound, bound))

    def forward(self, x):  # ubah fitur tiap submodel ke dimensi keluaran
        return torch.einsum("bki,kio->bko", x, self.weight) + self.bias


class LinearBatchEnsemble(nn.Module):
    """lapisan batchensemble dengan bobot utama bersama dan adapter per submodel.

    rumus forward: ((x * r) @ w) * s + bias.
    """

    def __init__(self, d_in: int, d_out: int, k: int, r_init: str, s_init: str):
        super().__init__()
        self.shared = nn.Linear(d_in, d_out, bias=False)  # bobot utama bersama
        self.r = ScaleEnsemble(k, d_in, r_init)
        self.s = ScaleEnsemble(k, d_out, s_init)
        bound = d_in ** -0.5
        self.bias = nn.Parameter(torch.empty(k, d_out).uniform_(-bound, bound))

    def forward(self, x):  # proses fitur dengan bobot bersama dan adapter
        return self.s(self.shared(self.r(x))) + self.bias


class TabM(nn.Module):
    def __init__(self, d_in: int, d_out: int, k: int = 32, n_blocks: int = 3,
                 d_block: int = 512, dropout: float = 0.1, arch_type: str = "tabm"):
        super().__init__()
        if arch_type not in ARCH_TYPES:
            raise ValueError(f"arch_type harus salah satu dari {ARCH_TYPES}")
        if arch_type == "mlp":
            k = 1  # baseline mlp memakai satu submodel
        self.k, self.arch_type = k, arch_type

        blocks = []
        for i in range(n_blocks):
            d = d_in if i == 0 else d_block
            blocks.append(nn.Sequential(self._linear(i, d, d_block), nn.ReLU(), nn.Dropout(dropout)))
        self.blocks = nn.Sequential(*blocks)
        self.head = LinearEnsemble(d_block, d_out, k)  # setiap submodel punya head

    def _linear(self, i: int, d_in: int, d_out: int) -> nn.Module:
        k, a = self.k, self.arch_type
        if a == "mlp":
            return nn.Linear(d_in, d_out)
        if a == "tabm-packed":
            return LinearEnsemble(d_in, d_out, k)
        if a == "tabm-naive":  # semua adapter memakai inisialisasi tanda acak
            return LinearBatchEnsemble(d_in, d_out, k, "random-signs", "random-signs")
        if a == "tabm":  # hanya adapter r pada blok pertama yang acak
            return LinearBatchEnsemble(d_in, d_out, k, "random-signs" if i == 0 else "ones", "ones")
        if a == "tabm-mini":  # adapter hanya dipakai pada blok pertama
            lin = nn.Linear(d_in, d_out)
            if i == 0:
                return nn.Sequential(ScaleEnsemble(k, d_in, "random-signs"), lin)
            return lin
        raise AssertionError(a)

    def forward(self, x):
        """terima batch bersama atau batch berbeda untuk setiap submodel."""
        if x.ndim == 2:
            x = x[:, None, :].expand(-1, self.k, -1)
        return self.head(self.blocks(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # uji bahwa batchensemble setara dengan bobot efektif per submodel
    torch.manual_seed(0)
    k, d_in, d_out, B = 4, 6, 5, 3
    lay = LinearBatchEnsemble(d_in, d_out, k, "random-signs", "random-signs")
    nn.init.normal_(lay.s.weight)  # pastikan adapter s tidak bernilai trivial
    x = torch.randn(B, k, d_in)
    y = lay(x)
    W = lay.shared.weight
    for i in range(k):
        Wi = W * (lay.s.weight[i][:, None] * lay.r.weight[i][None, :])
        ref = x[:, i] @ Wi.T + lay.bias[i]
        assert torch.allclose(y[:, i], ref, atol=1e-5), f"member {i} berbeda"
    print("OK  BatchEnsemble == W_i = W * (s_i r_i^T)")

    # uji bentuk keluaran dan jumlah parameter setiap varian
    for a in ARCH_TYPES:
        m = TabM(d_in=20, d_out=3, k=32, n_blocks=3, d_block=256, arch_type=a)
        out = m(torch.randn(8, 20))
        assert out.shape == (8, m.k, 3)
        print(f"OK  {a:12s} out={tuple(out.shape)}  params={count_parameters(m):,}")

    # uji masukan dengan batch berbeda untuk tiap submodel
    m = TabM(20, 1, k=8, arch_type="tabm")
    assert m(torch.randn(5, 8, 20)).shape == (5, 8, 1)
    print("OK  input (B, k, d) diterima")
