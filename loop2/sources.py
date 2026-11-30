"""Loop v2 source defenders (protocols/R0_DESIGN_V1.json loop_v2.sources).

Both are retrained from scratch every round on Train-normal + the CUMULATIVE bank and give a
continuous score (higher = attack); threshold = Calibration-normal 1% quantile (method 'higher').
  RFSource   the transfer RF settings (= C2)
  GRUSource  GRU(64) over the [50 x 12] keystroke block + MLP(32) over the 12 context features ->
             one logit; class-balanced BCE, 8 epochs, Adam 1e-3, batch 512, fixed seed.
"""
from __future__ import annotations

import numpy as np


class RFSource:
    name = "rf"

    def __init__(self, seed=20261107, n_jobs=8):
        self.seed, self.n_jobs = seed, n_jobs

    def fit(self, x_norm, x_att, x_cal):
        from transfer import runner as R
        from src.training_v9.scoring import quantile_threshold
        m = R.make_model("random_forest", self.seed, len(x_norm), len(x_att), self.n_jobs)
        x = np.concatenate([x_norm, x_att])
        y = np.r_[np.zeros(len(x_norm), int), np.ones(len(x_att), int)]
        R.fit_model(m, "random_forest", x, y)
        self.m, self.ai = m, list(m.classes_).index(1)
        self.thr = float(quantile_threshold(self.score(x_cal), target_fpr=0.01))
        return self

    def score(self, x):
        return self.m.predict_proba(x)[:, self.ai]


class GRUSource:
    name = "gru"

    def __init__(self, seed=20261107, device="cuda:0", epochs=8, batch=512, lr=1e-3):
        self.seed, self.device, self.epochs, self.batch, self.lr = seed, device, epochs, batch, lr

    def _net(self):
        import torch

        class Net(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.gru = torch.nn.GRU(12, 64, batch_first=True)
                s.ctx = torch.nn.Sequential(torch.nn.Linear(12, 32), torch.nn.ReLU())
                s.head = torch.nn.Sequential(torch.nn.Linear(64 + 32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))

            def forward(s, x):
                seq = x[:, :600].reshape(-1, 50, 12)
                _, h = s.gru(seq)
                return s.head(torch.cat([h[-1], s.ctx(x[:, 600:])], -1)).squeeze(-1)
        return Net()

    def fit(self, x_norm, x_att, x_cal):
        import torch
        from src.training_v9.scoring import quantile_threshold
        torch.manual_seed(self.seed)
        g = np.random.default_rng(self.seed)
        net = self._net().to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        x = torch.as_tensor(np.concatenate([x_norm, x_att]), dtype=torch.float32, device=self.device)
        y = torch.as_tensor(np.r_[np.zeros(len(x_norm)), np.ones(len(x_att))], dtype=torch.float32, device=self.device)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(len(x_norm) / max(1, len(x_att)), device=self.device))
        n = len(y)
        net.train()
        for _ in range(self.epochs):
            perm = torch.as_tensor(g.permutation(n), device=self.device)
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                loss = lossf(net(x[b]), y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        self.net = net
        self.thr = float(quantile_threshold(self.score(x_cal), target_fpr=0.01))
        return self

    def score(self, x):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(x), 8192):
                xb = torch.as_tensor(x[i:i + 8192], dtype=torch.float32, device=self.device)
                out.append(self.net(xb).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def make_source(name, device="cuda:0"):
    return RFSource() if name == "rf" else GRUSource(device=device)
