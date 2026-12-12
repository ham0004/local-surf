"""Upgrades U4 and U5: the final choice of at most four frames. SKELETON.

`fused_pick` is training-free (system S6, S7). `ListwiseScorer` is the small model trained on lecture data
(system S8); it is kept only if it beats the fused picker on dev2 (docs/v4/DIRECTION.md, task A4 rule).
"""

from __future__ import annotations

import numpy as np

HIDDEN = 64
SEEDS = (0, 1, 2)
REPEAT_WEIGHT = 0.5      # label weight of a valid repeat of the source slide; the source segment itself has 1.0


def greedy_distinct(score: np.ndarray, identity: np.ndarray, k: int = 4) -> list[int]:
    """Indices of up to k candidates, best score first, at most one per slide identity (identity -1 = unknown:
    treated as its own identity). If fewer than k identities exist, return fewer; never repeat an identity."""
    order = sorted(range(len(score)), key=lambda i: (-float(score[i]), i))
    out, seen = [], set()
    for i in order:
        key = int(identity[i]) if int(identity[i]) >= 0 else ("u", i)
        if key in seen:
            continue
        seen.add(key)
        out.append(i)
        if len(out) == k:
            break
    return out


def fused_score(visual: np.ndarray, speech: np.ndarray, ocr: np.ndarray, w: tuple[float, float, float]) -> np.ndarray:
    """w[0] * z(visual) + w[1] * z(speech) + w[2] * z(ocr), z within the pool (statedocs.z).
    visual: the option-aware picture-text similarity ("opt_max"); speech: "speech_z"; ocr: "ocr_opt_max"."""
    from .statedocs import z  # noqa: PLC0415

    return w[0] * z(visual) + w[1] * z(speech) + w[2] * z(ocr)


def fused_pick(features: np.ndarray, names: list[str], identity: np.ndarray, times: np.ndarray,
               rep_times: np.ndarray, w: tuple[float, float, float], frame_in_state: str = "rep", k: int = 4) -> list[float]:
    """S6/S7 picker: fused_score, greedy_distinct, then return the times to show: the candidate's own time
    (frame_in_state="own") or its state's representative time ("rep")."""
    col = {n: i for i, n in enumerate(names)}
    sc = fused_score(features[:, col["opt_max"]], features[:, col["speech_z"]], features[:, col["ocr_opt_max"]], w)
    idx = greedy_distinct(sc, identity, k)
    return [float(rep_times[i] if frame_in_state == "rep" else times[i]) for i in idx]


class ListwiseScorer:
    """S8. An MLP (features -> hidden -> hidden -> 1, GELU) scoring each candidate; several seeds are averaged.

    Training (CPU is enough): one pool = one list. Loss per pool:
        -log( sum_i weight_i * softmax(score)_i )   over candidates with weight_i > 0
    (listwise multiple-instance, as Head A in v3). Pools without a positive candidate are skipped and counted.
    Features are standardised with the training mean and standard deviation, stored in the model.
    Early stopping on an inner validation split of 15% of the training LECTURES (not questions), by the share of
    inner-validation pools whose top-scored candidate is positive.
    """

    def __init__(self, n_features: int, hidden: int = HIDDEN) -> None:
        self.n_features, self.hidden = n_features, hidden
        self.nets: list = []
        self.mu = np.zeros(n_features, np.float32)
        self.sd = np.ones(n_features, np.float32)

    def _net(self, seed: int):
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
        return torch.nn.Sequential(torch.nn.Linear(self.n_features, self.hidden), torch.nn.GELU(),
                                   torch.nn.Linear(self.hidden, self.hidden), torch.nn.GELU(), torch.nn.Linear(self.hidden, 1))

    def fit(self, pools: list[np.ndarray], weights: list[np.ndarray], lectures: list[str], seed: int,
            epochs: int = 60, lr: float = 1e-3) -> dict:
        """Train one seed and append it; return the history (loss, inner-validation top-1 per epoch, chosen epoch)."""
        import hashlib  # noqa: PLC0415

        import torch  # noqa: PLC0415

        keep = [k for k, w in enumerate(weights) if len(w) and float(np.max(w)) > 0]
        skipped = len(pools) - len(keep)
        allx = np.concatenate([pools[k] for k in keep])
        self.mu, self.sd = allx.mean(0).astype(np.float32), (allx.std(0) + 1e-6).astype(np.float32)
        inner = {k for k in keep if int(hashlib.sha256(f"v4-inner:{lectures[k]}".encode()).hexdigest(), 16) % 100 < 15}
        tr = [k for k in keep if k not in inner]
        X = [torch.tensor((pools[k] - self.mu) / self.sd) for k in range(len(pools))]
        W = [torch.tensor(np.asarray(weights[k], np.float32)) for k in range(len(pools))]
        net = self._net(seed)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        rng = np.random.default_rng(seed)
        best, best_state, hist = -1.0, None, []
        for ep in range(epochs):
            net.train()
            tot = 0.0
            for k in rng.permutation(tr):
                s = net(X[k])[:, 0]
                p = torch.softmax(s, 0)
                loss = -torch.log((p * W[k]).sum() / W[k].max() + 1e-9)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss)
            net.eval()
            with torch.no_grad():
                acc = float(np.mean([float(W[k][int(torch.argmax(net(X[k])[:, 0]))] > 0) for k in inner])) if inner else 0.0
            hist.append({"epoch": ep, "loss": tot / max(len(tr), 1), "inner_top1": acc})
            if acc > best:
                best, best_state = acc, {n: v.clone() for n, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        self.nets.append(net)
        return {"seed": seed, "skipped_pools": skipped, "inner_pools": len(inner), "train_pools": len(tr),
                "best_inner_top1": best, "best_epoch": int(np.argmax([h["inner_top1"] for h in hist])), "history": hist}

    def score(self, features: np.ndarray) -> np.ndarray:
        import torch  # noqa: PLC0415

        x = torch.tensor((np.asarray(features, np.float32) - self.mu) / self.sd)
        with torch.no_grad():
            return np.mean([n(x)[:, 0].numpy() for n in self.nets], axis=0)

    def save(self, path: str) -> None:
        import torch  # noqa: PLC0415

        Path_ = __import__("pathlib").Path
        Path_(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"n_features": self.n_features, "hidden": self.hidden, "mu": self.mu, "sd": self.sd,
                    "states": [n.state_dict() for n in self.nets]}, path)

    @classmethod
    def load(cls, path: str) -> "ListwiseScorer":
        import torch  # noqa: PLC0415

        ck = torch.load(path, weights_only=False)
        m = cls(ck["n_features"], ck["hidden"])
        m.mu, m.sd = ck["mu"], ck["sd"]
        for st in ck["states"]:
            n = m._net(0)
            n.load_state_dict(st)
            n.eval()
            m.nets.append(n)
        return m


def labels_for(times: np.ndarray, source_spans: list[tuple[float, float]], repeat_spans: list[tuple[float, float]]) -> np.ndarray:
    """Per-candidate label weight: 1.0 inside the source segment's own visible span, REPEAT_WEIGHT inside a valid
    repeat's span, else 0. Uses the 1 s tolerance of metrics.interval_hit."""
    from .metrics import interval_hit  # noqa: PLC0415

    return np.array([1.0 if interval_hit([t], source_spans) else REPEAT_WEIGHT if interval_hit([t], repeat_spans) else 0.0
                     for t in np.asarray(times, float)], dtype=np.float32)


def crossfit_folds(lectures: list[str], n: int = 4) -> dict[str, int]:
    """Lecture -> fold by sha256 of the lecture id. Training pools for fold f must be built with a Head A that
    did not see fold f's lectures (as the v3 pool `hybrid_ahead_cf`)."""
    import hashlib  # noqa: PLC0415

    return {x: int(hashlib.sha256(f"v4-fold:{x}".encode()).hexdigest(), 16) % n for x in set(lectures)}
