"""Train the overtone/singer classifier from feature files made of CSD singers (CC BY 4.0).

usage: python tools/train_verifier.py out.json test.pkl train1.pkl [train2.pkl ...]
Each pickle holds (features [n, d], fraction of the contour that matches a real f0 [n], length [n]).
"""
import json
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from splitanything.pitch import FEATURES  # noqa: E402

out, test, *train = sys.argv[1:]
d = [pickle.load(open(p, "rb")) for p in train]
X, Y, W = (np.concatenate([a[i] for a in d]) for i in range(3))
Xt, Yt, Wt = pickle.load(open(test, "rb"))
mean, std = X.mean(0), X.std(0) + 1e-3
T = lambda a: torch.tensor(a, dtype=torch.float32)
norm = lambda a: T(np.clip((a - mean) / std, -6, 6))
x, y, w = norm(X), T((Y > 0.5).astype(float)), T(np.sqrt(W) / np.sqrt(W).mean())
xt, yt = norm(Xt), Yt > 0.5
members, preds = [], []
for seed in range(6):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(len(FEATURES), 32), torch.nn.Tanh(), torch.nn.Linear(32, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=3e-2)
    n = 500
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n)
    for _ in range(n):
        noisy = x + 0.08 * torch.randn_like(x)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(noisy)[:, 0], y * 0.96 + 0.02, reduction="none") * w).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        preds.append(torch.sigmoid(net(xt)[:, 0]).numpy())
    a, b, c = net[0], net[2], net[4]
    members.append({"w1": a.weight.T, "b1": a.bias, "w2": b.weight.T, "b2": b.bias, "w3": c.weight.T, "b3": c.bias})
p = np.mean(preds, 0)
rep = lambda q: "precision %.3f recall %.3f" % ((Wt * (q & yt)).sum() / (Wt * q).sum(), (Wt * (q & yt)).sum() / (Wt * yt).sum())
print("train contours", len(X), "real", (Y > .5).mean().round(2), "| test", len(Xt), "unfiltered:", rep(np.ones(len(yt), bool)))
for thr in (.3, .4, .5, .6, .7):
    print(thr, rep(p > thr))
ip = FEATURES.index("par")
m = Xt[:, ip] > 0.4
print("test contours above a possible parent:", int(m.sum()), "real", yt[m].mean().round(2), "accuracy", ((p > .5) == yt)[m].mean().round(3))
r = lambda t: np.round(t.detach().numpy(), 4).tolist()
json.dump({"features": list(FEATURES), "mean": np.round(mean, 5).tolist(), "std": np.round(std, 5).tolist(),
           "members": [{k: r(v) for k, v in q.items()} for q in members]}, open(out, "w"))
