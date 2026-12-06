"""Step 3 — train the autoencoder whose latent code is the TAE vector.

The reference paper's TAE is a *separate, unsupervised* image encoder
(TorchXRayVision autoencoder), deliberately independent of the classifier, so
that "image-space drift" and "output-space drift" are not the same measurement.
We cannot download those weights here, so we train the same kind of object
locally on the train split: a convolutional autoencoder, label-free, and its
bottleneck (256-d) becomes the TAE vector.

Run:  python 03_train_autoencoder.py [--epochs 8]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "models")
CROP = 128
LATENT = 256


class Encoder(nn.Module):
    def __init__(self, latent=LATENT):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True),      # 64
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),     # 32
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),   # 16
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(True),  # 8
        )
        self.fc = nn.Linear(256 * 8 * 8, latent)

    def forward(self, x):
        return self.fc(self.body(x).flatten(1))


class Decoder(nn.Module):
    def __init__(self, latent=LATENT):
        super().__init__()
        self.fc = nn.Linear(latent, 256 * 8 * 8)
        self.body = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, z):
        return self.body(self.fc(z).view(-1, 256, 8, 8))


class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    torch.set_num_threads(16)
    os.makedirs(OUT, exist_ok=True)
    X = np.load(os.path.join(CACHE, "train.npy"))
    n = len(X)
    print("train", X.shape)

    model = AutoEncoder()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.MSELoss()

    log = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            if len(idx) < 8:
                continue
            crops = np.stack([X[j, 16:16 + CROP, 16:16 + CROP] for j in idx])
            xb = torch.from_numpy(crops).float().unsqueeze(1) / 255.0
            recon, _ = model(xb)
            loss = lossf(recon, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        sched.step()
        print("epoch %d  recon-MSE %.5f  (%.0fs)" % (ep, tot / n, time.time() - t0), flush=True)
        log.append({"epoch": ep, "mse": tot / n})
        torch.save({"model": model.state_dict(), "latent": LATENT, "size": CROP},
                   os.path.join(OUT, "autoencoder.pt"))

    with open(os.path.join(OUT, "autoencoder_log.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)
    print("saved", os.path.join(OUT, "autoencoder.pt"))


if __name__ == "__main__":
    main()
