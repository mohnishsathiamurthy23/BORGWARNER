"""Side-view and top-view CNN branches for bush/plate link inspection.

Each branch takes one grayscale ROI crop (native resolution, values 0..1) and predicts
measurements as deviation from nominal (0 = perfect), plus an uncertainty per value.
Dataset loaders must yield (x, y): x [B,1,H,W], y [B,n_targets] in mm / degrees.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- targets (deviation from nominal) and normalisation scales (placeholders) ----
SIDE_TARGETS = ["gap_mm", "ext_tl_mm", "ext_tr_mm", "ext_bl_mm", "ext_br_mm", "tilt_deg"]
TOP_TARGETS = ["pitch_mm", "conc_l_mm", "conc_r_mm", "skew_deg"]
SIDE_SCALE = torch.tensor([0.10, 0.20, 0.20, 0.20, 0.20, 1.0])
TOP_SCALE = torch.tensor([0.05, 0.05, 0.05, 1.0])


class Res(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Identity() if cin == cout and stride == 1 else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + self.skip(x))


def add_coords(x):
    """CoordConv: append x/y position channels so the net can localise edges."""
    b, _, h, w = x.shape
    ys = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1).expand(b, 1, h, w)
    xs = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w).expand(b, 1, h, w)
    return torch.cat([x, xs, ys], 1)


class Branch(nn.Module):
    """Stride-1 stem (keeps full resolution for sub-pixel cues), 4 stride-2 residual stages,
    spatial pooling that keeps coarse position (no global average), then mean + log-variance heads."""

    def __init__(self, targets, scale, widths=(24, 32, 64, 96, 128), pool=(4, 6), feat_dim=256):
        super().__init__()
        self.targets = targets
        self.register_buffer("scale", scale.clone())
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        layers, c = [], widths[0]
        for w in widths[1:]:
            layers += [Res(c, w, 2), Res(w, w, 1)]
            c = w
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(pool)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(c * pool[0] * pool[1], feat_dim),
                                nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.mu = nn.Linear(feat_dim, len(targets))
        self.logvar = nn.Linear(feat_dim, len(targets))

    def forward(self, x):
        f = self.fc(self.pool(self.body(self.stem(add_coords(x)))))
        # "feat" is what the later fusion model will concatenate across the two views
        return {"mu": self.mu(f), "logvar": self.logvar(f).clamp(-6, 4), "feat": f}

    @torch.no_grad()
    def predict(self, x):
        """Returns (value, std) in real units (mm / degrees)."""
        o = self.forward(x)
        return o["mu"] * self.scale, (0.5 * o["logvar"]).exp() * self.scale


def SideNet():
    return Branch(SIDE_TARGETS, SIDE_SCALE)


def TopNet():
    return Branch(TOP_TARGETS, TOP_SCALE)


def nll_huber(out, y_norm, delta=1.0):
    """Heteroscedastic loss: Huber error weighted by predicted precision + log-variance penalty."""
    err = F.huber_loss(out["mu"], y_norm, delta=delta, reduction="none")
    return (torch.exp(-out["logvar"]) * err + 0.5 * out["logvar"]).mean()


def photometric(x):
    """Brightness, contrast and noise only. No scaling or rotation: they change what a pixel means in mm."""
    b = x.shape[0]
    g = 1 + 0.15 * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1)
    o = 0.05 * (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1)
    return (x * g + o + 0.01 * torch.randn_like(x)).clamp(0, 1)


def train_epoch(model, loader, opt, device):
    model.train()
    tot, n = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True) / model.scale
        loss = nll_huber(model(photometric(x)), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        tot += loss.item() * len(x)
        n += len(x)
    return tot / n


@torch.no_grad()
def evaluate(model, loader, device):
    """Mean absolute error per target, in mm / degrees."""
    model.eval()
    err, n = 0, 0
    for x, y in loader:
        mu, _ = model.predict(x.to(device, non_blocking=True))
        err = err + (mu - y.to(device, non_blocking=True)).abs().sum(0)
        n += len(x)
    return dict(zip(model.targets, (err / n).cpu().tolist()))


if __name__ == "__main__":
    # Smoke test: shapes, parameter count, and overfitting one random batch.
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for name, make, shape in [("side", SideNet, (1, 384, 512)), ("top", TopNet, (1, 256, 384))]:
        m = make().to(dev)
        x = torch.rand(4, *shape, device=dev)
        y = torch.randn(4, len(m.targets), device=dev) * m.scale
        opt = torch.optim.AdamW(m.parameters(), 1e-3)
        print(name, "params(M):", round(sum(p.numel() for p in m.parameters()) / 1e6, 2),
              "out:", tuple(m.predict(x)[0].shape))
        for _ in range(30):
            loss = nll_huber(m(x), y / m.scale)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(name, "final overfit loss:", round(loss.item(), 4))