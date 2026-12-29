"""Deep learning models M3-M6. Equations follow Section 7 of docs/research_plan.md.

Tensor layout: batch, year, channel, height, width.
  base     (B, 10, 9, H, W)  6 Landsat bands, NBR, distance to cleared land, cleared before (scaled)
  recovery (B, 10, 5, H, W)  d, u, n, r, e (d, u, n scaled; r and e already 0-1)

Zero must stay zero when d, u and n are scaled: divide by a constant, do not subtract a mean.
All models return logits (B, 1, H, W); apply a sigmoid to get probabilities.
Run this file to execute its self-test.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE, RECOVERY = 9, 5
D, U, N, R, E = range(5)


class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch, hidden, kernel=3):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(in_ch + hidden, 4 * hidden, kernel, padding=kernel // 2)
        nn.init.zeros_(self.gates.bias)
        with torch.no_grad():
            self.gates.bias[hidden:2 * hidden] = 1.0  # start by remembering

    def forward(self, x, state):
        h, c = state
        i, f, o, g = self.gates(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTM(nn.Module):
    """Stacked ConvLSTM returning the top hidden state for every year."""

    def __init__(self, in_ch, hidden, layers=2):
        super().__init__()
        self.cells = nn.ModuleList(
            ConvLSTMCell(in_ch if k == 0 else hidden, hidden) for k in range(layers))

    def forward(self, x):
        b, steps, _, h, w = x.shape
        states = [(x.new_zeros(b, c.hidden, h, w),) * 2 for c in self.cells]
        out = []
        for s in range(steps):
            y = x[:, s]
            for k, cell in enumerate(self.cells):
                states[k] = cell(y, states[k])
                y = states[k][0]
            out.append(y)
        return torch.stack(out, 1)


def head(in_ch, width=32):
    return nn.Sequential(nn.Conv2d(in_ch, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, 1, 1))


class ConvLSTMForecaster(nn.Module):
    """M3 (use_recovery=False) and M4 (use_recovery=True)."""

    def __init__(self, use_recovery, hidden):
        super().__init__()
        self.use_recovery = use_recovery
        self.encoder = ConvLSTM(BASE + (RECOVERY if use_recovery else 0), hidden)
        self.head = head(hidden)

    def forward(self, base, recovery):
        x = torch.cat([base, recovery], 2) if self.use_recovery else base
        return self.head(self.encoder(x)[:, -1])


class RecoveryMemory(nn.Module):
    """Memory written by disturbance and erased by recovery."""

    def __init__(self, hidden, mem, recovery_gate):
        super().__init__()
        self.recovery_gate = recovery_gate
        self.init = nn.Conv2d(4, mem, 3, padding=1)
        self.write = nn.Conv2d(4 + hidden, mem, 3, padding=1)
        self.content = nn.Conv2d(4 + hidden, mem, 3, padding=1)
        self.forget = nn.Conv2d(2 + hidden, mem, 3, padding=1)

    def gate(self, rec, h):
        g = torch.sigmoid(self.forget(torch.cat([rec[:, [D, U]], h], 1)))
        # M6: forgetting is scaled by observed recovery, so no recovery means no forgetting.
        # M5: ordinary learned forgetting that does not use recovery.
        return rec[:, [R]] * g if self.recovery_gate else g

    def forward(self, recovery, hidden):
        x = recovery[:, :, [D, U, N, R]]
        ever = (recovery[:, 0, [D]] > 0).float()  # severity > 0 is the same as N > 0
        m = ever * torch.tanh(self.init(x[:, 0]))
        for s in range(1, x.shape[1]):
            z = torch.cat([x[:, s], hidden[:, s]], 1)
            new = torch.sigmoid(self.write(z)) * torch.tanh(self.content(z))
            m = (1 - self.gate(recovery[:, s], hidden[:, s])) * m \
                + recovery[:, s, [E]] * new
        return m


class RADMemNet(nn.Module):
    """M6 (recovery_gate=True) and M5 (recovery_gate=False)."""

    def __init__(self, recovery_gate, hidden, mem=16):
        super().__init__()
        self.encoder = ConvLSTM(BASE, hidden)
        self.memory = RecoveryMemory(hidden, mem, recovery_gate)
        self.head = head(hidden + mem)

    def forward(self, base, recovery):
        h = self.encoder(base)
        return self.head(torch.cat([h[:, -1], self.memory(recovery, h)], 1))


def build(name):
    """Hidden sizes are chosen so that all four models have similar parameter counts."""
    return {
        "M3": lambda: ConvLSTMForecaster(False, hidden=35),
        "M4": lambda: ConvLSTMForecaster(True, hidden=34),
        "M5": lambda: RADMemNet(False, hidden=32),
        "M6": lambda: RADMemNet(True, hidden=32),
    }[name]()


def masked_loss(logits, target, forest, pos_weight):
    """Weighted binary cross-entropy + Dice, on forest pixels only."""
    forest = forest.float()
    bce = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none", pos_weight=torch.as_tensor(pos_weight, device=logits.device))
    bce = (bce * forest).sum() / forest.sum().clamp(min=1)
    p = torch.sigmoid(logits) * forest
    t = target * forest
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return bce + dice


def _self_test():
    torch.manual_seed(0)
    b, s, size = 2, 10, 64
    base = torch.randn(b, s, BASE, size, size)
    rec = torch.rand(b, s, RECOVERY, size, size)
    rec[:, :, E] = (rec[:, :, E] > .8).float()
    forest = torch.rand(b, 1, size, size) > .2
    target = (torch.rand(b, 1, size, size) > .97).float()
    for name in ("M3", "M4", "M5", "M6"):
        model = build(name)
        out = model(base, rec)
        assert out.shape == (b, 1, size, size)
        masked_loss(out, target, forest, 20.).backward()
        missing = [k for k, p in model.named_parameters() if p.grad is None]
        assert not missing, (name, missing)
        print(name, f"{sum(p.numel() for p in model.parameters()):,} parameters")

    mem = build("M6").memory
    h = torch.randn(1, 32, 8, 8)
    r0 = torch.rand(1, RECOVERY, 8, 8)

    def g(r):
        x = r0.clone()
        x[:, R] = r
        return mem.gate(x, h)

    assert (g(0.) == 0).all()                    # no recovery: nothing forgotten
    assert (g(.9) > g(.4)).all()                 # more recovery: more forgotten
    clean = torch.zeros(1, s, RECOVERY, 8, 8)    # never disturbed: memory stays empty
    assert (mem(clean, torch.randn(1, s, 32, 8, 8)) == 0).all()

    # Controlled sequence: one disturbance in year 3, then no further events
    def memory_size(recovery_after):
        q = torch.zeros(1, s, RECOVERY, 8, 8)
        q[:, 3:, D], q[:, 3:, U], q[:, 3, E] = .4, .2, 1.
        for year in range(4, s):
            q[:, year, R] = recovery_after(year)
        zero_h = torch.zeros(1, s, 32, 8, 8)
        return [mem(q[:, :k], zero_h[:, :k]).abs().mean().item() for k in range(1, s + 1)]

    none, full = memory_size(lambda y: 0.), memory_size(lambda y: min(1., (y - 3) / 4))
    assert max(none[:3]) == 0 and none[3] > 0            # empty before the event, written during it
    assert all(abs(v - none[3]) < 1e-7 for v in none[4:])  # kept exactly while there is no recovery
    assert all(a > b for a, b in zip(full[3:], full[4:]))  # fades step by step as the forest recovers
    print("Memory, no recovery :", [round(v, 3) for v in none])
    print("Memory, recovering  :", [round(v, 3) for v in full])
    print("All checks passed")


if __name__ == "__main__":
    _self_test()
