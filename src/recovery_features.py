"""Yearly disturbance and recovery features for one pixel, using only past and current years.

Matches Section 5 of docs/research_plan.md. Run this file to execute its self-test.
"""
import numpy as np


def recovery_features(nbr, threshold):
    """nbr: yearly NBR values without gaps. Returns one dict (e, N, n, d, u, r) per year."""
    rows = []
    count, duration = 0, 0
    active = False
    pre = low = peak = None  # peak = highest NBR since the last low
    for t, value in enumerate(nbr):
        event = 0
        if active and value < low:  # ongoing disturbance reaches a new low
            low = peak = value
            duration += 1
            event = 1
        else:
            active = False
            if t >= 3:
                ref = float(np.median(nbr[t - 3:t]))
                if count:
                    ref = min(ref, peak)
                if ref - value > threshold:  # new disturbance starts
                    count += 1
                    active, pre, low, peak, duration, event = True, ref, value, value, 1, 1
            if count:
                peak = max(peak, value)
        d = pre - low if count else 0.0
        r = float(np.clip((value - low) / (pre - low), 0, 1)) if count else 0.0
        rows.append(dict(e=event, N=count, n=max(count - 1, 0), d=d, u=duration, r=r))
    return rows


def _self_test():
    cases = {  # name: (NBR series, expected number of disturbances)
        "undisturbed": ([.7, .71, .69, .7, .7, .71, .7, .7], 0),
        "two-year disturbance": ([.7, .7, .7, .4, .3, .45, .6, .7, .7], 1),
        "repeated disturbance": ([.7, .7, .7, .3, .5, .65, .68, .3, .4, .5], 2),
        "cleared, stays low": ([.7, .7, .7, .2, .21, .2, .19, .2], 1),
        "slow decline": ([.7, .7, .7, .6, .5, .4, .3, .35], 1),
        "early second drop counts as same": ([.7, .7, .7, .3, .4, .55, .3, .35], 1),
    }
    for name, (series, expected) in cases.items():
        assert recovery_features(series, .15)[-1]["N"] == expected, name
    rng = np.random.default_rng(0)
    for _ in range(5000):
        x = np.clip(.6 + np.cumsum(rng.normal(0, .12, 20)), -.2, .9)
        y = x.copy()
        cut = rng.integers(4, 19)
        y[cut + 1:] = rng.random(19 - cut)  # change only the future
        a, b = recovery_features(x, .15), recovery_features(y, .15)
        assert a[:cut + 1] == b[:cut + 1], "future data leaked"
        for f in a:
            assert 0 <= f["r"] <= 1
            assert (f["N"] == 0) == (f["d"] == 0) == (f["u"] == 0)
            assert not f["e"] or f["r"] == 0
    print("All checks passed")


if __name__ == "__main__":
    _self_test()
