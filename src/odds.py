"""
Big-drop odds from the backtest (V2 signals on volatile stocks, Oct 2025 to Oct 2026,
short at the 3 PM close, cover next close). Keyed by (spike size bucket, volatility bucket).
p5 / p10 = share of trades where the stock fell 5% / 10%+ by the next close.
up10 = share where it ROSE 10%+ against you. avg = average short return.
"""

ODDS = {
    ("<20%", "normal 3-5%"): {"n": 98, "p5": 0.296, "p10": 0.092, "up10": 0.071, "avg": 0.016},
    ("<20%", "volatile 5%+"): {"n": 97, "p5": 0.423, "p10": 0.320, "up10": 0.175, "avg": 0.049},
    ("20-30%", "normal 3-5%"): {"n": 42, "p5": 0.357, "p10": 0.214, "up10": 0.071, "avg": 0.028},
    ("20-30%", "volatile 5%+"): {"n": 53, "p5": 0.472, "p10": 0.264, "up10": 0.132, "avg": 0.019},
    ("30-50%", "normal 3-5%"): {"n": 36, "p5": 0.472, "p10": 0.278, "up10": 0.194, "avg": 0.017},
    ("30-50%", "volatile 5%+"): {"n": 37, "p5": 0.649, "p10": 0.432, "up10": 0.108, "avg": 0.076},
    ("50%+", "normal 3-5%"): {"n": 25, "p5": 0.560, "p10": 0.480, "up10": 0.160, "avg": 0.128},
    ("50%+", "volatile 5%+"): {"n": 42, "p5": 0.643, "p10": 0.571, "up10": 0.167, "avg": 0.095},
}


def bucket(gain, vol20):
    g = "<20%" if gain < 0.20 else "20-30%" if gain < 0.30 else "30-50%" if gain < 0.50 else "50%+"
    v = "volatile 5%+" if vol20 >= 0.05 else "normal 3-5%"
    return g, v


def lookup(gain, vol20):
    if vol20 != vol20 or vol20 < 0.03:   # NaN or quiet stock: no table
        return None
    return ODDS.get(bucket(gain, vol20))
