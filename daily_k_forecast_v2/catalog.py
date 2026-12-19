"""Attachment entries and their explicitly mapped research proxies."""
from pathlib import Path

import numpy as np
import pandas as pd

CATALOG = tuple(Path(__file__).with_name("catalog_103.txt").read_text(encoding="utf8").splitlines())
# Direction filters apply to the library score, not to the future return.
_MAPPINGS = """
1 BELTHOLD -  2 BELTHOLD +  4 SHORTLINE -  5 SHORTLINE +
7 DRAGONFLYDOJI *  8 GRAVESTONEDOJI *  9 LONGLEGGEDDOJI *
12 HAMMER *  13 HANGINGMAN *  14 HIGHWAVE *  15 LONGLINE -  16 LONGLINE +
17 MARUBOZU -  18 CLOSINGMARUBOZU -  19 CLOSINGMARUBOZU +  22 MARUBOZU +
23 RICKSHAWMAN *  24 SHOOTINGSTAR *  25 SPINNINGTOP -  26 SPINNINGTOP +  27 TAKURI *
30 DARKCLOUDCOVER *  33 DOJISTAR -  34 DOJISTAR +  35 ENGULFING -  36 ENGULFING +
37 INVERTEDHAMMER *  38 HARAMI -  39 HARAMI +  40 HARAMICROSS -  41 HARAMICROSS +
42 HOMINGPIGEON *  43 INNECK *  44 KICKING -  45 KICKING +  48 MATCHINGLOW *
49 COUNTERATTACK -  50 COUNTERATTACK +  51 ONNECK *  52 PIERCING *
53 SEPARATINGLINES -  54 SEPARATINGLINES +  56 THRUSTING *
61 ABANDONEDBABY -  62 ABANDONEDBABY +  63 ADVANCEBLOCK *  64 STALLEDPATTERN *
66 XSIDEGAP3METHODS -  67 TASUKIGAP -  68 EVENINGDOJISTAR *  69 EVENINGSTAR *
70 IDENTICAL3CROWS *  71 MORNINGDOJISTAR *  72 MORNINGSTAR *
73 GAPSIDESIDEWHITE -  74 GAPSIDESIDEWHITE +  75 STICKSANDWICH *  76 3BLACKCROWS *
77 3INSIDE -  78 3INSIDE +  79 3OUTSIDE -  80 3OUTSIDE +  81 3STARSINSOUTH *
82 3WHITESOLDIERS *  83 TRISTAR -  84 TRISTAR +  86 2CROWS *  87 UNIQUE3RIVER *
88 XSIDEGAP3METHODS +  89 UPSIDEGAP2CROWS *  90 TASUKIGAP +  91 CONCEALBABYSWALL *
92 3LINESTRIKE -  93 3LINESTRIKE +  94 BREAKAWAY -  95 BREAKAWAY +
96 RISEFALL3METHODS -  97 LADDERBOTTOM *  98 MATHOLD *  99 RISEFALL3METHODS +
""".split()
LIBRARY_MAP = {int(i): ("pattern_cdl" + f.lower(), s) for i, f, s in zip(*[iter(_MAPPINGS)] * 3)}
LEGACY_CUSTOM_IDS = (3, 6, 10, 11, 20, 21, 31, 32, 57, 58, 59, 60)
LEGACY_IDS = tuple(sorted((*LIBRARY_MAP, *LEGACY_CUSTOM_IDS)))
CUSTOM_IDS = (*LEGACY_CUSTOM_IDS, 28, 29, 46, 47, 55, 65, 85, 100, 101, 102, 103)
ACTIVE_IDS = tuple(sorted((*LIBRARY_MAP, *CUSTOM_IDS)))


def attachment_patterns(bars: pd.DataFrame, lib: pd.DataFrame) -> pd.DataFrame:
    """Return one causal score per named entry in the attachment."""
    op, hi, lo, cl = (bars[c] for c in ("open", "high", "low", "close"))
    doji = lib["pattern_cdldoji"].ne(0)
    trend = cl.shift(1) / cl.shift(6) - 1
    spread = (hi - lo).shift(1).rolling(10).mean()
    eps = spread * 0.1
    body = (cl - op).abs()
    long_body = body.ge(body.shift(1).rolling(10).mean())
    prior_up = trend.shift(1).gt(0)
    prior_down = trend.shift(1).lt(0)
    white, black = cl.gt(op), cl.lt(op)
    body_top, body_bottom = np.maximum(op, cl), np.minimum(op, cl)
    previous_mid = (op.shift(1) + cl.shift(1)) / 2
    outside_body = body_top.gt(body_top.shift(1)) & body_bottom.lt(body_bottom.shift(1))
    # Rule geometry follows Bulkowski's identification notes. The five-session
    # pre-pattern close trend and ten-session median scale are research choices.
    small = body.lt(body.shift(1).rolling(10).median())
    star = small & body.gt(0) & doji.eq(False) & (hi - body_top).ge(2 * body) & (body_bottom - lo).le(eps)
    higher_high = hi.gt(hi.shift(1)).astype(float)
    custom = {
        3: cl.lt(op), 6: cl.gt(op), 10: doji & trend.gt(0), 11: doji & trend.lt(0),
        20: cl.lt(op) & (hi - op).le(eps) & long_body,
        21: cl.gt(op) & (op - lo).le(eps) & long_body,
        31: doji & hi.lt(lo.shift(1)), 32: doji & lo.gt(hi.shift(1)),
        57: (lo - lo.shift(1)).abs().le(eps) & cl.gt(op) & cl.shift(1).lt(op.shift(1)),
        58: (hi - hi.shift(1)).abs().le(eps) & cl.lt(op) & cl.shift(1).gt(op.shift(1)),
        59: hi.lt(lo.shift(1)), 60: lo.gt(hi.shift(1)),
        28: prior_down & black.shift(1, fill_value=False) & white & body_bottom.ge(previous_mid),
        29: prior_up & white.shift(1, fill_value=False) & long_body.shift(1, fill_value=False) & body_top.lt(previous_mid),
        46: prior_down & white.shift(1, fill_value=False) & black & outside_body,
        47: prior_up & black.shift(1, fill_value=False) & white & outside_body,
        55: prior_up & white.shift(1, fill_value=False) & star & body_bottom.gt(body_top.shift(1)),
        65: trend.shift(2).gt(0) & white.shift(2, fill_value=False) & doji.shift(1, fill_value=False)
            & hi.shift(1).lt(lo.shift(2)) & black & hi.lt(lo.shift(1)),
        85: prior_down & black.shift(1, fill_value=False) & black & hi.shift(1).lt(lo.shift(2)) & hi.lt(hi.shift(1)),
        100: higher_high.rolling(7).sum().eq(7),
        101: higher_high.rolling(9).sum().eq(9),
        102: higher_high.rolling(11).sum().eq(11),
        103: higher_high.rolling(12).sum().eq(12),
    }
    fields = {}
    for i in range(1, len(CATALOG) + 1):
        if i in LIBRARY_MAP:
            col, sign = LIBRARY_MAP[i]
            value = lib[col]
            detected = value.gt(0) if sign == "+" else value.lt(0) if sign == "-" else value.ne(0)
            field = value.abs().where(detected, 0.0).where(value.notna())
        else:
            field = custom[i].astype(np.float32)
        fields[f"attachment_{i:03d}"] = field
    return pd.DataFrame(fields, index=bars.index, dtype=np.float32)

