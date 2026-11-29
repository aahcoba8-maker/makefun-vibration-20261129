#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (timestamps in elapsed days,
positive amplitudes) and classifies the underlying trend, estimating the
onset of any lasting or temporary change. Standard library only.

Method (log10 amplitudes): separate low inactive ("floor") readings from
the active baseline, remove isolated glitches, estimate noise from
consecutive differences, then compare constant / step / rise / spike
models. A change is confirmed only when enough post-onset readings span
enough days and are actually elevated. The three insufficient-data rules
(A: <15 active readings, B: active span <14 days, C: tail-only departure)
take precedence as specified.
"""
import json
import math
import os


def med(a):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def q(a, p):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = p * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mad(a, m=None):
    if not a:
        return 0.0
    if m is None:
        m = med(a)
    return med([abs(x - m) for x in a])


def rmed(y, w=5):
    n = len(y)
    if n == 0:
        return []
    h = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        out.append(med(y[lo:hi]))
    return out


CFG = dict(floor_off=0.45, gap_min=0.6, gap_big=1.0, rescue_dex=0.8,
           step_min=0.06, step_sig=4.0, rise_min=0.08, sig_t=6.0,
           tight_min=1.0)


def classify(t, v, cfg=CFG, dbg=False):
    n = len(t)
    if n < 4 or len(v) != n:
        return ('insufficient_data', None)
    y = [math.log10(x) for x in v]
    # ---- floor (inactive low readings) ----
    ys = sorted(y)
    m75 = q(y, 0.75)
    thr = m75 - cfg['floor_off']
    bg, bs = 0.0, None
    for i in range(n - 1):
        g = ys[i + 1] - ys[i]
        if g > bg:
            bg, bs = g, 0.5 * (ys[i] + ys[i + 1])
    if bg >= cfg['gap_min'] and bs is not None:
        lo_idx = [i for i in range(n) if y[i] <= bs]
        hi_idx = [i for i in range(n) if y[i] > bs]
        overlap = (t[hi_idx[0]] < t[lo_idx[-1]] and t[hi_idx[-1]] > t[lo_idx[0]]) if lo_idx and hi_idx else False
        up_frac = len(hi_idx) / n if n else 0.0
        pure_early = (t[lo_idx[-1]] < t[hi_idx[0]]) if lo_idx and hi_idx else False
        step_like = pure_early and up_frac > 0.5 and bg < 1.5
        if (bg >= cfg['gap_big'] and not step_like) or overlap or up_frac < 0.35:
            thr = bs
    act = [i for i in range(n) if y[i] > thr]
    excl = [i for i in range(n) if y[i] <= thr]
    # step rescue: an excluded block that sits mostly before (or after) the
    # active median time and is separated by <0.7 dex is a step level, not
    # floor. The fraction test is robust to isolated low glitches that
    # contaminate the excluded set.
    if excl and act:
        med_ta = med([t[i] for i in act])
        frac_early = sum(1 for i in excl if t[i] < med_ta) / len(excl)
        frac_late = sum(1 for i in excl if t[i] > med_ta) / len(excl)
        sep = min(y[i] for i in act) - max(y[i] for i in excl)
        if (frac_early >= 0.8 or frac_late >= 0.8) and sep < 0.7:
            act = list(range(n))
            excl = []
    if excl and len(excl) > 0.25 * n and act:
        med_ta = med([t[i] for i in act])
        frac_early = sum(1 for i in excl if t[i] < med_ta) / len(excl)
        cut_continuum = (thr - max(y[i] for i in excl)) < 0.15
        if frac_early >= 0.8 and cut_continuum:
            act = list(range(n))
            excl = []
    ta = [t[i] for i in act]
    ya = [y[i] for i in act]
    na = len(act)
    if dbg:
        print(f"  floor thr log={thr:.3f} active={na}/{n} span={(ta[-1] - ta[0]) if na else 0:.1f} gap={bg:.2f} excl={len(excl)}")
    if na < 15 or ta[-1] - ta[0] < 14.0:
        return ('insufficient_data', None)
    # ---- glitch removal (values only; timestamps kept for the rules) ----
    keep = [True] * na
    gd = [ya[i + 1] - ya[i] for i in range(na - 1) if ta[i + 1] - ta[i] < 3.0]
    if gd:
        gmd = med(gd)
        gsc = 1.4826 * mad([x - gmd for x in gd]) / math.sqrt(2.0)
    else:
        gsc = 0.02
    gthr = max(0.20, 6.0 * gsc)
    for i in range(na):
        left = ya[max(0, i - 4):i]
        right = ya[i + 1:i + 5]
        if left and right:
            if abs(ya[i] - med(left)) > gthr and abs(ya[i] - med(right)) > gthr:
                keep[i] = False
    tk = [ta[i] for i in range(na) if keep[i]]
    yk = [ya[i] for i in range(na) if keep[i]]
    m = len(tk)
    if dbg:
        print(f"  de-glitched={m} removed={[round(ta[i], 1) for i in range(na) if not keep[i]]}")
    if m < 13:
        return ('insufficient_data', None)
    # ---- noise sigma from centred consecutive diffs (trend-robust) ----
    diffs = [yk[i + 1] - yk[i] for i in range(m - 1) if tk[i + 1] - tk[i] < 3.0]
    if diffs:
        md = med(diffs)
        sig = max(1.4826 * mad([x - md for x in diffs]) / math.sqrt(2.0), 0.005)
    else:
        sig = 0.02
    if dbg:
        print(f"  sigma={sig:.4f} yk range [{min(yk):.2f},{max(yk):.2f}]")
    # ---- model comparison on de-glitched active log values (prefix sums) ----
    py = [0.0] * (m + 1)
    pyy = [0.0] * (m + 1)
    pt = [0.0] * (m + 1)
    ptt = [0.0] * (m + 1)
    pty = [0.0] * (m + 1)
    for i in range(m):
        py[i + 1] = py[i] + yk[i]
        pyy[i + 1] = pyy[i] + yk[i] * yk[i]
        pt[i + 1] = pt[i] + tk[i]
        ptt[i + 1] = ptt[i] + tk[i] * tk[i]
        pty[i + 1] = pty[i] + tk[i] * yk[i]

    def sse_const(a, b):
        nn = b - a
        if nn <= 0:
            return 0.0
        sy = py[b] - py[a]
        syy = pyy[b] - pyy[a]
        return syy - sy * sy / nn

    SSE0 = sse_const(0, m)
    best_step = None
    best_rise = None
    for k in range(6, m - 6):
        sse_s = sse_const(0, k) + sse_const(k, m)
        if best_step is None or sse_s < best_step[0]:
            mu1 = py[k] / k
            mu2 = (py[m] - py[k]) / (m - k)
            best_step = (sse_s, k, mu1, mu2)
        # rise: constant c0 before k, then a line through (tk[k], c0). The
        # line is continuous with the pre level; only a positive slope
        # counts as a rise (a negative slope would fit a spike's decline
        # and crowd out the spike comparison).
        c0 = py[k] / k
        nn = m - k
        sy = py[m] - py[k]
        syy = pyy[m] - pyy[k]
        st = pt[m] - pt[k]
        stt = ptt[m] - ptt[k]
        sty = pty[m] - pty[k]
        tk0 = tk[k]
        num = (sty - tk0 * sy) - c0 * (st - nn * tk0)
        den = stt - 2.0 * tk0 * st + nn * tk0 * tk0
        s = num / den if abs(den) > 1e-12 else 0.0
        if s > 0:
            a_post = syy - 2.0 * c0 * sy + nn * c0 * c0
            sse_r = sse_const(0, k) + a_post - num * num / den
            if best_rise is None or sse_r < best_rise[0]:
                best_rise = (sse_r, k, c0, s)
    if dbg:
        print(f"  SSE const={SSE0:.3f} step={None if not best_step else round(best_step[0], 3)} rise={None if not best_rise else round(best_rise[0], 3)}")
        if best_step:
            _, k, mu1, mu2 = best_step
            print(f"  step k={k} t0~{tk[k]:.2f} d={mu2 - mu1:.3f}")
        if best_rise:
            _, k, c0, s = best_rise
            print(f"  rise k={k} t0~{tk[k]:.2f} slope={s:.5f}/d total={s * (tk[-1] - tk[k]):.3f}")
    # ---- spike: frozen local baseline, elevated region, recovery ----
    spike = None
    sm = rmed(yk, 3)
    delta = max(0.05, 2.5 * sig)
    i = 0
    while i < m:
        lo = max(0, i - 12)
        lb0 = med(yk[lo:i]) if i > lo else med(yk[:1])
        if sm[i] > lb0 + delta:
            j = i
            while j < m and (sm[j] > lb0 + delta or (j + 1 < m and sm[j + 1] > lb0 + delta)):
                j += 1
            if j - i >= 3 and tk[j - 1] - tk[i] >= 1.5:
                amp_local = med(yk[i:j]) - lb0
                peak = max(yk[i:j])
                amp = peak - lb0
                pk = max(range(i, j), key=lambda qq: yk[qq])
                j2 = j
                for qq in range(pk + 1, j):
                    if sm[qq] < lb0 + 0.5 * amp:
                        j2 = qq
                        break
                if j2 - i >= 3:
                    j = j2
                    amp_local = med(yk[i:j]) - lb0
                    peak = max(yk[i:j])
                    amp = peak - lb0
                if amp_local > max(0.10, 4 * sig) and amp > max(0.15, 4 * sig):
                    rec = False
                    for r in range(j, m - 2):
                        if sm[r] < lb0 + 0.6 * amp and sm[r + 1] < lb0 + 0.6 * amp and sm[r + 2] < lb0 + 0.6 * amp:
                            if tk[r + 2] - tk[r] >= 1.0:
                                rec = True
                                break
                    if rec:
                        rmed_reg = med(yk[i:j])
                        recurs = False
                        for a in range(0, m - 2):
                            if a + 3 <= i or a >= j:
                                w = yk[a:a + 3]
                                if abs(med(w) - rmed_reg) < 0.03:
                                    recurs = True
                                    break
                        if recurs:
                            i = j
                            continue
                        pre_out = yk[:i]
                        post_out = yk[j:]
                        c_pre = med(pre_out) if pre_out else lb0
                        c_post = med(post_out) if post_out else c_pre
                        c0f = c_pre
                        Af = med(yk[i:j]) - c_pre
                        sse = (sum((x - c_pre) ** 2 for x in pre_out)
                               + sum((x - c_pre - Af) ** 2 for x in yk[i:j])
                               + sum((x - c_post) ** 2 for x in post_out))
                        spike = (sse, i, j, c0f, Af, amp)
                        break
            i = j if j > i else i + 1
        else:
            i += 1
    if dbg and spike:
        _, i0, i1, c0f, Af, amp = spike
        print(f"  spike region t=[{tk[i0]:.2f},{tk[i1 - 1]:.2f}] amp_med={Af:.3f} amp_peak={amp:.3f}")
    # ---- departure confirmation: >=7 post-onset readings spanning >=14 days,
    # and the first post-onset readings actually elevated ----
    def confirmed(onset, pre_base):
        post = [(tk[i], yk[i]) for i in range(m) if tk[i] >= onset]
        if len(post) < 7 or post[-1][0] - post[0][0] < 14:
            return False
        first7 = [v for _, v in post[:7]]
        return med(first7) > pre_base + max(0.02, 1.0 * sig)

    # ---- transition width (gradual rise vs abrupt step) ----
    # Data-driven: time for the smoothed series to go from 25% to 75% of the
    # actual total change (pre-baseline to late level). Using the step model's
    # own split is unreliable: operating levels alone can span it.
    trans_w = 0.0
    trans_tot = 0.0
    if best_step and best_rise:
        _, kr, _, _ = best_rise
        pre_b = med(yk[:kr]) if kr > 0 else med(yk[:max(1, m // 5)])
        late_n = max(5, m // 10)
        late_lvl = med(yk[-late_n:])
        tot = late_lvl - pre_b
        if tot > 0:
            sm5w = rmed(yk, 5)
            l25 = pre_b + 0.25 * tot
            l75 = pre_b + 0.75 * tot
            t25 = None
            t75 = None
            for idx in range(m - 2):
                if t25 is None and sm5w[idx] > l25 and sm5w[idx + 1] > l25 and sm5w[idx + 2] > l25:
                    t25 = tk[idx]
                if t25 is not None and sm5w[idx] > l75 and sm5w[idx + 1] > l75 and sm5w[idx + 2] > l75:
                    t75 = tk[idx]
                    break
            if t25 is not None and t75 is not None:
                trans_w = t75 - t25
        trans_tot = best_rise[3] * (tk[-1] - tk[best_rise[1]]) if best_rise else 0.0
    if dbg:
        print(f"  transition width={trans_w:.1f}")

    def step_ok():
        _, k, mu1, mu2 = best_step
        d = mu2 - mu1
        pre = yk[:k]
        post = yk[k:]
        tight = d / max(1.4826 * max(mad(pre, mu1), mad(post, mu2), 0.005), 1e-9)
        se = sig * math.sqrt(1.0 / k + 1.0 / (m - k))
        tstat = d / max(se, 1e-9)
        if dbg:
            print(f"  step gate: d={d:.3f} tight={tight:.1f} tstat={tstat:.1f} need d>{max(cfg['step_min'], cfg['step_sig'] * sig):.3f}")
        return d > max(cfg['step_min'], cfg['step_sig'] * sig) and tstat > cfg['sig_t'] and tight > cfg['tight_min']

    def rise_ok():
        _, k, c0, s = best_rise
        total = s * (tk[-1] - tk[k])
        if dbg:
            print(f"  rise gate: total={total:.3f} slope={s:.5f}")
        return total > cfg['rise_min'] and s > 0

    # ---- spike wins when its fit clearly beats constant / step / rise ----
    if spike:
        others = SSE0
        if best_step:
            others = min(others, best_step[0])
        if best_rise:
            others = min(others, best_rise[0])
        if spike[0] < others * 0.98:
            _, i0, i1, c0f, Af, amp = spike
            onset = 0.5 * (tk[i0 - 1] + tk[i0]) if i0 > 0 else tk[i0]
            post_sp = [(tk[i], yk[i]) for i in range(m) if tk[i] >= onset]
            if len(post_sp) >= 7 and post_sp[-1][0] - post_sp[0][0] >= 14:
                return ('spike_recovery', onset)

    # ---- rise vs step ----
    if best_rise and best_step:
        wide = (trans_w > max(8.0, 0.25 * (tk[-1] - tk[best_step[1]]))
                and best_step[3] - best_step[2] > max(0.08, 3 * sig)
                and trans_tot > max(0.12, 4 * sig))
        if (best_rise[0] < best_step[0] * 0.85 or wide) and rise_ok():
            _, k, c0, s = best_rise
            sm5 = rmed(yk, 5)
            pre = yk[:k]
            sm9 = rmed(yk, 9)
            thr_r = max(med(pre) + 0.06, max(sm9[:k]) + max(0.01, 1.5 * sig)) if k > 0 else med(pre) + 0.06
            onset = None
            # primary: running slope over 7-reading windows on the smoothed
            # series, restricted to at/after the fitted rise start. A level
            # switch spikes one window only; a rise sustains the slope. A
            # candidate must also show slope persistence over ~15 days.
            sl_thr = max(0.003, 0.4 * s)
            slopes = []
            for qq in range(m - 6):
                dt = tk[qq + 6] - tk[qq]
                slopes.append((sm5[qq + 6] - sm5[qq]) / dt if dt > 0 else 0.0)
            for qq in range(max(0, k - 3), len(slopes) - 2):
                if slopes[qq] > sl_thr and slopes[qq + 1] > sl_thr and slopes[qq + 2] > sl_thr:
                    cand = tk[qq]
                    short_s = med(slopes[qq:qq + 3])
                    near = [sm5[z] for z in range(m) if tk[qq] - 3 <= tk[z] <= tk[qq] + 3]
                    far = [sm5[z] for z in range(m) if tk[qq] + 12 <= tk[z] <= tk[qq] + 18]
                    if not far:
                        far = [sm5[z] for z in range(m) if tk[qq] + 25 <= tk[z] <= tk[qq] + 35]
                    long_s = (med(far) - med(near)) / 15.0 if (near and far) else 1e9
                    if long_s > max(0.003, 0.45 * short_s) and confirmed(cand, med(pre)):
                        onset = cand
                        break
            if onset is None:
                # fallback: threshold crossing of the smoothed series
                idx = 0
                while idx < m - 2:
                    if sm5[idx] > thr_r and sm5[idx + 1] > thr_r and sm5[idx + 2] > thr_r:
                        post10 = [sm5[z] for z in range(m) if tk[idx] <= tk[z] <= tk[idx] + 10.0]
                        if post10 and med(post10) > thr_r + 0.02:
                            onset = 0.5 * (tk[idx - 1] + tk[idx]) if idx > 0 else tk[idx]
                            break
                    idx += 1
            if onset is None:
                onset = 0.5 * (tk[k - 1] + tk[k])
            if dbg:
                print(f"  rise onset: thr_r={thr_r:.3f} onset={onset:.2f} (k={k} t0~{tk[k]:.2f})")
            if confirmed(onset, med(pre)):
                return ('sustained_rise', onset)
        if step_ok():
            _, k, mu1, mu2 = best_step
            onset = 0.5 * (tk[k - 1] + tk[k])
            if confirmed(onset, mu1):
                return ('step_stable', onset)
    elif best_step and step_ok():
        _, k, mu1, mu2 = best_step
        onset = 0.5 * (tk[k - 1] + tk[k])
        if confirmed(onset, mu1):
            return ('step_stable', onset)

    # ---- rule C: clear upward departure only at the very end ----
    gmed = med(yk)
    thr_c = gmed + max(0.07, 4.0 * sig)
    for mm in (5, 4, 3, 2):
        if m < mm:
            continue
        tail = yk[-mm:]
        if med(tail) > thr_c and sum(1 for x in tail if x > thr_c) >= mm - 1:
            first_idx = m - mm
            for j in range(m - mm, m):
                if yk[j] > thr_c:
                    first_idx = j
                    break
            t_first = tk[first_idx]
            pre_times = [x for x in ta if x < t_first]
            if not pre_times:
                continue
            last_pre = pre_times[-1]
            mid = 0.5 * (last_pre + t_first)
            if ta[-1] - mid < 7.0:
                tlev = med(tail)
                recurs = False
                for a in range(0, max(0, first_idx - 2)):
                    w = yk[a:a + 3]
                    if len(w) == 3 and abs(med(w) - tlev) < 0.03:
                        recurs = True
                        break
                gap_before = t_first - last_pre
                transient = False
                if gap_before > 10.0 and mm >= 2 and tail[0] > tail[-1] + 0.05:
                    transient = True
                if not recurs and not transient:
                    return ('insufficient_data', None)
    return ('no_change', None)


def _no_dup(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("duplicate key")
        obj[k] = v
    return obj


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            raw = f.read().strip()
        data = json.loads(raw, object_pairs_hook=_no_dup)
        ts = data["timestamps"]
        vs = data["values"]
        label, onset = classify(ts, vs)
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None or not (ts[0] <= onset <= ts[-1]):
                onset = 0.5 * (ts[0] + ts[-1])
        else:
            onset = None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
