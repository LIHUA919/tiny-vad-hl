"""Small program grammars and their vectorized, development-only equivalents.

For A a sequence of real-valued block sums is a short polynomial. Evaluating
it at roots of unity gives the magnitudes of selected DFT bins. Search uses
rfft on those sums. The submitted function uses only Python arithmetic.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d

A0 = dict(dec=8, lo=4, hi=22, fl=60000000, hp=5000, k=14, peak=4, tilt=1, window=True)
B0 = dict(lo=3, hi=25, fl=380, k=13, peak=4, lag=3, mid=100, high=155, end=230,
          jl=12, jh=70, hp=5, lp=18, window=True)
START = {"A": (1, 1, 3, 36), "B": (1, 1, 2, 3, .5, 6, 3, 3, 13)}
# For A the last two values are denominators. Zero removes a term.
GRID = {
    "A": [(.5, .8, 1, 1.2, 1.5, 2), (0, .5, 1, 1.5, 2, 3),
          (2, 3, 4, 5, 6), (0, 22, 26, 30, 34, 36, 40, 45, 50, 60, 75)],
    "B": [(.5, .8, 1, 1.2, 1.5, 2), (0, .5, .8, 1, 1.3, 1.5, 2),
          (0, 1, 1.5, 2, 2.5, 3, 4), (0, 1, 2, 3, 4, 5),
          (0, .2, .3, .4, .5, .7, 1), (3, 4, 5, 6, 7, 8, 9, 10),
          (0, 1, 1.5, 2, 2.5, 3, 4, 5), (0, 1, 1.5, 2, 2.5, 3, 4),
          (0, 5, 8, 10, 12, 13, 15, 18, 22, 26)],
}


def lit(a):
    raw = f"{a:g}".replace("e+0", "e").replace("e+", "e").lstrip("0") or "0"
    if a > 0 and a % 1000 == 0 and a < 1000000:
        return min((raw, f"{int(a)//1000}e3"), key=len)
    return raw


def times(t, expr, sign="+"):
    if not t:
        return ""
    return sign + ("" if t == 1 else lit(t)+"*") + expr


def emit_a(p, w, cut):
    d, i, j = p["dec"], p["lo"], p["hi"]
    k, m = p["k"]-1, p["peak"]
    u, b, r, e = w
    ny = 240//d
    q = ["m", "3*m-h", "2*m-h"][p["tilt"]]
    taper = "*j*(480-j)" if p["window"] else ""
    intro = f"""from math import*
def vad(x,s):
 x=memoryview(x).cast('h')
 y=[sum(x[j:j+{d}]){taper}for j in range(0,480,{d})]
 v=[]
 for i in range({i},{j}):
  z,t=(-1)**(i/{ny}),0
  for j in y:t=t*z+j
  v+=log({lit(p['fl'])}+abs(t)),
 m=sum(v)/{j-i}
 D=lambda x:[i-j for i,j in zip(x,x[1:])]
 A=lambda x:sum(map(abs,x))
 d=D(x)
 h,p=[log({lit(p['hp'])}+A(z))for z in(d,D(d))]
 s[:]=s[-{k}:]+[({q},m-p,{"h-p," if b else ""}*[a-m for a in v])]
 a,b,{"c," if b else ""}*t=zip(*s)
 R=lambda v:max(v)-min(v)
 return max(a[-{m}:])"""
    terms = "/2" if p["tilt"] == 1 else ""
    terms += times(u, "R(b)") + times(b, "R(c)")
    cost = f"-A(D(v))/{e}" if e else ""
    terms += f"+sum(R(v)/{r}{cost} for v in t)-{lit(cut)}\n"
    return intro + terms


def emit_b(p, w, cut):
    u, b, g, avg, span, long, short, swing, color = w
    i, j, k, lag, peak = p["lo"], p["hi"], p["k"]-1, p["lag"], p["peak"]
    fields = [f"x[{p['hp']}:{p['lp']}].mean()", "y.mean()", f"x[{p['high']}:{p['end']}].mean()"]
    names = ["p", "m", "h"]
    if b:
        fields.append(f"x[{p['mid']}:{p['high']}].mean()")
        names.append("b")
    if g or avg:
        fields.append("abs(diff(y)).mean()")
        names.append("g")
    if span:
        fields.append("j.max()-j.mean()")
        names.append("d")
    l, r = len(fields), len(fields)+j-i
    fields.append("y")
    if color:
        fields.append("exp(j-j.max())")
    code = "from numpy import*\n"
    if p["window"]:
        code += "w=hanning(480)\n"
    code += f"""def vad(x,s):
 x=log({p['fl']}+abs(fft.rfft(frombuffer(x,'h'){"*w" if p['window'] else ""})))
 y=x[{i}:{j}]
"""
    if span or color:
        code += f" j=x[{p['jl']}:{p['jh']}]\n"
    code += f""" r=r_[{','.join(fields)}]
 s[:]=(s or[r]*{k})[-{k}:]+[r]
 a=array(s).T
 {','.join(names)}=a[:{l}]
 v=a[{l}:{r}]-m
 R=ptp
 return max(p[-{peak}:])"""
    code += times(u, "R(m-h)") + times(b, "R(b-h)") + times(g, "R(g)") + times(avg, "g.mean()")
    code += times(span, "R(d)") + times(long, f"abs(v[:,{lag}:]-v[:,:-{lag}]).mean()")
    code += times(short, "abs(diff(v)).mean()", "-") + times(swing, f"a[{l}:{r}].std(1).mean()", "-")
    code += times(color, f"a[{r}:].mean(1).std()", "-")
    if code.count("R(") < 4:
        code = code.replace(" R=ptp\n", "").replace("R(", "ptp(")
    return code + f"-{lit(cut)}\n"


def emit(name, p, w, cut):
    return (emit_a if name == "A" else emit_b)(p, w, cut)


def trailing_mean(x, k):
    # Recompute each finite window independently. A running sum can retain
    # roundoff from previous frames, spuriously breaking ties on silence.
    # The first k-1 positions belong to padding and are never scored.
    out = np.empty_like(x)
    out[:k-1] = x[0]
    out[k-1:] = np.lib.stride_tricks.sliding_window_view(x, k, axis=0).mean(axis=-1)
    return out


def trailing_peak(x, k):
    return maximum_filter1d(x, k, axis=0, origin=(k-1)//2, mode="nearest")


def movement(x, k, lag):
    delta = abs(x-np.roll(x, lag, axis=0)).mean(axis=1)
    return trailing_mean(delta, k-lag)


def project_a(x, p):
    d = p["dec"]
    jumps = np.arange(0, 480, d)
    scale = jumps*(480-jumps) if p["window"] else 1
    y = x.reshape(-1, 480//d, d).sum(2)*scale
    v = np.log(p["fl"]+abs(np.fft.rfft(y))[:, p["lo"]:p["hi"]])
    diff = np.diff(x, axis=1)
    h, a = [np.log(p["hp"]+abs(z).sum(1)) for z in (diff, np.diff(diff, axis=1))]
    return np.column_stack((h, a, v))


def project_b(x, p):
    z = x*np.hanning(480) if p["window"] else x
    v = np.log(p["fl"]+abs(np.fft.rfft(z)))
    avg = lambda i, j: v[:, p[i]:p[j]].mean(1)
    f, h, t = avg("hp","lp"), avg("high","end"), avg("mid","high")
    j = v[:, p["jl"]:p["jh"]]
    y = v[:, p["lo"]:p["hi"]]
    g = abs(np.diff(y, axis=1)).mean(1)
    color = np.exp(j-j.max(1, keepdims=True))
    return np.column_stack((f, h, t, g, j.max(1)-j.mean(1), y, color))


def feature_block(name, data, parts, p):
    start, end = parts[0].start, parts[-1].stop
    x = data.frames[start:end]
    k = p["k"]
    # Replicate the first observation on the left only; never cross streams.
    ii = np.concatenate([np.r_[np.full(k, sl.start-start), np.arange(sl.start-start, sl.stop-start)]
                         for sl in parts])
    back = np.arange(len(x)) + k*(1+np.searchsorted([sl.stop-start for sl in parts], np.arange(len(x)), side="right"))
    project = project_a if name == "A" else project_b
    z = np.vstack([project(x[i:i+2048].astype(np.float64), p) for i in range(0, len(x), 2048)])[ii]
    span = lambda a: trailing_peak(a, k)+trailing_peak(-a, k)
    if name == "A":
        h, a = z[:,0], z[:,1]
        y = z[:,2:]
        m = y.mean(1)
        v = y-m[:,None]
        level = (m, (3*m-h)/2, 2*m-h)[p["tilt"]]
        rows = [trailing_peak(level, p["peak"]), span(m-a), span(h-a),
                span(v).sum(1), -movement(v, k, 1)*(k-1)*v.shape[1]]
    else:
        f, h, t, g, peak = z[:,:5].T
        r = 5 + p["hi"] - p["lo"]
        y = z[:,5:r]
        m = y.mean(1)
        v = y-m[:,None]
        # Match the submitted program even for almost stationary spectra.
        # E[x²] - E[x]² loses tiny variations through cancellation.
        windows = np.lib.stride_tricks.sliding_window_view(y, k, axis=0)
        swing = np.zeros(len(y))
        swing[k-1:] = windows.std(axis=-1).mean(axis=1)
        rows = [trailing_peak(f, p["peak"]), span(m-h), span(t-h), span(g),
                trailing_mean(g, k), span(peak), movement(v, k, p["lag"]),
                -movement(v, k, 1), -swing, -trailing_mean(z[:,r:], k).std(1)]
    return np.stack([r[back] for r in rows])


def features(name, data, p):
    blocks, chunk, size = [], [], 0
    for sl in data.parts():
        chunk.append(sl)
        size += sl.stop-sl.start
        if size >= 24000:
            blocks.append(feature_block(name, data, chunk, p))
            chunk, size = [], 0
    if chunk:
        blocks.append(feature_block(name, data, chunk, p))
    return np.hstack(blocks)


def weights(name, w):
    if name == "A":
        return (1, w[0], w[1], 1/w[2], 1/w[3] if w[3] else 0)
    return (1, *w)


def margins(name, f, w, cut=0):
    return sum(x*c for x, c in zip(f, weights(name, w)) if c) - cut
