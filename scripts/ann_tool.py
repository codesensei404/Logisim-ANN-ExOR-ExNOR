#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ann_tool.py  -  input generator and output checker for the
2-level, 6-neuron ExOR / ExNOR neural network (PLAN tanh, FXP(6,10)) built in Logisim.

    python ann_tool.py                 interactive menu
    python ann_tool.py generate        write data.txt  (ROM image for ANN_Testbench)
    python ann_tool.py check output.txt [--data data.txt]
    python ann_tool.py selftest        test this script without Logisim
    python ann_tool.py settings        print the Logisim settings again

Only the Python 3 standard library is used.

FXP(6,10): 16-bit two's complement, 10 fractional bits (1.0 = 0x0400, resolution 2^-10).
ROM word (32 bits) = (X2 << 16) | X1  -> low 16 bits = X1, high 16 bits = X2.
"""
import argparse
import math
import os
import random
import re
import sys

S = 1024                       # 2^10
HALF = 512                     # 0.5 in FXP(6,10)
ROM_WORDS = 1 << 16            # 16-bit ROM address
LOG_ORDER = ["Index", "X1_Mon", "X2_Mon", "Y5_FXP", "Y6_FXP", "ExOR_Bit", "ExNOR_Bit"]

# --------------------------------------------------------------------------
# Bit-accurate model of the Logisim circuit
# --------------------------------------------------------------------------
def wrap16(v):
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v

def s16(v):
    return wrap16(v)

def fxp_mult(a, b):            # FXP_Mult: exact product, >> 10 (floor), keep 16 bits
    return wrap16((a * b) >> 10)

def fxp_add(a, b):
    return wrap16(a + b)

# PLAN table (constants of PLAN_tanh, FXP integers, 10 sections)
PLAN_XI = [-16384, -8192, -4096, -2048, -1024, -512, 512, 1024, 2048, 4096]
PLAN_YI = [-1024, -1024, -1023, -987, -780, -473, 473, 780, 987, 1023]
PLAN_MI = [0, 0, 18, 207, 613, 946, 613, 207, 18, 0]
PLAN_TH = [-8192, -4096, -2048, -1024, -512, 512, 1024, 2048, 4096]   # comparators C1..C9 (X >= TH)

def plan(x):
    sel = 0
    for k, t in enumerate(PLAN_TH, 1):
        if x >= t:
            sel = k
    dx = wrap16(x - PLAN_XI[sel])
    return fxp_add(PLAN_YI[sel], fxp_mult(dx, PLAN_MI[sel]))

# weights / biases of the circuit (project sheet values x 1024, rounded)
WQ = {
    "n1": (-945, 945, 828),        # (-0.92243, 0.9229, 0.80811)
    "n2": (-1226, 1226, -841),     # (-1.1971, 1.1976, -0.82135)
    "n3": (15058, 14955, -4260),   # (14.7048, 14.6043, -4.1603)
    "n4": (13286, 13212, -22613),  # (12.9745, 12.9027, -22.0829)
    "n5": (-8158, 6395, 9774),     # (-7.9664, 6.2453, 9.5445)
    "n6": (-3737, 4820, 8557),     # (-3.6492, 4.7069, 8.3561)
}
WREAL = {
    "n1": (-0.92243, 0.9229, 0.80811), "n2": (-1.1971, 1.1976, -0.82135),
    "n3": (14.7048, 14.6043, -4.1603), "n4": (12.9745, 12.9027, -22.0829),
    "n5": (-7.9664, 6.2453, 9.5445), "n6": (-3.6492, 4.7069, 8.3561),
}

def neuron_fxp(x1, x2, w):
    z = fxp_add(fxp_add(fxp_mult(x1, w[0]), fxp_mult(x2, w[1])), w[2])
    return z, plan(z)

def ann_fxp(x1, x2):
    """returns (Y5, Y6) as signed FXP integers, exactly as the hardware computes them"""
    _, y1 = neuron_fxp(x1, x2, WQ["n1"])
    _, y2 = neuron_fxp(x1, x2, WQ["n2"])
    _, y3 = neuron_fxp(x1, x2, WQ["n3"])
    _, y4 = neuron_fxp(x1, x2, WQ["n4"])
    _, y5 = neuron_fxp(y1, y2, WQ["n5"])
    _, y6 = neuron_fxp(y3, y4, WQ["n6"])
    return y5, y6

# floating-point references --------------------------------------------------
_PX = [-16, -8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 20]      # breakpoints of the MATLAB PLAN (10 sections)

def plan_float(x):
    k = 0
    while k < 9 and x >= _PX[k + 1]:
        k += 1
    x0, x1 = _PX[k], _PX[k + 1]
    y0, y1 = math.tanh(x0), math.tanh(x1)
    return y0 + (y1 - y0) / (x1 - x0) * (x - x0)

def ann_float(x1, x2, act):
    n = lambda a, b, w: act(a * w[0] + b * w[1] + w[2])
    y1 = n(x1, x2, WREAL["n1"]); y2 = n(x1, x2, WREAL["n2"])
    y3 = n(x1, x2, WREAL["n3"]); y4 = n(x1, x2, WREAL["n4"])
    return n(y1, y2, WREAL["n5"]), n(y3, y4, WREAL["n6"])

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def ask(prompt, default, cast=str, valid=None):
    while True:
        raw = input("%s [%s]: " % (prompt, default)).strip()
        if raw == "":
            raw = str(default)
        try:
            v = cast(raw)
        except ValueError:
            print("  invalid input, try again")
            continue
        if valid is not None and not valid(v):
            print("  value not allowed, try again")
            continue
        return v

def settings_text():
    return """
=========================  LOGISIM SETTINGS (version 2.7.15)  =========================
 A) ROM in the circuit ANN_Testbench (already set in the supplied file - verify it)
      Address Bit Width : 16          (2^16 = 65536 words)
      Data Bit Width    : 32          (low 16 bits = X1, high 16 bits = X2)
    Load the data:  Poke/Edit tool -> right-click the ROM -> "Load Image..." -> data.txt
    (the file starts with the line "v2.0 raw"; Logisim keeps the contents in the ROM).
    A ROM image has to be loaded again after every File > Open, because the saved
    circuit file does not store it unless you save the project after loading.

 B) Counter / clock (already in ANN_Testbench): Counter width 16, max 0xFFFF; one input
    pair per clock cycle, so 65536 rising edges are needed for 65536 inputs.

 C) Simulation options
      Project > Options > Simulation > Iterations Until Oscillation : 10000 (set in the file)
      Simulate > Simulation Enabled (ticked); then Simulate > Reset Simulation (Ctrl+R)
      Simulate > Tick Frequency : choose the highest your PC can follow (1024 Hz maximum)
      Simulate > Ticks Enabled (Ctrl+K) starts the run.

 D) Logging  (Simulate > Logging... while ANN_Testbench is the open circuit)
      Selection tab : add   Index, X1_Mon, X2_Mon, Y5_FXP, Y6_FXP, ExOR_Bit, ExNOR_Bit
                      (use "Change Base" so the 16-bit signals are shown in base 16)
      File tab      : tick "Enable File Output", choose  output.txt ,
                      tick "Include Header Line"
      Stop the clock after the Index has passed 65535 (the counter then wraps to 0).
    The log keeps one row per clock cycle (a row is written whenever a logged value changes).
===========================================================================================
"""

# --------------------------------------------------------------------------
# generate
# --------------------------------------------------------------------------
def make_inputs(n, mode, delta, seed, shuffle):
    rnd = random.Random(seed)
    pts = []
    if mode == 1:                                   # uniform grid over [0,1] x [0,1]
        g = max(2, math.isqrt(n - 1) + 1)
        vals = [int(math.floor(i * S / (g - 1) + 0.5)) for i in range(g)]
        for a in vals:
            for b in vals:
                pts.append((a, b))
        pts = pts[:n]
    elif mode == 2:                                 # uniform random
        pts = [(rnd.randint(0, S), rnd.randint(0, S)) for _ in range(n)]
    elif mode in (3, 4):                            # logic corners with noise
        d = int(math.floor(delta * S + 0.5))
        def noisy(bit):
            v = bit * S + rnd.randint(-d, d)
            return min(S, max(0, v))
        for i in range(n):
            if mode == 4 and i % 2 == 1:
                pts.append((rnd.randint(0, S), rnd.randint(0, S)))
            else:
                pts.append((noisy(rnd.randint(0, 1)), noisy(rnd.randint(0, 1))))
    if shuffle:
        rnd.shuffle(pts)
    return pts

def write_rom_image(path, pts):
    with open(path, "w") as f:
        f.write("v2.0 raw\n")
        for i in range(0, len(pts), 8):
            f.write(" ".join("%08x" % (((x2 & 0xFFFF) << 16) | (x1 & 0xFFFF)) for x1, x2 in pts[i:i + 8]) + "\n")

def do_generate(args=None):
    print("\n--- Generate the ROM image (data.txt) for ANN_Testbench ---")
    print("The ROM has 16 address bits, so it holds at most %d input pairs (X1, X2)." % ROM_WORDS)
    n = ask("How many input pairs do you want", ROM_WORDS, int, lambda v: 1 <= v <= ROM_WORDS)
    print("\nInput styles (all values are FXP(6,10) numbers in [0, 1], i.e. 0 ... 1024):")
    print("  1 = uniform grid over the whole square [0,1] x [0,1]")
    print("  2 = uniform random over the whole square [0,1] x [0,1]")
    print("  3 = logic corners (0 or 1) plus random noise of +/- delta   <- the regime the ANN is designed for")
    print("  4 = mixed: half logic corners with noise, half uniform random")
    mode = ask("Choose input style", 3, int, lambda v: v in (1, 2, 3, 4))
    delta = 0.1
    if mode in (3, 4):
        delta = ask("Noise amplitude delta (0 ... 0.45, e.g. 0.1 = +/-0.1 around 0 and 1)", 0.1, float, lambda v: 0 <= v <= 0.45)
    seed = ask("Random seed (integer)", 1, int)
    shuffle = ask("Shuffle the order (useful if you may stop the simulation early)? y/n", "n", str, lambda v: v.lower() in ("y", "n")).lower() == "y"
    path = ask("Output file name", "data.txt")
    pts = make_inputs(n, mode, delta, seed, shuffle)
    write_rom_image(path, pts)
    print("\nWrote %d input pairs to %s  (%d bytes)." % (len(pts), path, os.path.getsize(path)))
    if n < ROM_WORDS:
        print("NOTE: addresses %d ... %d are not in the file; the ROM reads 0x00000000 (X1 = X2 = 0) there."
              " Stop the clock after %d rows." % (n, ROM_WORDS - 1, n))
    print("Remember the noise amplitude for the checker:  --delta %g" % (delta if mode in (3, 4) else 0.1))
    print(settings_text())
    return path

# --------------------------------------------------------------------------
# log parsing
# --------------------------------------------------------------------------
def read_rom_image(path):
    words = []
    with open(path) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if lines and lines[0].lower().startswith("v2.0"):
        lines = lines[1:]
    for ln in lines:
        for tok in ln.split():
            if "*" in tok:
                cnt, val = tok.split("*", 1)
                words.extend([int(val, 16)] * int(cnt))
            else:
                words.append(int(tok, 16))
    return [(w & 0xFFFF, (w >> 16) & 0xFFFF) for w in words]

UNKNOWN_TOKEN_RE = re.compile(r"^(?:[xXuU?*-]+|E+)$|[xXuU?*]")   # x / E / - / ? : undefined or error value in the log

def is_unknown(tok):
    """Logisim prints x (undefined) and E (error) in binary, '-' for an undefined hex nibble"""
    if not tok:
        return True
    if re.fullmatch(r"-\d+", tok):          # negative decimal number, not an unknown marker
        return False
    return bool(UNKNOWN_TOKEN_RE.search(tok)) or "-" in tok

def find_column(names, key):
    low = [n.lower() for n in names]
    for i, n in enumerate(low):
        if key == "index" and ("index" in n or "addr" in n or "count" in n):
            return i
        if key == "x1" and "x1" in n:
            return i
        if key == "x2" and "x2" in n:
            return i
        if key == "y5" and "y5" in n:
            return i
        if key == "y6" and "y6" in n:
            return i
        if key == "exnor" and "exnor" in n:
            return i
        if key == "exor" and "exor" in n and "exnor" not in n:
            return i
    return None

def detect_radix(tokens, forced):
    if forced != "auto":
        return forced
    toks = [t for t in tokens if not is_unknown(t)]
    if not toks:
        return "hex"
    if all(re.fullmatch(r"[01]+", t) for t in toks) and max(len(t) for t in toks) >= 8:
        return "bin"
    if any(t.startswith("-") for t in toks):
        return "dec"
    if all(re.fullmatch(r"\d+", t) for t in toks) and len(set(len(t) for t in toks[:500])) > 1:
        return "dec"           # (if every number has the same digit count use --radix dec to force decimal)
    if all(re.fullmatch(r"[0-9a-fA-F]+", t) for t in toks):
        return "hex"
    return "dec"

def to_int(tok, radix, width, signed=True):
    if is_unknown(tok):
        return None
    try:
        if radix == "bin":
            v = int(tok, 2)
        elif radix == "hex":
            v = int(tok, 16)
        else:
            v = int(tok, 10)
    except ValueError:
        return None
    if width == 1:
        return v & 1
    return wrap16(v) if signed else (v & 0xFFFF)

def parse_log(path, forced_radix="auto"):
    with open(path, "r", errors="replace") as f:
        raw = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
    info = {"lines": len(raw), "malformed": 0, "undefined": 0, "header": None}
    if not raw:
        return [], info
    split = lambda ln: [t for t in re.split(r"[\t,; ]+", ln) if t != ""]
    first = split(raw[0])
    has_header = any(re.search(r"[g-zG-Z_]", t) for t in first)
    if has_header:
        names = first
        body = raw[1:]
        info["header"] = names
    else:
        body = raw
        names = LOG_ORDER if len(first) == 7 else LOG_ORDER[1:]
    cols = {k: find_column(names, k) for k in ("index", "x1", "x2", "y5", "y6", "exor", "exnor")}
    if has_header is False and len(first) == 6:
        cols["index"] = None
    need = ("x1", "x2", "y5", "y6")
    for k in need:
        if cols[k] is None:
            raise SystemExit("ERROR: column for %s not found in the log header %s" % (k.upper(), names))
    table = [split(ln) for ln in body]
    ncol = len(names)
    good = [r for r in table if len(r) == ncol]
    info["malformed"] = len(table) - len(good)
    radix = {}
    for k, c in cols.items():
        if c is not None:
            radix[k] = detect_radix([r[c] for r in good], "bin" if forced_radix == "bin" else forced_radix) if k not in ("exor", "exnor") else "dec"
    info["radix"] = radix
    rows = []
    for n, r in enumerate(good):
        vals = {}
        bad = False
        for k, c in cols.items():
            if c is None:
                continue
            w = 1 if k in ("exor", "exnor") else 16
            v = to_int(r[c], radix[k], w, signed=(k != "index"))
            if v is None and k in ("exor", "exnor", "y5", "y6", "x1", "x2"):
                bad = True
            vals[k] = v
        if cols["index"] is None:
            vals["index"] = n
        if bad:
            info["undefined"] += 1
            continue
        rows.append(vals)
    return rows, info

# --------------------------------------------------------------------------
# statistics helpers
# --------------------------------------------------------------------------
def pct(sorted_vals, p):
    if not sorted_vals:
        return float("nan")
    k = min(len(sorted_vals) - 1, max(0, int(math.ceil(p / 100.0 * len(sorted_vals))) - 1))
    return sorted_vals[k]

class Err:
    def __init__(self):
        self.v = []
    def add(self, e):
        self.v.append(abs(e))
    def summary(self):
        if not self.v:
            return "n/a"
        s = sorted(self.v)
        mae = sum(s) / len(s)
        rms = math.sqrt(sum(x * x for x in s) / len(s))
        return "mean %.5f  rms %.5f  p99 %.5f  max %.5f   (max = %.1f LSB)" % (mae, rms, pct(s, 99), s[-1], s[-1] * S)

def histogram(vals, edges):
    counts = [0] * (len(edges) + 1)
    for v in vals:
        i = 0
        while i < len(edges) and v > edges[i]:
            i += 1
        counts[i] += 1
    return counts

def print_hist(title, vals, out=print):
    edges = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25]
    c = histogram(vals, edges)
    labels = ["= 0"] + ["<= %g" % e for e in edges[1:]] + ["> %g" % edges[-1]]
    tot = max(1, len(vals))
    out("  %s" % title)
    for lab, n in zip(labels, c):
        bar = "#" * int(40.0 * n / tot)
        out("    |err| %-9s %7d  %5.1f%%  %s" % (lab, n, 100.0 * n / tot, bar))

# --------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------
def do_check(logpath, datapath=None, delta=0.1, radix="auto", csvpath=None, max_print=10, expected=None, out=print):
    rows, info = parse_log(logpath, radix)
    ok_all = True
    out("=" * 78)
    out(" ANN CHECK  -  log file: %s" % logpath)
    out("=" * 78)
    out("\n1. LOG INTEGRITY")
    out("   header columns        : %s" % (info["header"] if info["header"] else "(none - assumed order %s)" % LOG_ORDER))
    out("   detected radix        : %s" % {k: v for k, v in info.get("radix", {}).items() if k not in ("exor", "exnor")})
    out("   text lines            : %d" % info["lines"])
    out("   malformed lines       : %d" % info["malformed"])
    out("   rows with unknown bits: %d  (x / E / - values, e.g. before the first propagation)" % info["undefined"])
    seen = {}
    dup = 0
    for r in rows:
        if r["index"] in seen:
            dup += 1
        else:
            seen[r["index"]] = r
    uniq = [seen[k] for k in sorted(seen)]
    out("   usable rows           : %d   (distinct Index values: %d, repeated rows ignored: %d)" % (len(rows), len(uniq), dup))
    rom = read_rom_image(datapath) if datapath else None
    n_exp = expected or (len(rom) if rom else ROM_WORDS)
    missing = n_exp - len([k for k in seen if 0 <= k < n_exp])
    out("   expected inputs       : %d   missing Index values: %d" % (n_exp, max(0, missing)))
    if missing > 0 and missing < 20:
        out("   missing Index values  : %s" % [i for i in range(n_exp) if i not in seen][:20])
    complete = (missing <= 0)
    if rom:
        wrong = 0; swapped = 0; first_bad = []
        for r in uniq:
            i = r["index"]
            if 0 <= i < len(rom):
                x1, x2 = rom[i]
                if (r["x1"] & 0xFFFF, r["x2"] & 0xFFFF) != (x1, x2):
                    wrong += 1
                    if (r["x1"] & 0xFFFF, r["x2"] & 0xFFFF) == (x2, x1):
                        swapped += 1
                    if len(first_bad) < 3:
                        first_bad.append((i, (x1, x2), (r["x1"] & 0xFFFF, r["x2"] & 0xFFFF)))
        out("   inputs vs data.txt    : %d rows differ from the ROM image (%d of them look like X1/X2 swapped)" % (wrong, swapped))
        for i, a, b in first_bad:
            out("      Index %d: data.txt X1,X2 = %04x,%04x   log X1,X2 = %04x,%04x" % (i, a[0], a[1], b[0], b[1]))
        if wrong:
            ok_all = False
    if not uniq:
        out("\nNo usable rows - nothing to evaluate.")
        return False

    # evaluate -------------------------------------------------------------
    dthr = int(math.floor(delta * S + 0.5))
    def clean(v): return v <= dthr or v >= S - dthr
    n = len(uniq)
    mism5 = mism6 = 0; maxd5 = maxd6 = 0; firsts = []
    bitinc5 = bitinc6 = 0
    e_true = {5: Err(), 6: Err()}; e_plan = {5: Err(), 6: Err()}; e_fxp = {5: Err(), 6: Err()}
    ec_true = {5: Err(), 6: Err()}
    cm = {"exor": [0, 0, 0, 0], "exnor": [0, 0, 0, 0]}          # TP, TN, FP, FN on clean inputs
    ambig = 0; ambig_ok = [0, 0]
    ok_all_bits = [0, 0]; tot_bits = [0, 0]
    cls = {(a, b): {"n": 0, "y5": [], "y6": [], "ok5": 0, "ok6": 0} for a in (0, 1) for b in (0, 1)}
    margin = {"y5_1": [], "y5_0": [], "y6_1": [], "y6_0": []}
    err_hist5 = []; err_hist6 = []
    out_of_range = 0
    csv = open(csvpath, "w") if csvpath else None
    if csv:
        csv.write("index,x1,x2,y5_hw,y6_hw,exor,exnor,y5_model,y6_model,y5_true,y6_true,xor_truth,clean\n")
    for r in uniq:
        x1, x2 = r["x1"], r["x2"]
        if x1 < 0 or x2 < 0 or x1 > S or x2 > S:
            out_of_range += 1
        m5, m6 = ann_fxp(x1, x2)
        y5, y6 = r["y5"], r["y6"]
        if y5 != m5: mism5 += 1
        if y6 != m6: mism6 += 1
        if (y5 != m5 or y6 != m6) and len(firsts) < max_print:
            firsts.append((r["index"], x1, x2, y5, m5, y6, m6))
        maxd5 = max(maxd5, abs(y5 - m5)); maxd6 = max(maxd6, abs(y6 - m6))
        b5, b6 = r.get("exor"), r.get("exnor")
        if b5 is not None and b5 != (1 if y5 >= HALF else 0): bitinc5 += 1
        if b6 is not None and b6 != (1 if y6 >= HALF else 0): bitinc6 += 1
        f1, f2 = x1 / S, x2 / S
        t5, t6 = ann_float(f1, f2, math.tanh)
        p5, p6 = ann_float(f1, f2, plan_float)
        h5, h6 = y5 / S, y6 / S
        for k, h, t, p in ((5, h5, t5, p5), (6, h6, t6, p6)):
            e_true[k].add(h - t); e_plan[k].add(p - t); e_fxp[k].add(h - p)
        truth = (1 if x1 >= HALF else 0) ^ (1 if x2 >= HALF else 0)
        isclean = clean(x1) and clean(x2)
        if b5 is None: b5 = 1 if y5 >= HALF else 0
        if b6 is None: b6 = 1 if y6 >= HALF else 0
        tot_bits[0] += 1; tot_bits[1] += 1
        ok_all_bits[0] += (b5 == truth); ok_all_bits[1] += (b6 == 1 - truth)
        if isclean:
            ec_true[5].add(h5 - t5); ec_true[6].add(h6 - t6)
            err_hist5.append(abs(h5 - t5)); err_hist6.append(abs(h6 - t6))
            for key, b, tr in (("exor", b5, truth), ("exnor", b6, 1 - truth)):
                c = cm[key]
                if tr == 1: c[0 if b == 1 else 3] += 1
                else: c[1 if b == 0 else 2] += 1
            corner = (1 if x1 >= HALF else 0, 1 if x2 >= HALF else 0)
            d = cls[corner]; d["n"] += 1; d["y5"].append(h5); d["y6"].append(h6)
            d["ok5"] += (b5 == truth); d["ok6"] += (b6 == 1 - truth)
            margin["y5_1" if truth == 1 else "y5_0"].append(h5)
            margin["y6_1" if truth == 0 else "y6_0"].append(h6)
        else:
            ambig += 1; ambig_ok[0] += (b5 == truth); ambig_ok[1] += (b6 == 1 - truth)
        if csv:
            csv.write("%d,%.6f,%.6f,%.6f,%.6f,%d,%d,%.6f,%.6f,%.6f,%.6f,%d,%d\n" % (r["index"], f1, f2, h5, h6, b5, b6, m5 / S, m6 / S, t5, t6, truth, isclean))
    if csv:
        csv.close()

    out("   inputs outside [0,1]  : %d" % out_of_range)
    out("\n2. HARDWARE vs BIT-ACCURATE MODEL  (same FXP(6,10) arithmetic in Python)")
    out("   Y5 identical in %d / %d rows   (largest difference %d LSB)" % (n - mism5, n, maxd5))
    out("   Y6 identical in %d / %d rows   (largest difference %d LSB)" % (n - mism6, n, maxd6))
    for (i, x1, x2, y5, m5, y6, m6) in firsts:
        out("      Index %-6d X1=%04x X2=%04x  Y5 hw=%04x model=%04x   Y6 hw=%04x model=%04x" % (i, x1 & 0xFFFF, x2 & 0xFFFF, y5 & 0xFFFF, m5 & 0xFFFF, y6 & 0xFFFF, m6 & 0xFFFF))
    model_ok = (mism5 == 0 and mism6 == 0)
    out("   -> circuit implements the specified arithmetic: %s" % ("YES (bit-exact)" if model_ok else "NO"))
    out("\n3. OUTPUT-BIT LOGIC  (ExOR_Bit must equal Y5 >= 0.5, ExNOR_Bit must equal Y6 >= 0.5)")
    out("   inconsistent ExOR_Bit : %d     inconsistent ExNOR_Bit : %d" % (bitinc5, bitinc6))
    out("\n4. LOGIC ACCURACY  (truth: input = 1 when X >= 0.5;  ExOR = X1 xor X2;  ExNOR = not ExOR)")
    nclean = n - ambig
    out("   'clean' inputs = both X within %.3f of 0 or 1 : %d rows   (others: %d rows)" % (delta, nclean, ambig))
    for key, label in (("exor", "ExOR "), ("exnor", "ExNOR")):
        tp, tn, fp, fn = cm[key]
        tot = tp + tn + fp + fn
        acc = 100.0 * (tp + tn) / tot if tot else float("nan")
        out("   %s on clean inputs: accuracy %.4f %%  (TP %d  TN %d  FP %d  FN %d)" % (label, acc, tp, tn, fp, fn))
    out("   all inputs (incl. undefined region): ExOR %.2f %%   ExNOR %.2f %%   - inputs between the corners are not part of the design target"
        % (100.0 * ok_all_bits[0] / tot_bits[0], 100.0 * ok_all_bits[1] / tot_bits[1]))
    clean_ok = (cm["exor"][2] + cm["exor"][3] + cm["exnor"][2] + cm["exnor"][3] == 0) and nclean > 0
    out("\n5. OUTPUT VALUES PER LOGIC CORNER (clean inputs)")
    out("   X1 X2 | rows   | Y5 mean   min      max     | Y6 mean   min      max     | bits ok (ExOR/ExNOR)")
    for (a, b), d in sorted(cls.items()):
        if d["n"] == 0:
            out("    %d  %d |      0 |" % (a, b)); continue
        out("    %d  %d | %6d | %7.4f %7.4f %7.4f | %7.4f %7.4f %7.4f | %d / %d" % (a, b, d["n"], sum(d["y5"]) / d["n"], min(d["y5"]), max(d["y5"]),
            sum(d["y6"]) / d["n"], min(d["y6"]), max(d["y6"]), d["ok5"], d["ok6"]))
    out("\n6. DECISION MARGIN TO THE 0.5 THRESHOLD (clean inputs)")
    for key, lab, want_hi in (("y5", "Y5 (ExOR) ", True), ("y6", "Y6 (ExNOR)", True)):
        hi = margin[key + "_1"]; lo = margin[key + "_0"]
        if hi and lo:
            out("   %s logic 1: min %.4f (margin %+.4f)   logic 0: max %.4f (margin %+.4f)" % (lab, min(hi), min(hi) - 0.5, max(lo), 0.5 - max(lo)))
    out("\n7. NUMERICAL ERROR OF THE OUTPUTS (|value difference|, per row)")
    for k, name in ((5, "Y5 (ExOR) "), (6, "Y6 (ExNOR)")):
        out("   %s hardware vs true tanh network        : %s" % (name, e_true[k].summary()))
        out("   %s   - clean inputs only                  : %s" % (name, ec_true[k].summary()))
        out("   %s ideal PLAN (float) vs true tanh       : %s" % (name, e_plan[k].summary()))
        out("   %s hardware vs ideal PLAN (FXP effect)   : %s" % (name, e_fxp[k].summary()))
    out("   (PLAN approximation error is expected to dominate; FXP(6,10) resolution = %.6f)" % (1.0 / S))
    out("\n8. ERROR HISTOGRAM, hardware vs true tanh network, clean inputs")
    print_hist("Y5 (ExOR)", err_hist5, out)
    print_hist("Y6 (ExNOR)", err_hist6, out)
    out("\n" + "=" * 78)
    verdict_cov = complete and (dup >= 0)
    out(" SUMMARY")
    out("   all %d inputs logged and defined .............. %s" % (n_exp, "PASS" if complete and info["undefined"] == 0 else "CHECK (%d missing, %d undefined)" % (max(0, missing), info["undefined"])))
    out("   hardware bit-exact with the FXP model ........ %s" % ("PASS" if model_ok else "FAIL"))
    out("   output bits consistent with Y >= 0.5 ........ %s" % ("PASS" if bitinc5 + bitinc6 == 0 else "FAIL"))
    out("   ExOR / ExNOR correct on all clean inputs ..... %s" % ("PASS" if clean_ok else "FAIL"))
    performed = model_ok and clean_ok and bitinc5 + bitinc6 == 0
    note = "" if (complete and info["undefined"] == 0) else "  (judged on the %d usable rows only - the log is incomplete)" % n
    out("   NEURAL NETWORK PERFORMED WELL: %s%s" % ("YES" if performed else "NO", note))
    out("=" * 78)
    return performed and ok_all and complete and info["undefined"] == 0

# --------------------------------------------------------------------------
# self test (no Logisim needed)
# --------------------------------------------------------------------------
def fake_log(path, pts, radix="hex", header=True, corrupt=None):
    fmt = {"hex": lambda v: "%04x" % (v & 0xFFFF), "bin": lambda v: format(v & 0xFFFF, "016b"), "dec": lambda v: str(wrap16(v))}[radix]
    with open(path, "w") as f:
        if header:
            f.write("\t".join(LOG_ORDER) + "\n")
        for i, (x1, x2) in enumerate(pts):
            y5, y6 = ann_fxp(x1, x2)
            if corrupt and i == corrupt:
                y5 ^= 0x0040
            f.write("\t".join([fmt(i), fmt(x1), fmt(x2), fmt(y5), fmt(y6), str(1 if y5 >= HALF else 0), str(1 if y6 >= HALF else 0)]) + "\n")

def do_selftest():
    import tempfile
    d = tempfile.mkdtemp()
    pts = make_inputs(4000, 4, 0.1, 3, False)
    img = os.path.join(d, "data.txt"); write_rom_image(img, pts)
    quiet = lambda *_: None
    results = []
    for radix in ("hex", "bin", "dec"):
        p = os.path.join(d, "out_%s.txt" % radix); fake_log(p, pts, radix)
        results.append(("log in %s" % radix, do_check(p, img, 0.1, "auto", out=quiet) is True))
    p = os.path.join(d, "out_nohdr.txt"); fake_log(p, pts, "hex", header=False)
    results.append(("log without header", do_check(p, img, 0.1, "auto", out=quiet) is True))
    p = os.path.join(d, "out_bad.txt"); fake_log(p, pts, "hex", corrupt=1234)
    results.append(("corrupted row must be detected", do_check(p, img, 0.1, "auto", out=quiet) is False))
    ok = all(r for _, r in results)
    for name, r in results:
        print("  %-38s %s" % (name, "ok" if r else "FAILED"))
    print("SELF TEST %s" % ("PASSED" if ok else "FAILED"))
    return ok

# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Generator / checker for the Logisim ExOR-ExNOR neural network")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("generate", help="write data.txt (ROM image)")
    c = sub.add_parser("check", help="check the log file written by Logisim")
    c.add_argument("log", help="log file (output.txt)")
    c.add_argument("--data", help="data.txt used for the run (optional, checks the logged inputs)")
    c.add_argument("--delta", type=float, default=0.1, help="'clean input' distance from 0 / 1 (default 0.1)")
    c.add_argument("--radix", choices=("auto", "hex", "bin", "dec"), default="auto", help="base of the 16-bit log columns")
    c.add_argument("--csv", help="also write a per-row csv file")
    c.add_argument("--report", help="also save the report to this text file")
    c.add_argument("--expected", type=int, help="number of inputs expected (default: size of data.txt or 65536)")
    sub.add_parser("selftest", help="test the script with a synthetic log")
    sub.add_parser("settings", help="print the Logisim settings")
    a = ap.parse_args()
    if a.cmd is None:
        print("\nANN tool - ExOR / ExNOR network, FXP(6,10)\n  1) generate data.txt\n  2) check output.txt\n  3) self test\n  4) show Logisim settings\n  5) quit")
        ch = ask("Choose", 1, int, lambda v: 1 <= v <= 5)
        if ch == 1: do_generate()
        elif ch == 2:
            log = ask("Log file written by Logisim", "output.txt")
            data = ask("ROM image used (data.txt, or - for none)", "data.txt")
            delta = ask("Clean-input distance delta", 0.1, float)
            do_check(log, None if data == "-" else data, delta)
        elif ch == 3: do_selftest()
        elif ch == 4: print(settings_text())
        return 0
    if a.cmd == "generate":
        do_generate()
    elif a.cmd == "check":
        lines = []
        def out(s):
            print(s); lines.append(s)
        ok = do_check(a.log, a.data, a.delta, a.radix, a.csv, expected=a.expected, out=out)
        if a.report:
            with open(a.report, "w") as f:
                f.write("\n".join(lines) + "\n")
            print("report saved to %s" % a.report)
        return 0 if ok else 1
    elif a.cmd == "selftest":
        return 0 if do_selftest() else 1
    elif a.cmd == "settings":
        print(settings_text())
    return 0

if __name__ == "__main__":
    sys.exit(main())
