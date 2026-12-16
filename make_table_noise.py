import subprocess, re, numpy as np
NS = 12
TRUE = dict(A=(0.4408,0.2542), B=(5.4245,0.9380), C=(5.5409,5.5498),
            D=(0.8290,5.0437), E=(0.4138,1.2576), F=(3.9068,1.5297),
            G=(4.4547,4.0183), H=(1.2051,4.1745))
DIAM = 7.3522
PIN = list("ABCDEF"); BUR = list("GH")


def run(prog, sig, seed, extra):
    out = subprocess.run(["python3", prog, str(sig), str(seed)]+extra,
                         capture_output=True, text=True).stdout
    pos = {}
    for nm in TRUE:
        m = re.search(r"^   %s  \(([-\d.]+), ([-\d.]+)\)" % nm, out, re.M)
        if m:
            pos[nm] = (float(m.group(1)), float(m.group(2)))
    ex = re.search(r"(\d+) of %d samples assigned exactly" % 960, out)
    return pos, (int(ex.group(1)) if ex else 0)


def errlist(pos, names):
    return [np.linalg.norm(np.array(pos[n])-np.array(TRUE[n]))
            for n in names if n in pos]


def err(pos, names):
    e = errlist(pos, names)
    return max(e) if e else np.nan


for label, prog, extra in (
        ("branches given", "exp_noise.py", ["oracle"]),
        ("branches separated from the data", "exp_noise.py", []),
        ("branches given, free-chord test off", "exp_noise.py",
         ["oracle", "nofree"])):
    print("\n%s" % label)
    print("%8s  %8s  %10s  %10s  %10s  %7s"
          % ("sigma", "exact%", "pin max%", "bur med%", "bur max%", "ok"))
    for sig in (0.0005, 0.001, 0.002, 0.005):
        ep, eb, eall, tr, good = [], [], [], [], 0
        for sd in range(NS):
            pos, ex = run(prog, sig, sd, extra)
            tr.append(100.0*ex/960)
            a, b = err(pos, PIN), err(pos, BUR)
            ep.append(a); eb.append(b)
            #  The table tabulates the median over the individual buried-vertex
            #  errors, two per realization, NOT the median of the per-
            #  realization maxima.  Keep the two apart or the column printed
            #  here stops agreeing with the one in the paper.
            eall += errlist(pos, BUR)
            if b == b and b < 0.05:
                good += 1
        ep = 100*np.array(ep)/DIAM; eb = 100*np.array(eb)/DIAM
        eall = 100*np.array(eall)/DIAM
        print("%8.4f  %7.1f%%  %10.3f  %10.3f  %10.3f  %4d/%d"
              % (sig, np.mean(tr), np.nanmax(ep), np.nanmedian(eall),
                 np.nanmax(eb), good, NS))
