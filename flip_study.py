"""Index-robustness study: perturb the integer diffraction index and re-run.

Two stages are run per perturbation.  reconstruct.py gives the greedy result.
rigid1_candidates.py gives the structural quantities the method rests on --
which branches are trilaterated (the set P), how many remain, and how many
records the label condition m_a = m_b + 1 produces -- and it is also where a
bad label is expected to hurt, the candidate enumeration growing with the
number of branches left to place.  It is run unbuffered into a file with a
time limit, so its output is read whether or not it finishes.
"""
import os, re, subprocess, sys
import numpy as np

M = 960
LIMIT = 60                      # unperturbed, rigid1 finishes in about 8 s
BASE = dict(placed=6, toplace=7, rec_pl=12, rec_bb=10, cand=4419)


def run(flip):
    env = dict(os.environ)
    if flip:
        env["FLIP_INDEX"] = flip
    out = {}
    r = subprocess.run(["python3", "reconstruct.py", "0.0", "0"],
                       capture_output=True, text=True, env=env, timeout=600)
    out["rec"] = r.stdout + r.stderr
    with open("_r1.log", "w") as fh:
        p = subprocess.Popen(["python3", "-u", "rigid1_candidates.py"],
                             stdout=fh, stderr=subprocess.STDOUT, env=env)
        try:
            p.wait(timeout=LIMIT)
            out["finished"] = True
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
            out["finished"] = False
    out["r1"] = open("_r1.log").read()
    return out


def parse(out):
    d = {"finished": out.get("finished")}
    m = re.search(r"placed points (\d+); branches to place (\d+)", out["r1"])
    if m:
        d["placed"], d["toplace"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"records: (\d+) to a placed point, (\d+) between two branches", out["r1"])
    if m:
        d["rec_pl"], d["rec_bb"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"candidate new points (\d+)", out["r1"])
    if m:
        d["cand"] = int(m.group(1))
    m = re.search(r"RESULT positions (\d+)\s+max err ([\d.e+-]+) = ([\d.]+)%", out["rec"])
    if m:
        d["positions"], d["err"] = int(m.group(1)), float(m.group(3))
    return d


def classify(d):
    changed = [k for k, v in BASE.items() if k in d and d[k] != v]
    if not d.get("finished"):
        return "LOUD", "enumeration did not finish in %ds" % LIMIT
    if changed:
        return "LOUD", "structure changed: " + ", ".join(
            "%s %s->%s" % (k, BASE[k], d[k]) for k in changed)
    if d.get("err", 0.0) > BASE_ERR + 1.0:
        return "SILENT", "structure intact, geometry off by %.1f%%" % d["err"]
    return "ABSORBED", "no structural change, geometry unchanged"


BASE_ERR = 10.6762

if __name__ == "__main__":
    keys = np.load("data/data_E.npz")["keys"]
    names = ["%s^%d" % ("ABCDEFGH"[int(k[0])], int(k[1])) for k in keys]
    which = sys.argv[1] if len(sys.argv) > 1 else "systematic"
    n = {"systematic": M, "local": 96, "single": 1}[which]
    print("### %s flip, n = %d of %d samples, delta = +1" % (which, n, M))
    print("### baseline: P=6, to place 7, records 12+10, candidates 4419\n")
    print("%-6s %-9s %s" % ("branch", "verdict", "detail"))
    tally = {}
    for b, nm in enumerate(names):
        try:
            d = parse(run("%d,1,%d" % (b, n)))
        except subprocess.TimeoutExpired:
            d = {"finished": False}
        v, det = classify(d)
        tally[v] = tally.get(v, 0) + 1
        print("%-6s %-9s %s" % (nm, v, det), flush=True)
    print("\ntally:", tally)
