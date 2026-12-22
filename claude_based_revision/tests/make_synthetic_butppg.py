"""Write a *synthetic* stand-in for BUT PPG v1.0.0 (same folder layout and WFDB headers),
only to test the pipeline end to end without the real data.  Never use it for results.

    python revision/tests/make_synthetic_butppg.py /tmp/fake_butppg
"""
import os
import sys

import numpy as np


def main(root):
    rng = np.random.default_rng(0)
    os.makedirs(root, exist_ok=True)
    recs, ann, info = [], ["ID,Quality,HR"], ["ID,Gender,Age,Height,Weight,Motion"]
    t = np.arange(300) / 30
    for s in range(12):
        hr = rng.uniform(55, 95)
        for m in range(1, 5):
            rid = f"{100 + s:03d}{m:03d}"
            walking = m == 4
            bad = (walking and s not in (3, 8)) or (s == 5 and m == 2) or (s == 10 and m == 1)
            pulse = np.sin(2 * np.pi * hr / 60 * t) + 0.3 * np.sin(4 * np.pi * hr / 60 * t + 0.5)
            noise = rng.normal(0, 1.2 if bad else 0.15, 300)
            drift = (np.cumsum(rng.normal(0, 0.25, 300)) if bad else 0.2 * np.sin(2 * np.pi * 0.2 * t))
            sig = 200 + 20 * (pulse * (0.4 if bad else 1) + noise + drift)
            d = os.path.join(root, rid)
            os.makedirs(d, exist_ok=True)
            dig = np.clip(np.round(sig * 100) + 0, 0, 65535).astype(">u2")     # big-endian, as the original reader decodes
            dig.tofile(os.path.join(d, f"{rid}_PPG.dat"))
            with open(os.path.join(d, f"{rid}_PPG.hea"), "w") as f:
                f.write(f"{rid}_PPG 1 30 300\n{rid}_PPG.dat 16 100(0)/a.u. 16 0 0 0 PPG\n")
            recs.append(f"{rid}/{rid}_PPG")
            ann.append(f"{rid},{0 if bad else 1},{hr:.0f}")
            info.append(f"{rid},{'F' if s % 2 else 'M'},{20 + s},170,70,{1 if walking else 0}")
    open(os.path.join(root, "RECORDS"), "w").write("\n".join(recs) + "\n")
    open(os.path.join(root, "quality-hr-ann.csv"), "w").write("\n".join(ann) + "\n")
    open(os.path.join(root, "subject-info.csv"), "w").write("\n".join(info) + "\n")
    print("synthetic dataset written to", root)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fake_butppg")
