import os, re, subprocess, sys
os.environ["PF_FIELD"] = "iwp"
PY = sys.executable
tag, R, want = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
os.makedirs("pf_iwp_%s" % tag, exist_ok=True)
m = want
for it in range(5):
    r = subprocess.run([PY, "pf.py", str(R), "%.5f" % m, "pf_iwp_%s/pf_cal.obj" % tag, "64", "30000"],
                       capture_output=True, text=True)
    mt = re.search(r"frac_gt05 ([\d.]+)", r.stdout)
    if not mt:
        print(tag, it, "FAIL", r.stdout[-200:], r.stderr[-200:], flush=True)
        break
    v = float(mt.group(1))
    print(tag, it, "mean %.4f -> frac_gt05 %.4f (want %.4f)" % (m, v, want), flush=True)
    if abs(v - want) < 0.004:
        break
    m += (want - v)
print(tag, "CALIBDONE", flush=True)
