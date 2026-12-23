import glob, re, os, ast, math
from collections import defaultdict

logs = sorted(glob.glob(os.path.expanduser("~/Baseline/DATTF/b_*_train.log")))
DEV_RE = re.compile(r"\{'dev_F1':.*?\}")
TEST_RE = re.compile(r"\{'test_F1':.*?\}")

rows = {}
for lg in logs:
    run = os.path.basename(lg)[2:-10]
    txt = open(lg, errors='ignore').read()
    devs = [ast.literal_eval(m.group(0)) for m in DEV_RE.finditer(txt)]
    tests = [ast.literal_eval(m.group(0)) for m in TEST_RE.finditer(txt)]
    best_dev = max(devs, key=lambda d: d['dev_F1']) if devs else None
    test = tests[-1] if tests else None
    rows[run] = dict(epochs=len(devs), best_dev=best_dev, test=test,
                     done=test is not None)

print("%-14s %4s %8s %8s | %8s %8s %8s %8s" % (
    "run", "ep", "devF1", "devIgn", "testF1", "testIgn", "testLT", "testInter"))
for run in sorted(rows):
    r = rows[run]; bd = r['best_dev']; ts = r['test']
    dv = "%.2f" % bd['dev_F1'] if bd else "-"
    di = "%.2f" % bd['dev_F1_ign'] if bd else "-"
    tf = "%.2f" % ts['test_F1'] if ts else "(run)"
    ti = "%.2f" % ts['test_F1_ign'] if ts else "-"
    tl = "%.2f" % ts['test_f1_long_tail'] if ts else "-"
    te = "%.2f" % ts['test_f1_inter'] if ts else "-"
    print("%-14s %4d %8s %8s | %8s %8s %8s %8s" % (run, r['epochs'], dv, di, tf, ti, tl, te))


def stat(vals):
    n = len(vals)
    if n == 0: return None
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    return m, sd, n

groups = defaultdict(list)
for run, r in rows.items():
    if r['test']:
        cfg = re.sub(r'_s\d+$', '', run)
        groups[cfg].append(r['test']['test_F1'])
print("\n=== completed-seed test F1 mean+/-std ===")
for cfg in sorted(groups):
    s = stat(groups[cfg])
    print("%-12s n=%d  %.2f +/- %.2f  %s" % (cfg, s[2], s[0], s[1], sorted(groups[cfg])))
