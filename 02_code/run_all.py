"""Re-run every script cited in the Supplementary Materials (check5-check21, check27 to check29), four at a time, and compare the number of
passed checks with the number printed in the code index. Usage: python run_all.py [output folder]. Exit code 0 = all agree."""
import os, pathlib, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
EXPECTED = {5: 14, 6: 18, 7: 8, 8: 13, 9: 11, 10: 5, 11: 9, 12: 9, 13: 13, 14: 10, 15: 6, 16: 2, 17: 4, 18: 3, 19: 3, 20: 3, 21: 11, 27: 10, 28: 11, 29: 9}
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}      # one thread each: much faster overall
here = pathlib.Path(__file__).resolve().parent; out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
def run(n):
    f = next(here.glob("check%d_*.py" % n)); t = time.time()
    r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, encoding="utf-8", env=ENV)
    if out: out.mkdir(parents=True, exist_ok=True); (out / (f.stem + ".out.txt")).write_text(r.stdout, encoding="utf-8")
    good = r.returncode == 0 and "[FAIL]" not in r.stdout and r.stdout.count("[PASS]") == EXPECTED[n]
    return n, f.stem, r.stdout.count("[PASS]"), good, time.time() - t, r.stderr[-300:] if r.returncode else ""
with ThreadPoolExecutor(4) as ex: res = list(ex.map(run, EXPECTED))
for n, name, k, good, dt, err in res: print("%-4s %-40s %2d of %2d checks  %4.0f s %s" % ("OK" if good else "BAD", name, k, EXPECTED[n], dt, err))
print("TOTAL: %d checks in %d scripts; %d scripts disagree" % (sum(r[2] for r in res), len(res), sum(not r[3] for r in res)))
sys.exit(any(not r[3] for r in res))
