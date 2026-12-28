"""
Run every comparison test on every results file (or on the files given):

    python stat_tests/run_all_tests.py [results/.../forecasts.pkl ...]

  dm.py        Diebold-Mariano, pairwise and against each GL, by subset of days
  spa.py       Hansen's SPA test, every model as the benchmark
  mcs.py       model confidence set (T_R and T_max)
  mz.py        Mincer-Zarnowitz regressions and encompassing
  yearly.py    year-by-year winners and % vs GL
  episodes.py  high-vol periods with an episode bootstrap

Output: a tests/ folder next to each forecasts.pkl. SPA and MCS take a few minutes per file (2000 bootstrap draws per
subset; set SPA_B=500 for a quick look).
"""
import os, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, dm, spa, mcs, mz, yearly, episodes  # noqa: E402

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for pk in C.result_files(sys.argv[1:]):
        t0 = time.time()
        print(f"\n##### {pk}")
        for mod in (dm, yearly, episodes, mz, spa, mcs):
            mod.run(pk)
        print(f"##### done in {(time.time() - t0) / 60:.1f} min -> {C.out_dir(pk)}")
