"""CPU timing. Usage: python tests/benchmark_cpu.py [optional_recording.edf]"""
import os, platform, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from inference import SleepScorer

scorer = SleepScorer()
print("CPU:", platform.processor() or platform.machine(), "| torch threads:", torch.get_num_threads(), "| torch", torch.__version__)
x = np.random.randn(1, 3000).astype(np.float32) * 20           # one 30-s epoch (timing does not depend on content)
for _ in range(10): scorer.predict_epochs(x)                    # warm-up
t = []
for _ in range(100):
    t0 = time.perf_counter(); scorer.predict_epochs(x); t.append((time.perf_counter() - t0) * 1000)
print(f"One 30-s epoch (model only), 100 runs: median {statistics.median(t):.1f} ms | mean {statistics.mean(t):.1f} ms | max {max(t):.1f} ms")
if len(sys.argv) > 1:
    r = scorer.score_file(sys.argv[1])
    tm = r["timing"]
    print(f"Whole recording ({r['n_epochs']} epochs, {r['hours']} h): read+preprocess {tm['read_and_preprocess_s']} s, "
          f"model {tm['model_s']} s, total {tm['total_s']} s  ({1000*tm['model_s']/r['n_epochs']:.1f} ms/epoch)")
