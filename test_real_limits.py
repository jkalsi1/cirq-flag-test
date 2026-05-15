#!/usr/bin/env python3
"""
Finds the n boundary where flag=True (copy) OOMs on actual physical RAM
while flag=False succeeds — no artificial memory caps.

Sweeps n upward from START_N, running each test in a subprocess with a
timeout to avoid hanging the machine on swap thrashing.
"""

import subprocess
import sys
import textwrap
import time

import matplotlib.pyplot as plt
import psutil

START_N = 25
MAX_N = 30

# I use MacOS with 16gb ram -> difficult to disable
# disk swap so set a timeout instead to detect out of RAM

TIMEOUT = 60  # seconds

TEMPLATE = textwrap.dedent("""
    import sys
    import numpy as np
    from cirq.sim.state_vector_simulation_state import _BufferedStateVector

    n = {n}
    flag = {flag}

    # Fully-written state vector: every amplitude physically backed
    # in RAM because vals are assigned via rng.random(...),
    # matching what qsim produces after a real simulation.
    rng = np.random.default_rng(5)
    flat = rng.random(2 * 2**n, dtype=np.float32).view(np.complex64)
    flat /= np.linalg.norm(flat)
    sv = flat.reshape(tuple([2] * n))

    try:
        bsv = _BufferedStateVector.create(
            initial_state=sv,
            qid_shape=tuple([2] * n),
            dtype=np.complex64,
            should_preserve_initial_state=flag,
        )
        print("SUCCEEDED")
        sys.exit(0)
    except MemoryError as exc:
        print(f"OOM: {{exc}}")
        sys.exit(42)
""")

def fmt_result(status: str, t: time):
    if status == "ok":
        return f"ok           ({t:.2f}s)"
    elif status == "oom":
        return f"OOM  ✓       ({t:.2f}s)"
    elif status == "timeout":
        return f"TIMEOUT      (>{TIMEOUT}s)"
    else:
        return status


def run(n: int, flag: bool) -> tuple[str, float]:
    """Returns (status, elapsed_seconds). Status: 'ok' | 'oom' | 'timeout' | 'error'."""
    t0 = time.time()
    try:
        result = subprocess.run(
            [sys.executable, "-c", TEMPLATE.format(n=n, flag=flag)],
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
        elapsed = time.time() - t0
        if result.returncode == 0:
            return "ok", elapsed
        elif result.returncode == 42:
            return "oom", elapsed
        else:
            last_err = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "unknown"
            return f"error: {last_err}", elapsed
    except subprocess.TimeoutExpired:
        return "timeout", TIMEOUT


vm = psutil.virtual_memory()
print(f"Total RAM               : {vm.total / 2**30:.1f} GB")
print(f"Available               : {vm.available / 2**30:.1f} GB")
print(f"Timeout                 : {TIMEOUT}s per test")
print(f"Range (# qubits)        : n = {START_N} to {MAX_N}\n")
print(f"{'n':>3}  {'sv size':>8}  {'flag=True':>22}  {'flag=False':>22}")
print("-" * 63)

ns = []
times_true = []
times_false = []

for n in range(START_N, MAX_N + 1):
    sv_gb = 2**n * 8 / 2**30

    status_true, t_true = run(n, True)
    status_false, t_false = run(n, False)



    print(f"{n:>3}  {sv_gb:>6.1f} GB  {fmt_result(status_true, t_true):>22}  {fmt_result(status_false, t_false):>22}")

    # Record plottable points (timeouts recorded as TIMEOUT sentinel)
    ns.append(n)
    times_true.append(t_true if status_true != "timeout" else TIMEOUT)
    times_false.append(t_false if status_false != "timeout" else TIMEOUT)

    if "timeout" in status_true and "timeout" in status_false:
        print("\nBoth tests timing out — stopping to protect the machine.")
        break

# ── Plot ──────────────────────────────────────────────────────────────────────
plottable_true  = list(zip(ns, times_true))
plottable_false = list(zip(ns, times_false))

fig, ax = plt.subplots(figsize=(8, 5))

if plottable_true:
    ax.plot(*zip(*plottable_true),  marker="o", label="flag=True  (copy + buffer)", color="tab:red")
if plottable_false:
    ax.plot(*zip(*plottable_false), marker="o", label="flag=False (no copy, lazy buffer)", color="tab:blue")

ax.set_xlabel("Number of qubits (n)")
ax.set_ylabel("Time (s)")
ax.set_title("StateVectorSimulationState construction time\nshould_preserve_initial_state=True vs False")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xticks(ns)

out = "/tmp/oom_boundary_plot.png"
plt.tight_layout()
plt.savefig(out, dpi=150)
print(f"\nPlot saved to {out}")
subprocess.run(["open", out])

