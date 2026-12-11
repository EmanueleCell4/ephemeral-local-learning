"""
PROJECT GENESIS - Esperimento 0b
================================

Rende solido il risultato dell'esperimento 0:
  1. ripete ogni misura 5 volte (per togliere il rumore);
  2. aggiunge l'avversario piu' duro: pesi a 4 bit (un "armadio" 4 volte piu' leggero);
  3. misura l'ENERGIA, non solo il tempo (opzione --energia).

Come si esegue (Terminale, nella cartella Download):
    source ~/mlx-env/bin/activate
    python exp0b_bench.py             # solo tempi
    python exp0b_bench.py --energia   # tempi + energia (chiede la password del Mac)

Con --energia il Mac chiede la TUA password: serve allo strumento di sistema
"powermetrics" per leggere quanta energia consuma la GPU. Mentre la scrivi
non compaiono caratteri: e' normale.
"""

import csv
import platform
import re
import statistics
import subprocess
import sys
import time

try:
    import mlx.core as mx
except Exception as e:
    print("Errore nel caricare MLX. Incolla questo messaggio a Claude:")
    print(f"Python {sys.version}")
    print(f"{type(e).__name__}: {e}")
    sys.exit(1)

HEADER = """
inline uint hash_u32(uint x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
inline float gen_raw(uint i, uint j, uint n, uint seed) {
    uint h = hash_u32(j * n + i + seed * 0x9E3779B9U);
    return float(h) * (1.0f / 4294967296.0f) * 2.0f - 1.0f;
}
inline float gen_weight(uint i, uint j, uint n, uint seed) {
    return float(half(gen_raw(i, j, n, seed)));
}
inline uint quant4(float v) {
    float q = rint((v + 1.0f) * 0.5f * 15.0f);
    return (uint)clamp(q, 0.0f, 15.0f);
}
"""

# LEGGERE a 16 bit (come nell'esperimento 0)
READ16_SRC = """
    uint i = thread_position_in_grid.x;
    uint n = (uint)N;
    if (i >= n) return;
    float acc = 0.0f;
    for (uint j = 0; j < n; ++j) {
        acc += float(Wt[j * n + i]) * x[j];
    }
    out[i] = acc;
"""

# LEGGERE a 4 bit: 8 pesi impacchettati in un numero da 32 bit
READ4_SRC = """
    uint i = thread_position_in_grid.x;
    uint n = (uint)N;
    if (i >= n) return;
    float acc = 0.0f;
    for (uint jb = 0; jb < n / 8; ++jb) {
        uint word = Wq[jb * n + i];
        for (uint k = 0; k < 8; ++k) {
            float w = float((word >> (4 * k)) & 15u) * (2.0f / 15.0f) - 1.0f;
            acc += w * x[jb * 8 + k];
        }
    }
    out[i] = acc;
"""

# GENERARE i pesi al volo dal seme (come nell'esperimento 0)
GEN_SRC = """
    uint i = thread_position_in_grid.x;
    uint n = (uint)N;
    if (i >= n) return;
    float acc = 0.0f;
    for (uint j = 0; j < n; ++j) {
        acc += gen_weight(i, j, n, (uint)SEED) * x[j];
    }
    out[i] = acc;
"""

FILL16_SRC = """
    uint e = thread_position_in_grid.x;
    uint n = (uint)N;
    if (e >= n * n) return;
    Wt[e] = half(gen_weight(e % n, e / n, n, (uint)SEED));
"""

FILL4_SRC = """
    uint e = thread_position_in_grid.x;
    uint n = (uint)N;
    if (e >= (n / 8) * n) return;
    uint i = e % n;
    uint jb = e / n;
    uint word = 0u;
    for (uint k = 0; k < 8; ++k) {
        word |= quant4(gen_raw(i, jb * 8 + k, n, (uint)SEED)) << (4 * k);
    }
    Wq[e] = word;
"""

def kernel(name, ins, outs, src):
    return mx.fast.metal_kernel(name=name, input_names=ins, output_names=outs,
                                source=src, header=HEADER)

k_read16 = kernel("g_read16", ["Wt", "x"], ["out"], READ16_SRC)
k_read4 = kernel("g_read4", ["Wq", "x"], ["out"], READ4_SRC)
k_gen = kernel("g_gen", ["x"], ["out"], GEN_SRC)
k_fill16 = kernel("g_fill16", ["x"], ["Wt"], FILL16_SRC)
k_fill4 = kernel("g_fill4", ["x"], ["Wq"], FILL4_SRC)

SEED = 1234
TG = 256
TRIALS = 5


def vec_call(k, inputs, n, extra_tpl=()):
    return k(inputs=inputs, template=[("N", n), *extra_tpl],
             grid=(n, 1, 1), threadgroup=(min(TG, n), 1, 1),
             output_shapes=[(n,)], output_dtypes=[mx.float32])[0]


def run_read16(Wt, x, n):
    return vec_call(k_read16, [Wt, x], n)


def run_read4(Wq, x, n):
    return vec_call(k_read4, [Wq, x], n)


def run_gen(x, n):
    return vec_call(k_gen, [x], n, [("SEED", SEED)])


def fill16(x, n):
    return k_fill16(inputs=[x], template=[("N", n), ("SEED", SEED)],
                    grid=(n * n, 1, 1), threadgroup=(TG, 1, 1),
                    output_shapes=[(n * n,)], output_dtypes=[mx.float16])[0]


def fill4(x, n):
    m = (n // 8) * n
    return k_fill4(inputs=[x], template=[("N", n), ("SEED", SEED)],
                   grid=(m, 1, 1), threadgroup=(TG, 1, 1),
                   output_shapes=[(m,)], output_dtypes=[mx.uint32])[0]


def reference4(Wq, x, n):
    """Calcolo di controllo fatto in modo indipendente, con le operazioni normali di MLX."""
    W = Wq.reshape(n // 8, 1, n)
    shifts = (mx.arange(8, dtype=mx.uint32) * 4).reshape(1, 8, 1)
    nib = mx.bitwise_and(mx.right_shift(W, shifts), mx.array(15, dtype=mx.uint32))
    vals = nib.astype(mx.float32) * (2.0 / 15.0) - 1.0
    vals = vals.reshape(n, n)          # riga j, colonna i
    return mx.matmul(x.reshape(1, n), vals).reshape(n)


def close(a, b):
    diff = mx.max(mx.abs(a - b)).item()
    scale = max(mx.max(mx.abs(b)).item(), 1e-6)
    return diff / scale < 1e-3


def time_once(fn, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        mx.eval(fn())
    return (time.perf_counter() - t0) / reps


def bench(fn, reps):
    for _ in range(3):
        mx.eval(fn())
    samples = [time_once(fn, reps) for _ in range(TRIALS)]
    med = statistics.median(samples)
    spread = (max(samples) - min(samples)) / med
    return med, spread


# ---------------------------------------------------------------- energia
def measure_gpu_power(fn, seconds=4):
    """Tiene la GPU occupata con fn mentre powermetrics misura la potenza (mW)."""
    n_samples = int(seconds * 5)
    proc = subprocess.Popen(
        ["sudo", "-n", "powermetrics", "--samplers", "gpu_power", "-i", "200", "-n", str(n_samples)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    while proc.poll() is None:
        mx.eval(fn())
    out = proc.stdout.read()
    vals = [float(v) for v in re.findall(r"GPU (?:HW )?Power:\s*([\d.]+)\s*mW", out)]
    if not vals:
        err = proc.stderr.read().strip()
        return None, err or out[-500:]
    return statistics.median(vals), None


def energy_section(n):
    print("\nMisura dell'energia (alcuni secondi per prova)...")
    if subprocess.run(["sudo", "-v"]).returncode != 0:
        print("Password non accettata: salto la misura dell'energia.")
        return None
    x = mx.random.normal((n,))
    Wt = fill16(x, n)
    Wq = fill4(x, n)
    mx.eval(x, Wt, Wq)
    tests = {
        "leggere 16 bit": lambda: run_read16(Wt, x, n),
        "leggere 4 bit": lambda: run_read4(Wq, x, n),
        "generare": lambda: run_gen(x, n),
    }
    results = {}
    for name, fn in tests.items():
        t, _ = bench(fn, 20)
        p, err = measure_gpu_power(fn)
        if p is None:
            print(f"Non riesco a leggere la potenza per '{name}'. Dettagli per Claude:\n{err}")
            return None
        results[name] = (t, p, p * t * 1e3)   # mW * s * 1000 = microjoule
    print(f"{'metodo':>16} {'tempo':>10} {'potenza GPU':>12} {'energia/calcolo':>16}")
    for name, (t, p, uj) in results.items():
        print(f"{name:>16} {t * 1e3:>8.3f}ms {p:>9.0f} mW {uj:>13.1f} uJ")
    return results


# ---------------------------------------------------------------- principale
def main():
    want_energy = "--energia" in sys.argv
    sizes = [256, 512, 1024, 2048, 4096, 8192]
    print("=" * 96)
    print("PROJECT GENESIS - Esperimento 0b: leggere (16 o 4 bit) o generare? 5 ripetizioni per misura")
    print(f"Macchina: {platform.machine()} | macOS {platform.mac_ver()[0]} | MLX {mx.__version__}")
    print("=" * 96)
    print(f"{'pesi':>12} {'16bit':>8} {'leggere16':>10} {'leggere4':>10} {'generare':>10} "
          f"{'gen vs 16':>10} {'gen vs 4':>10} {'rumore':>7} {'controllo':>10}")

    rows = []
    for n in sizes:
        x = mx.random.normal((n,))
        Wt = fill16(x, n)
        Wq = fill4(x, n)
        mx.eval(x, Wt, Wq)

        ok16 = close(run_gen(x, n), run_read16(Wt, x, n))
        ok4 = close(run_read4(Wq, x, n), reference4(Wq, x, n))
        ok = ok16 and ok4

        reps = 50 if n <= 2048 else 20
        t16, s16 = bench(lambda: run_read16(Wt, x, n), reps)
        t4, s4 = bench(lambda: run_read4(Wq, x, n), reps)
        tg, sg = bench(lambda: run_gen(x, n), reps)
        noise = max(s16, s4, sg)

        r16, r4 = t16 / tg, t4 / tg
        fmt = lambda r: f"x{r:.2f}" if r >= 1 else f"perde x{1 / r:.2f}"
        print(f"{n * n:>12,} {n * n * 2 / 1e6:>6.1f}MB {t16 * 1e3:>8.3f}ms {t4 * 1e3:>8.3f}ms "
              f"{tg * 1e3:>8.3f}ms {fmt(r16):>10} {fmt(r4):>10} {noise * 100:>6.0f}% "
              f"{'OK' if ok else 'ERRORE':>10}")
        rows.append({"n": n, "pesi": n * n, "MB_16bit": round(n * n * 2 / 1e6, 2),
                     "leggere16_ms": round(t16 * 1e3, 4), "leggere4_ms": round(t4 * 1e3, 4),
                     "generare_ms": round(tg * 1e3, 4), "gen_vs_16": round(r16, 3),
                     "gen_vs_4": round(r4, 3), "rumore_pct": round(noise * 100, 1),
                     "controllo": "OK" if ok else "ERRORE"})
        del Wt, Wq

    with open("results_exp0b.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("=" * 96)
    if any(r["controllo"] == "ERRORE" for r in rows):
        print("ATTENZIONE: il controllo anti-imbroglio e' fallito. I tempi NON sono affidabili.")
        print("Incolla tutto questo output a Claude.")
        return

    big = rows[-1]
    print(f"Con l'armadio piu' grande ({big['pesi']:,} pesi):")
    print(f"  generare contro leggere a 16 bit: {'VINCE' if big['gen_vs_16'] > 1 else 'PERDE'} "
          f"(x{max(big['gen_vs_16'], 1 / big['gen_vs_16']):.2f})")
    print(f"  generare contro leggere a 4 bit:  {'VINCE' if big['gen_vs_4'] > 1 else 'PERDE'} "
          f"(x{max(big['gen_vs_4'], 1 / big['gen_vs_4']):.2f})")
    print("  La colonna 'rumore' dice quanto variano le 5 ripetizioni: sotto il 10% il numero e' solido.")

    if want_energy:
        energy_section(sizes[-1])
    else:
        print("\n(Per misurare anche l'energia: python exp0b_bench.py --energia)")
    print("\nRisultati salvati in results_exp0b.csv. Incolla questo output a Claude.")


if __name__ == "__main__":
    main()
