"""
PROJECT GENESIS - Esperimento 0c
================================

Due correzioni rispetto allo 0b:
  1. MACCHINETTA EFFICIENTE: un solo numero casuale da 32 bit produce 8 pesi da 4 bit
     (prima ne produceva 1 solo e buttava il resto).
  2. CONTATORE COMPLETO: misura il consumo di TUTTO il Mac leggendo la batteria,
     quindi conta anche la memoria (la "camminata fino all'armadio").
     Per questo il Mac deve essere SCOLLEGATO dalla corrente durante la misura.

Come si esegue (Terminale, cartella Download):
    source ~/mlx-env/bin/activate
    python exp0c_bench.py
Non serve la password.
"""

import csv
import platform
import re
import statistics
import subprocess
import sys
import threading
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
inline float gen_weight(uint i, uint j, uint n, uint seed) {
    uint h = hash_u32(j * n + i + seed * 0x9E3779B9U);
    float v = float(h) * (1.0f / 4294967296.0f) * 2.0f - 1.0f;
    return float(half(v));
}
inline uint gen_word(uint i, uint jb, uint n, uint seed) {
    return hash_u32(jb * n + i + seed * 0x9E3779B9U);
}
"""

READ16_SRC = """
    uint i = thread_position_in_grid.x; uint n = (uint)N;
    if (i >= n) return;
    float acc = 0.0f;
    for (uint j = 0; j < n; ++j) acc += float(Wt[j * n + i]) * x[j];
    out[i] = acc;
"""

READ4_SRC = """
    uint i = thread_position_in_grid.x; uint n = (uint)N;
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

# Macchinetta SEMPLICE: un numero casuale per ogni peso
GEN1_SRC = """
    uint i = thread_position_in_grid.x; uint n = (uint)N;
    if (i >= n) return;
    float acc = 0.0f;
    for (uint j = 0; j < n; ++j) acc += gen_weight(i, j, n, (uint)SEED) * x[j];
    out[i] = acc;
"""

# Macchinetta EFFICIENTE: un numero casuale per 8 pesi da 4 bit.
# Identica a READ4, tranne che la parola viene CALCOLATA invece che LETTA.
GEN8_SRC = """
    uint i = thread_position_in_grid.x; uint n = (uint)N;
    if (i >= n) return;
    float acc = 0.0f;
    for (uint jb = 0; jb < n / 8; ++jb) {
        uint word = gen_word(i, jb, n, (uint)SEED);
        for (uint k = 0; k < 8; ++k) {
            float w = float((word >> (4 * k)) & 15u) * (2.0f / 15.0f) - 1.0f;
            acc += w * x[jb * 8 + k];
        }
    }
    out[i] = acc;
"""

FILL16_SRC = """
    uint e = thread_position_in_grid.x; uint n = (uint)N;
    if (e >= n * n) return;
    Wt[e] = half(gen_weight(e % n, e / n, n, (uint)SEED));
"""

# L'armadio a 4 bit contiene ESATTAMENTE le parole che la macchinetta efficiente calcola.
FILL4_SRC = """
    uint e = thread_position_in_grid.x; uint n = (uint)N;
    if (e >= (n / 8) * n) return;
    Wq[e] = gen_word(e % n, e / n, n, (uint)SEED);
"""


def kernel(name, ins, outs, src):
    return mx.fast.metal_kernel(name=name, input_names=ins, output_names=outs,
                                source=src, header=HEADER)


K = {
    "read16": kernel("c_read16", ["Wt", "x"], ["out"], READ16_SRC),
    "read4": kernel("c_read4", ["Wq", "x"], ["out"], READ4_SRC),
    "gen1": kernel("c_gen1", ["x"], ["out"], GEN1_SRC),
    "gen8": kernel("c_gen8", ["x"], ["out"], GEN8_SRC),
    "fill16": kernel("c_fill16", ["x"], ["Wt"], FILL16_SRC),
    "fill4": kernel("c_fill4", ["x"], ["Wq"], FILL4_SRC),
}
SEED, TG, TRIALS = 1234, 256, 7


def vec(name, inputs, n):
    return K[name](inputs=inputs, template=[("N", n), ("SEED", SEED)],
                   grid=(n, 1, 1), threadgroup=(min(TG, n), 1, 1),
                   output_shapes=[(n,)], output_dtypes=[mx.float32])[0]


def fill(name, x, n, size, dtype):
    return K[name](inputs=[x], template=[("N", n), ("SEED", SEED)],
                   grid=(size, 1, 1), threadgroup=(TG, 1, 1),
                   output_shapes=[(size,)], output_dtypes=[dtype])[0]


def same(a, b):
    diff = mx.max(mx.abs(a - b)).item()
    return diff / max(mx.max(mx.abs(b)).item(), 1e-6) < 1e-4


def bench(fn):
    for _ in range(3):
        mx.eval(fn())
    t0 = time.perf_counter(); mx.eval(fn()); est = time.perf_counter() - t0
    reps = max(10, int(0.25 / max(est, 1e-6)))
    samples = []
    for _ in range(TRIALS):
        t0 = time.perf_counter()
        for _ in range(reps):
            mx.eval(fn())
        samples.append((time.perf_counter() - t0) / reps)
    med = statistics.median(samples)
    return med, (statistics.quantiles(samples, n=4)[2] - statistics.quantiles(samples, n=4)[0]) / med


# ------------------------------------------------------------- batteria
def battery():
    """Ritorna (collegato_alla_corrente, potenza_mW) leggendo la batteria del Mac."""
    try:
        out = subprocess.run(["ioreg", "-rn", "AppleSmartBattery"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None, None
    ext = re.search(r'"ExternalConnected"\s*=\s*(Yes|No)', out)
    amp = re.search(r'"InstantAmperage"\s*=\s*(\d+)', out) or re.search(r'"Amperage"\s*=\s*(\d+)', out)
    volt = re.search(r'"Voltage"\s*=\s*(\d+)', out)
    if not (ext and amp and volt):
        return None, None
    a = int(amp.group(1))
    if a >= 2 ** 63:
        a -= 2 ** 64
    return ext.group(1) == "Yes", abs(a) * int(volt.group(1)) / 1000.0


def sample_power(seconds, work=None):
    """Campiona la potenza del Mac per `seconds`, mentre esegue `work` (o resta a riposo)."""
    readings, stop = [], threading.Event()

    def sampler():
        while not stop.is_set():
            _, p = battery()
            if p is not None:
                readings.append((time.perf_counter(), p))
            time.sleep(0.5)

    th = threading.Thread(target=sampler, daemon=True)
    t_start = time.perf_counter()
    th.start()
    calls = 0
    end = t_start + seconds
    while time.perf_counter() < end:
        if work is None:
            time.sleep(0.05)
        else:
            mx.eval(work()); calls += 1
    elapsed = time.perf_counter() - t_start
    stop.set(); th.join()
    # scarta la prima meta' (la batteria aggiorna con ritardo)
    late = [p for (t, p) in readings if t - t_start > seconds / 2]
    power = statistics.median(late) if late else None
    return power, (elapsed / calls if calls else None)


def energy_section(n):
    print("\n" + "=" * 92)
    print("MISURA DELL'ENERGIA DI TUTTO IL MAC (anche la memoria)")
    plugged, p = battery()
    if plugged is None:
        print("Non riesco a leggere la batteria su questo Mac: salto la misura.")
        return None
    if plugged:
        print(">>> STACCA ORA IL CARICATORE. Aspetto fino a 60 secondi...")
        for _ in range(30):
            time.sleep(2)
            plugged, _ = battery()
            if not plugged:
                break
        if plugged:
            print("Il caricatore e' ancora collegato: salto la misura dell'energia.")
            return None
    print("Caricatore staccato. Non toccare il Mac per circa 2 minuti.\n")

    x = mx.random.normal((n,))
    Wt = fill("fill16", x, n, n * n, mx.float16)
    Wq = fill("fill4", x, n, (n // 8) * n, mx.uint32)
    mx.eval(x, Wt, Wq)
    tests = [
        ("leggere 16 bit", lambda: vec("read16", [Wt, x], n)),
        ("leggere 4 bit", lambda: vec("read4", [Wq, x], n)),
        ("generare semplice", lambda: vec("gen1", [x], n)),
        ("generare efficiente", lambda: vec("gen8", [x], n)),
    ]
    results = []
    print(f"{'metodo':>20} {'tempo':>10} {'potenza in piu':>15} {'energia/calcolo':>16}")
    for name, fn in tests:
        idle, _ = sample_power(8)            # riposo: misura il consumo di base
        load, t_call = sample_power(15, fn)  # lavoro
        if idle is None or load is None or t_call is None:
            print(f"{name:>20}  misura non riuscita")
            continue
        extra = max(load - idle, 0.0)       # mW consumati IN PIU' rispetto al riposo
        uj = extra * t_call * 1e3           # mW * s * 1000 = microjoule
        results.append({"metodo": name, "tempo_ms": round(t_call * 1e3, 4),
                        "potenza_extra_W": round(extra / 1000, 3), "energia_uJ": round(uj, 1)})
        print(f"{name:>20} {t_call * 1e3:>8.3f}ms {extra / 1000:>12.2f} W {uj:>13.1f} uJ")
    print("Puoi ricollegare il caricatore.")
    return results


# ------------------------------------------------------------- principale
def main():
    sizes = [1024, 2048, 4096, 8192, 16384]
    print("=" * 92)
    print("PROJECT GENESIS - Esperimento 0c: macchinetta efficiente + contatore completo")
    print(f"Macchina: {platform.machine()} | macOS {platform.mac_ver()[0]} | MLX {mx.__version__}")
    print("Consiglio: altre app chiuse. Il test dura circa 4-5 minuti.")
    print("=" * 92)
    print(f"{'pesi':>13} {'leggere16':>10} {'leggere4':>10} {'gen semplice':>13} {'gen efficiente':>15} "
          f"{'eff. vs 4bit':>13} {'rumore':>7} {'controllo':>10}")
    rows = []
    for n in sizes:
        x = mx.random.normal((n,))
        Wt = fill("fill16", x, n, n * n, mx.float16)
        Wq = fill("fill4", x, n, (n // 8) * n, mx.uint32)
        mx.eval(x, Wt, Wq)
        ok = same(vec("gen1", [x], n), vec("read16", [Wt, x], n)) and \
             same(vec("gen8", [x], n), vec("read4", [Wq, x], n))
        t16, s16 = bench(lambda: vec("read16", [Wt, x], n))
        t4, s4 = bench(lambda: vec("read4", [Wq, x], n))
        tg1, s1 = bench(lambda: vec("gen1", [x], n))
        tg8, s8 = bench(lambda: vec("gen8", [x], n))
        noise = max(s16, s4, s1, s8)
        r = t4 / tg8
        verdict = f"VINCE x{r:.2f}" if r >= 1 else f"perde x{1 / r:.2f}"
        print(f"{n * n:>13,} {t16 * 1e3:>8.3f}ms {t4 * 1e3:>8.3f}ms {tg1 * 1e3:>11.3f}ms "
              f"{tg8 * 1e3:>13.3f}ms {verdict:>13} {noise * 100:>6.0f}% {'OK' if ok else 'ERRORE':>10}")
        rows.append({"n": n, "pesi": n * n, "leggere16_ms": round(t16 * 1e3, 4),
                     "leggere4_ms": round(t4 * 1e3, 4), "gen_semplice_ms": round(tg1 * 1e3, 4),
                     "gen_efficiente_ms": round(tg8 * 1e3, 4), "eff_vs_4bit": round(r, 3),
                     "rumore_pct": round(noise * 100, 1), "controllo": "OK" if ok else "ERRORE"})
        del Wt, Wq
        time.sleep(3)   # lascia raffreddare il chip

    with open("results_exp0c.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print("=" * 92)
    if any(r["controllo"] == "ERRORE" for r in rows):
        print("ATTENZIONE: controllo anti-imbroglio fallito. Incolla tutto a Claude.")
        return
    big = rows[-1]
    print(f"Armadio piu' grande ({big['pesi']:,} pesi): la macchinetta EFFICIENTE "
          f"{'BATTE' if big['eff_vs_4bit'] >= 1 else 'PERDE CONTRO'} l'armadio a 4 bit "
          f"(x{max(big['eff_vs_4bit'], 1 / big['eff_vs_4bit']):.2f}).")
    print("Colonna 'rumore': sotto il 10% il numero e' solido.")

    energy = energy_section(8192)
    if energy:
        with open("results_exp0c_energia.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(energy[0].keys()))
            w.writeheader(); w.writerows(energy)
    print("\nRisultati salvati. Incolla tutto questo output a Claude.")


if __name__ == "__main__":
    main()
