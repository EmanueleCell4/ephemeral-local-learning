"""
PROJECT GENESIS - Esperimento 0
================================

Domanda: sul tuo MacBook M3, conviene GENERARE i pesi al volo da un seme
invece di LEGGERLI dalla memoria?

Analogia: per usare un calzino puoi
  - andarlo a prendere nell'armadio (LEGGERE dalla memoria), oppure
  - fabbricarlo sul momento con la macchinetta e il biglietto (GENERARE dal seme).
Questo test misura quale dei due e' piu' veloce sul TUO chip, al crescere
del numero di calzini.

Come si esegue (Terminale del Mac):
    python3 -m venv ~/genesis
    source ~/genesis/bin/activate
    pip install mlx
    python exp0_bench.py

Il test controlla anche da solo di non barare: i pesi generati e quelli letti
devono dare lo STESSO risultato. Se non e' cosi', il test lo dice.
"""

import csv
import platform
import sys
import time

try:
    import mlx.core as mx
except Exception as e:
    print("Errore nel caricare MLX. Incolla questo messaggio a Claude:")
    print(f"Python {sys.version}")
    print(f"{type(e).__name__}: {e}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Il "biglietto con le istruzioni": una funzione che, dato un seme e la
# posizione (i, j), produce sempre lo stesso peso, senza salvarlo da nessuna parte.
# ---------------------------------------------------------------------------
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
    // Arrotondato a 16 bit, cosi' e' identico al peso salvato in memoria.
    return float(half(v));
}
"""

# LEGGERE: ogni thread calcola un'uscita leggendo i pesi dalla memoria.
READ_SRC = """
    uint i = thread_position_in_grid.x;
    uint n = (uint)N;
    if (i >= n) return;
    float acc = 0.0f;
    for (uint j = 0; j < n; ++j) {
        acc += float(Wt[j * n + i]) * x[j];
    }
    out[i] = acc;
"""

# GENERARE: stesso calcolo, ma ogni peso viene creato al volo dal seme.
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

# RIEMPIRE: scrive in memoria gli stessi pesi che GENERARE crea al volo
# (serve per il test LEGGERE e per il controllo anti-imbroglio).
FILL_SRC = """
    uint e = thread_position_in_grid.x;
    uint n = (uint)N;
    if (e >= n * n) return;
    uint i = e % n;
    uint j = e / n;
    Wt[e] = half(gen_weight(i, j, n, (uint)SEED));
"""

read_kernel = mx.fast.metal_kernel(
    name="genesis_read", input_names=["Wt", "x"], output_names=["out"],
    source=READ_SRC, header=HEADER,
)
gen_kernel = mx.fast.metal_kernel(
    name="genesis_gen", input_names=["x"], output_names=["out"],
    source=GEN_SRC, header=HEADER,
)
fill_kernel = mx.fast.metal_kernel(
    name="genesis_fill", input_names=["x"], output_names=["Wt"],
    source=FILL_SRC, header=HEADER,
)

SEED = 1234
THREADS = 256


def run_read(Wt, x, n):
    return read_kernel(
        inputs=[Wt, x], template=[("N", n)],
        grid=(n, 1, 1), threadgroup=(min(THREADS, n), 1, 1),
        output_shapes=[(n,)], output_dtypes=[mx.float32],
    )[0]


def run_gen(x, n):
    return gen_kernel(
        inputs=[x], template=[("N", n), ("SEED", SEED)],
        grid=(n, 1, 1), threadgroup=(min(THREADS, n), 1, 1),
        output_shapes=[(n,)], output_dtypes=[mx.float32],
    )[0]


def make_weights(x, n):
    return fill_kernel(
        inputs=[x], template=[("N", n), ("SEED", SEED)],
        grid=(n * n, 1, 1), threadgroup=(THREADS, 1, 1),
        output_shapes=[(n * n,)], output_dtypes=[mx.float16],
    )[0]


def bench(fn, reps):
    for _ in range(3):          # riscaldamento
        mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(reps):
        mx.eval(fn())
    return (time.perf_counter() - t0) / reps


def main():
    sizes = [256, 512, 1024, 2048, 4096, 8192]
    print("=" * 72)
    print("PROJECT GENESIS - Esperimento 0: leggere i pesi o generarli?")
    print(f"Macchina: {platform.machine()} | macOS {platform.mac_ver()[0]} | MLX {mx.__version__}")
    print("=" * 72)
    print(f"{'pesi':>12} {'memoria':>9} {'leggere':>10} {'generare':>10} {'vincitore':>14} {'controllo':>10}")

    rows = []
    for n in sizes:
        x = mx.random.normal((n,))
        mx.eval(x)
        Wt = make_weights(x, n)
        mx.eval(Wt)

        # Controllo anti-imbroglio: stessi pesi => stesso risultato.
        y_read = run_read(Wt, x, n)
        y_gen = run_gen(x, n)
        diff = mx.max(mx.abs(y_read - y_gen)).item()
        scale = max(mx.max(mx.abs(y_read)).item(), 1e-6)
        ok = diff / scale < 1e-4

        reps = 50 if n <= 2048 else 10
        t_read = bench(lambda: run_read(Wt, x, n), reps)
        t_gen = bench(lambda: run_gen(x, n), reps)

        n_weights = n * n
        mb = n_weights * 2 / 1e6
        ratio = t_read / t_gen
        winner = f"GENERA x{ratio:.1f}" if ratio > 1 else f"LEGGE x{1 / ratio:.1f}"
        print(f"{n_weights:>12,} {mb:>7.1f}MB {t_read * 1e3:>8.3f}ms {t_gen * 1e3:>8.3f}ms "
              f"{winner:>14} {'OK' if ok else 'ERRORE':>10}")
        rows.append({
            "n": n, "pesi": n_weights, "memoria_MB": round(mb, 2),
            "leggere_ms": round(t_read * 1e3, 4), "generare_ms": round(t_gen * 1e3, 4),
            "rapporto_leggere_su_generare": round(ratio, 3), "controllo": "OK" if ok else "ERRORE",
        })
        del Wt

    with open("results_exp0.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 72)
    if any(r["controllo"] == "ERRORE" for r in rows):
        print("ATTENZIONE: il controllo anti-imbroglio e' fallito. I tempi NON sono affidabili.")
        print("Incolla tutto questo output a Claude.")
        return

    gen_wins = [r for r in rows if r["rapporto_leggere_su_generare"] > 1]
    if not gen_wins:
        print("RISULTATO: su questo chip LEGGERE e' sempre piu' veloce di GENERARE.")
        print("Tradotto: l'armadio e' piu' comodo della macchinetta, a ogni dimensione.")
    else:
        first = gen_wins[0]
        best = max(rows, key=lambda r: r["rapporto_leggere_su_generare"])
        print(f"RISULTATO: GENERARE batte LEGGERE da circa {first['memoria_MB']} MB di pesi in su.")
        print(f"Miglior caso: generare e' {best['rapporto_leggere_su_generare']:.1f} volte piu' veloce "
              f"({best['pesi']:,} pesi).")
        print("Tradotto: quando l'armadio diventa troppo grande, fabbricare il calzino")
        print("al momento costa meno che andarlo a cercare.")
    print("Risultati salvati in results_exp0.csv. Incolla questo output a Claude.")


if __name__ == "__main__":
    main()
