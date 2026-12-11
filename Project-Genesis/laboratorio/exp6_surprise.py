"""
PROJECT GENESIS - Esperimento 6: imparare solo dal sorprendente
===============================================================

La rete migliore dell'esp. 5 (8 fogli, squadre da 4) legge 5 MB di Wikipedia una volta.
Per OGNI byte prima indovina (questo costa sempre: e' la "sola inferenza").
Poi IMPARA, ma solo da una parte dei byte:

  tutto         impara da tutti i byte (= esp. 5, squadre da 4: 2,467)
  sorpresa 50%  impara solo dalla meta' dei byte su cui ha sbagliato di piu'
  sorpresa 25%  ... dal quarto piu' sorprendente
  sorpresa 10%  ... dal decimo piu' sorprendente
  sorpresa 2%   ... dal 2% piu' sorprendente
  casuale 10%   impara dal 10% dei byte scelti A CASO   (controllo)
  casuale 2%    impara dal 2% dei byte scelti A CASO    (controllo)
  inferenza     non impara mai: misura il costo della sola previsione

I due "casuale" servono a capire se conta DAVVERO la sorpresa, o solo imparare meno spesso.

Domanda: quanta qualita' si perde, e quanto tempo ed energia si risparmiano?
E' il primo numero sul denominatore dell'Indice Genesis (energia spesa per risultato).

CRITERI FISSATI PRIMA (stampati anche all'avvio):
  C0 validita':      "tutto" deve ridare 2,467 +/- 0,03 (esp. 5)
  C1 anti-imbroglio: ogni versione che impara resta sopra 7,9 bit su byte casuali
  C2 ipotesi:        "sorpresa 10%" perde al massimo 0,05 bit/byte rispetto a "tutto"
                     E impiega al massimo il 60% del tempo di "tutto"
  C3 la sorpresa conta: "sorpresa" batte "casuale" alla stessa percentuale
                     di almeno 0,012 bit/byte (il doppio del rumore dell'esp. 5)

Ripartenza sicura: ogni prova e' salvata appena finisce. Se il Mac si ferma,
rilancia lo stesso comando: le prove gia' fatte vengono saltate.

Come si esegue (circa 2-2,5 ore). Caricatore COLLEGATO, coperchio APERTO, UNA sola copia:
    cd ~/Desktop/Project-Genesis/laboratorio && source ~/mlx-env/bin/activate && caffeinate -dims python exp6_surprise.py
"""

import csv
import math
import os
import re
import statistics
import subprocess
import sys
import time

try:
    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import exp1_learners as E
    from exp5_reach import GroupNet, CTX
except Exception as e:
    print("Errore: servono numpy, mlx, exp1_learners.py ed exp5_reach.py nella stessa cartella.")
    print(f"{type(e).__name__}: {e}")
    sys.exit(1)

LN2 = math.log(2)
GROUP = 4
BATCH = 256
LRS = [3e-4, 1e-3, 3e-3]
SEEDS = [0, 1, 2]
REF_ESP5 = 2.467
OUT = "results_exp6.csv"
FIELDS = ["versione", "lr", "seme", "bit_per_byte", "secondi", "potenza_mW", "fase"]

# nome -> (frazione di byte da cui imparare, modo di scelta)
CONDS = [
    ("tutto", 1.0, "tutto"),
    ("sorpresa 50%", 0.50, "sorpresa"),
    ("sorpresa 25%", 0.25, "sorpresa"),
    ("sorpresa 10%", 0.10, "sorpresa"),
    ("sorpresa 2%", 0.02, "sorpresa"),
    ("casuale 10%", 0.10, "casuale"),
    ("casuale 2%", 0.02, "casuale"),
]


# ------------------------------------------------------------- energia (come esp. 0e)
def telemetry():
    try:
        out = subprocess.run(["ioreg", "-rn", "AppleSmartBattery"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None
    acc = re.search(r'"AccumulatedSystemLoad"=(\d+)', out)
    cnt = re.search(r'"SystemLoadAccumulatorCount"=(\d+)', out)
    if not (acc and cnt):
        return None
    return int(acc.group(1)), int(cnt.group(1))


def power_between(a, b):
    """Consumo medio del Mac (mW) tra due letture del contatore, o None."""
    if a and b and b[1] > a[1]:
        return (b[0] - a[0]) / (b[1] - a[1])
    return None


# ------------------------------------------------------------- una prova
def run(data, frac, mode, lr, seed):
    """Legge i dati una volta. Restituisce (bit/byte, secondi, potenza media mW o None)."""
    mx.random.seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model = GroupNet(GROUP)
    mx.eval(model.parameters())
    opt = optim.Adam(learning_rate=lr)
    step = nn.value_and_grad(model, lambda m, xb, yb: m.losses(xb, yb))

    def predict_each(xb, yb):                       # sola previsione, errore byte per byte
        h = nn.gelu(model.inp(model.emb(xb).reshape(xb.shape[0], -1)))
        for blk in model.blocks:
            h = blk(h)
        logits = model.heads[-1](h)
        return nn.losses.cross_entropy(logits, yb, reduction="none")

    X, Y = E.windows(data, CTX)
    tel0 = telemetry()
    t0 = time.time()
    total = 0.0
    for s in range(0, len(Y), BATCH):
        xb = mx.array(X[s:s + BATCH].astype(np.int32))
        yb = mx.array(Y[s:s + BATCH].astype(np.int32))
        n = yb.shape[0]
        if mode == "tutto":                         # identico all'esp. 5
            (_, top), grads = step(model, xb, yb)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, top)
            total += top.item()
            continue
        each = predict_each(xb, yb)                 # PRIMA misura l'errore (su tutti i byte)
        mx.eval(each)
        err = np.array(each)
        total += float(err.sum())
        if mode == "inferenza":
            continue
        k = max(1, int(round(frac * n)))
        if mode == "sorpresa":
            idx = np.argpartition(-err, k - 1)[:k]  # i k byte con l'errore piu' alto
        else:
            idx = rng.choice(n, size=k, replace=False)
        sel = mx.array(idx.astype(np.int32))
        _, grads = step(model, xb[sel], yb[sel])    # POI impara, solo da quelli
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
    secs = time.time() - t0
    pw = power_between(tel0, telemetry())
    bpb = total / LN2 / len(Y)
    return (bpb if math.isfinite(bpb) else 99.0), secs, pw


# ------------------------------------------------------------- salvataggio e ripartenza
def load_done():
    done = {}
    if os.path.exists(OUT):
        with open(OUT, newline="") as f:
            for r in csv.DictReader(f):
                pw = r.get("potenza_mW") or ""
                done[(r["versione"], float(r["lr"]), int(r["seme"]))] = (
                    float(r["bit_per_byte"]), float(r["secondi"]), float(pw) if pw else None)
    else:
        with open(OUT, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    return done


def save(name, lr, seed, res, fase):
    b, secs, pw = res
    with open(OUT, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow(
            {"versione": name, "lr": lr, "seme": seed, "bit_per_byte": round(b, 4),
             "secondi": round(secs, 1), "potenza_mW": round(pw) if pw else "", "fase": fase})


def main():
    print("=" * 92)
    print("PROJECT GENESIS - Esperimento 6: imparare solo dal sorprendente (8 fogli, squadre da 4, 5 MB)")
    print("=" * 92)
    print("Criteri fissati prima:")
    print("  C0 'tutto' ridà 2,467 +/- 0,03 | C1 tutti sopra 7,9 su byte casuali")
    print("  C2 'sorpresa 10%': perdita <= 0,05 e tempo <= 60% di 'tutto'")
    print("  C3 'sorpresa' batte 'casuale' alla stessa percentuale di almeno 0,012")
    if telemetry() is None:
        print("Nota: contatore di energia non disponibile, misuro solo il tempo.")

    data = E.load_enwik8(5_000_000)
    done = load_done()
    if done:
        print(f"Riprendo: {len(done)} prove gia' fatte, le salto.")

    def get(name, frac, mode, lr, seed, fase, d):
        key = (name, lr, seed)
        if key in done:
            return done[key], True
        res = run(d, frac, mode, lr, seed)
        save(name, lr, seed, res, fase)
        done[key] = res
        return res, False

    # C1: controllo anti-imbroglio
    rnd = os.urandom(30_000)
    for name, frac, mode in CONDS:
        (b, _, _), _ = get(name, frac, mode, 1e-3, 99, "controllo casuale", rnd)
        print(f"Controllo su dati casuali, {name:>13}: {b:.3f}  {'OK' if b > 7.9 else 'ERRORE'}")
        if b <= 7.9:
            print("ATTENZIONE: sotto 7,9 bit su dati casuali. Mi fermo. Incolla tutto a Claude.")
            return

    # riposo: consumo del Mac senza lavoro
    idle = None
    if telemetry() is not None:
        print("\nMisuro il consumo a riposo (2 minuti, non toccare il Mac)...")
        a = telemetry(); time.sleep(120); idle = power_between(a, telemetry())
        print(f"   riposo: {idle / 1000:.2f} W" if idle else "   riposo: misura non riuscita")

    # costo della sola previsione
    (b_inf, t_inf, p_inf), skip = get("inferenza", 0.0, "inferenza", 0.0, 0, "riferimento", data)
    print(f"\n--- inferenza (non impara mai) ---\n   {b_inf:.3f} bit/byte ({t_inf:.0f}s)"
          + ("  [gia' fatta]" if skip else ""))

    summary = {}
    for name, frac, mode in CONDS:
        print(f"\n--- {name} ---")
        best_lr, best_b = None, None
        for lr in LRS:
            (b, secs, _), skip = get(name, frac, mode, lr, 0, "regolazione", data)
            print(f"   lr {lr:<7} -> {b:.3f} bit/byte ({secs:.0f}s)" + ("  [gia' fatta]" if skip else ""))
            if best_b is None or b < best_b:
                best_lr, best_b = lr, b
        runs = [done[(name, best_lr, 0)]]
        for sd in SEEDS[1:]:
            res, skip = get(name, frac, mode, best_lr, sd, "ripetizione", data)
            print(f"   lr {best_lr:<7} seme {sd} -> {res[0]:.3f} bit/byte ({res[1]:.0f}s)"
                  + ("  [gia' fatta]" if skip else ""))
            runs.append(res)
        bs = [r[0] for r in runs]
        ts = [r[1] for r in runs]
        pws = [r[2] for r in runs if r[2]]
        summary[name] = {"b": statistics.mean(bs), "sd": statistics.stdev(bs),
                         "t": statistics.mean(ts), "p": statistics.mean(pws) if pws else None,
                         "lr": best_lr}
        time.sleep(10)

    # ------------------------------------------------------------- riepilogo
    full = summary["tutto"]
    print("\n" + "=" * 92)
    print(f"{'versione':>13} {'bit/byte':>9} {'rumore':>7} {'perdita':>8} {'tempo':>7} "
          f"{'tempo vs tutto':>15} {'x inferenza':>12} {'energia in piu':>15}")
    for name, _, _ in CONDS:
        s = summary[name]
        energy = ""
        if idle and s["p"]:
            energy = f"{(s['p'] - idle) / 1000 * s['t']:.0f} J"
        print(f"{name:>13} {s['b']:>9.3f} {s['sd']:>7.3f} {s['b'] - full['b']:>+8.3f} {s['t']:>6.0f}s "
              f"{s['t'] / full['t'] * 100:>14.0f}% {s['t'] / t_inf:>11.2f}x {energy:>15}")
    print(f"{'inferenza':>13} {b_inf:>9.3f} {'':>7} {'':>8} {t_inf:>6.0f}s "
          f"{t_inf / full['t'] * 100:>14.0f}% {1.0:>11.2f}x")

    print("\nVERDETTI (criteri fissati prima):")
    c0 = abs(full["b"] - REF_ESP5) <= 0.03
    print(f"  C0 validita': 'tutto' = {full['b']:.3f} contro {REF_ESP5} -> {'OK' if c0 else 'NON COERENTE: da capire'}")
    s10 = summary["sorpresa 10%"]
    loss, tr = s10["b"] - full["b"], s10["t"] / full["t"]
    c2 = loss <= 0.05 and tr <= 0.60
    print(f"  C2 'sorpresa 10%': perdita {loss:+.3f}, tempo {tr * 100:.0f}% -> "
          f"{'CONFERMATA' if c2 else 'NON confermata'}")
    for pct in ["10%", "2%"]:
        d = summary[f"casuale {pct}"]["b"] - summary[f"sorpresa {pct}"]["b"]
        print(f"  C3 a {pct}: sorpresa meglio del caso di {d:+.3f} -> "
              f"{'la sorpresa CONTA' if d >= 0.012 else 'la sorpresa NON fa differenza'}")
    print("\n'x inferenza' = quante volte costa rispetto alla sola previsione (1,00 = gratis imparare).")
    print(f"Risultati salvati in {OUT}. Incolla tutto questo output a Claude.")


if __name__ == "__main__":
    main()
