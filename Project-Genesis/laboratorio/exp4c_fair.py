"""
PROJECT GENESIS - Esperimento 4c: il test fatto bene (protocollo fissato PRIMA)
==============================================================================

Domande:
  1. La distanza tra fogli locali e backpropagation cresce passando da 2 a 8 fogli?
  2. La SOVRAPPOSIZIONE ("a capo": l'errore di ogni foglio attraversa anche il
     foglio precedente, ma non oltre) riduce la distanza?

Protocollo (deciso prima di vedere i risultati):
  - primo foglio CORRETTO (con la funzione non lineare, errore dell'esp. 4);
  - 5 MB di enwik8, contesto di 64 lettere;
  - 2 e 8 fogli; tre metodi: backpropagation, fogli locali, sovrapposizione;
  - regolazione equa: 3 velocita' di apprendimento per ciascun metodo, sul seme 0;
    la migliore viene poi ripetuta con altri 2 semi (3 semi in tutto);
  - criteri: "la distanza non cresce" solo se (distanza a 8) - (distanza a 2) e'
    minore di 2 volte il rumore tra i semi; "la sovrapposizione aiuta" solo se
    riduce la distanza di piu' di 2 volte il rumore.

Come si esegue (Terminale, cartella laboratorio), da lasciare lavorare 2-3 ore:
    source ~/mlx-env/bin/activate
    caffeinate -i python exp4c_fair.py
Versione rapida di prova (2 MB, circa 40 minuti):
    caffeinate -i python exp4c_fair.py --veloce
I risultati vengono salvati riga per riga in results_exp4c.csv: se si interrompe, non si perde nulla.
"""

import csv
import math
import os
import statistics
import sys
import time

try:
    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import exp1_learners as E
except Exception as e:
    print("Errore: servono numpy, mlx ed exp1_learners.py nella stessa cartella.")
    print(f"{type(e).__name__}: {e}")
    sys.exit(1)

LN2 = math.log(2)
CTX = 64
LRS = [3e-4, 1e-3, 3e-3]
SEEDS = [0, 1, 2]
METHODS = ["backpropagation", "fogli locali", "sovrapposizione"]
DEPTHS = [2, 8]


class Head(nn.Module):
    def __init__(self, hid):
        super().__init__()
        self.norm = nn.LayerNorm(hid)
        self.lin = nn.Linear(hid, 256)

    def __call__(self, h):
        return self.lin(self.norm(h))


class Block(nn.Module):
    def __init__(self, hid):
        super().__init__()
        self.norm = nn.LayerNorm(hid)
        self.lin = nn.Linear(hid, hid)

    def __call__(self, h):
        return h + nn.gelu(self.lin(self.norm(h)))


class Net(nn.Module):
    def __init__(self, n_sheets, method, emb=32, hid=512):
        super().__init__()
        self.method = method
        self.emb = nn.Embedding(256, emb)
        self.inp = nn.Linear(CTX * emb, hid)
        self.blocks = [Block(hid) for _ in range(n_sheets - 1)]
        self.heads = [Head(hid) for _ in range(1 if method == "backpropagation" else n_sheets)]

    def sheet1(self, x):
        return nn.gelu(self.inp(self.emb(x).reshape(x.shape[0], -1)))   # CORRETTO: con non linearita'

    def losses(self, x, y):
        ce = lambda logits: nn.losses.cross_entropy(logits, y, reduction="sum")
        h = self.sheet1(x)
        if self.method == "backpropagation":
            for b in self.blocks:
                h = b(h)
            top = ce(self.heads[0](h))
            return top, top
        total = ce(self.heads[0](h))
        top = total
        prev = h                                    # uscita del foglio precedente (errore solo verso di lui)
        for b, head in zip(self.blocks, self.heads[1:]):
            if self.method == "fogli locali":
                out = b(mx.stop_gradient(prev))     # errore solo dentro questo foglio
                nxt = out
            else:                                   # sovrapposizione: l'errore attraversa anche il foglio precedente
                out = b(prev)
                nxt = b(mx.stop_gradient(prev))     # al foglio successivo passa la versione "locale"
            top = ce(head(out))
            total = total + top
            prev = nxt
        return total, top


def run(data, n_sheets, method, lr, seed, batch=256):
    mx.random.seed(seed)
    model = Net(n_sheets, method)
    mx.eval(model.parameters())
    opt = optim.Adam(learning_rate=lr)
    step = nn.value_and_grad(model, lambda m, xb, yb: m.losses(xb, yb))
    X, Y = E.windows(data, CTX)
    t0 = time.time()
    total = 0.0
    for s in range(0, len(Y), batch):
        xb = mx.array(X[s:s + batch].astype(np.int32))
        yb = mx.array(Y[s:s + batch].astype(np.int32))
        (_, top), grads = step(model, xb, yb)       # errore misurato PRIMA dell'aggiornamento
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, top)
        total += top.item()
    bpb = total / LN2 / len(Y)
    return (bpb if math.isfinite(bpb) else 99.0), time.time() - t0


def main():
    fast = "--veloce" in sys.argv
    mb = 2 if fast else 5
    data = E.load_enwik8(mb * 1_000_000)
    rnd = os.urandom(30_000)
    out_path = "results_exp4c.csv"
    fields = ["fogli", "metodo", "lr", "seme", "bit_per_byte", "secondi", "fase"]
    with open(out_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    def save(row):
        with open(out_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

    print("=" * 90)
    print(f"PROJECT GENESIS - Esperimento 4c ({mb} MB, contesto {CTX}). Protocollo fissato prima.")
    print("=" * 90)

    # controllo anti-imbroglio: ogni metodo su byte casuali deve restare sopra 7,9
    for m in METHODS:
        b, _ = run(rnd, 8, m, 1e-3, 0)
        status = "OK" if b > 7.9 else "ERRORE"
        print(f"Controllo su dati casuali, {m:>16}: {b:.3f}  {status}")
        if status == "ERRORE":
            print("ATTENZIONE: un metodo scende sotto 8 bit su dati casuali. Mi fermo. Incolla tutto a Claude.")
            return

    summary = {}
    for n in DEPTHS:
        for m in METHODS:
            print(f"\n--- {n} fogli, {m}: scelta della velocita' di apprendimento (seme 0) ---")
            best_lr, best_b = None, None
            for lr in LRS:
                b, secs = run(data, n, m, lr, 0)
                print(f"   lr {lr:<7} -> {b:.3f} bit/byte ({secs:.0f}s)")
                save({"fogli": n, "metodo": m, "lr": lr, "seme": 0, "bit_per_byte": round(b, 4),
                      "secondi": round(secs, 1), "fase": "regolazione"})
                if best_b is None or b < best_b:
                    best_lr, best_b = lr, b
            results = [best_b]
            for sd in SEEDS[1:]:
                b, secs = run(data, n, m, best_lr, sd)
                print(f"   lr {best_lr:<7} seme {sd} -> {b:.3f} bit/byte ({secs:.0f}s)")
                save({"fogli": n, "metodo": m, "lr": best_lr, "seme": sd, "bit_per_byte": round(b, 4),
                      "secondi": round(secs, 1), "fase": "ripetizione"})
                results.append(b)
            summary[(n, m)] = (statistics.mean(results), statistics.stdev(results), best_lr)
            time.sleep(10)

    print("\n" + "=" * 90)
    print(f"{'fogli':>6} {'metodo':>16} {'media bit/byte':>15} {'rumore (dev.st.)':>17} {'lr scelto':>10}")
    for (n, m), (mean, sd, lr) in summary.items():
        print(f"{n:>6} {m:>16} {mean:>15.3f} {sd:>17.3f} {lr:>10}")

    noise = max(sd for (_, sd, _) in summary.values())
    gap = {(n, m): summary[(n, m)][0] - summary[(n, "backpropagation")][0]
           for n in DEPTHS for m in METHODS[1:]}
    print("\nDistanza dalla backpropagation:")
    for n in DEPTHS:
        print(f"  {n} fogli: fogli locali {gap[(n, 'fogli locali')]:+.3f} | "
              f"sovrapposizione {gap[(n, 'sovrapposizione')]:+.3f}")
    print(f"Rumore di riferimento (massima deviazione tra semi): {noise:.3f}")

    growth = gap[(8, "fogli locali")] - gap[(2, "fogli locali")]
    print("\nVERDETTI (criteri fissati prima):")
    if growth < 2 * noise:
        print(f"  1. La distanza NON cresce in modo significativo da 2 a 8 fogli (crescita {growth:+.3f}).")
    else:
        print(f"  1. La distanza CRESCE da 2 a 8 fogli (crescita {growth:+.3f}): l'ipotesi della ricerca e' confermata.")
    for n in DEPTHS:
        gain = gap[(n, "fogli locali")] - gap[(n, "sovrapposizione")]
        verdict = "AIUTA" if gain > 2 * noise else "non aiuta in modo significativo"
        print(f"  2. Con {n} fogli la sovrapposizione {verdict} (riduzione {gain:+.3f}).")
    print("\nRisultati salvati in results_exp4c.csv. Incolla tutto questo output a Claude.")


if __name__ == "__main__":
    main()
