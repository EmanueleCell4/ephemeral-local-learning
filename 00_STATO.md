# PROJECT GENESIS — Stato del progetto
Ultimo aggiornamento: 2026-12-03

## Stella polare (dal 2026-12-03)
Superintelligenza efficiente: istinti minimi -> risolve problemi mai visti, spendendo poca esperienza ed energia.
Regola: ogni esperimento dichiara su quale gradino della scala ci fa salire e come lo misuriamo. Mappa completa in 12_STELLA_POLARE.md.
Siamo al gradino 1 di 5.

## Obiettivo
Una scoperta sulle architetture AI, non un business. Hardware: MacBook Air M3, 8 GB.

## Domanda di ricerca
Si può eliminare la separazione tra training e inferenza? Un sistema che impara mentre lavora,
a un costo vicino a quello della sola inferenza, partendo da hardware minimo.
Scacchiera scelta: qualità di apprendimento per unità di energia e di dati, in streaming, su 8 GB.

## Architettura ipotizzata
- Due cicli: lento ("evoluzione", cambia il genoma) e veloce ("vita", a ogni byte letto).
- Genoma: motivi di struttura (~100 pattern), regola di apprendimento, parametri del feromone.
- Pesi effimeri generati dal seme dentro il chip.
- Router a feromoni: si accende ~2% della rete; tracce rinforzate se riducono la sorpresa, evaporano col tempo.
- Intuizione di default, calcolo extra solo sul 2% più sorprendente (soglia = 98° percentile adattivo).
- Obiettivo unico ("il re"): lunghezza minima della descrizione (modello + dati).

## Cosa sappiamo DAI DATI (non ipotesi)
1. Esp. 0: generare pesi da seme è ~1,3-1,8x più veloce dell'armadio 4 bit di Apple (armadi grandi). Energia: pareggio (~-10%, non significativo).
2. Esp. 1: su 2 MB di enwik8 in streaming: xz 2,29 | rete completa 2,59 | conteggi 3,34 | rete a seme 4,41 bit/byte.
3. Esp. 2: imparare solo l'"alfabeto" (8.000 pesi) porta la rete a seme da 4,41 a 3,60 (44% della distanza). Seme largo + alfabeto: 3,27 (62%) ma 9x più lento.
   Lezione: conta DOVE impari, non QUANTO.
4. Esp. 3: FOGLI LOCALI (ogni strato impara col proprio errore, niente backprop tra strati): 2,669 bit/byte,
   a 0,08 dalla rete completa (95% della distanza). Ma solo 2 strati, e 69 s contro 26 (misura dei tempi non equa).
   Regolatori sui pesi del seme: quasi inutili (3,51).
5. Esp. 4: con 2, 4 e 8 fogli la distanza locale-backprop resta circa costante (~0,3): non cresce.
   Ma nessun vantaggio di memoria o tempo in questa implementazione, e la profondita non aiuta
   nemmeno la backprop in questo regime (pochi dati, contesto corto). Incoerenza con l'esp. 3 da spiegare.
6. Esp. 4b: l'incoerenza era un ERRORE nel codice dell'esp. 4 (primo foglio senza non linearita').
   Distanza vera fogli locali - backprop con 2 fogli: circa 0,08 (3%). Risultato riprodotto.
7. Esp. 4c (protocollo fissato prima, 3 semi, rumore 0,005): con 8 fogli la distanza dei fogli locali
   RADDOPPIA (+0,18) e i fogli locali non guadagnano nulla dalla profondita' (2,630 -> 2,623), mentre la
   backprop si' (2,555 -> 2,441). La sovrapposizione ("a capo") dimezza la distanza (+0,10).
   Lezione: l'errore deve viaggiare almeno un po' perche' la profondita' serva.

8. Esp. 5 (3 semi, validita superata): squadre da 1/2/4/8 fogli -> 2,623 / 2,528 / 2,467 / 2,441.
   Recuperato 0% / 52% / 86% / 100% della distanza dalla backprop. Le squadre da 2 battono gia la sovrapposizione.
   Lezione: l'errore deve arrivare a META della rete, non fino in fondo. Risparmio di memoria solo teorico (1/2), NON misurato.
   Riserve: griglia lr di 2 valori (miglior lr al bordo per squadre 4 e 8); risultato probabilmente gia noto in letteratura.

## Prossimo passo
Esp. 6 in corso (exp6_surprise.py): risultati parziali NEGATIVI. Studiare solo gli errori piu' grossi
peggiora molto (sorpresa 50% = 3,02 | 25% = 3,96 | 10% = 4,84 contro 2,467) e non fa risparmiare energia.
Ipotesi: lo studente si convince che il mondo sia fatto solo di cose difficili.
Poi: esp. 6b (exp6b_threshold.py, PRONTO e testato): soglia di sorpresa (studia tanto all'inizio,
sempre meno dopo), ripasso, sforzo programmato. Costo CONTATO (indovinare = 1, studiare = 3), non cronometrato.
Primo test della tesi "la comprensione si paga a bit, non a pagine".

## CHANGELOG
- 2026-12-03 (sera): esp. 6 quasi finito (negativo); esp. 6b scritto e testato; decisioni su ITS/startup e strada del teorema in 07.
- 2026-12-03: esp. 5 completato; aggiunta stella polare e 12_STELLA_POLARE.md; candidati esp. 6; idee in idee_dopo.md.

## Regole del progetto
- Ogni direzione ha 4 settimane: segnale o chiusura documentata.
- Repository pubblico con i fallimenti.
- Idee nuove in idee_dopo.md, non nel codice.
- Lanciare con: caffeinate -dims python NOME.py, caricatore collegato, coperchio aperto, UNA sola copia.
- Ambiente Python: SEMPRE ~/mlx-env (il Python 3.15 alpha di sistema non funziona con MLX).
