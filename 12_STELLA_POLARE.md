# STELLA POLARE — Superintelligenza efficiente
Creato: 2026-12-03. Etichette: [CERTO] [PROBABILE] [IPOTESI] [APERTA]

## Definizione
L'intelligenza e' sapere COME ricostruire e risolvere, a partire da frammenti.
Superintelligenza efficiente: partendo da istinti minimi, risolve problemi mai visti meglio di qualunque umano,
spendendo meno esperienza ed energia.

Indice Genesis = problemi mai visti risolti / (istinti + esperienza + energia)   [IPOTESI; Chollet 2019 + energia]

## La scala
| 5 | SI efficiente | non misurabile oggi |
| 4 | Agente che risolve compiti ARC mai visti con efficienza umana | benchmark ARC |
| 3 | Agente con due paure in sandbox batte la curiosita pubblicata (H2) | MiniGrid |
| 2 | Studente in streaming economico che rimpara dai frammenti (H1, solo-sorprendente) | laboratorio attuale |
| 1 | Quanto lontano deve viaggiare l'errore (esp. 5) | FATTO: 86% con squadre da 4 |

## Le domande e la prima risposta
D1  Cos'e'? -> definizione sopra [IPOTESI]
D2  Come si misura? -> Indice Genesis, compiti ARC + contatore ioreg [IPOTESI]
D3  Istinti minimi? -> due paure: fallire (costo dell'errore) e non essere abbastanza (progresso rispetto a se' ieri) [IPOTESI]
D4  Quanto grande? -> piccolo: TRM ragiona su ARC con 7M parametri (~28 MB) [CERTO che il piccolo puo' ragionare]
D5  Regola di apprendimento? -> fogli locali a squadre; squadre da 4 = 86% della backprop [CERTO sui dati]
D6  Da cosa impara? -> 1% rete, 99% sperimentare; sceglie da se' (paura 2) [IPOTESI]
D7  Dimenticanza? -> non serve ricordare tutto, serve rimparare in fretta dai frammenti [IPOTESI, test H1]
D8  Auto-miglioramento? -> ciclo lento (genoma), logica 20/80 [IPOTESI]
D9  Come ragiona? -> numeri e probabilita', ripassando il problema piu' volte (come il TRM) [PROBABILE]
D10 Sa di non sapere? -> in parte: le probabilita' sono gia' incertezza, se calibrate [PROBABILE]
D11 Idee nuove? -> reazioni, conseguenze, interazioni [PROBABILE]
D12 Perche' funziona? -> comprimere e' capire (MDL, Hutter Prize) [IPOTESI forte]
D13 Sicurezza? -> win-win + sandbox; chi decide cos'e' il bene: [APERTA]
D14 Riuso dei pezzi? -> mattoncini dalla rete, colla dallo sperimentare, biblioteca per compressione (DreamCoder) [IPOTESI]
D15 Esperienza minima? -> quella di un umano alla stessa eta' (BabyLM) [IPOTESI]
D16 Memoria? -> frammenti giusti + logica per ricostruire (Bartlett 1932, Ryle 1949) [PROBABILE]
D17 Calcolo? -> il minimo per finire il compito (calcolo adattivo, Graves 2016) [PROBABILE]
D18 Tempo? -> conta il rapporto sforzo/qualita', ma sul Mac il tempo va misurato [PROBABILE]
D19 Incastro? -> parti con compiti precisi; i puntini sono nella neuroscienza (tabella sotto) [PROBABILE]
D20 Energia? -> piena solo sul nuovo, ~1/100 sul noto (codifica predittiva) [IPOTESI, test esp. 6]
D21 Specializzazione innata o appresa? -> un circuito, molte copie, specializzazione appresa (Mountcastle, Sur 2000) [IPOTESI]
Senza risposta: chi decide il "bene" (D13).

## I puntini
1906 Cajal: neuroni separati -> fogli | 1932 Bartlett: memoria ricostruttiva -> D7, D16 | 1949 Hebb: regola locale -> fogli locali
1957 Mountcastle: circuito ripetuto -> motivi del genoma | 1959 Hubel e Wiesel: strati -> profondita'
1961 Barlow: compressione -> il re | 1995 McClelland: sistema veloce + lento -> due cicli
1996 Olshausen e Field: pochi neuroni attivi -> router 2% | 1999 Rao e Ballard: trasmettere solo l'errore -> D20
2016 Graves: calcolo adattivo -> D17 | 2025 TRM: cervello minuscolo che ragiona -> D4, D9
Nessun pezzo e' nuovo da solo. Il contributo possibile e' l'incastro, su hardware minimo, misurando l'energia.

## Misura piu' piccola
Leggere: byte (gia' fatto). Ricordare: pesi a 1,58 bit (da testare). Comunicare a impulsi: non sul Mac.
Regola: la misura piu' piccola che l'hardware sa usare in modo efficiente.

## Tappe per mettere alla prova "SI su M3"
1. Battere i riferimenti BabyLM imparando sul Mac
2. Un sistema addestrato sul Mac batte il TRM su ARC-1
3. Due paure in sandbox: Indice Genesis su compiti mai visti
4. L'Indice cresce con la grandezza (la ricetta scala)
Regola 4 settimane per direzione: una tappa fallita chiude una strada, non l'obiettivo.
