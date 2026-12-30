# Risultati

Ogni tabella viene da file generati dagli script; accanto ai risultati c'è il manifest per riprodurli.

## Baseline (gate G1)

20 episodi di test per scenario, media ± deviazione standard fra episodi. Dati in [reports/baselines/](../reports/baselines/), prodotti con:

```bash
python -m scripts.run_experiment --name baselines_g1 --split test --episodes 20
```

| Scenario | Controller | Ritardo medio (s) | Ritardo p95 (s) | Attesa media (s) | Coda media (veicoli) | Non serviti a fine episodio |
|---|---|---:|---:|---:|---:|---:|
| normal | fixed_time | 51.9 ± 2.8 | 111.1 ± 8.7 | 39.3 ± 2.3 | 26.1 ± 3.0 | 67.2 ± 19.7 |
| normal | max_pressure | 38.8 ± 2.3 | 111.3 ± 8.1 | 26.5 ± 1.8 | 17.6 ± 2.2 | 59.7 ± 18.4 |
| rush | fixed_time | 71.8 ± 13.8 | 202.9 ± 74.8 | 55.9 ± 12.0 | 36.3 ± 7.1 | 42.3 ± 11.8 |
| rush | max_pressure | 55.0 ± 12.6 | 173.2 ± 52.3 | 38.8 ± 9.3 | 26.7 ± 8.0 | 33.6 ± 6.5 |
| unseen | fixed_time | 68.8 ± 9.5 | 192.9 ± 46.6 | 53.2 ± 8.1 | 33.5 ± 5.9 | 39.0 ± 5.9 |
| unseen | max_pressure | 54.1 ± 9.0 | 171.2 ± 33.5 | 38.0 ± 6.7 | 24.9 ± 5.7 | 31.7 ± 6.3 |

Vantaggio di max-pressure sul ciclo fisso, sugli stessi episodi:

| Scenario | Riduzione del ritardo medio | In percentuale | Episodi in cui vince |
|---|---:|---:|---:|
| normal | 13.0 s | 25% | 20 su 20 |
| rush | 16.8 s | 24% | 20 su 20 |
| unseen | 14.7 s | 22% | 20 su 20 |

**Come leggerli**

- Max-pressure è l'avversario da battere per il DQN. Superare solo il ciclo fisso non basta.
- In `normal` il ritardo al 95° percentile è quasi uguale fra i due: max-pressure migliora la media, ma fa aspettare qualcuno a lungo. Ipotesi da verificare: le corsie di sinistra, che con poche auto accumulano poca pressione. È uno spazio di miglioramento per il RL.
- `rush` varia molto da un episodio all'altro, perché altezza e ora del picco cambiano. Per questo i confronti vanno fatti episodio per episodio.

## Baseline su 16 incroci

20 episodi di **validation** per scenario, ritardo medio. Dati in [reports/baselines_4x4/](../reports/baselines_4x4/).

| Scenario | Condizione | Ciclo fisso (s) | Max-pressure (s) | Riduzione media | Episodi in cui vince max-pressure |
|---|---|---:|---:|---:|---:|
| normal | none | 101.8 | 72.1 | +29% | 20 su 20 |
| rush | none | 132.4 | 96.7 | +27% | 20 su 20 |

## Baseline con imprevisti

Rete 2x2, 20 episodi di **validation** per riga, ritardo medio. Le auto sono le stesse in ogni condizione. Dati in [reports/baselines_conditions/](../reports/baselines_conditions/), prodotti con:

```bash
python -m scripts.run_experiment --name base_cond --split val --episodes 20 --conditions none lane_closure incident rain pedestrians
```

| Scenario | Condizione | Ciclo fisso (s) | Max-pressure (s) | Riduzione media | Episodi in cui vince max-pressure |
|---|---|---:|---:|---:|---:|
| normal | incident | 53.5 | 46.1 | +14% | 17 su 20 |
| normal | lane_closure | 51.7 | 43.5 | +16% | 18 su 20 |
| normal | none | 51.7 | 38.7 | +25% | 20 su 20 |
| normal | pedestrians | 52.3 | 40.3 | +23% | 20 su 20 |
| normal | rain | 62.3 | 47.0 | +25% | 20 su 20 |
| rush | incident | 77.3 | 71.1 | +8% | 17 su 20 |
| rush | lane_closure | 73.2 | 80.7 | -12% | 14 su 20 |
| rush | none | 71.5 | 52.5 | +26% | 20 su 20 |
| rush | pedestrians | 73.3 | 56.9 | +22% | 20 su 20 |
| rush | rain | 97.6 | 71.3 | +27% | 20 su 20 |

**Come leggerli**

- "Riduzione media" è la media delle riduzioni percentuali episodio per episodio; un valore negativo significa che max-pressure fa peggio.
- **Con una corsia chiusa nell'ora di punta max-pressure in media perde contro il ciclo fisso**, pur vincendo in 14 episodi su 20: quando sbaglia, sbaglia molto. Nei 4 episodi peggiori è chiusa una corsia di sinistra: chi deve svoltare blocca la corsia del dritto, max-pressure vede quella coda, le dà ancora più verde e ne toglie alla sinistra.
- I pedoni aspettano in media circa 22 s con max-pressure e 29 s col ciclo fisso.
- La pioggia allunga i ritardi ma non cambia chi vince.
