# Contratto fra i moduli

Stato: **proposto**, in attesa dell'approvazione di entrambi. La versione leggibile dalle macchine è [configs/schema.yaml](../configs/schema.yaml), e `tests/test_contracts.py` controlla che il codice la rispetti. I tipi Python sono in [env/contracts.py](../env/contracts.py).

Cambiare qualcosa qui richiede l'ok di entrambi e, nella stessa PR, l'aggiornamento di schema, codice e test.

## Tempo

- SUMO avanza a passi di 1 s. Ogni **10 s** (intervallo di controllo) ogni semaforo sceglie una fase.
- Se la fase cambia: 3 s di giallo e 7 s di verde. Se resta uguale: 10 s di verde.
- L'intervallo degli arrivi coincide con quello di controllo, quindi non c'è nulla da riallineare.
- `timestamps[k]` è la **fine** dell'intervallo k: il conteggio con timestamp 150 copre (140, 150].
- Un episodio dura 3600 s, cioè 360 decisioni.

## Ordine di incroci e corsie

Tutti gli array usano gli assi `[incroci, corsie]` in questo ordine.

- **Incroci** `I<riga><colonna>`: `I00` nord-ovest, `I01` nord-est, `I10` sud-ovest, `I11` sud-est.
- **Corsie in ingresso**, uguali per ogni incrocio: `N_TR, N_L, E_TR, E_L, S_TR, S_L, W_TR, W_L`. La lettera è il lato **da cui arriva** il veicolo; `TR` = dritto o destra, `L` = solo sinistra.
- L'id SUMO corrispondente si ottiene con `GridTopology.incoming_lanes("I00")`, per esempio `N0_I00_1` per `N_L`.

## Reti disponibili

| Configurazione | Incroci | Uso |
|---|---:|---|
| `env_1x1.yaml` | 1 | prove rapide |
| `env_2x2.yaml` | 4 | sviluppo ed esperimento principale |
| `env_4x4.yaml` | 16 | rete grande, come nel paper |

Le shape qui sotto sono scritte per 4 incroci: sulla 4x4 l'asse degli incroci vale 16. Conviene quindi un predittore che tratti **ogni incrocio come un esempio separato**, con gli stessi pesi per tutti: funziona su entrambe le reti senza riaddestrarlo.

## Imprevisti

Oltre allo scenario, che decide quante auto arrivano, `reset` accetta una **condizione**, che decide cosa succede sulla strada: `env.reset(seed=0, options={"scenario": "rush", "condition": "incident"})`. Il valore predefinito è `none`.

| Condizione | Cosa succede |
|---|---|
| `lane_closure` | un mezzo da lavoro chiude una corsia per 21-30 minuti |
| `incident` | la strada è chiusa del tutto per 3-5 minuti, poi una corsia riapre; in tutto 10-15 minuti |
| `rain` | auto più lente del 15% e più distanziate |
| `pedestrians` | 300 pedoni l'ora per incrocio; chi svolta a destra dà la precedenza |

- La domanda di auto non cambia: stesso scenario e seed, stesse auto con e senza imprevisto.
- Osservazioni, azioni, reward, storia e formato del dataset non cambiano. Gli agenti e il predittore **non vengono avvisati** dell'imprevisto.
- I mezzi che bloccano la strada non sono contati né come veicoli né come arrivi.
- Con `pedestrians` le metriche contengono anche `mean_pedestrian_delay_s`.

## Agenti RL

**Azione**: un intero, l'indice della fase verde. Tutte le azioni sono sempre valide.

| Azione | Fase | Corsie con il verde |
|---:|---|---|
| 0 | `NS_TR` | nord e sud, dritto e destra |
| 1 | `NS_L` | nord e sud, sinistra |
| 2 | `EW_TR` | est e ovest, dritto e destra |
| 3 | `EW_L` | est e ovest, sinistra |

**Osservazione**: `float32[21]`, valori in [0, 1].

| Posizioni | Contenuto |
|---|---|
| 0-3 | fase attuale, one-hot |
| 4 | secondi dall'ultimo cambio di fase / 60, limitato a 1 |
| 5-12 | densità per corsia: veicoli presenti / capienza |
| 13-20 | coda per corsia: veicoli fermi (< 0,1 m/s) / capienza |

**Reward**: uno per agente, in [-1, 0]: meno la quota di capienza occupata da veicoli fermi, mediata sui 10 s.

**Fine episodio**: sempre `truncated`, mai `terminated`. Nel DQN il target **non** va azzerato sull'ultimo passo. All'ultimo passo `infos[agente]["episode_metrics"]` contiene le metriche finali.

## Predittore

```python
forecaster(history: TrafficHistory) -> TrafficForecast
```

**Ingresso**, da `env.history()`:

| Campo | Shape | Significato |
|---|---|---|
| `timestamps` | `[30]` | secondi; l'ultimo è l'istante attuale t |
| `incoming_counts` | `[30, 4, 8]` | veicoli per intervallo, **non normalizzati** |
| `valid_mask` | `[30, 4, 8]` | `False` per gli intervalli prima dell'inizio episodio |

**Uscita**: `predicted_arrivals` di shape `[6, 4, 8]`, veicoli per intervallo nei 60 s dopo t, più `horizon_steps`, `interval_seconds` e `model_version`.

**Cos'è un arrivo**: il passaggio di un veicolo su una spira a 100 m dalla linea di stop. Ogni veicolo conta una volta sola per approccio, anche se si ferma sulla spira o cambia corsia.

**Chi fa cosa:**

| Questione | Responsabile |
|---|---|
| Normalizzazione | il predittore, al suo interno: riceve e restituisce veicoli. Statistiche calcolate solo sul train e salvate nel checkpoint |
| Padding a inizio episodio | l'ambiente riempie con 0 e `valid_mask=False`; il predittore deve tenerne conto |
| Valori negativi o non finiti | li evita il predittore; `TrafficForecast` li rifiuta con un errore |
| Modello non disponibile | si usa `persistence_forecaster`, mai un ripiego silenzioso |
| Determinismo | stessa storia, stessa previsione (`eval()`, nessun dropout attivo) |
| Aggregazione per la policy (Fase 3) | somma sui 6 passi: 8 numeri per incrocio, osservazione da 21 a 29 |

## Dataset

Ogni episodio registrato produce `<id>.npz` e `<id>.json`. Asse 0 = tempo, un elemento per intervallo.

| Array | Shape | Unità |
|---|---|---|
| `timestamps` | `[360]` | s, fine intervallo |
| `arrivals` | `[360, 4, 8]` | veicoli nell'intervallo |
| `vehicles`, `queue` | `[360, 4, 8]` | veicoli a fine intervallo |
| `mean_queue` | `[360, 4, 8]` | veicoli fermi, media sull'intervallo |
| `waiting_time` | `[360, 4, 8]` | s, somma sui veicoli in corsia |
| `phase` | `[360, 4]` | azione applicata nell'intervallo |
| `rewards` | `[360, 4]` | |

Il JSON contiene scenario, condizione, seed, split, controller, versioni e metriche finali.

**Attenzione al leakage**: la stessa coppia (scenario, seed) genera la stessa domanda con qualunque controller. Se si registrano più controller, si divide per seed e mai per file. Gli split di `episode_seed()` lo garantiscono già.
