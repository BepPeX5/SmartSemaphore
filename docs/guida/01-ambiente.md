# Guida 1: l'ambiente

Per capire il codice di `env/` ed `evaluation/` e saperlo spiegare all'orale. Le motivazioni delle scelte sono in [DECISIONS](../DECISIONS.md); qui si spiega come funziona.

## L'idea in un minuto

Il reinforcement learning ha bisogno di un mondo in cui provare. Il nostro è una città in miniatura simulata da SUMO: quattro incroci, veicoli che entrano dai bordi, attraversano e se ne vanno. Ogni 10 secondi quattro agenti, uno per semaforo, guardano le proprie corsie e scelgono a chi dare il verde. Il mondo avanza e a ognuno restituisce un voto: tanto più basso quante più auto sono ferme davanti a lui.

```text
              N0          N1
              |           |
      W0 --- I00 ------- I01 --- E0
              |           |
      W1 --- I10 ------- I11 --- E1
              |           |
              S0          S1
```

Formalmente è un **gioco stocastico parzialmente osservabile**: più agenti, uno stato condiviso, e ciascuno ne vede solo una parte.

| Elemento | Qui |
|---|---|
| Stato | posizione e velocità di tutti i veicoli, luci di tutti i semafori |
| Osservazione | 21 numeri: fase, durata, densità e coda delle proprie 8 corsie |
| Azione | una delle 4 fasi verdi |
| Transizione | 10 s di simulazione SUMO |
| Reward | meno la quota di corsie occupata da auto ferme |
| Orizzonte | 360 decisioni, cioè un'ora |

## Il percorso di un episodio

1. **[config.py](../../env/config.py)** legge il file YAML e controlla che i valori abbiano senso.
2. **[network.py](../../env/network.py)** genera la rete. `GridTopology` è la mappa logica (chi confina con chi, quali corsie, quali percorsi); `build_network` la traduce in un file per SUMO e lo tiene in cache.
3. **[traffic_generation.py](../../env/traffic_generation.py)** decide chi parte, quando e per dove. Avviene **prima** della simulazione: la domanda non dipende da quanto è bravo il controller, quindi tutti affrontano lo stesso traffico.
4. **[traffic_env.py](../../env/traffic_env.py)** è il cuore. `reset()` avvia SUMO, `step()` applica le azioni e simula 10 s.
5. **[observables.py](../../env/observables.py)** raccoglie le misure in un `NetworkState` e ne ricava l'osservazione di ogni agente.
6. **[reward.py](../../env/reward.py)** calcola il voto.
7. **[trip_metrics.py](../../env/trip_metrics.py)**, a episodio finito, legge da SUMO il viaggio di ogni singolo veicolo e calcola le metriche ufficiali.

## I punti da capire bene

### Cosa succede dentro `step()`

Se un semaforo cambia fase, i primi 3 secondi sono di giallo per le corsie che perdono il verde e di rosso per tutte le altre; poi scatta il nuovo verde per 7 secondi. Cambiare quindi **costa**: 3 secondi in cui non passa quasi nessuno. L'agente deve imparare quando ne vale la pena.

### Perché il reward è proprio la coda

Se in un secondo ci sono 5 auto ferme, in quel secondo si accumulano 5 secondi di attesa. Sommando su tutto l'episodio:

$$\sum_t \text{auto ferme}(t) \cdot 1\,\text{s} = \text{attesa totale di tutti i veicoli}$$

Massimizzare la somma dei reward equivale quindi a minimizzare l'attesa sulle corsie controllate. Con il fattore di sconto γ < 1 l'equivalenza è solo approssimata: le attese lontane pesano meno. Il test `test_metrics_account_for_every_vehicle` confronta le due grandezze, misurate in modo indipendente, con una tolleranza del 5%.

### `truncated` contro `terminated`

Un episodio finisce perché scade il tempo, non perché il traffico sia "finito". La differenza conta nel DQN, il cui target è

$$y = r + \gamma \max_{a'} Q(s', a')$$

Se lo stato fosse terminale si userebbe solo $y = r$. Qui sarebbe un errore: insegnerebbe alla rete che dopo l'ultima decisione non c'è più attesa. Con `truncated` il secondo termine resta.

### Cos'è un "arrivo"

A 100 m da ogni semaforo c'è una spira virtuale, come quelle vere sotto l'asfalto. Un'auto ferma sulla spira verrebbe contata ogni secondo, quindi `_count_arrivals` ricorda chi ha già visto. Se la coda supera i 100 m, gli arrivi nuovi si registrano in ritardo: è un limite anche delle spire reali.

### Perché non si vede il futuro

`history()` restituisce solo intervalli già conclusi. Il test di causalità simula due volte lo stesso episodio, ma nella seconda elimina tutto il traffico dopo l'istante t: la storia visibile a t deve risultare identica. Se qualche informazione futura filtrasse, sarebbe diversa.

### Un solo cervello per quattro agenti

Ogni incrocio elenca le corsie nello stesso ordine, quindi "posizione 5 dell'osservazione" significa sempre "densità da nord". Una sola rete può controllare tutti (*parameter sharing*) e impara da quattro esperienze per volta. Attenzione alle parole: condividere i pesi **non** significa cooperare. Ogni agente ottimizza il proprio reward.

Per ogni agente l'ambiente è inoltre **non stazionario**: mentre impara, imparano anche i vicini, e il traffico che gli mandano cambia. È la difficoltà tipica del multi-agente e uno dei motivi per cui prevedere gli arrivi potrebbe aiutare.

## Le baseline

**Ciclo fisso**: 30 s dritto nord-sud, 10 s sinistre nord-sud, 30 s dritto est-ovest, 10 s sinistre est-ovest. Non guarda il traffico.

**Max-pressure**: per ogni fase calcola la *pressione*, cioè le auto in attesa di passare meno quelle già presenti a valle, e dà il verde alla più alta. Non manda auto dove non c'è posto, non richiede addestramento e in letteratura è un avversario difficile. Se il DQN batte il ciclo fisso ma non max-pressure, bisogna dirlo.

## Domande da orale

<details><summary>Perché simulare invece di usare dati reali?</summary>

Il RL impara dalle conseguenze delle proprie azioni. Un dataset registrato mostra solo cosa è successo con i semafori di allora, non cosa sarebbe successo con scelte diverse.
</details>

<details><summary>Perché non usare il reward per confrontare i controller?</summary>

È un surrogato pensato per l'apprendimento: locale, normalizzato e calcolato solo sui veicoli in corsia. Per esempio non vede chi è rimasto fuori dalla rete perché l'ingresso è pieno. Il ritardo medio per veicolo invece conta tutti.
</details>

<details><summary>Come mai serve lo scenario unseen?</summary>

Per distinguere chi ha imparato a gestire il traffico da chi ha imparato quel traffico. Picchi in direzioni mai viste in training misurano la generalizzazione.
</details>

<details><summary>L'osservazione è markoviana?</summary>

No. L'agente non vede gli altri incroci né le auto in arrivo da oltre la propria corsia: è un problema parzialmente osservabile. La previsione LSTM riassume la storia recente e può recuperare parte dell'informazione mancante. È l'ipotesi del progetto.
</details>

<details><summary>Che differenza c'è fra i seed di training e i seed degli episodi?</summary>

Il seed dell'episodio fissa il traffico. Il seed di training fissa i pesi iniziali e l'esplorazione. Servono più seed di training perché due addestramenti identici in tutto il resto possono dare politiche molto diverse.
</details>

## Per prendere confidenza

1. Guardare `python -m scripts.smoke_env --gui --scenario rush` prima con `--controller fixed_time`, poi con `max_pressure`.
2. Aprire `step()` in `traffic_env.py` e seguirlo con questa guida accanto.
3. Provare un controller che sceglie sempre la fase 0: `--controller fixed_time:1-0-0-0`. Chi resta bloccato, e cosa dicono le metriche?
