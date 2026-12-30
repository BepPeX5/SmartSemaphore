# SmartSemaphore

Quattro semafori che imparano a coordinare il traffico. Il progetto risponde a una domanda:

> **Le previsioni LSTM dei flussi in arrivo migliorano una politica Multi-Agent RL rispetto alla stessa politica addestrata solo su ciò che si osserva adesso?**

Progetto di Deep Learning, a.a. 2026/2027. Punto di partenza: [Abdoos & Bazzan (2021)](https://doi.org/10.1016/j.eswa.2021.114580), di cui studiamo una **variante semplificata**, non una replica ([differenze](docs/PAPER_NOTES.md)).

**A che punto siamo:** [docs/STATUS.md](docs/STATUS.md)

```mermaid
flowchart LR
    D[Domanda sintetica<br/>seed + scenario] --> S[SUMO<br/>griglia 2x2]
    S -->|code, densità, fase| O[Osservazioni locali]
    S -->|arrivi ultimi 5 min| L[LSTM<br/>predictor_rnn]
    L -.->|arrivi previsti, 1 min| O
    O --> A[DQN condiviso<br/>agents_rl]
    A -->|fase verde ogni 10 s| S
    B[Baseline<br/>ciclo fisso, max-pressure] -->|stessa interfaccia| S
```

La freccia tratteggiata è l'esperimento: con e senza previsioni, a parità di tutto il resto.

## Installazione

Serve solo [uv](https://docs.astral.sh/uv/) (`pip install uv`): installa anche Python 3.12 e SUMO, senza programmi di sistema.

```bash
git clone https://github.com/BepPeX5/SmartSemaphore.git
cd SmartSemaphore
uv sync --extra cu130     # GPU NVIDIA; altrimenti: uv sync --extra cpu
uv run python -m scripts.smoke_env
```

L'ultimo comando simula un'ora di traffico in circa un secondo e deve finire con `OK`.

> `uv run` riallinea l'ambiente al lock e toglie PyTorch se non si ripete l'extra. Per non pensarci, attivare l'ambiente (`.venv\Scripts\activate` su Windows, `source .venv/bin/activate` altrove) e usare `python` direttamente, come nei comandi qui sotto.

## Comandi principali

| Cosa | Comando |
|---|---|
| Guardare i semafori all'opera | `python -m scripts.smoke_env --gui --scenario rush` |
| Provare un imprevisto | `python -m scripts.smoke_env --gui --scenario rush --condition incident` |
| Test (meno di un minuto) | `pytest -n auto` |
| Stile | `ruff check . && ruff format .` |
| Confrontare controller | `python -m scripts.run_experiment --name prova --split val --episodes 10` |
| Lo stesso su 16 incroci | aggiungere `--config configs/env_4x4.yaml` |
| Lo stesso con imprevisti | aggiungere `--conditions lane_closure incident rain pedestrians` |
| Creare il dataset per l'LSTM | `python -m scripts.run_experiment --name dataset_train --split train --episodes 100 --scenarios normal rush --log-episodes` |

## Mappa del repository

| Cartella | Contenuto | Responsabile |
|---|---|---|
| [env/](env/) | Rete, domanda, osservazioni, reward, ambiente PettingZoo, logging | entrambi |
| [agents_rl/](agents_rl/) | DQN multi-agente | Studente A |
| [predictor_rnn/](predictor_rnn/) | LSTM per gli arrivi | Studente B |
| [evaluation/](evaluation/) | Baseline, esecuzione episodi, metriche | entrambi |
| [scripts/](scripts/) | Comandi da terminale | entrambi |
| [configs/](configs/) | Parametri e schema del contratto | entrambi |

## Documenti

| Se vuoi... | Leggi |
|---|---|
| sapere cosa fare adesso | [STATUS](docs/STATUS.md) |
| capire e studiare il codice | [Guida all'ambiente](docs/guida/01-ambiente.md) |
| sapere cosa si scambiano i moduli | [INTERFACES](docs/INTERFACES.md) |
| sapere perché abbiamo scelto così | [DECISIONS](docs/DECISIONS.md) |
| progettare o leggere un esperimento | [EXPERIMENT_PROTOCOL](docs/EXPERIMENT_PROTOCOL.md) e [RESULTS](docs/RESULTS.md) |
| vedere il piano completo | [PROJECT_PLAN](docs/PROJECT_PLAN.md) |
