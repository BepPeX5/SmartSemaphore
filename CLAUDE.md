# SmartSemaphore: istruzioni per Claude Code

Progetto universitario di due studenti. Domanda di ricerca: le previsioni LSTM degli arrivi migliorano una politica multi-agent RL per semafori, sulla stessa rete SUMO? Un esperimento piccolo, corretto e riproducibile vale più di codice ambizioso non verificato.

Stato attuale, caricato in automatico a ogni sessione:

@docs/STATUS.md

## All'inizio di ogni sessione

1. `git status`, `git branch --show-current`, `git fetch origin`: capire dove si è e se il collega ha pubblicato novità.
2. Capire con quale studente si sta lavorando (A = RL, B = LSTM). Se non è chiaro, chiederlo.
3. Leggere il documento giusto per il compito, non tutti: contratto in `docs/INTERFACES.md`, motivazioni in `docs/DECISIONS.md`, metodo in `docs/EXPERIMENT_PROTOCOL.md`, spiegazione del codice in `docs/guida/`.

## Alla fine di un lavoro

Nello stesso commit del codice:
- aggiornare `docs/STATUS.md` (fatto, prossimo passo, blocchi), tenendolo breve: è caricato in ogni sessione;
- aggiungere a `docs/DECISIONS.md` ogni scelta non ovvia, con l'alternativa scartata e il perché;
- aggiornare o creare il capitolo in `docs/guida/`: gli studenti ci preparano l'orale.

## Comandi

Usare l'ambiente `.venv` del progetto (`.venv/Scripts/python` su Windows, `.venv/bin/python` altrove).

- Test: `pytest -n auto`. Stile: `ruff check .` e `ruff format .`
- Smoke test: `python -m scripts.smoke_env`
- Esperimenti: `python -m scripts.run_experiment --help`
- Dipendenze: modificare `pyproject.toml`, poi `uv lock` e `uv sync --extra cu130` (o `cpu`)

## Proprietà dei moduli

`agents_rl/` Studente A; `predictor_rnn/` Studente B; `env/`, `evaluation/`, `scripts/`, `configs/` condivisi. Non modificare il modulo dell'altro. Cambiare `env/contracts.py`, `configs/schema.yaml`, osservazioni, reward, clock o split richiede l'accordo di entrambi, con codice, test e `docs/INTERFACES.md` aggiornati nella stessa PR.

## Regole

- Mai lavorare direttamente su `main`. Push, PR, merge e cancellazione di branch solo su richiesta esplicita dello studente. Mai `push --force` su branch condivisi.
- Per modifiche ampie, prima un piano breve; aspettare l'ok se cambia il contratto o la metodologia.
- Mai inventare metriche, citazioni, API o risultati del paper. I numeri nei documenti vengono da file generati dagli script.
- Mai far arrivare al modello dati successivi all'istante t. Lo scenario `unseen` e lo split `test` non si usano per addestrare né per scegliere iperparametri.
- È una variante di Abdoos & Bazzan, non una replica; DQN indipendenti con pesi condivisi non sono "cooperativi".
- Niente dataset o checkpoint in Git (vedi `artifacts/README.md`).

## Trappole note

- `env/` è codice, non un virtualenv: non metterlo in `.gitignore`.
- libsumo ammette una sola simulazione per processo. Per il parallelismo usare processi con metodo `spawn`, mai thread o `fork`.
- `uv run` senza `--extra` disinstalla PyTorch.
- La stessa coppia (scenario, seed) genera la stessa domanda con ogni controller: dividere i dataset per seed, mai per file.
