# Piano operativo per Claude Code — Traffic AI: RNN + Multi-Agent RL

**Versione:** 1.0 — 16 dicembre 2026  
**Destinatari:** due studenti di Ingegneria Informatica, progetto di Deep Learning a.a. 2026/2027.  
**Uso:** incollare il *Prompt di avvio* nella prima sessione Claude Code, con questo documento disponibile nel repository come `docs/PROJECT_PLAN.md`. Non generare l'intero progetto in una sola esecuzione.

## 0. Contesto e riferimenti scientifici

Paper centrale: Monireh Abdoos, Ana L. C. Bazzan (2021), *Hierarchical traffic signal optimization using reinforcement learning and traffic prediction with long-short term memory*, Expert Systems with Applications, 171, 114580. DOI: https://doi.org/10.1016/j.eswa.2021.114580 .

Il paper originale usa una struttura gerarchica a due livelli, agenti locali RL e agenti regionali, previsioni LSTM e sperimentazione su 16 incroci. **Il nostro progetto NON dichiara di replicare esattamente quella struttura:** propone una variante più semplice, inizialmente con quattro agenti di controllo su una griglia 2×2, e studia sperimentalmente l'effetto dell'informazione predittiva nelle osservazioni degli agenti. Citare e motivare esplicitamente questa differenza nella relazione.

Altri riferimenti tecnici da consultare: documentazione SUMO e TraCI; SUMO-RL https://lucasalegre.github.io/sumo-rl/ ; PettingZoo Parallel API https://pettingzoo.farama.org/api/parallel/ ; paper DCRNN https://research.google/pubs/diffusion-convolutional-recurrent-neural-network-data-driven-traffic-forecasting/ come lettura facoltativa sul forecasting spazio-temporale. Verificare sempre versioni e API installate, non inventare interfacce.

**Domanda di ricerca principale:** `Le previsioni LSTM dei flussi veicolari in arrivo migliorano le politiche di controllo Multi-Agent RL rispetto a politiche addestrate soltanto su osservazioni correnti?`  
**Domanda secondaria:** `Quanto il possibile beneficio dipende dalla qualità delle previsioni e dalla distribuzione del traffico?`

Il progetto deve restituire: codice sorgente, riproducibilità, dati e configurazioni dei test, risultati visualizzati, relazione di circa 20 pagine, slide per una presentazione di 15 minuti. Sia il codice sia il report devono distinguere risultati osservati, ipotesi e limiti.

## 1. Organizzazione del gruppo e ownership

**Fase condivisa — infrastruttura**: entrambi definiscono scenario SUMO, contratti, reward, action/observation spaces, metriche, test smoke e configurazioni.

**Studente A (responsabile RL e compute)**: `agents_rl/`, policy multi-agent, baseline, training, checkpoint, misure dell'Indagine 1; gestisce gli esperimenti SUMO più costosi sul proprio PC. Non riscrive il predictor del collega senza PR concordata.

**Studente B (responsabile forecasting)**: `predictor_rnn/`, logging e trasformazione dei dataset mediante API concordate, training LSTM/GRU, normalizzazione, test di leakage, inferenza `predict_traffic`, risultati previsionali. Può usare Colab per addestramento e riportare artefatti/versioni al repository o a uno storage esterno condiviso.

**Fase condivisa — integrazione e valutazione**: entrambi sviluppano `evaluation/`, fissano condizioni sperimentali, confrontano risultati e scrivono relazione/slide. Usare branch dedicati e PR anche per questa fase.

Il responsabile di un modulo revisiona le PR altrui che modificano quel modulo. Le decisioni che impattano entrambi (forma output, clock, reward, feature, split, dipendenze) richiedono approvazione reciproca. Il termine **Multi-Agent** non implica da solo cooperazione: distinguere Independent DQN, parameter sharing, eventuale reward globale e comunicazione esplicita.

## 2. Scelte di progetto e confini

- **MVP:** rete 2×2 di quattro incroci, domanda sintetica generata con seed riproducibile, intersezioni uniformi. Considerare 3×3 solo dopo benchmark stabile.
- **Ambiente:** SUMO, SUMO-RL / PettingZoo se compatibili, wrapper Python sottile di proprietà del progetto. Ogni agente controlla un solo semaforo.
- **Azioni:** selezionare fasi semaforiche valide; rispettare giallo, tempi minimi di verde e fasi incompatibili. Non inventare segnali irrealistici.
- **Osservazioni RL iniziali:** fase corrente, timer/fase se disponibile, densità e code per corsia in ingresso, opzionalmente occupancy dei downstream link; dimensioni e ordinamento documentati.
- **Reward:** scegliere una singola funzione principale replicabile (per esempio variazione di ritardo cumulato o penalizzazione di attese/code). Separare reward di training dalle metriche finali; valutare eventuale ricompensa globale solo come variante esplicita. Documentare reward clipping/normalizzazione.
- **RL iniziale:** DQN indipendente con *parameter sharing* se osservazioni e azioni degli agenti sono omogenee. Implementare baseline fixed-time + max-pressure / heuristic prima di RL. Chiarire se il parameter sharing è compatibile con le feature di identità.
- **RNN iniziale:** LSTM univariata o multivariata per flussi di arrivo alle corsie per intervallo, a orizzonte breve; GRU solo se tempo consente. Non assumere che la predizione futura sia automaticamente disponibile.
- **Ibrido:** stessa architettura RL e stessa procedura di training, ma osservazione estesa con predizioni generate *online* solo dai dati disponibili al tempo t. Addestrare da zero la policy ibrida: non aggiungere feature a checkpoint con input incompatibile.
- **Ambiti esclusi dall'MVP:** replica integrale gerarchica del paper, GAT, PPO/MAPPO, dinamiche di veicoli reali, controllo di una città completa, sistemi di visione stradale, deployment su infrastrutture reali.

## 3. Contratti tecnici obbligatori prima del lavoro parallelo

Creare `docs/INTERFACES.md`, `configs/schema.yaml`, test sintetici e piccoli esempi. Non iniziare i due moduli fino a quando entrambi non hanno approvato il contratto.

**Clock**: un intervallo decisionale fisso (`control_interval_sec`, da scegliere e giustificare, ad es. 10 s) e un intervallo di aggregazione per il forecasting; evitare disallineamenti temporali e leakage. Il predictor non deve vedere veicoli futuri dal simulatore prima dell'istante decisionale.

**Indice stradale e feature:** ordine deterministico e stabile degli incroci e delle corsie, metadati associati a ciascun `lane_id`; documentare unità (veicoli/periodo, veicoli presenti, secondi), shape e normalizzazione. Preferire naming semantico al semplice array anonimo.

**API proposta (da congelare prima dell'implementazione):**

```python
@dataclass(frozen=True)
class TrafficHistory:
    timestamps: np.ndarray  # [T], passato/presente soltanto
    incoming_counts: np.ndarray  # [T, intersections, lanes]
    valid_mask: np.ndarray  # stessa shape, eventuali missing


@dataclass(frozen=True)
class TrafficForecast:
    predicted_arrivals: np.ndarray  # [H, intersections, lanes], veicoli/step
    horizon_steps: int
    interval_seconds: int
    model_version: str


def predict_traffic(history: TrafficHistory) -> TrafficForecast: ...
```

Questi tipi sono *proposta contrattuale*, non codice già esistente. Definire nel contratto chi gestisce normalizzazione, NaN, padding iniziale, ordine delle corsie, modello non disponibile e output negativi (flussi previsti >= 0). Il wrapper ambiente deve poter sostituire il forecast reale con un forecast fittizio deterministico nei test. Quando H>1 decidere come aggregare H previsioni per la policy (per esempio appiattimento o somma su un orizzonte definito) senza modificare la dimensione fra episodi.

**Output dell'ambiente:** osservazioni e ricompense per ogni `agent_id`, `terminated` e `truncated` in modo coerente con la Parallel API scelta. L'interfaccia di logging registra `episode_id`, `scenario_id`, `seed`, timestamp, agente, azione, fase, veicoli in ingresso, lunghezza delle code, attese e informazioni sufficienti per ricostruire gli input del predictor. Separare dati di training RL dai dataset per validazione RNN e dai test finali.

## 4. Struttura del repository

```text
traffic-ai/
├── CLAUDE.md
├── README.md
├── pyproject.toml               # dipendenze e comandi di progetto
├── .gitignore
├── .github/
│   ├── workflows/ci.yml
│   └── pull_request_template.md
├── configs/
│   ├── schema.yaml
│   ├── env_2x2.yaml
│   ├── rl_dqn.yaml
│   ├── rnn_lstm.yaml
│   └── experiments.yaml
├── docs/
│   ├── PROJECT_PLAN.md
│   ├── INTERFACES.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── PAPER_NOTES.md
│   ├── DECISIONS.md
│   └── RESULTS.md
├── env/
│   ├── networks/
│   ├── routes/
│   ├── traffic_env.py
│   ├── observables.py
│   ├── reward.py
│   ├── traffic_generation.py
│   └── logging.py
├── agents_rl/
│   ├── agent.py
│   ├── train.py
│   ├── evaluate.py
│   ├── replay_buffer.py
│   └── checkpoint_io.py
├── predictor_rnn/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── inference.py
│   └── evaluate.py
├── evaluation/
│   ├── baselines.py
│   ├── compare.py
│   ├── stress_tests.py
│   ├── metrics.py
│   └── plots.py
├── scripts/
│   ├── check_install.py
│   ├── smoke_env.py
│   ├── generate_dataset.py
│   └── run_experiment.py
├── tests/
│   ├── test_contracts.py
│   ├── test_environment.py
│   ├── test_rl.py
│   ├── test_predictor.py
│   └── test_no_leakage.py
├── artifacts/                  # soltanto manifest/artefatti piccoli
└── reports/
    ├── figures/
    ├── paper/
    └── slides/
```

Non versionare in Git ordinario: `.venv/`, file temporanei SUMO, log voluminosi, raw dataset, checkpoint pesanti, output binari giganti, credenziali e file personali. Usare `.gitignore`, manifest versionati con hash dei dati e, solo se necessario, Git LFS o storage esterno per pesi/dataset grandi. Non fare dipendere la riproducibilità da percorsi locali assoluti.

## 5. Workflow GitHub: due persone in parallelo

**Preparazione (insieme):** creare repository GitHub, concedere accesso al collega, definire `main` come branch di integrazione, attivare protezione ove possibile (niente push diretto su main, CI, almeno 1 review, blocco merge con test rossi). Fare primo merge di struttura, ambiente smoke e contratti. Creare Issue/GitHub Project con task e dipendenze.

**Branch principale iniziali:**
- `feat/env-bootstrap` — condiviso ma un solo autore per volta; PR prima dei lavori separati.
- `feat/rl-baseline` — Studente A.
- `feat/rnn-predictor` — Studente B.
- `feat/hybrid-integration` — quando entrambi i moduli sono stati integrati su main.
- `experiment/*`, `docs/*`, `fix/*` per modifiche circoscritte.

**Rituale quotidiano di ciascuno:**
1. `git status` e verifica di essere sul branch giusto.
2. `git fetch origin`; su una feature già avviata, aggiornarsi con la `main` più recente soltanto in modo consapevole (`git merge origin/main` oppure rebase coordinato; non riscrivere history condivisa senza accordo).
3. Modificare soltanto la propria area; tenere commit piccoli, significativi e testati.
4. `git add <file-specifici>` → `git commit -m "feat(rl): ..."` → `git push -u origin <branch>`.
5. Aprire/aggiornare PR in Draft per lavoro in corso; descrivere interfacce, test, metriche e limitazioni. CI controlla i test veloci.
6. L'altro legge e approva; merge da GitHub; entrambi eseguono `git switch main && git pull --ff-only origin main` e poi si sincronizzano sui rispettivi branch.

**Regole inderogabili:** non fare `git push --force` su branch condivisi; non cambiare interfacce senza aggiornare test e documenti e ottenere review; non sovrascrivere file altrui; non committare credenziali, checkpoint voluminosi, risultati non riproducibili; prima di una modifica multi-cartella aprire issue e assegnare un responsabile unico; nessun merge silenzioso di Claude Code.

**Collaborazione con Claude Code:** ogni studente usa la propria sessione nel proprio clone/branch. Se uno stesso studente apre più sessioni di Claude Code che scrivono sullo stesso repository, usare worktree Git separati per isolarle; Git worktree non è necessario quando ciascuno lavora su PC e clone differenti. `CLAUDE.md` deve essere condiviso e versionato; la modalità di pianificazione va usata prima di modifiche ampie. Richiedere a Claude di controllare sempre `git status` e branch corrente prima di edit, commit, push o creazione di PR. Ogni push o PR avviene solo su richiesta/approvazione esplicita del rispettivo studente.

**Comandi tipo (eseguire da terminale, adattando i branch):**

```bash
# PRIMA VOLTA: ciascuno clona il repository tramite URL comunicato dal proprietario
# git clone <URL_DEL_REPOSITORY>
# cd traffic-ai

git switch main
git pull --ff-only origin main
git switch -c feat/rl-baseline    # STUDENTE A; B usa feat/rnn-predictor

# DOPO MODIFICHE VERIFICATE
git status
git add agents_rl/ tests/test_rl.py docs/RESULTS.md
git commit -m "feat(rl): add minimal shared-parameter DQN baseline"
git push -u origin feat/rl-baseline

# DOPO IL MERGE DELLA PR
git switch main
git pull --ff-only origin main
```

`git pull` non integra direttamente il lavoro ancora presente su branch altrui: bisogna prima fare merge delle PR in `main`, oppure usare esplicitamente `fetch`/merge di uno specifico branch quando serve una dipendenza temporanea. Preferire i merge su `main` e interfacce stub per sviluppo disaccoppiato.

## 6. Piano incrementale con gate di accettazione

### Fase 0 — Ricerca, specifica e versioni (insieme)
- Leggere abstract e sezioni metodologiche disponibili del paper; se il testo integrale non è accessibile, annotare che alcune parti non sono verificate.
- Verificare installazioni effettive di Python, SUMO, `sumo`, `sumo-gui`, TraCI, SUMO-RL e PettingZoo.
- Bloccare versioni compatibili in `pyproject.toml` e lockfile.
- Scrivere `PAPER_NOTES.md` (metodo originale vs variante), `INTERFACES.md`, `EXPERIMENT_PROTOCOL.md` e prime issues.
- **Gate G0:** dipendenze installabili, accordo sulle interfacce, piano approvato da entrambi; non iniziare training.

### Fase 1 — SUMO e baseline deterministiche (insieme)
- Realizzare 2×2 con fasi sicure, percorsi validi e flussi con seed fissati.
- Testare che veicoli entrino/escono, tempi di episodio, reward e metriche siano ragionevoli e non NaN.
- Scrivere controller fixed-time e max-pressure/actuated leggero.
- Generare almeno 3 famiglie di scenari: normale, rush hour, domanda non vista; train/validation/test distinti.
- Validare `env.reset(seed=...)` e step di tutti gli agenti, inclusi `terminated/truncated`.
- **Gate G1:** smoke test end-to-end + dati di baseline salvati con config e seed; merge di PR in main.

### Fase 2A — Multi-Agent RL (Studente A, in parallelo alla 2B)
- Implementare DQN iniziale con componenti testabili; se utile adottare implementazione battle-tested, annotando esattamente cosa è riusato.
- Costruire replay buffer, update, epsilon-greedy, target network, checkpoint e resume.
- Definire osservazioni di dimensioni fisse, azioni valide, eventuale parameter sharing.
- Eseguire prima training su un singolo incrocio, poi 2×2; loggare reward, loss, episodi, seed e tempi.
- Valutare policy senza esplorazione su test separati; confrontare fixed-time e max-pressure.
- **Gate G2A:** policy caricabile da checkpoint, test di riproducibilità essenziali, risultati preliminari rispetto alle baseline (senza imporre un miglioramento non verificato).

### Fase 2B — Predittore LSTM (Studente B, in parallelo alla 2A)
- Estrarre sequenze dal simulatore con `episode_id`, `scenario_id`, seed, origine policy e timestamp.
- Concordare target: arrivi alle corsie/intersezioni nei successivi H intervalli.
- Costruire split per episodio/scenario, evitando leakage da finestre sovrapposte.
- Baseline naive/persistence e media storica; LSTM; opzionale GRU.
- Misurare MAE/RMSE e errori per scenario e orizzonte, compresi picchi; verificare causalità e normalizzazione fit solo sul train.
- Implementare `predict_traffic(history)` con test di shape, input breve, missing e output finiti.
- **Gate G2B:** modello/pipeline riproducibili, forecast deterministico in inference, firma API e manifest del checkpoint.

### Fase 3 — Integrazione e training ibrido (insieme)
- Creare adapter osservazioni che concateni feature attuali e forecast LSTM, rispettando stesso lane ordering e clocks.
- Prima usare un predittore stub (es. zero/persistence), poi checkpoint LSTM congelato.
- Assicurarsi che la pipeline online usi solo storia al tempo t; vietato leggere il futuro dal simulatore.
- Addestrare una nuova policy RL da zero con input esteso, senza cambiare arbitrariamente reward/scenari/budget.
- Fare smoke test anche con forecast assente e con prediction error notevole.
- **Gate G3:** pipeline completa funziona su 2×2 per più episodi; nessun leakage evidente; modulo RL e RNN non accoppiati da dipendenze circolari.

### Fase 4 — Esperimenti finali e analisi (insieme)
- E0: fixed-time.
- E0b: max-pressure o altra baseline non neurale.
- E1: MARL senza forecast.
- E2: MARL + LSTM forecast.
- E3 opzionale: MARL + forecast perturbato, o persistence forecast, per controllare se aggiungere semplicemente feature storiche basta.
- E4 opzionale: forecast ideale **solo se definito correttamente**; cautela: il futuro dipende dalle azioni del controller e una 'previsione perfetta' controfattuale non è banalmente accessibile.
- Per valutazione: stessi scenario seeds/test episodes e domanda esogena dove fattibile; almeno 3 seed di training se computazionalmente sostenibili; riportare media e dispersione, non solo il best run.
- Metriche: delay medio, waiting time, queue length, throughput, veicoli non serviti al termine, eventualmente CO2 se disponibili e metodologicamente definite; metriche RNN separate dalle metriche controllo.
- Plot: learning curves, confronto bar/box per scenari, forecast vs real, errori ai picchi, ablation, trade-off costi di training/inferenza.
- **Gate G4:** risultati riproducibili dai manifest, grafici generati da file machine-readable, nessun numero inserito manualmente nei plot.

### Fase 5 — Report e presentazione (insieme)
- Relazione circa 20 pagine: introduzione e problema; related work e paper base; proposta metodologica; ambiente e dati; implementazione; protocollo; risultati; ablation; limiti; conclusioni; riproducibilità.
- Slide per 15 min: motivazione, paper, domanda, diagramma, dati/ambiente, baseline, risultati, analisi, limiti, takeaway.
- Verificare citazioni bibliografiche, tabella original-paper-vs-ours, assunzioni esplicite; non attribuire al paper ciò che è invenzione nostra.
- **Gate G5:** prova di esecuzione da clone pulito almeno dei test e di un esperimento breve; repository documentato; slide e relazione coerenti con metriche reali.

## 7. Protocollo scientifico: minacce alla validità da prevenire

1. **Data leakage:** LSTM non deve vedere il futuro, né train/test devono condividere finestre sovrapposte dello stesso episodio.
2. **Distribution shift:** il forecast addestrato solo con semafori fissi potrebbe non generalizzare al traffico indotto dalla policy RL; raccogliere dati da più policy o testare esplicitamente la differenza.
3. **Confronto equo:** stesse reti, domanda, seed di test, metriche e vincoli semaforici; budget training RL annotato; hyperparameter search simile e dichiarata.
4. **Episodi troncati:** un controller che semplicemente lascia auto in coda alla fine può ingannare metriche parziali; conteggiare veicoli ancora nel sistema.
5. **Overclaiming:** non chiamare il metodo del paper 'replicato' se si eliminano livelli gerarchici; non chiamare 'cooperativo' un set di DQN indipendenti senza meccanismo verificabile; non promettere superiorità dell'ibrido.
6. **Performance:** runtime SUMO è principalmente CPU-bound; GPU utile per reti ma non automaticamente per accelerare simulazioni; profilare prima di parallelizzare.
7. **Risultati negativi:** se E2 non supera E1, il risultato è scientificamente valido quando se ne analizzano le cause.
8. **Riproducibilità:** seed, commit SHA, config, versione SUMO, dipendenze, macchina, numero di episodi e stato del modello salvati per ogni run.

## 8. `CLAUDE.md` — regole da creare nel repository

```markdown
# Traffic AI — Claude Code operating instructions

- We are two students in a shared GitHub repository. Prioritize a correct, small, reproducible scientific experiment over ambitious unverified code.
- Main scientific question: does LSTM traffic arrival forecasting improve a multi-agent traffic signal RL policy on the same SUMO network?
- Original Abdoos & Bazzan (2021) method is hierarchical. Our simplified four-intersection architecture is an adaptation, not an exact reproduction.
- Modules: `env/` shared; `agents_rl/` Student A; `predictor_rnn/` Student B; `evaluation/` shared. Respect ownership and contracts in `docs/INTERFACES.md`.
- Before edits: inspect `git status`, current branch, relevant files, docs, and dependency versions. Never change `main` directly.
- For any nontrivial change: first produce a concise implementation plan with impacted files, acceptance tests, dependencies, and risks. Wait for explicit approval if scope changes interfaces/experiment methodology.
- Never push, force-push, merge, delete branches, create PRs, or rewrite public history without explicit user instruction. No destructive git commands. Do not silently overwrite collaborator work.
- Keep commits small, tests runnable, no raw datasets or large checkpoints in Git. Use deterministic configuration, clear logging and manifest files.
- Never invent metrics, sources, API signatures or paper results. Consult installed SUMO-RL/PettingZoo APIs and run smoke tests.
- Prevent leakage of future traffic information into online forecasts. Distinguish forecast accuracy from policy-control performance.
- Each change should document exact commands used, files modified, tests actually executed and any failures/blockers.
- Prefer incrementally working code with tests; do not generate the full project in one pass.
```

## 9. Prompt di avvio per Claude Code (incollare nella prima sessione)

> Agisci come lead research software engineer di un progetto accademico di Deep Learning, sviluppato da due studenti su GitHub. Devi pianificare e implementare *incrementalmente*, insieme a noi, il progetto RNN + Multi-Agent Reinforcement Learning per semafori intelligenti. Il riferimento scientifico è Abdoos & Bazzan (2021), DOI 10.1016/j.eswa.2021.114580. Il loro lavoro è gerarchico: la nostra proposta è una variante semplificata con SUMO 2×2, agenti RL locali e LSTM per la previsione dei flussi in arrivo. Il nostro obiettivo è valutare quantitativamente fixed-time e max-pressure vs multi-agent RL vs RL+LSTM su scenari confrontabili. Non inventare dettagli del paper non verificati.
>
> Prima di generare codice, leggi `docs/PROJECT_PLAN.md` (questo documento), il repository e gli eventuali file presenti. Inizia in modalità progettazione: verifica strumenti/versioni, identifica scelte non ancora bloccate, proponi `docs/INTERFACES.md` e una roadmap in PR incrementali. Non sviluppare i due moduli in parallelo finché l'interfaccia condivisa non è approvata. Il lavoro è diviso: Studente A possiede `agents_rl/` e training pesante, Studente B `predictor_rnn/`; `env/` ed `evaluation/` sono condivisi. Collaboriamo attraverso due cloni/branch GitHub, PR, code review e integrazione su `main`. Vietati push/merge non autorizzati, modifiche silenziose ai contratti, dati futuri in input al modello e risultati inventati.
>
> Nel PRIMO INTERVENTO, esegui SOLO: (1) audit dello stato del repository e del branch, (2) verifica fattibilità stack e paper, (3) proposta di fasi/issues/PR, (4) lista delle decisioni contrattuali da approvare, (5) piano di smoke test. Non avviare training né creare migliaia di righe di codice. Aspetta il nostro via per Fase 0/Fase 1. Dopo ciascun gate presenta evidenze dei test, file modificati e istruzioni git precise per il responsabile.

## 10. Prompt separati, dopo G1 e merge di `env/`

### Per Studente A (RL)

> Lavora ESCLUSIVAMENTE sul branch `feat/rl-baseline` e sulle aree `agents_rl/` + test/documenti di tua pertinenza. Leggi `CLAUDE.md`, `docs/INTERFACES.md` e l'ambiente già integrato su main. Implementa per piccoli step baseline RL multi-agent a partire da un solo incrocio e poi quattro; checkpoint, resume, logging, seed e smoke test. Non cambiare API di `env/` né file `predictor_rnn/` senza issue/PR condivisa. Prima di ogni modifica proponi piano e test; non eseguire push o PR senza autorizzazione. Come prima consegna, crea una policy che esegua rollouts deterministici e salva metriche confrontabili con fixed-time e max-pressure.

### Per Studente B (RNN)

> Lavora ESCLUSIVAMENTE sul branch `feat/rnn-predictor` e sulle aree `predictor_rnn/` + test/documenti di tua pertinenza. Leggi `CLAUDE.md`, `docs/INTERFACES.md` e il logging dell'ambiente già integrato su main. Costruisci dataset per episodio con split senza leakage, baseline persistence, modello LSTM e `predict_traffic()` che rispetti esattamente il contratto. Fai test di shape, causalità, finite predictions, serializzazione e inferenza; documenta MAE/RMSE per orizzonte e scenario. Non cambiare stato, reward, timestep o ordinamento delle corsie senza PR condivisa. Prima proponi piano; nessun push o PR senza autorizzazione.

### Per integrazione (insieme)

> Il modulo `agents_rl/` e `predictor_rnn/` sono stati uniti su `main`. Sul branch `feat/hybrid-integration`, leggi i contratti e scrivi un piano per un adapter di forecast. Prima usa uno stub deterministico e verifica lo step completo; poi carica il checkpoint LSTM, esegui online inference causale, riaddestra RL con input esteso e confronta con la policy RL originale. Non modificare la reward o gli scenari fra i due confronti senza documentare il motivo. Registra seed, commit, metriche e grafici; nessuna modifica su main direttamente e nessun push/merge senza nostro consenso.

## 11. Checklist prima di ogni PR

- [ ] Issue collegata e ambito chiaro; file condivisi segnalati.
- [ ] Branch corretto, `git status` noto, main sincronizzata quando appropriato.
- [ ] Modifiche minime rispetto al task, nessun codice non pertinente.
- [ ] Contratti verificati; nessuna feature che usa dati futuri.
- [ ] Test veloci e smoke test realmente eseguiti (o motivazione se impossibile).
- [ ] Config, seed e versioni registrati; risultati distinguibili per esperimento.
- [ ] Nessun dataset grezzo o checkpoint ingombrante aggiunto per errore.
- [ ] PR con summary, comandi di test, evidenze, rischi, screenshot/grafici se utili.
- [ ] Review del collega prima di merge.

## 12. Criterio di completamento minimo

Il progetto è consegnabile anche senza miglioramento dell'ibrido se dispone di: ambiente riproducibile; baseline di controllo; RL addestrato e valutato; LSTM con forecasting validato; pipeline RL+LSTM funzionante senza leakage; confronto controllato fra E0, E1 ed E2 con almeno più scenari e seed dichiarati; analisi critica dei risultati e limiti; relazione/slides/codice leggibili. La complessità delle architetture è secondaria rispetto alla correttezza degli esperimenti.
