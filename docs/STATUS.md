# Stato del progetto

Ultimo aggiornamento: 27 dicembre 2026 (Studente A). Tenere questo file breve: dice dove siamo, non come ci siamo arrivati.

| Fase | Stato |
|---|---|
| 0. Specifica e versioni | Fatta, **contratto da approvare** |
| 1. SUMO e baseline | Codice completo sul branch `feat/env-bootstrap`, **manca la review di B** (gate G1) |
| 2A. DQN multi-agente (Studente A) | Non iniziata, parte dopo G1 |
| 2B. LSTM (Studente B) | Non iniziata, parte dopo G1 |
| 3. Integrazione RL + LSTM | Non iniziata |
| 4. Esperimenti finali | Non iniziata |
| 5. Relazione e slide | Non iniziata |

## Cosa funziona già

- Ambiente PettingZoo su griglia 2x2 e su incrocio singolo; un'ora simulata in circa 1 s.
- Tre famiglie di traffico (`normal`, `rush`, `unseen`) con split per seed.
- Baseline a ciclo fisso e max-pressure, con risultati in [RESULTS.md](RESULTS.md).
- Registrazione degli episodi, cioè il formato del dataset per l'LSTM.

## Prossimo passo

**Studente B**
1. Installare seguendo il README e lanciare `python -m scripts.smoke_env --gui`.
2. Leggere [INTERFACES.md](INTERFACES.md) e revisionare la PR di `feat/env-bootstrap`, rispondendo alle domande aperte qui sotto.
3. Dopo il merge: branch `feat/rnn-predictor`, generare il dataset (comando nel README), costruire lo split per seed e misurare le previsioni ingenue prima di scrivere l'LSTM.

**Studente A**
1. Aprire la PR di `feat/env-bootstrap` e chiedere la review a B.
2. Dopo il merge: branch `feat/rl-baseline`, DQN sull'incrocio singolo (`configs/env_1x1.yaml`), poi sulla 2x2.

## Domande aperte, da decidere insieme

1. **Orizzonte e risoluzione della previsione.** Proposta: passi da 10 s, 30 di storia, 6 di futuro, sommati in 8 numeri per incrocio quando entrano nella policy. Va bene a B? ([D7](DECISIONS.md#d7-previsione-30-passi-di-storia-6-di-futuro))
2. **Ambiente nostro al posto di SUMO-RL.** Il piano lo suggeriva "se compatibile"; abbiamo trovato motivi concreti per non usarlo. Confermiamo? ([D2](DECISIONS.md#d2-ambiente-proprio-su-libsumo-invece-di-sumo-rl))
3. **Regole d'esame.** Gli appunti della Lezione 1 parlano di progetto *individuale* su un codice di partenza fornito dal docente. Chiedere conferma al docente che il lavoro in due su questo tema vada bene.

Quando 1 e 2 sono decise, mettere `status: approved` in `configs/schema.yaml`.
