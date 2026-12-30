# Stato del progetto

Ultimo aggiornamento: 30 dicembre 2026 (Studente A). Tenere questo file breve: dice dove siamo, non come ci siamo arrivati.

| Fase | Stato |
|---|---|
| 0. Specifica e versioni | Fatta, **contratto da approvare** |
| 1. SUMO e baseline | Codice completo sul branch `feat/env-bootstrap`, **manca la review di B** (gate G1) |
| 2A. DQN multi-agente (Studente A) | In corso, in locale da A: su validation batte max-pressure con 3 seed su 3 |
| 2B. LSTM (Studente B) | Non iniziata, **può partire subito da questo branch** |
| 3. Integrazione RL + LSTM | Non iniziata |
| 4. Esperimenti finali | Non iniziata |
| 5. Relazione e slide | Non iniziata |

## Cosa funziona già

- Ambiente PettingZoo su 1, 4 e 16 incroci; un'ora simulata sulla 2x2 in circa 1 s.
- Tre famiglie di traffico (`normal`, `rush`, `unseen`) con split per seed.
- Quattro imprevisti facoltativi: corsia chiusa, incidente, pioggia, pedoni ([INTERFACES](INTERFACES.md#imprevisti)).
- Baseline a ciclo fisso e max-pressure, con risultati in [RESULTS.md](RESULTS.md).
- Registrazione degli episodi, cioè il formato del dataset per l'LSTM.

## Prossimo passo

**Studente B**
1. Installare seguendo il README e lanciare `python -m scripts.smoke_env --gui`.
2. Leggere [INTERFACES.md](INTERFACES.md) e rispondere alle domande aperte qui sotto.
3. Creare il branch `feat/rnn-predictor` da questo, generare il dataset (comando nel README; senza imprevisti) e misurare le previsioni ingenue prima di scrivere l'LSTM.
4. Trattare ogni incrocio come un esempio separato: lo stesso modello funzionerà su 4 e su 16 incroci.

**Studente A**
1. Finire i training su 16 incroci e con gli imprevisti.
2. Preparare l'osservazione estesa con le previsioni, usando `persistence_forecaster` finché l'LSTM non è pronta.

## Domande aperte, da decidere insieme

1. **Orizzonte e risoluzione della previsione.** Proposta: passi da 10 s, 30 di storia, 6 di futuro, sommati in 8 numeri per incrocio quando entrano nella policy. Va bene a B? ([D7](DECISIONS.md#d7-previsione-30-passi-di-storia-6-di-futuro))
2. **Ambiente nostro al posto di SUMO-RL.** Il piano lo suggeriva "se compatibile"; abbiamo trovato motivi concreti per non usarlo. Confermiamo? ([D2](DECISIONS.md#d2-ambiente-proprio-su-libsumo-invece-di-sumo-rl))
3. **Imprevisti come prova di robustezza a parte**, fuori dal confronto principale. Va bene a B? ([D14](DECISIONS.md#d14-imprevisti-separati-dagli-scenari))
4. **Regole d'esame.** Gli appunti della Lezione 1 parlano di progetto *individuale* su un codice di partenza fornito dal docente. Chiedere conferma al docente che il lavoro in due su questo tema vada bene.

Quando 1 e 2 sono decise, mettere `status: approved` in `configs/schema.yaml`.
