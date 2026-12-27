# Note sul paper di riferimento

M. Abdoos, A. L. C. Bazzan (2021), *Hierarchical traffic signal optimization using reinforcement learning and traffic prediction with long-short term memory*, Expert Systems with Applications 171, 114580. [DOI](https://doi.org/10.1016/j.eswa.2021.114580)

> **Da completare.** Finora abbiamo consultato solo estratti dell'abstract da cataloghi bibliografici, non il testo integrale. Prima di scrivere la relazione va letto il paper (accesso tramite l'università) e va compilata la colonna "da verificare".

## Cosa risulta dall'abstract

- Sistema multi-agente gerarchico a due livelli.
- Primo livello: un agente per semaforo, che impara con reinforcement learning e invia informazioni locali al livello superiore.
- Livello superiore: agenti che cercano la migliore politica congiunta usando il traffico previsto da una LSTM.
- Esperimenti su una rete di 16 incroci.

## Confronto con il nostro progetto

| Aspetto | Paper | Noi | Da verificare nel testo |
|---|---|---|---|
| Struttura | due livelli gerarchici | un solo livello | come comunicano i livelli |
| Rete | 16 incroci | 4 incroci (2x2) | geometria e simulatore |
| Uso della LSTM | agenti di livello superiore | direttamente nell'osservazione di ogni agente | variabile prevista e orizzonte |
| RL | reinforcement learning | DQN con pesi condivisi | algoritmo, stato, reward |
| Baseline | non note | ciclo fisso, max-pressure | quali e con quali risultati |

Nella relazione: "variante semplificata ispirata a", mai "replica di".
