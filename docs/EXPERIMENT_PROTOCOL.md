# Protocollo sperimentale

## Confronti

| Id | Controller | Domanda a cui risponde |
|---|---|---|
| E0 | Ciclo fisso | Quanto vale reagire al traffico? |
| E0b | Max-pressure | Il RL batte una buona euristica? |
| E1 | DQN multi-agente | Riferimento senza previsioni |
| E2 | DQN + LSTM | **Domanda principale**: E2 contro E1 |
| E3 | DQN + persistenza | Se E2 vince, è merito dell'LSTM o basta aggiungere la storia? |

E3 nel piano è facoltativo, ma lo consigliamo: senza, un vantaggio di E2 non si può attribuire alla previsione.

## Dati

| Split | Seed | Scenari | Uso |
|---|---|---|---|
| train | da 0 | `normal`, `rush` | addestramento RL e LSTM, calibrazione del ciclo fisso |
| val | da 1.000.000 | `normal`, `rush` | iperparametri, scelta del checkpoint |
| test | da 2.000.000 | `normal`, `rush`, `unseen` | **solo** numeri finali |

Gli imprevisti (`condition`) sono una prova di robustezza **a parte**: i confronti E0-E3 si fanno con `none`, e i risultati con imprevisti si riportano in una tabella separata.

## Regole del confronto

1. Stessi episodi di test per tutti: stesso seed significa stessa domanda. Si confrontano quindi le **differenze appaiate** episodio per episodio, più precise delle medie separate.
2. E1, E2 ed E3 usano stessa architettura, reward, iperparametri e numero di passi di training. Cambia solo l'ingresso.
3. Almeno 3 seed di training per ogni variante RL; si riportano media e dispersione, mai solo il run migliore.
4. In valutazione nessuna esplorazione (epsilon = 0).
5. Un E2 che non batte E1 è un risultato valido, se ne analizziamo le cause.

## Metriche

Principale: **ritardo medio per veicolo** (tempo perso rispetto al viaggio libero, più l'attesa per entrare in rete). Secondarie: ritardo al 95° percentile, attesa media, coda media, veicoli non serviti a fine episodio. Il reward non è una metrica di confronto.

Per l'LSTM: MAE e RMSE per orizzonte e per scenario, anche solo sui picchi, contro persistenza e media storica.

## Minacce alla validità

| Rischio | Contromisura |
|---|---|
| Leakage temporale | l'ambiente espone solo la storia fino a t; `test_history_has_no_future_information` lo verifica |
| Leakage fra split | seed disgiunti per costruzione |
| Distribution shift dell'LSTM | la policy RL cambia gli arrivi interni alla griglia: raccogliere dati da più controller e misurare l'errore anche sul traffico generato dal RL |
| Previsione ridondante | l'agente vede già la densità su 200 m: E3 e l'analisi dell'orizzonte servono a capire se la previsione aggiunge informazione |

## Tracciabilità

Ogni run scrive un manifest con commit, stato del repository, hash della configurazione, versioni, split e controller. I risultati finali si producono con `git_dirty: false`.
