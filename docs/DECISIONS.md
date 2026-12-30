# Decisioni di progetto

Ogni voce: cosa abbiamo scelto, perché, cosa abbiamo scartato. Le voci nuove vanno in fondo. Tutte sono state proposte dallo Studente A il 27 dicembre 2026 e diventano definitive con l'approvazione della PR.

## D1. SUMO e Python installati da `uv`

SUMO 1.29.0 arriva come pacchetto Python, con versioni bloccate in `uv.lock`: stesso simulatore per entrambi, su Windows, Linux e macOS con chip Apple. Python è fissato alla 3.12. PyTorch 2.14.1 con CUDA 13.0 è stato verificato sulla RTX 5070 Ti.

*Scartato*: installer di sistema più `SUMO_HOME`, perché le versioni divergerebbero facilmente.

## D2. Ambiente proprio su libsumo invece di SUMO-RL

SUMO-RL 1.4.5 si installa e si importa con il nostro stack, ma leggendone il sorgente abbiamo trovato problemi per questo esperimento:

- ignora in silenzio un cambio di fase richiesto prima del verde minimo: nel replay buffer finirebbe un'azione diversa da quella eseguita;
- ordina le corsie in uscita con un `set` di stringhe, il cui ordine cambia da un processo all'altro;
- non conta gli arrivi per corsia, che sono il cuore della parte LSTM;
- non fornisce metriche di fine episodio che includano i veicoli mai entrati in rete.

Il nostro ambiente implementa l'API standard PettingZoo ed è abbastanza piccolo da poterlo spiegare tutto all'esame.

*Scartato*: ereditare da SUMO-RL modificandone i metodi interni, più fragile e meno leggibile.

## D3. Quattro fasi, svolta a sinistra protetta

Nessuna fase contiene manovre in conflitto; un test lo verifica sulla rete generata da SUMO. Ogni ingresso ha una corsia per dritto e destra e una per la sinistra, così ogni corsia dipende da una sola fase.

*Scartato*: due fasi con sinistra permissiva. Meno azioni, ma le precedenze nascoste rendono il comportamento più difficile da interpretare.

## D4. Una decisione ogni 10 secondi

Con 3 s di giallo restano almeno 7 s di verde: il verde minimo è rispettato **per costruzione** e tutte le azioni sono sempre valide, senza mascheramento. Non c'è un verde massimo: un agente può lasciare una corsia in attesa a lungo, e per questo riportiamo anche il 95° percentile del ritardo.

*Scartato*: 5 s, perché con 3 s di giallo ne resterebbero 2 di verde e servirebbe mascherare le azioni.

## D5. Reward = meno la coda media

In ogni istante i veicoli fermi accumulano un secondo di attesa per ogni secondo che passa. Sommare le code nel tempo dà quindi il tempo totale di attesa: il reward punta direttamente a ciò che vogliamo ridurre. È limitato in [-1, 0], quindi non serve clipping, e un test ne confronta il valore con le attese calcolate da SUMO.

Limite: considera solo le corsie dell'incrocio stesso. Un agente può scaricare traffico sul vicino senza pagarne il costo.

*Scartato*: variazione del tempo di attesa (il default di SUMO-RL), il cui valore dipende dalla memoria dell'attesa dei singoli veicoli e non solo dallo stato osservato. *Rimandato*: reward globale, come variante esplicita.

## D6. Osservazioni uguali per tutti, senza identità dell'agente

Ogni incrocio vede le proprie 8 corsie nello stesso ordine: una sola rete neurale può controllarli tutti (*parameter sharing*) e ogni episodio produce esperienza per quattro. Aggiungere l'identità one-hot è una possibile ablation.

## D7. Previsione: 30 passi di storia, 6 di futuro

Un minuto in avanti copre circa 6 decisioni ed è oltre ciò che l'agente vede già: una corsia di 200 m si percorre in circa 15 s. Se l'orizzonte fosse più corto, la previsione ripeterebbe la densità osservata.

Gli arrivi per corsia in 10 s sono rari: circa 0,7 veicoli sulle corsie `TR`, 0,2 sulle `L`, e il 70% dei valori è zero. Per questo alla policy arriva la **somma** sui 60 s, meno rumorosa dei singoli passi.

In una prova su 32 episodi di train, la media degli ultimi 5 minuti prevede la somma a 60 s meglio della media dell'ultimo minuto (MAE circa 1,36 contro 1,69 veicoli). È quindi la finestra predefinita di `persistence_forecaster`, l'avversario che l'LSTM deve battere.

## D8. Domanda sintetica con parametri estratti dal seed

Partenze di Poisson con tasso variabile. L'ora e l'altezza del picco cambiano a ogni episodio: se fossero fisse, il modello potrebbe impararle a memoria invece di prevedere. `unseen` ha forma e direzione mai viste in training ed è riservato al test: il codice rifiuta di usarlo altrove.

## D9. Ciclo fisso calibrato

Abbiamo provato 6 cicli su 20 episodi di **train**; 30-10-30-10 s ha il ritardo medio più basso sia in `normal` sia in `rush`. Una baseline scelta a caso renderebbe il confronto con il RL troppo facile. Per rifarlo: `python -m scripts.run_experiment --name tune --split train --controllers fixed_time:2-1-2-1 fixed_time:3-1-3-1 fixed_time:4-1-4-1 fixed_time:3-2-3-2 fixed_time:4-2-4-2 fixed_time:5-2-5-2`.

Limite: tutti gli incroci hanno lo stesso ciclo senza sfasamento, cioè non c'è un'onda verde.

## D10. Le metriche contano tutti i veicoli

Il ritardo include i veicoli ancora in rete a fine episodio e quelli rimasti fuori per mancanza di spazio. I veicoli bloccati non vengono teletrasportati, come farebbe SUMO di default: altrimenti un ingorgo si risolverebbe da solo.

## D13. Rete 4x4 accanto alla 2x2

*30 dicembre 2026. D11 e D12 riguardano il DQN e stanno sul branch del RL.* La 4x4 ha 16 incroci come il paper e ogni agente vede gli stessi 21 numeri, quindi una politica passa da una rete all'altra. La 2x2 resta la rete principale perché un episodio costa molto meno.

*Scartato*: una mappa reale. Gli incroci sarebbero tutti diversi e cadrebbe l'idea di una rete neurale condivisa.

## D14. Imprevisti separati dagli scenari

*30 dicembre 2026, da confermare con B.* Corsia chiusa, incidente, pioggia e pedoni sono un'opzione a parte (`condition`), spenta di default. Così i risultati già ottenuti restano validi, e lo stesso traffico si confronta con e senza imprevisto. Il contratto fra i moduli non cambia.

- **Blocchi**: un veicolo in sosta che gli altri aggirano. Un veicolo "lentissimo" non bastava: SUMO cambiava corsia all'ostacolo e lasciava ferme le auto dietro.
- **Pioggia**: -15% di velocità e distanza di 1,2 s invece di 1,0. La FHWA riporta, su strade con semafori, -10/-25% di velocità e -2/-21% di flusso di saturazione ([fonte](https://ops.fhwa.dot.gov/weather/roadimpact.htm)). Il ritardo è calcolato rispetto a un viaggio libero *sotto la pioggia*.
- **Pedoni**: attraversano mentre passano le auto parallele, senza fasi in più. Limite: l'agente non li vede e non viene premiato se aspettano poco, quindi il loro ritardo va sempre riportato.

*Scartato*: chiudere la corsia intera nella rete. Ogni corsia serve manovre diverse, quindi alcune auto non avrebbero avuto alcun modo di proseguire.
