# Estensioni future — non incluse nella baseline

- Eterogeneità dell'apertura al confronto (epsilon) e della suscettibilità (mu); indipendenza iniziale come ipotesi, non evidenza.
- Opinioni multidimensionali e metriche di distanza.
- Studio autonomo dei meccanismi di omofilia e delle predisposizioni individuali, percezioni soggettive delle opinioni altrui, pregiudizi interpersonali e topologie dinamiche. Non esclude la selezione degli interlocutori e l’osservazione dell’esposizione necessarie alla domanda principale sulle echo chambers.
- Interazione fra topologia e distribuzione iniziale delle opinioni.
- Confronto di scheduling e modalità di aggiornamento; path dependence.
- Individui ponte, persistenza delle opinioni, segregazione.
- Approfondimenti delle metriche di echo chambers oltre gli indicatori essenziali di interazione ed esposizione, che restano da definire in M7 per il progetto d’esame.
- Validazione della stance detection: distinguere posizione, intensità, confidenza del classificatore e sentiment.
- Valutatore esterno della stance degli agenti LLM: confrontare la posizione numerica autodichiarata con una stima indipendente dal testo, verificare coerenza e bias di misurazione; valutare separatamente un eventuale uso del punteggio esterno per aggiornare lo stato. Estensione futura proposta dallo studente, non inclusa nella configurazione iniziale.
- Approfondimenti epistemologici su simulazione linguistica, rappresentatività e validazione empirica.

- Valutazione della persistenza e delle misure cumulative della polarizzazione, con orizzonti temporali e opportunità di interazione comparabili (proposta del tutor da discutere in M7).

- Introduzione di personalità, biografie, valori e identità socioculturali eterogenee negli agenti LLM, confrontandole con la configurazione a identità minimale. Estensione futura esplicitamente concordata, esclusa dalla configurazione iniziale.

- **Validazione empirica delle società artificiali (priorità futura espressa dallo studente, 4 dicembre 2026).** Approfondire Cinelli, De Francisci Morales, Galeazzi, Quattrociocchi e Starnini (2021), *The echo chamber effect on social media*, PNAS, [DOI](https://doi.org/10.1073/pnas.2023301118). Esaminare i dati e i metodi dello studio per valutare la comparabilità delle reti di interazione e delle misure di segregazione ideologica. Distinguere validazione distributiva, relazionale e comportamentale; separare dati di calibrazione e validazione. Verificare disponibilità delle variabili, definizione delle interazioni, scale temporali, orientamento ideologico e opportunità di esposizione: senza queste ultime non è garantita la calcolabilità dell'indice S originale. L'eventuale replica o estensione dello studio richiede un protocollo autonomo. I file grezzi non sono stati ancora esaminati. Esplicitamente esclusa dal progetto d'esame.

- **Dashboard interattiva (rinvio M13.3, 9 dicembre 2026).** Possibile estensione per la tesi: configurazione degli esperimenti, caricamento degli archivi, replay temporale e visualizzazione di opinioni, reti e statistiche mediante una UI separata dal motore (ad es. Streamlit/Plotly, non ancora adottati). Non necessaria per l’esame; sono già disponibili grafici offline Matplotlib e NetworkX. Valutarla soltanto se apporta un vantaggio scientifico, didattico o comunicativo concreto.

Questi temi sono candidati a studi successivi o alla tesi. Non ampliare la baseline senza discussione e approvazione dello studente.

## M14–M15 — Ulteriori sviluppi (10 dicembre 2026)
- R84: confronto controllato di checkpoint con base comune e post-training differenziato; popolazioni omogenee versus miste. I checkpoint Base/SFT/DPO/RLVR di OLMo 3 possono consentire studi sulle fasi di allineamento senza riaddestramento integrale. Non identificano automaticamente gli effetti causali né garantiscono indipendenza epistemica.
- Confronto sistematico fra LLM e quantizzazioni, verifica della sensibilità alla lingua e approfondimento della validità semantica; esclusi dalla baseline d'esame. OLMo 2 e Qwen2.5 restano alternative non benchmarkate.

## M16–M20 — Estensioni consolidate (10 dicembre 2026)
- Dialoghi multi-turn, reciprocità e durata dello scambio, confronto controllato fra aggiornamento simultaneo e sequenziale, effetti di ruolo e ordine; separare dal confronto principale.
- Memoria episodica con decadimento, reputazione e valutazione longitudinale degli interlocutori (R92); non prevista nella baseline, che mantiene solo stance e testo corrente.
- Evoluzione semantica: sentence embeddings e distanza coseno come candidati, cluster argomentativi, omofilia tematica distinta da ideologica, convergenza delle motivazioni, divergenza numerico-semantica (R95). Validare le misure: somiglianza semantica non coincide con accordo e riformulazione non implica cambiamento di posizione.
- Ablation study: Base/Instruct o checkpoint intermedi, rappresentazione scalare vs semantica, selezione casuale vs autonoma, ordine degli aggiornamenti, memoria, varianti dei prompt. Isolare i fattori con controlli pertinenti; nessuna prova causale già ottenuta (R96).
- Equifinalità e sufficienza generativa: confrontare traiettorie e configurazioni, definire margini di equivalenza motivati, distinguere analogia macrosociale e identità dei meccanismi (R97). Non trasformare il confronto esplorativo d'esame in test di equivalenza non pianificati.

Nessuna di queste estensioni è un requisito aggiuntivo della baseline.
