# Dinamiche di opinione — Modelli classici e agenti LLM

**Studio esplorativo dell'influenza sociale, della polarizzazione e della formazione delle camere dell'eco (echo chambers) attraverso la simulazione sociale computazionale.**

Progetto universitario per l'esame di Deep Learning del corso di laurea magistrale in Ingegneria Informatica, concepito anche come possibile punto di partenza per un futuro lavoro di tesi.

## Motivazioni e obiettivi

Le interazioni sociali possono modificare le opinioni individuali e dare origine a fenomeni collettivi come il consenso, il disaccordo persistente, la polarizzazione e la formazione di camere dell'eco. Come emergono questi fenomeni a partire dalle interazioni tra individui? In che modo le regole che governano tali interazioni contribuiscono a determinare il comportamento collettivo?

I modelli matematici classici di dinamica delle opinioni rappresentano questi meccanismi attraverso regole esplicite. I Large Language Models (LLM) introducono un diverso approccio alla simulazione: gli agenti artificiali possono scegliere i propri interlocutori, scambiare argomentazioni in linguaggio naturale e aggiornare le posizioni che esprimono.

Il progetto si propone di confrontare questi due approcci, collocandosi all'intersezione tra intelligenza artificiale, scienze sociali computazionali (*Computational Social Science*), modellazione ad agenti (*Agent-Based Modeling*) e studio dei sistemi complessi.

L'obiettivo non è riprodurre fedelmente una società umana, ma studiare in un ambiente controllato le dinamiche osservabili dei sistemi simulati, individuando analogie, differenze e limiti dei due paradigmi.

## Domanda di ricerca

> In condizioni di simulazione controllate, quali differenze emergono nella formazione e nell'evoluzione della polarizzazione delle opinioni e delle camere dell'eco tra i sistemi multi-agente basati su LLM e i modelli matematici classici di dinamica delle opinioni?

Il confronto ha carattere esplorativo: non si assume a priori che gli agenti LLM producano una maggiore o minore polarizzazione rispetto ai modelli classici, né che l'impiego del linguaggio naturale renda automaticamente la simulazione più realistica.

## Approcci di modellazione

| Modelli matematici classici | Agenti basati su LLM |
| --- | --- |
| Implementazioni dei modelli di Deffuant e Hegselmann–Krause (HK) | OLMo 3 7B Instruct, eseguito tramite Ollama |
| Regole esplicite di aggiornamento a confidenza limitata (*bounded confidence*) | Scambi in linguaggio naturale e aggiornamenti delle opinioni generati dal modello |
| Opinioni scalari nell'intervallo [0, 1] | Opinioni scalari nell'intervallo [0, 1], accompagnate da una descrizione testuale |
| Regole di interazione ed esposizione specifiche di ciascun modello | Selezione dell'interlocutore da parte del modello tra i vicini disponibili |

Entrambi i modelli classici sono implementati; la loro inclusione nel confronto definitivo e il relativo protocollo sperimentale devono ancora essere confermati. I meccanismi di esposizione, selezione e influenza sono considerati distinti, senza assumere che abbiano lo stesso significato nei due paradigmi.

### Progettazione della simulazione

Gli agenti sono collocati in una rete di interazione potenziale completa, statica, non orientata e priva di autoarchi. Nel sistema LLM le opinioni numeriche iniziali vengono assegnate esplicitamente; il modello genera le corrispondenti descrizioni testuali.

Ogni scambio sociale nel sistema LLM si articola in tre fasi:

1. L'agente iniziatore seleziona un interlocutore tra quelli disponibili e formula un messaggio.
2. L'interlocutore riceve il messaggio, aggiorna la propria opinione e formula una risposta.
3. L'iniziatore riceve la risposta e aggiorna la propria opinione.

Gli agenti hanno accesso al proprio stato corrente e allo scambio in corso, senza una memoria episodica delle interazioni precedenti. I log dettagliati vengono conservati per l'analisi del ricercatore. L'ordine degli interlocutori disponibili viene rimescolato in modo riproducibile.

Il confronto sperimentale prevede condizioni iniziali appaiate, esecuzioni ripetute, flussi pseudocasuali controllati e una normalizzazione del tempo basata sul numero cumulativo di attivazioni individuali. Il protocollo sperimentale prevede 50 agenti, 20 blocchi appaiati, 17 configurazioni e un orizzonte normalizzato di 20. Le metriche DER, S e Q sono implementate e verificate offline; la campagna sperimentale non è ancora avviata.

La sola dispersione numerica delle opinioni non è sufficiente per identificare una camera dell'eco: occorre considerare anche la struttura delle interazioni e l'esposizione selettiva nel tempo.

## Stato di avanzamento

- Implementazione dei motori classici e del sistema di simulazione basato su LLM completata.
- 291 test offline superati nella versione M27 e dopo la riorganizzazione del repository. La suite utilizza risposte simulate per verificare la componente LLM senza inferenze reali.
- Benchmark preliminare di OLMo e collaudo tecnico con quattro agenti completati su Google Colab (NVIDIA Tesla T4).
- Protocollo comparativo definito e metriche implementate offline; orchestrazione delle repliche, collaudo con 50 agenti e analisi statistica ancora da svolgere.

### Collaudo tecnico preliminare

Il primo pilot ha coinvolto quattro agenti chiamati a discutere del reddito di base universale (*Universal Basic Income*, UBI). Sono stati completati due scambi sociali, per un totale di dieci tentativi di inferenza (inizializzazione inclusa), senza errori. La durata media di inferenza riportata dal modello è stata di 1,69 secondi.

Nell'unica esecuzione osservata, una coppia di agenti ha interagito ripetutamente e le rispettive posizioni numeriche si sono avvicinate. Questi risultati attestano il funzionamento della pipeline, ma non dimostrano che gli agenti formino generalmente camere dell'eco, né che riproducano il comportamento umano. Non è stata ancora formulata alcuna conclusione scientifica comparativa.

Per i dettagli si rimanda alle [note del collaudo M28](docs/research/M28_PILOT.md).

### Esempio di simulazione classica

Il grafico seguente mostra l'evoluzione delle opinioni in una precedente simulazione dimostrativa del modello di Deffuant. Illustra gli strumenti di visualizzazione disponibili e non rappresenta un risultato della futura campagna sperimentale comparativa.

![Esempio dimostrativo delle traiettorie delle opinioni nel modello di Deffuant](examples/figures/deffuant/trajectories.png)

## Struttura del repository

```text
src/opinion_dynamics/
  core/          Stato numerico e topologia condivisi
  classical/     Modelli classici, scheduling, eventi e osservazioni
  llm/           Inferenza, prompt, validazione, interazioni e simulazione
  analysis/      Strumenti di visualizzazione dei modelli classici
  demos/         Simulazioni dimostrative e analisi di sensibilità
  tools/         Benchmark e comandi di visualizzazione
tests/           Test automatici e dati di supporto
experiments/     Configurazione iniziale del pilot
examples/        Esempi dimostrativi e grafici storici
docs/            Note tecniche, guide e registri della ricerca
runs/            Risultati generati localmente (esclusi da Git)
```

## Installazione ed esecuzione

È necessario un ambiente Python compatibile. Per il pilot LLM è inoltre richiesto un server Ollama attivo con il modello previsto già installato.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

È possibile eseguire una simulazione dimostrativa del modello di Deffuant senza Ollama:

```bash
python -m opinion_dynamics.demos.demo_deffuant --output runs/deffuant_demo_01
```

La [guida tecnica](docs/technical/RUNNING.md) contiene le istruzioni per il benchmark, il pilot LLM e le visualizzazioni, oltre alla descrizione degli output, delle dipendenze e della migrazione dalla struttura precedente.

La [panoramica della ricerca](docs/research/OVERVIEW.md) descrive i registri scientifici e il loro stato di avanzamento.

## Limiti metodologici ed epistemologici

Le risposte degli LLM dipendono dal modello preaddestrato, dalle successive procedure di addestramento e allineamento, dai prompt, dai parametri di campionamento e dalla rappresentazione delle opinioni.

Le posizioni numeriche dichiarate dagli agenti sono variabili operative della simulazione, non misurazioni di credenze interne. Un aggiornamento testuale o numerico non dimostra l'esistenza di un autentico cambiamento cognitivo.

Il sistema attuale utilizza un unico LLM condiviso e un solo argomento di discussione; non è stata effettuata una validazione empirica rispetto a dati sociali umani. I meccanismi di esposizione dei modelli classici e degli agenti LLM differiscono: il protocollo sperimentale definitivo dovrà tenere conto di tali differenze. Il [protocollo sperimentale](docs/research/M31_PROTOCOL.md) esplicita le scelte di misurazione e i loro limiti. Il pilot attuale è troppo limitato per consentire generalizzazioni.

## Riferimenti bibliografici essenziali

- Deffuant et al. (2000). *Mixing beliefs among interacting agents.*
- Hegselmann & Krause (2002). *Opinion dynamics and bounded confidence: models, analysis and simulation.*
- Cinelli et al. (2021). *The echo chamber effect on social media.*
- Chuang et al. (2024). *Simulating Opinion Dynamics with Networks of LLM-based Agents.*

La [bibliografia di lavoro](docs/research/BIBLIOGRAPHY.md) raccoglie gli ulteriori riferimenti teorici e metodologici del progetto.

---

**Stato del progetto:** ricerca universitaria in corso. Non sono ancora state formulate conclusioni definitive sulla polarizzazione o sulla formazione delle camere dell'eco.

### M32.2 — Campagna sperimentale riproducibile

`python -m opinion_dynamics.tools.campaign --help` espone i comandi `plan`,
`run` e `status`. Il profilo `campaign` definisce le 340 simulazioni concordate;
`pilot` definisce una prova separata con 50 agenti e T=1. Il runner conserva
manifest, tentativi e risultati, permette di saltare simulazioni già completate
e non modifica le dinamiche. Consultare [la guida operativa](docs/technical/RUNNING.md)
prima di avviare inferenze reali. Validazione offline: 317 test.
