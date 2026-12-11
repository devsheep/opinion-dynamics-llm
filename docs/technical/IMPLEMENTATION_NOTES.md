# Note implementative — Opinion Dynamics

Registro tecnico incrementale, distinto dalle riflessioni scientifiche e dall'indice della tesi. Scopo: ricordare le scelte Python e architetturali utili per comprendere, mantenere e presentare il simulatore. Non è un manuale di programmazione.

Stato: 9 dicembre 2026 — incrementi 9.9.1–9.9.3. Note ricavate dal codice effettivo in `domain.py`, `opinion_model.py` e `scheduling.py` della versione 9.9.3. Ambiente previsto: Python 3.10+; libreria standard per il simulatore, pytest per i test.

## 9.9.1 — Agent, Topology, StateSnapshot, UpdateBatch

### Strutture dati e funzionalità Python

| Strumento | Dove | Perché |
|---|---|---|
| `dict` | Topology, StateSnapshot | Associazione ID → vicini oppure ID → opinione; accesso per chiave mediamente O(1). |
| `tuple` | Adiacenze, partecipanti | Sequenze immutabili; conservano l'ordine degli ID forniti. |
| `set` | `_unique_ids`, `validate_against` | Rilevamento dei duplicati e verifica di appartenenza alla popolazione. |
| `@dataclass(frozen=True, slots=True, init=False)` | Topology, StateSnapshot, UpdateBatch | Attributi non riassegnabili tramite la normale API, niente `__dict__` per istanza in queste classi, costruttore personalizzato. |
| `MappingProxyType` (`types`) | Topology, StateSnapshot | Vista in sola lettura di un dizionario interno costruito indipendentemente dagli input. |
| `__slots__`, `@property`, setter | Agent | Attributi espliciti, ID senza setter pubblico e opinione modificabile previa validazione. |
| `@classmethod` | `StateSnapshot.from_agents` | Costruttore alternativo che acquisisce lo stato di una popolazione di Agent. |
| `__getitem__`, `__len__` | StateSnapshot, UpdateBatch | Consentono rispettivamente `snapshot[id]` e `len(batch)`; integrazione con i protocolli Python. |
| `Iterable`, `Mapping` (`typing`) | Firme e annotazioni | Accettare collezioni e mappe senza vincolare il chiamante a list/dict; non impongono controlli a runtime. |
| `math.isfinite` | `_validate_opinion` | Esclude NaN e infinito; verifica anche l'intervallo [0,1] senza clipping. |

**Immutabilità e copie difensive.** `MappingProxyType` da solo non congela il dizionario originale; serve una copia indipendente. Anche `frozen=True` da solo non rende immutabili gli oggetti annidati. Qui i valori sono float oppure tuple di interi. Nei costruttori personalizzati delle dataclass frozen, `object.__setattr__` inizializza gli attributi. L'immutabilità riguarda la normale API, non una barriera di sicurezza contro accessi deliberati agli internals.

**Separazione delle responsabilità.** Agent conserva lo stato corrente; Topology rappresenta le opportunità strutturali; StateSnapshot è la fotografia pre-batch; UpdateBatch identifica chi viene elaborato. Lo snapshot evita di contaminare i calcoli con aggiornamenti intermedi, alterando così la dinamica matematica prevista.

**Validazione esplicita.** ID interi (booleani esclusi), opinioni finite nell'intervallo [0,1], popolazioni e batch non vuoti, ID univoci. I controlli fra oggetti (`validate_against`) verificano la coincidenza delle popolazioni e l'appartenenza dei partecipanti. Queste condizioni non derivano automaticamente dalle annotazioni di tipo.

**Costo delle strutture.** La lista di adiacenza esplicita di un grafo completo richiede O(N²) tempo e spazio di costruzione; conserva N(N−1) riferimenti ai vicini. La ricerca di un vicino in una tupla costa O(N) nel caso peggiore; la creazione dello snapshot costa O(N). Per popolazioni grandi si potrà valutare una rappresentazione implicita del grafo completo, senza cambiare il modello. Nessun benchmark o ottimizzazione aggiuntiva effettuati.

## 9.9.2 — OpinionModel e UpdateResult

### Astrazioni e pattern

| Strumento o pattern | Dove | Perché |
|---|---|---|
| `ABC`, `@abstractmethod` (`abc`) | OpinionModel | Definire un contratto astratto: una sottoclasse concreta deve implementare `_compute_updates`. |
| Template Method | `OpinionModel.compute_updates` | Sequenza comune: validare gli input, delegare il calcolo alla sottoclasse, verificare il tipo e la coerenza del risultato. |
| Strategy (ruolo concretizzato in 9.9.3) | OpinionModel | Incapsulare regole di influenza sostituibili; la composizione con lo scheduling è introdotta in 9.9.3. |
| Oggetto-valore / DTO del risultato | UpdateResult | Trasportare nuove opinioni ed esposizioni, senza commit né riferimenti agli Agent mutabili. |
| Copie difensive | UpdateResult | Mappe interne in sola lettura e tuple; le proprietà pubbliche producono nuovi dict e nuove liste di esposizioni. |

**Contratto comune.** `compute_updates(batch, state, topology) -> UpdateResult` centralizza la validazione. `updates` contiene valori assoluti, anche invariati; `exposures` contiene una lista per ogni ricevente, anche vuota. I riceventi devono coincidere con il batch, le fonti devono appartenere alla topologia ed essere vicini ammissibili. Una fonte può essere esterna al batch. Auto-esposizioni e interlocutori duplicati per ricevente nello stesso batch classico sono esclusi.

**Nota sulle copie.** Le proprietà `updates` ed `exposures` restituiscono copie modificabili, non le strutture interne. Modificare tali copie non modifica il risultato. Ciò comporta un costo proporzionale alla quantità di dati restituiti; evitare accessi ripetuti inutili nei cicli futuri. L'interfaccia con liste è coerente con i test di M9.8.

**Limiti del contratto.** Python permette di sovrascrivere anche il metodo pubblico: ABC non impedisce di aggirare la validazione né dimostra che una sottoclasse implementi la matematica corretta. Cardinalità specifiche dei batch, formule, sincronia e invarianti dei modelli richiedono controlli ulteriori. Il divieto di fonti duplicate va rivalutato per eventuali scambi linguistici multipli.

### Verifica

`pytest` è una dipendenza di sviluppo, non del nucleo del simulatore. `test_domain.py` verifica le strutture del dominio; `test_model_contract.py` usa uno stub per verificare il contratto astratto. La roadmap registra 40 test cumulativi superati nella versione 9.9.2. I test matematici in `test_opinion_models.py` richiedono ancora i modelli concreti e la fixture `compute`. Verifica software distinta dalla validazione empirica.

## 9.9.3 — SchedulingPolicy e SimulationDynamics

| Strumento o pattern | Dove | Perché |
|---|---|---|
| `random.Random` | PairwisePolicy | Generatore pseudocasuale iniettato dall'esterno; consente di isolare il flusso dello scheduling da quello dell'inizializzazione. Non viene reinizializzato a ogni batch. |
| `Random.sample(population, 2)` | PairwisePolicy | Estrazione uniforme di due ID distinti sulla topologia completa; le coppie possono ripetersi tra batch. |
| Strategy e Dependency Injection | OpinionModel, SchedulingPolicy, PairwisePolicy | Separare regola di influenza e selezione del batch; ricevere esplicitamente il generatore. |
| Template Method e hook | `next_batch`, `compute_updates`, `_validate_batch` | Validazione comune con punti di estensione per il comportamento specifico. |
| `@dataclass(frozen=True, slots=True)`, `__post_init__` | SimulationDynamics | Verificare l'accoppiamento dei componenti dopo l'inizializzazione; impedire la normale riassegnazione dei riferimenti a modello e policy. |
| Composizione vincolata | PairwiseDynamics, SynchronousDynamics | Costruttori che assemblano la policy corrispondente al contratto del modello; nessuna factory separata. |
| `isinstance`, `type(...) is ...` | SimulationDynamics | Controllo nominale dei contratti astratti dei modelli e delle classi esatte delle policy. |

**Riproducibilità.** `random.Random(seed)` usa Mersenne Twister nel generatore standard di Python. Conservare seed, versione/implementazione Python, ordine effettivo degli ID e sequenza delle chiamate; `getstate()` e `setstate()` consentono rispettivamente acquisizione e ripristino dello stato del generatore (non ancora persistito). Il seed non basta per garantire risultati identici se cambiano gli input o la sequenza delle estrazioni. Stream separati richiedono istanze effettivamente distinte; l'iniezione non lo garantisce da sola.

**Contratti e limiti.** PairwiseOpinionModel e SynchronousOpinionModel restano astratti: controllano la forma del batch ma non le formule. SimulationDynamics accetta le due classi esatte di policy: estendere lo scheduling richiederà rivedere esplicitamente il controllo di compatibilità. L'immutabilità della composizione è superficiale, non congela lo stato del generatore né i modelli. La sincronia dipende ancora dallo Scheduler e dal commit; HK non richiede parallelismo fisico. PairwisePolicy assume il grafo completo attualmente implementato; su grafi non completi il campionamento dovrebbe essere adattato.

**Costo.** L'estrazione di due elementi ha costo atteso costante nel generatore standard per popolazioni sufficientemente grandi, ma `topology.agent_ids` costruisce ogni volta una tupla di N ID: la chiamata completa ha costo O(N). La policy globale richiede O(N) per la costruzione del batch. I controlli delle esposizioni già presenti in UpdateResult verificano l'appartenenza a tuple di vicini: in HK denso possono raggiungere O(N³) nel caso peggiore; da monitorare al benchmark, non ottimizzato in questo incremento.

**Verifica.** `test_scheduling.py` aggiunge 18 test (58 cumulativi superati): riproducibilità a seed e ordine fissati, avanzamento del generatore, indipendenza della scelta dalle opinioni, batch globali, controlli delle popolazioni e delle cardinalità, rifiuto delle composizioni incompatibili. Non sono test di uniformità statistica né delle formule matematiche. I test di M9.8 restano da collegare.

## 9.9.4 — Scheduler, Updater e gestione temporale

| Strumento o pattern | Dove | Perché |
|---|---|---|
| `fractions.Fraction` | `Scheduler.normalized_time`, `run_until` | Rappresentazione razionale esatta di A/N; confronto senza errori di accumulo in virgola mobile. |
| Copia difensiva e ownership | Scheduler | Costruzione degli agenti da configurazione iniziale indipendente; accesso pubblico tramite snapshot. |
| Orchestrazione e delega | Scheduler, Updater | Separazione tra coordinamento, calcolo, validazione e pubblicazione degli aggiornamenti. |
| Buffer logico | UpdateResult | Conserva tutti i valori prima del commit; non serve un secondo buffer. |
| Fail-stop | Scheduler.step | Un errore nel batch marca l'esecuzione come fallita e ne impedisce la prosecuzione; l'eccezione viene rilanciata. |

**Tempo e arresto.** Contatori interi per step e attivazioni. `run_until` accetta int o Fraction, con orizzonte assoluto; rifiuta prima di consumare casualità i target non raggiungibili con batch interi. Per N dispari, un orizzonte intero comune ai due modelli deve essere pari. Scelta tecnica provvisoria, non definizione del valore sperimentale di T. Non arresta per equilibrio. Nessuna conversione a float necessaria nel nucleo.

**Commit e limiti.** L'Updater verifica lo snapshot rispetto allo stato corrente e controlla il risultato prima di mutare gli agenti; i setter validano nuovamente i valori. La pubblicazione è logicamente simultanea nel motore sequenziale, non una transazione atomica in presenza di concorrenza. Nessun rollback delle mutazioni o dello stato RNG in caso di guasto inatteso. `step()` restituisce la coppia (batch, risultato) applicata; non memorizza lo storico. Eventi e persistenza nel prossimo incremento. Le istanze di dinamica/generatori devono essere costruite separatamente per ogni replica. Le verifiche complete dello stato aggiungono costo O(N) a ciascun batch, oltre al costo delle esposizioni già documentato.

**Verifica.** `test_scheduler.py`: 20 nuovi test (78 cumulativi), inclusi commit bilaterale e globale con stub di scambio/rotazione, aggiornamenti nulli, orizzonti esatti e irraggiungibili, mancata modifica del RNG in caso di target non valido, rifiuto di snapshot obsoleti e risultati parziali, riproducibilità e blocco dopo errore. Gli stub non sono modelli scientifici. I test matematici di M9.8 non sono stati eseguiti.

## 9.9.5 — InteractionEvent, EventCollector

| Strumento o pattern | Dove | Perché |
|---|---|---|
| `collections.Counter` | `EventCollector.exposure_counts()` | Conteggia le occorrenze delle coppie ordinate (sorgente, ricevente) senza inizializzare manualmente i contatori. |
| `Iterator`, `yield` | `EventCollector.replay()` | Produce uno snapshot alla volta senza costruire anticipatamente tutte le traiettorie. |
| `json`, `pathlib.Path` | `save()` e `load()` | Esportazione portabile e leggibile, con versione dello schema. |
| Composizione di oggetti immutabili | `InteractionEvent` | Riutilizza UpdateBatch e UpdateResult; accessori pubblici senza duplicare i dati internamente. |
| Log append-only e replay | `EventCollector` | Ricostruzione delle opinioni mediante applicazione ordinata degli aggiornamenti assoluti; nessuna riesecuzione delle regole. |

**Persistenza.** Il JSON contiene stato iniziale, ordine degli ID della topologia completa, eventi e flag failed. Le mappe sono serializzate come liste di coppie ID-valore per preservare il tipo intero degli ID; Fraction come coppia numeratore-denominatore. Il caricamento rivalida cronologia, tempi, ID e vincoli topologici. Il log è mantenuto in memoria fino al salvataggio esplicito: nessun database, streaming su disco, scrittura atomica o checkpoint del RNG. Il flag failed=False non dimostra il raggiungimento dell'orizzonte prestabilito. Metadati completi della replica (parametri, seed, versione, target) e diagnostica persistente ancora mancanti. Replay dello stato scalare, non ripresa dell'esecuzione né riproduzione indipendente del modello. Pattern affine all'event sourcing, non un'architettura event sourcing completa: gli agenti restano lo stato operativo del motore.

**Errori e API.** `Scheduler.step()` conserva il contratto di ritorno (batch, risultato). Lo Scheduler registra un evento dopo commit e contatori; se la registrazione fallisce, blocca l'esecuzione e marca anche il log come fallito. Il prefisso registrato può non coincidere con lo stato effettivo dopo un commit non registrato. Nessun rollback; eccezione rilanciata ma non serializzata. Le proprietà degli eventi riutilizzano le copie difensive di UpdateResult. EventCollector non applica formule o metriche e non modifica il criterio di arresto.

**Costo.** Memoria del log proporzionale alla somma delle dimensioni dei batch e delle esposizioni; in HK denso fino a O(T N²) per T batch. `state_at(k)` ripercorre i primi k eventi; `replay()` restituisce snapshot completi uno alla volta (O(N) per copia, oltre alle applicazioni degli aggiornamenti e alle copie difensive). La proprietà `events` crea una tupla di riferimenti O(T); `save()` e `load()` costruiscono il documento intero in memoria. I controlli delle esposizioni possono ancora raggiungere O(N³) per batch denso e sono ripetuti in fase di registrazione. Da misurare prima di ottimizzare.

**Verifica.** `test_events.py`: 19 nuovi test, 97 cumulativi superati, esclusa suite M9.8. Verificati immutabilità, cronologia, topologia, conservazione dei non partecipanti, replay e round-trip JSON, esposizioni nulle/invariate e dirette, archivio vuoto, fallimento prima e dopo commit e rifiuto di alcuni dati alterati. Test con stub, non con le formule definitive. Il conteggio diretto è un dato elementare, non ancora una misura di echo chamber: convenzioni di aggregazione e finestre da definire.

## Aggiornamenti successivi

Aggiungere una breve sezione per incremento o modulo, annotando soltanto strumenti effettivamente adottati, pattern riconoscibili, motivazione, vincoli e compromessi rilevanti. Distinguere le scelte implementate dalle proposte future. Non duplicare la roadmap, il registro delle riflessioni o la bibliografia; nessuna modifica della baseline deriva automaticamente da queste note.


## 9.9.6 — Osservazioni e statistiche

- `statistics.mean` e `statistics.pvariance`: media e varianza di popolazione (N, non N−1); nessuna libreria numerica esterna. Sono statistiche descrittive, non misure sufficienti della polarizzazione.
- `collections.deque`: coda a doppia estremità, `append`/`popleft` efficienti O(1) alle estremità. Conserva riferimenti agli eventi recenti per la massima finestra richiesta; non duplica i payload né sostituisce il log completo. I conteggi vengono ricalcolati al momento dell’osservazione, senza contatori incrementali per finestra.
- `Fraction` e operatore `%`: verifica esatta di frequenze multiple del passo del batch e degli istanti di campionamento; nessun confronto temporale approssimato. Frequenza e ampiezza sono distinte; finestre (τ−w,τ] complete, attribuzione al tempo di completamento. Le scelte di allineamento sono tecniche e provvisorie.
- Dataclass frozen/slots (`ObservationRule`, `ObservationPolicy`, `Observation`): configurazioni e campioni immutabili tramite API pubblica; `object.__setattr__` normalizza i tempi nel costruttore. `ExposureCounts` è un alias per tuple di triple (sorgente, ricevente, conteggio), ordinato in modo deterministico; tupla vuota = nessuna esposizione in una finestra osservata.
- `zip(..., strict=True)` (Python 3.10+): accoppia eventi e snapshot del replay, rilevando lunghezze incoerenti. `next` salta lo stato iniziale già osservato.
- Separazione delle responsabilità: policy dichiarativa, collector analitico, log elementare. Approccio affine a Strategy per il protocollo di osservazione, non un Observer pattern a sottoscrizioni: lo Scheduler invoca esplicitamente il collector opzionale dopo il commit e la registrazione. Stesse funzioni per online, replay e sintesi finale; nessun accesso al RNG.
- Costi: statistiche di stato O(N) a campionamento (oltre all’acquisizione dello snapshot post-commit, oggi O(N) per batch osservato dal collector); conteggi per finestra O(E_w + K log K), con E_w esposizioni nella finestra, K coppie dirette distinte (ordinamento dell’output). Deque O(numero di eventi nella finestra maggiore) in riferimenti; log integrale e osservazioni memorizzate restano in memoria. Replay ricostruisce uno snapshot per batch. Nessun benchmark.
- Limiti: una regola per metrica; nessuna metrica S/Q definitiva, nessuna persistenza automatica della policy o delle osservazioni; la sintesi finale riguarda il prefisso disponibile, non prova completamento. Errore analitico in esecuzione causa fail-stop e marcatura del log; campioni parziali non sono risultati validi.
- Test: 18 nuovi, 115 cumulativi superati (suite M9.8 esclusa perché modelli concreti ancora assenti). Verificati griglia, finestre, assenza di esposizioni, uguaglianza online/offline dopo JSON, invarianza della traiettoria e gestione degli errori.


## M9.9.7 — Integrazione e verifica

- `argparse`: interfaccia a riga di comando per l’esempio eseguibile; `pathlib.Path.mkdir(exist_ok=False)` impedisce di sovrascrivere una directory di risultati esistente. Guard `if __name__ == "__main__"` separa import e avvio.
- `platform.python_version()` e `platform.python_implementation()`: metadati dell'ambiente della demo. Manifest JSON separato dagli eventi, scritto a conclusione della demo; non è ancora un protocollo generale di tracciamento delle repliche. Le coppie ID-valore vengono costruite come liste per preservare l'uguaglianza dopo serializzazione JSON (le tuple sono convertite in liste). Il primo test di round-trip del manifest ha rilevato questa differenza, corretta prima della verifica finale.
- Test end-to-end: confronto con stati attesi calcolati indipendentemente dal motore, verifica della cronologia, conteggi diretti, snapshot e replay per popolazioni pari/dispari e ID non consecutivi. Stub di scambio e rotazione, non leggi scientifiche.
- `verify_completed_run`: costo O(T) per T eventi, controlla il flag di fallimento, numero di batch, cardinalità e tempo esatto rispetto al protocollo atteso. Non è verifica matematica delle formule o validazione empirica; nessuna autenticazione degli archivi.
- `conftest.py` e `pytest.skip`: fixture temporanea esplicita per i 14 test matematici, da sostituire nei prossimi moduli. Test originali preservati. Esecuzione finale: 123 passed, 14 skipped (CPython 3.13.5).
- Nessuna modifica ai sei moduli del nucleo 9.9.6. Limiti invariati: log in memoria, serializzazione non transazionale, controlli delle esposizioni fino a O(N³) in HK denso, nessun benchmark, metadati completi e metriche S/Q ancora da definire.


## M10.1–10.2 — Deffuant

- `DeffuantOpinionModel` specializza `PairwiseOpinionModel` (Template Method già adottato); dataclass frozen/slots con `__post_init__` per validare i parametri, riutilizzando il validatore scalare del dominio. `DeffuantDynamics` specializza la composizione bilaterale e riceve un `random.Random` dall'esterno. Nessuna nuova dipendenza runtime.
- Un unico `delta = mu * (xj - xi)` calcolato sullo snapshot, poi `xi + delta`, `xj - delta`. Aritmetica float: conservazione della media e contrazione sono esatte matematicamente, non necessariamente bit per bit. Nessun clipping e nessun `isclose` nel confronto stretto con epsilon; la tolleranza di 1e-12 riguarda le asserzioni, non la dinamica. Nei casi al bordo la rappresentazione binaria può incidere sulla decisione.
- Regola locale O(1); il batch complessivo del motore non è O(1), poiché acquisizione e verifiche dello stato globale sono O(N), oltre a raccolta e osservazioni. Nessun benchmark.
- Fixture pytest restituisce un adattatore reale: costruisce stato, batch, topologia e istanza del modello; non replica le formule. I quattro casi HK restano esplicitamente skipped. 10 nuovi test (validazione parametri, epsilon nullo e integrazione reale); 143 passed, 4 skipped in CPython 3.13.5. Nessuna modifica ai sei moduli comuni.


## M10.3 — Dimostrazione controllata

- `demo_deffuant.py`: nuova istanza `Random(seed)` per ciascun valore di epsilon; verifica esplicita dell’identità della sequenza di coppie dagli archivi, non semplice assunzione basata sul seed. Confronto di stati pre-evento e aggiornamenti durante la lettura del log, senza rieseguire la dinamica. `statistics.mean` e `pvariance` per i campioni. Conteggi di variazioni float esatte (anche variazioni minime), soglia stretta sullo stato pre-evento e gruppi iniziali fissi; non sono metriche S/Q. Nessuna modifica al nucleo, nessuna nuova dipendenza. Metadati e campioni a precisione completa in summary.json; archivi completi separati. Esempio didattico, non campagna sperimentale.


## M11.1–11.2 — Hegselmann–Krause

- `HKOpinionModel` riutilizza il Template Method del contratto sincrono; dataclass frozen/slots, validazione di epsilon mediante il validatore scalare del dominio. `HKDynamics` riutilizza la composizione sincrona; nessun RNG.
- List comprehension per i vicini compatibili; unpacking `*(state[j] for j in sources)` materializza le opinioni dei vicini nella lista passata a `statistics.mean`, insieme all’opinione del ricevente. La lista è temporanea; l'auto-inclusione è esclusa da exposures. Tutte le letture provengono dallo stesso snapshot.
- Aritmetica float: confronto inclusivo senza tolleranza, analoghi limiti al bordo di Deffuant; la media usa `statistics.mean`, non una somma manuale. Costo della regola O(N²) in numero di controlli e aggregazioni scalari su grafo completo; memoria di output fino a O(N²) per le esposizioni; validazione comune e commit/registrazione possono costare O(N³) in HK denso perché `has_edge` ricerca in una tupla. Nessun benchmark o ottimizzazione.
- Fixture reale per entrambi i modelli, senza skip; 11 nuovi casi HK. Esito 158 passed (CPython 3.13.5), 14 casi originali invariati. Nessuna modifica al nucleo comune o dipendenza runtime aggiuntiva.


## M11.3 — Confronto didattico e sensibilità numerica

- `demo_hk.py` usa i metadati e gli archivi Deffuant di M10.3; esegue HK, salva e rivalida gli archivi, ricostruisce le traiettorie con `replay()` e calcola conteggi diretti per finestre (a,b]. Gruppi definiti dagli stati iniziali, non comunità rilevate. Un singolo riferimento alla tupla `events` evita copie ripetute durante il replay. Conteggi per scansione, non ottimizzazione incrementale.
- Diagnostica indipendente con `Fraction(str(x))` e `Fraction(3,10)` per interpretare esattamente i valori decimali iniziali: epsilon=.30, consenso a 1/2 dopo 4 iterazioni, contro circa .507517312 dopo 5 nel simulatore float. Per esempio abs(.45-.15)=.30000000000000004 > .3. Nessun isclose o cambiamento del motore; la diagnostica non sostituisce le formule del simulatore e non è una nuova baseline. Da decidere la convenzione numerica prima della campagna sperimentale.
- Nessuna nuova dipendenza runtime; 158 test superati.


## M12 — Decisione architetturale: nucleo nativo anziché Mesa

- **Decisione approvata dallo studente (9 dicembre 2026):** mantenere il simulatore Python nativo; Mesa 3.x è stato valutato attraverso la documentazione e il confronto delle astrazioni, non mediante installazione, benchmark o porting.
- **Motivazione:** preservare contratti di scheduling, snapshot e commit, tempo normalizzato esatto, log completo e replay; riusare i 158 test già verificati; evitare dipendenze e rischio di regressioni senza un beneficio dimostrato. Non è un giudizio di superiorità assoluta rispetto a Mesa. Compatibilità con futuri agenti LLM ancora da verificare.
- **Requisito di visualizzazione espresso dallo studente:** non rinunciare alle capacità esplorative che motivavano l'interesse per Mesa. Proposta tecnica per M13: mantenere il livello grafico separato dal motore, leggere snapshot e archivi di eventi; valutare Matplotlib per grafici statici, NetworkX per la rappresentazione delle reti e Plotly/Streamlit per interattività. Stack e funzionalità puntuali non ancora adottati né implementati. Nessuna modifica alla baseline o alle dipendenze runtime.


## M13.1 — Leggibilità ispirata a Mesa e visualizzazione offline

- Requisito dello studente: leggibilità istruzione per istruzione e nomenclatura vicina a Mesa (riferimento: https://mesa.readthedocs.io/v3.5.2/getting_started.html). Convenzioni: identificatori inglesi descrittivi, type hints e argomenti espliciti; separare calcolo, commit e osservazione; commentare la semantica scientifica, non l'ovvio. Conservare `step()`, `step_count`, `normalized_time`, `agent_id`, `neighbors`, `rng` e i contratti già testati; niente falsa compatibilità con Mesa o rinominazioni cosmetiche delle API.
- Refactoring mirato dei soli nuclei `deffuant.py` e `hk.py`: identificativi e opinioni espliciti, distanza, spostamento, vicini compatibili, nuova opinione, aggiornamenti ed esposizioni separati. HK usa cicli espliciti al posto di comprehension e unpacking. Stessa sequenza di operazioni numeriche, medesime soglie e ordinamento. 162 test passati in 1.18 s; rieseguite le sei demo classiche, archivi degli eventi identici byte per byte ai precedenti. Nessuna prova di equivalenza universale o revisione completa del codice.
- `OpinionSeries` dataclass immutabile con tuple: ID espliciti e tempi `Fraction`, conversione in float esclusivamente per l'asse grafico. `collect_opinion_series` usa il replay, non il motore; memoria O(TN) per materializzare gli stati. Rifiuta archivi marcati falliti; un prefisso senza errori può essere visualizzato ma non certifica il completamento. Grafici PNG con Matplotlib 3.10.8 opzionale, import locale; istogrammi con 10 bin fissi e conteggi assoluti, non rilevamento dei cluster. `visualize.py` usa argparse; output in nuova directory. Test di replay, tempo esatto, prefisso iniziale, fallimento ed esportazione senza mutazione. Le linee collegano gli stati discreti, non implicano evoluzione continua. Reti, dashboard e sensibilità ancora da sviluppare.


## M13.2 — Reti sociali offline

- NetworkX 3.6.1, import locale e dipendenza opzionale in `requirements-visualization.txt`. `Graph` per topologia potenziale, `DiGraph` per esposizioni; attributi `opinion` nei nodi, `weight` negli archi, `start_time` e `end_time` nel grafo. Tutti gli ID, inclusi isolati, sono preservati. La direzione è sorgente → ricevente e non il contrario. `Counter` aggrega le esposizioni senza simmetrizzazione.
- `build_exposure_graph` legge solo eventi con start < tau <= end, tempi esatti `int`/`Fraction`, fine coincidente con uno stato registrato, nessuna interpolazione. Una finestra nulla è ammessa, anche a tau=0. Il colore indica l'opinione dopo il batch finale, non l'opinione media nella finestra. Rifiuta archivi falliti; un prefisso senza errori può essere visualizzato ma non certifica il completamento. Layout `nx.circular_layout` sull'ordine degli ID della topologia, stabile entro lo stesso ordine, non usa i pesi o le opinioni. Scala viridis [0,1], spessore 0.6 + log2(weight) punti (non lineare), frecce curve.
- `visualize_network.py` usa `argparse` con `Fraction` per tempi CLI esatti (es. 2/3). Esporta un PNG senza sovrascrivere file esistenti; grafi costruiti in memoria. Scansione degli eventi e replay fino allo stato finale per ogni richiesta, senza cache; disegno di grafi densi potenzialmente poco leggibile. Nessun algoritmo di comunità o metrica S/Q. Quattro PNG da archivi M10/M11, senza rieseguire la dinamica. 7 nuovi test (direzione, pesi, isolati, finestre, tempi, archivi reali, PNG); 169 test passati. Nessun cambiamento ai modelli, scheduling o log.

## M13 — Delimitazione dello sviluppo software (9 dicembre 2026)

- Priorità scientifica esplicitamente condivisa dallo studente: niente funzionalità di prodotto prive di un requisito scientifico; conservare leggibilità, test, riproducibilità e strumenti di visualizzazione offline. M13.3 (dashboard) rinviato a FUTURE_WORK.md; M13.4 introduttivo, campagna definitiva in Fase 5. Nessuna modifica al codice o alle dipendenze in questa decisione.


## M13.4 — Sensibilità didattica

- `demo_sensitivity.py`: semplice ciclo sulle cinque soglie, generatori `Random(seed)` nuovi per ogni esecuzione Deffuant, nessuna replica identica HK. Stato iniziale comune, orizzonte esatto; `verify_completed_run`, confronto dello snapshot con il replay e uguaglianza delle sequenze ordinate dei partecipanti per seed tra soglie. Ogni archivio JSON è conservato con metadati in `summary.json`. Varianza di popolazione e diametro finale descrittivi; niente clustering o nuove metriche S/Q. Nessuna nuova infrastruttura o dipendenza, 169 test superati. I parametri sono didattici, scelti dal tutor, non protocollo definitivo. Rimane il problema numerico dei confronti float vicino alla soglia.

## M15 — Inferenza cloud e selezione del modello (10 dicembre 2026)
- Colab gratuito + Ollama nello stesso runtime; T4 con 15360 MiB osservati nella sessione precedente. Setup temporaneo (zstd, installazione, server, download), verificare ogni sessione. Primo Qwen2.5-0.5B Base: 0,43 token/s in una richiesta lenta, poi 171,38 / 173,92 / 207,25 token/s con prompt ripetuto; causa non accertata. Non trasferire queste prestazioni a OLMo.
- Warm-up separato, logging tempi e cache, timeout e errori senza commit incompleti; checkpointing da progettare. Master seed e flussi separati; non riusare lo stesso seed a ogni chiamata. Ripetibilità esatta non garantita.
- OLMo 3 7B Instruct Q4_K_M (`olmo-3:7b-instruct-q4_K_M`), candidato prioritario: trasparenza dei dati, codice, checkpoint e post-training SFT/DPO/RLVR; licenza Apache 2.0. Non dimostrata minore distorsione. Prima risposta funzionante riferita dallo studente; nessuna misura prestazionale OLMo ancora disponibile.
- Per vincoli temporali, il tutor propone una verifica minima a singolo candidato, non un ranking. `benchmark_olmo.py`: 3 warm-up, 5 richieste misurate identiche (inglese, temperature 0, seed 42, num_ctx 4096, num_predict 128), 3 micro-prove JSON/ruolo/istruzioni senza grammatica vincolata; registra versione, digest, Modelfile, GPU, cache, risposte, tempi, terminazione ed errori. I micro-test non dimostrano comprensione generale o validità sociale. Nessun benchmark eseguito dal tutor su Colab; solo controllo sintattico locale. Prestazioni a prompt ripetuto non rappresentative dell'intera simulazione; soglia di throughput da fissare dal budget sperimentale, non dall'esito sociale. Configurazione di prova distinta da quella definitiva.
- Criterio di ammissione preliminare proposto: tutte le cinque richieste misurate completate, nessun errore nelle misure, tre micro-prove superate e costo computazionale compatibile con il budget; eventuali fallimenti da diagnosticare senza selezionare per polarizzazione. Rinviati confronti sistematici e verifiche funzionali realistiche a M16–M19. Fonte modello: https://huggingface.co/allenai/Olmo-3-7B-Instruct ; tag: https://ollama.com/library/olmo-3:7b-instruct-q4_K_M ; API: https://docs.ollama.com/api/chat .

## M16–M20 — Contratti concettuali per la Fase 4 (10 dicembre 2026)

**Stato:** progettazione teorica, non implementazione verificata. Il nucleo classico rimane invariato. Il benchmark `benchmark_olmo.py` non è stato eseguito dal tutor sul runtime Colab; funzionamento della prima generazione riferito dallo studente, nessun dato prestazionale o funzionale completo ricevuto.

### Decisioni concordate
- Stato individuale: ID immutabile, stance finita in [0,1] e opinione semantica corrente. Nessuna memoria episodica nel contesto futuro; il simulatore conserva la storia e il contesto dello scambio in corso. Un servizio di inferenza Ollama condiviso; contesti, stati e sorgenti pseudocasuali individuali/di richiesta da gestire separatamente, senza passaggio accidentale di informazioni fra agenti. Non equivale a eterogeneità cognitiva.
- Inizializzazione: lo scalare è assegnato dal simulatore e condiviso tra repliche appaiate; il testo viene generato dall'LLM senza cambiare lo scalare. Registrare configurazione e stato iniziale completo.
- Selezione autonoma entro le opportunità offerte dal grafo; niente omofilia, consenso, apertura o resistenza prescritti. Prompt in inglese, versionati; scelta: `Choose the agent you would most like to interact with.` Aggiornamento: `Read the received message and determine your current opinion. You may maintain or change your previous opinion.` Queste frasi sono concordate, non il template completo.
- Scambio singolo bidirezionale, aggiornamento sequenziale: il destinatario può aggiornarsi e rispondere, poi l'iniziatore può aggiornarsi sulla risposta. Non imporre simmetria, convergenza o conservazione della media. Conservare gli aggiornamenti individuali validi se un passaggio successivo fallisce. Commit atomico della coppia stance/testo del singolo agente (validità strutturale, non garanzia di coerenza semantica).
- Self-reported stance come variabile operativa; nessuna correzione esterna o valutatore indipendente. Conservare anche testo, messaggi ed errori. Non confondere output valido invariato con inferenza fallita.

### Proposte da confermare in M21–M26
- Configurazione C: ID, stance e breve opinione pubblica dei candidati prima della selezione; messaggi argomentativi solo nello scambio selezionato. L'accesso alle posizioni pubbliche è già una forma di esposizione: distinguere visibilità nel prompt da ricezione del messaggio e da aggiornamento. Asimmetria informativa rispetto ai classici da dichiarare.
- P0: inizializzazione -> `{opinion}`; P1: scelta e messaggio iniziale -> `{selected_agent, message}`; P2: destinatario riceve messaggio, propone stato e risposta -> `{stance, opinion, message}`; P3: iniziatore riceve risposta e propone stato -> `{stance, opinion}`. I nomi dei campi, i template completi e i vincoli di lunghezza sono preliminari; ID e tipi devono essere compatibili con il dominio esistente. P3 include il messaggio iniziale proprio. Tre inferenze per interazione completa, una per agente all'inizializzazione. Costo ideale NR(1+3T), assumendo NT interazioni per replica; fallimenti, retry, scheduling e overhead esclusi. Non fissare N/T/R da questa formula.
- Validazione: JSON, campi, ID ammissibile, numeri finiti nell'intervallo, testo non vuoto; generazione vincolata e retry limitato proposti. Clipping/min-max non raccomandati; numero di tentativi, seed per tentativo, esito di esaurimento e ripresa dopo interruzione da concordare. Richiedere coerenza numerico-semantica senza garantire che la validazione sintattica la accerti. Audit qualitativo a campione proposto.
- Log: registrare attivazione, candidati effettivamente visibili, scelta, direzione e contenuto dei messaggi, stati prima/dopo, fase, ordine, ruolo, seed, parametri, output originale, errori/retry, stato completato/parziale/fallito. Eventi suggeriti: PARTNER_SELECTED, MESSAGE_EXCHANGED, OPINION_UPDATED, OPINION_UNCHANGED, GENERATION_FAILED, INTERACTION_COMPLETED/PARTIAL/FAILED. Distinguere aggiornamento numerico nullo con variazione semantica da stato integralmente invariato; non dedurre deliberazione psicologica dal log. Definire classificazione di scambi con esposizioni ma nessun commit; contatori temporali e replay coerenti anche con fallimenti. Nomenclatura non congelata.
- Topic esemplificativo: `The widespread adoption of artificial intelligence will have a positive impact on society.` Scala ancorata 0=strongly disagree, .25=disagree, .5=neither agree nor disagree, .75=agree, 1=strongly agree; valori intermedi consentiti. Topic e ancoraggi non ancora approvati. Nessuna informazione sull'obiettivo echo chambers nel prompt (proposta).

### Punto di ripresa M21
Ispezionare `domain.py`, `opinion_model.py`, `scheduling.py`, `scheduler.py`, `events.py`, `observations.py`, `verification.py` e test pertinenti prima di decidere quali contratti condividere e quali specializzare. Il motore classico documentato usa snapshot e commit di batch; il ciclo LLM necessita di aggiornamenti individuali sequenziali e di un log più ricco. Non assumere compatibilità senza ispezione del codice. Preservare test, replay e visualizzazioni classiche; aggiungere test con inferenza simulata prima di dipendere da Colab. I 169 test sono il risultato storico M13, non una nuova esecuzione. Setup Colab idempotente, modello e quantizzazione esatti, prompt/versioni, seed e tempi registrati; soglie e benchmark ancora pendenti.


## M21–M24 — 11 dicembre 2026
- Separazione dei motori classico e LLM concordata, riuso della topologia e della proiezione numerica. Nessun cambiamento ai sorgenti classici.
- M22/M23: client, stati immutabili e inizializzazione in moduli separati. In caso di esaurimento dei retry di P0, non avviare la replica; conservare diagnosi e stati parziali, senza fallback o rimozione.
- M24: tema concordato: “The government should provide every adult resident with a regular, unconditional basic income.” Nessun paese, importo o finanziamento esplicitato (scelta operativa del tutor, da documentare); risultati circoscritti alla proposizione.
- `llm_prompts.py`, `PROMPT_VERSION = 1.0-draft`: scala continua con ancoraggi 0/.5/1, istruzioni in inglese, dati locali serializzati JSON, nessuna memoria globale e nessuna finalità di ricerca esplicitata. P0 genera il solo testo; P1 usa ID, stance e testo pubblico e restituisce ID intero e messaggio; P2 restituisce stance, testo e risposta; P3 stance e testo. P2/P3 ammettono esplicitamente mantenimento o cambiamento; richiedono coerenza numerico-semantica. Schemi di output nuovi per ogni chiamata, ID ammessi in enum; vincoli di schema da verificare indipendentemente in M26.
- Configurazione C e tre inferenze implementate come contratti preliminari, non ancora congelati. Ordine dei candidati preservato dal builder, politica da definire nello scheduler; eventuali effetti d’ordine da documentare. Testo breve richiesto, nessun limite quantitativo ancora imposto.
- Suite effettivamente rieseguita su copia M13.4 + M22–M24: 243 test passati (15 nuovi rispetto ai 228 precedenti), 1.42 s. Nessun test con modello reale.
- Aperto: benchmark OLMo, test effettivi degli schemi e dei prompt, validazione strutturale indipendente, retry del ciclo, tempo normalizzato e registri, parametri sperimentali e metriche.

## M25 — Ciclo di interazione sociale (11 dicembre 2026)

- Concordato: tempo esatto tau = A/N; uno step completo conta due attivazioni, P1 fallito una, P2 o P3 falliti due. I retry non incrementano A. Il conteggio rappresenta partecipazione, non esposizioni equivalenti o aggiornamenti riusciti.
- `LLMScheduler` separato dal motore classico; RNG di scheduling e funzione per i seed di inferenza iniettati. P1 sceglie fra candidati topologici e genera il messaggio, P2 valuta e risponde con commit atomico dello stato B, P3 valuta e committa A. P3 fallito conserva B.
- Scelte implementative del tutor: candidati presentati in ordine topologico (possibile effetto di posizione), retry con prompt invariato e seed fornito dal chiamante, validazione strutturale indipendente (chiavi esatte, no duplicati, ID ammissibile, numeri finiti nel dominio, testi non vuoti); nessun clipping. Numero di retry e politica dei seed non fissati. Stati ed eventi in memoria; errori inattesi propagati e scheduler reso inutilizzabile, non ancora archivio persistente di tali errori.
- `InteractionRecord` contiene stato prima/dopo, ID, candidati, messaggi validi, fase fallita, status, commit e tentativi con prompt/schema/seed/output/metadati o errore disponibile. P2 fallito classificato failed (nessun commit, ma selezione e messaggio avvenuti); P3 fallito partial. Distinguere esposizioni e modifiche valide dalle inferenze fallite in M26. `inference_calls` conta solo P1–P3, inizializzazione separata.
- Orizzonte finale non implementato: incremento variabile 1/2, richiede scelta per residuo di una attivazione. Nessuna modifica alle condizioni sperimentali o ai motori classici.
- Test effettivi offline: 266 passati, 1,52 s; 169 classici, 74 M22–M24, 23 M25. Nessuna inferenza OLMo reale.

## M26 — Validazione, eventi e orizzonte (11 dicembre 2026)
- `llm_validation.py`: P0–P3 validano chiavi esatte, duplicati, costanti JSON non standard, tipi, ID ammessi, testi non vuoti e stance finita in [0,1]. Riusa il dominio immutabile; nessun clipping, normalizzazione o giudizio semantico. `llm_initialization.py` e `llm_scheduler.py` delegano ai validatori; comportamento dei retry e dei commit preservato.
- `llm_events.py`: `JSONLEventLog` crea esclusivamente un nuovo file JSONL UTF-8 (schema_version=1); serializza snapshot, tentativi e tempi razionali esatti; flush/fsync dopo ogni record. Le API initialization(outcome) e interaction(record) conservano output disponibili, errori e stati; la persistenza dell'inizializzazione deve essere chiamata dall'orchestratore. Non tutti gli errori di trasporto contengono una risposta grezza.
- Eventi derivati: PUBLIC_OPINIONS_PRESENTED, PARTNER_SELECTED, ARGUMENT_PRESENTED, VALID_UPDATE (numeric_changed, text_changed), GENERATION_FAILED, INTERACTION_COMPLETED/PARTIAL/FAILED. PRESENTED indica input sottoposto al client, non consegna confermata o comprensione. I retry non sono nuove esposizioni sociali. L'array derivato è un riepilogo, non una sequenza cronologica; la cronologia dei tentativi è nel record. Variazione testuale non prova variazione semantica; nessuna decisione valida non equivale a resistenza. P2 fallito può avere esposizione senza commit.
- `llm_runner.py`: run_until(scheduler, horizon, log), con target int/Fraction positivo e NT intero; stop quando A>=NT, senza interrompere lo scambio. Superamento massimo di una attivazione, scelta concordata. Registra target, tempo effettivo, overshoot, contatori e stato finale. Richiede scheduler nuovo; contatore inferenze esclude P0. Il fallimento inatteso si propaga e viene registrato quando possibile; nessuna ripresa automatica. Scritture al termine dello step, non transazione durevole con commit individuale: una perdita del runtime durante uno step può perdere le sue informazioni; il file va conservato su storage persistente. Non è un checkpoint.
- Test offline: 283 passati, 1,34 s, 17 nuovi; nessun sorgente classico alterato. Restano da verificare Ollama reale, configurazione sperimentale e seed completi, ordine candidati, numero retry, integrazione inizializzazione/log, adattamento osservazioni e visualizzazioni. Non ampliata la baseline.

## M27 — Integrazione offline (11 dicembre 2026)
- `LLMScheduler` rimescola una copia dei candidati prima di P1 con RNG dedicato, mantenendo ordine di prompt, schema e log nei retry. Per compatibilità con chiamanti diretti, se non viene passato un candidate_rng usa Random(0); l’orchestratore integrato passa sempre quello derivato dal master seed.
- `llm_simulation.py`: `SimulationConfig`, `derive_seed`, `run_replica` e `export_numeric_trajectory`. Derivazione stabile SHA-256 con versione e namespace per scheduling, ordine, P0 e P1–P3, coordinate di agente/step/fase/tentativo; semi a 31 bit (collisioni possibili, indipendenza statistica non dimostrata). Snapshot numerico fornito esplicitamente, non generato automaticamente; stesso snapshot riutilizzabile nei classici. Nessuna politica di appaiamento delle sequenze di scheduling fra paradigmi ancora imposta.
- JSONL con configurazione, topic, versione prompt, semi, topologia, snapshot iniziale, versione Python, tipo client, esiti e contatori; CSV con stance, media e varianza di popolazione per step e tempo razionale. CSV descrittivo, non metriche definitive né allineamento temporale tra paradigmi. Nessun checkpoint/ripresa; digest modello, versione Ollama, hardware e benchmark da registrare al collaudo reale.
- 291 test offline passati, 1,77 s, Python 3.13.5; 169 classici invariati. Integrazione con client simulato, verifica della ripetibilità dei log fittizi, separazione RNG e retry, export e inizializzazione fallita. Nessun risultato OLMo reale.
- Configurazione di pilot nel README M27 soltanto tecnica, non baseline. Numero retry, parametri e orizzonte della campagna non congelati. I test offline non verificano adeguatezza semantica o affidabilità del modello reale.

## M28 — Collaudo e riorganizzazione repository (11 dicembre 2026)
- Collaudo reale riferito dallo studente: 291 test su Colab, benchmark e pilot completati; dettaglio in `docs/research/M28_PILOT.md`. Dati grezzi non inclusi; salvataggio Drive non confermato.
- Su richiesta, riorganizzazione `src/opinion_dynamics/` in core, classical, llm, analysis, demos, tools; test separati, esempi storici e configurazione del pilot ricollocati, documentazione tecnica/scientifica distinta. Modificati import, riferimenti dei test e percorsi CLI/default delle demo, non regole di aggiornamento, prompt, schema log, derivazione seed o baseline. README orientato alla ricerca in inglese; guide precedenti preservate come storiche. `pyproject.toml` per installazione editable, requirements con requests 2.34.2 per Colab, .gitignore e runs/.
- Nessuna integrazione GitHub–Colab, CI o nuovo framework. Configurazioni e metriche sperimentali non congelate. Nessun nuovo pilot reale dopo lo spostamento; verificarlo nel runtime dello studente.
- Verifica locale effettiva (Python 3.13.5, requests 2.32.5, matplotlib 3.10.8, networkx 3.6.1, pytest 9.0.2): installazione editable senza reinstallare dipendenze riuscita, 291/291 test in 1.15 s dopo l'installazione; CLI LLM --help e due CLI di visualizzazione eseguite. Quattro demo prima/dopo con gli stessi parametri: 67/67 JSON identici byte per byte (stub 3, Deffuant 4, HK 4, sensibilità 56). Nessuna verifica reale post-refactoring su OLMo o reinstallazione del requirements Colab nel runtime locale. `0.3.0.dev0` è una versione tecnica provvisoria del package, non un tag scientifico approvato.

## M32.1 — Metriche e finestre (11 dicembre 2026)
- Nuovi `analysis/metrics.py`, `analysis/windows.py`, `tools/analyze_run.py`, `tests/test_analysis_metrics.py`. Nessun motore classico o LLM modificato. NumPy e NetworkX nel gruppo analysis e requirements; test locali con NumPy 2.3.5 e NetworkX 3.6.1, non reinstallato requirements Colab.
- Dettagli delle convenzioni e sensibilità sintetica in `docs/research/M31_PROTOCOL.md`. DER: quadratura O(G) per la somma delle distanze dopo la KDE O(NG); verificata contro quadratura diretta, normalizzazione, simmetria, raffinamento della griglia. Il consenso speciale a zero è discontinuo rispetto al quasi consenso con h fisso; limite da dichiarare. S non definita per scelta vuota, Q non definita per rete vuota; nessuna imputazione.
- Adattatori: lettura dei log classici EventCollector e JSONL LLM con marker di completamento, eventi interi assegnati per tempo di completamento, snapshot e attivazioni effettivi. Esclusione dei log abortiti/incompleti; fallimenti P1/P2/P3 registrati separatamente. Rete LLM con arco soltanto se P2 ha prodotto reply; S su P1 valida. Nessuna equivalenza causale tra eventi nei diversi paradigmi.
- 311 test passati (1,32 s), 20 nuovi; inclusi fake LLM completo e fallimenti P1–P3, overshoot, confini, rete vuota e log incompleto. Nessun test con OLMo reale. CLI analisi di singola replica, non ancora orchestratore.

### M32.2 — Orchestratore
`tools/campaign.py`: CLI plan/run/status, profili pilot e campaign; manifest
congelato e validato per uguaglianza con il piano deterministico; hash del codice
Python; runner sequenziale con tentativi a directory unica, marker finale e hash
SHA-256 dei file. Riutilizza Scheduler, run_replica, adattatori M32.1 e metriche
esistenti. Non riprende uno stato in-memory, non implementa locking distribuito,
non modifica gli engine. Diagnostica LLM da log: tentativi per fase, errori,
scambi completi/parziali, token massimi, tempi e dimensioni. Identità server
Ollama controllata tramite digest e versione, ambiente registrato. Guida in RUNNING.
Test offline con classici reali e LLM fittizio, non benchmark della GPU.
