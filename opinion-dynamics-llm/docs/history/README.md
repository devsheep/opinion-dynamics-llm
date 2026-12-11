# Opinion Dynamics — M11.1–11.2

Versione M11.1–11.2. Python 3.10+; nessuna dipendenza runtime esterna. Deffuant e Hegselmann–Krause implementati.

## Esecuzione

Dalla directory estratta:

```sh
python -m pip install pytest
python -m pytest -q -rs
python demo.py --output demo_nuova
```

La suite matematica originale `test_opinion_models.py` è preservata. La fixture `conftest.py` esegue i 10 casi Deffuant e i quattro casi HK sui modelli reali. Esito verificato in CPython 3.13.5: 158 passed.

## File

- `domain.py`: agenti, topologia completa, snapshot e batch.
- `opinion_model.py`: contratti astratti e risultato.
- `scheduling.py`: policy bilaterale e globale, composizioni vincolate.
- `scheduler.py`: esecuzione sequenziale, commit logico, tempo normalizzato esatto.
- `events.py`: eventi, archivio JSON, replay.
- `observations.py`: media, varianza, conteggi diretti delle esposizioni e finestre.
- `verification.py`: controllo strutturale del completamento rispetto a orizzonte e dimensione del batch attesi.
- `demo.py`: esempio end-to-end con stub di scambio bilaterale e rotazione globale; NON modelli scientifici. Valori, seed, frequenze e durata sono esclusivamente dimostrativi.
- `test_integration.py`: verifiche end-to-end con stati attesi separati.

La demo crea una directory nuova (rifiuta di sovrascriverne una esistente), esegue entrambe le dinamiche fittizie, esporta i due archivi, verifica il replay e le osservazioni, e scrive `demo_manifest.json` solo alla conclusione. I file in `demo_output/` sono esempi realmente generati. Per una nuova esecuzione scegliere un'altra directory.

`verify_completed_run(archive, horizon, batch_size)` verifica assenza del flag di fallimento, numero di batch, cardinalità e tempi attesi. Non certifica la correttezza delle leggi di influenza, l'autenticità del file, la validità empirica o la corrispondenza a un protocollo non documentato. Un archivio può avere `failed=False` ed essere incompleto.

## Limiti aperti

Metadati della demo non equivalgono a un sistema generale di gestione delle repliche; da integrare parametri dei modelli, versioni del codice e ambiente, configurazioni e diagnostica. Persistenza non transazionale, log e serializzazione in memoria. Nessun benchmark. S e Q, regole comparative di selezione e configurazione sperimentale definitiva restano aperte. Le regole fittizie della demo non appartengono alla baseline.

## Esempio Deffuant reale (didattico)

```python
from random import Random
from deffuant import DeffuantDynamics
from domain import Topology
from scheduler import Scheduler

initial = {0: 0., 1: .375, 2: .75}
for seed in (0, 4):
    engine = Scheduler(initial, Topology(initial),
                       DeffuantDynamics(.5, .5, Random(seed)))
    engine.run_until(4)
    print(seed, dict(engine.state.opinions))
```

La regola è in `deffuant.py`; i controlli aggiuntivi sono in `test_deffuant.py`. Le demo M9 con stub restano distinte dal modello reale. Parametri e seed sopra sono illustrativi, non protocollo sperimentale. M10 concluso; prossimo punto M11.3.

## Dimostrazione M10.3

```sh
python demo_deffuant.py --output nuova_demo_deffuant
```

Tre esecuzioni con seed e opinioni iniziali comuni, soglie differenti. `deffuant_demo_output/` contiene i risultati effettivi: tre log e `summary.json`. La directory deve essere nuova. Le coppie sono confrontate dagli archivi; i gruppi sono fissati dalla posizione iniziale, non dedotti da un algoritmo di comunità. I conteggi non costituiscono S o Q né un protocollo definitivo.

## Esempio HK reale (didattico)

```python
from hk import HKDynamics
from domain import Topology
from scheduler import Scheduler

initial = {0: 0., 1: .25, 2: .5, 3: 1.}
engine = Scheduler(initial, Topology(initial), HKDynamics(.5))
engine.run_until(2)
print(dict(engine.state.opinions))
# {0: 0.421875, 1: 0.421875, 2: 0.421875, 3: 0.421875}
```

`hk.py` e `test_hk.py` contengono il modello e i controlli aggiuntivi. L'esempio non è un protocollo sperimentale.


## M11.3 — Confronto didattico HK / Deffuant

```bash
python demo_hk.py --output nuova_demo_hk
```

Usa `deffuant_demo_output/` incluso nell'archivio (oppure `--deffuant-dir` per un percorso alternativo). La directory di output non deve esistere. Produce tre archivi HK e `summary.json` con campioni e finestre per entrambi i modelli, più diagnostica separata in aritmetica razionale della soglia .30. I conteggi HK indicano fonti incluse nell'aggregazione, quelli Deffuant incontri effettivi: non misurano automaticamente lo stesso fenomeno. Non è il protocollo sperimentale definitivo.


## M12 — Scelta del framework

Mesa 3.x è stato valutato come alternativa architetturale (cfr. bibliografia e roadmap). Si mantiene il nucleo nativo per preservare scheduling, semantica temporale, snapshot, log/replay e test già disponibili, senza migrazione o nuove dipendenze. Non sono stati svolti benchmark comparativi né prove di integrazione. Le esigenze di visualizzazione sono soddisfatte dai grafici offline di M13.1–M13.2. La dashboard interattiva, inizialmente considerata, è rinviata tra gli sviluppi futuri per privilegiare gli obiettivi scientifici dell’esame. Al momento della decisione M12 nessuna libreria grafica era stata adottata.


## M13.1 — Convenzioni di codice e grafici offline

Il codice nativo adotta uno stile ispirato a Mesa: nomi descrittivi in inglese, firme esplicite, passaggi scientifici leggibili e separazione tra aggiornamento e osservazione. Non è compatibile con le API di Mesa. Le regole di Deffuant e HK sono state riscritte solo per leggibilità; 162 test superati e archivi delle sei demo identici dopo la riesecuzione.

Per creare grafici da un archivio già esistente (nessuna nuova simulazione):

```bash
python -m pip install -r requirements-visualization.txt
python visualize.py deffuant_demo_output/epsilon_0.3.json --output grafici_deffuant --title "Deffuant - epsilon 0.30"
python visualize.py hk_demo_output/epsilon_0.3.json --output grafici_hk --title "HK - epsilon 0.30"
```

L'output deve essere una directory nuova. Contiene `trajectories.png` e `distributions.png`. Gli esempi prodotti sono in `figures/`. Matplotlib è opzionale e non necessario al motore; la suite grafica salta il test di esportazione se assente. Gli istogrammi non identificano comunità o cluster; il tempo dei grafici è tau. Il grafico mostra l'ultimo stato registrato, non necessariamente il completamento del protocollo.


## M13.2 — Reti delle esposizioni

Dopo l'installazione delle dipendenze grafiche opzionali:

```bash
python -m pip install -r requirements-visualization.txt
python visualize_network.py hk_demo_output/epsilon_0.125.json --start-time 90 --end-time 100 --output grafico_hk.png --title "HK - epsilon 0.125"
```

Confronto fra topologia potenziale e rete orientata pesata delle esposizioni nella finestra (start, end]; default: da 0 all'ultimo evento registrato. I tempi possono essere frazioni (es. `2/3`), l'estremo finale deve coincidere con uno stato registrato. L'output non deve esistere. Colore: opinione a fine finestra; posizioni circolari fisse nell'ordine degli ID; spessore logaritmico, frecce sorgente → ricevente. Esempi in `figures/networks/`. I grafi densi possono essere difficili da leggere. Le esposizioni HK e Deffuant hanno semantiche diverse; non sono automaticamente misure comparabili di influenza o echo chambers. Il nucleo resta indipendente da NetworkX e Matplotlib.


## M13.4 — Analisi di sensibilità introduttiva

```bash
python demo_sensitivity.py --output nuova_sensibilita
```

La directory di output deve essere nuova. Contiene 55 archivi e `summary.json`, con condizioni iniziali, soglie, seed, risultati e metadati. I dati di esempio sono in `sensitivity_output/`. Dieci seed per soglia Deffuant, un solo caso HK deterministico; stessa popolazione iniziale e stesso orizzonte normalizzato. Verifica del completamento, replay e sequenze appaiate; nessuna nuova dipendenza. Non è il protocollo sperimentale definitivo. La varianza non è un indice di echo chambers.
