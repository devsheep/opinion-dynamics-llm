# Running the simulator

Run commands from the repository root unless stated otherwise. The M28 reorganization changes import paths and entry points, not scientific rules, prompts, seed derivation or log schemas.

## Environment

The source uses Python 3.10+; use a Python version supported by the selected dependencies. `requirements.txt` pins the direct dependencies used in Colab after resolving the requests conflict. It is not a complete transitive lockfile. Record `pip freeze`, Python version, Git commit, GPU and Ollama/model metadata for each experimental campaign. The earlier requirements were pinned to requests 2.32.5; the reported Colab run used 2.34.2. The reorganized code was tested locally with 2.32.5; confirm the new layout again on Colab.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

For an editable installation with already installed dependencies, `python -m pip install --no-deps -e .` is also available. Classical core has no external runtime dependencies. The optional `llm`, `visualization` and `test` extras in `pyproject.toml` permit smaller environments; they do not replace the pinned direct dependencies for a recorded experiment.

## Classical examples

```bash
python -m opinion_dynamics.demos.demo --output runs/stub_01
python -m opinion_dynamics.demos.demo_deffuant --output runs/deffuant_01
python -m opinion_dynamics.demos.demo_hk --deffuant-dir runs/deffuant_01 --output runs/hk_01
python -m opinion_dynamics.demos.demo_sensitivity --output runs/sensitivity_01
```

The stub demo is an integration example, not a scientific baseline. The other examples illustrate implemented dynamics, not the final campaign. Output directories must not exist. Historical archives and graphics are kept under `examples/` without altering their contents. The normalized time uses cumulative individual activations; exposures in the two classical models have different meanings.

## Visualizations of existing classical archives

```bash
python -m opinion_dynamics.tools.visualize examples/classical/deffuant_demo_output/epsilon_0.3.json --output runs/deffuant_figures_01
python -m opinion_dynamics.tools.visualize_network examples/classical/hk_demo_output/epsilon_0.125.json --start-time 90 --end-time 100 --output runs/hk_network_01.png
```

The visualization scripts use the existing classical archive format, not LLM JSONL. Graphs show potential topology or recorded exposure, not directly influence, community membership or echo chambers. For network visualization the end time must be a recorded state and the window is (start, end].

## LLM benchmark and technical pilot

Start Ollama and download `olmo-3:7b-instruct-q4_K_M` before running these commands. On Colab use a GPU runtime and preserve your established installation procedure; GitHub integration is not required. The benchmark writes its JSON in the working directory. Running it from `runs/` keeps the root tidy:

```bash
(cd runs && python -u -m opinion_dynamics.tools.benchmark_olmo)
```

Pilot from the repository root:

```bash
python -u -m opinion_dynamics.llm.simulation \
  --initial experiments/configs/pilot_initial.json \
  --output runs/pilot_01.jsonl \
  --master-seed 42 --horizon 1 --max-retries 1 \
  --model olmo-3:7b-instruct-q4_K_M \
  --temperature 0.7 --top-k 40 --top-p 0.9 \
  --num-ctx 4096 --num-predict 256 --timeout 300
```

All settings are technical pilot values, not the final campaign. The expected error-free run includes four initialization calls and two exchanges of three calls each. New output names are required; JSONL and CSV are not overwritten. If initialization fails, retain the diagnostic JSONL; CSV is not produced. No checkpoint/resume is available. `runs/` is ignored by Git; copy raw results to persistent storage. The CSV holds descriptive statistics; JSONL preserves states, attempts, prompts, seeds and messages. Derived events are a summary rather than a chronological trace of all calls. No echo chamber metric has been finalized.

## Migration from the flat M27 layout

| Former entry point | Replacement |
| --- | --- |
| `python demo.py` | `python -m opinion_dynamics.demos.demo` |
| `python demo_deffuant.py` | `python -m opinion_dynamics.demos.demo_deffuant` |
| `python demo_hk.py` | `python -m opinion_dynamics.demos.demo_hk` |
| `python demo_sensitivity.py` | `python -m opinion_dynamics.demos.demo_sensitivity` |
| `python visualize.py` | `python -m opinion_dynamics.tools.visualize` |
| `python visualize_network.py` | `python -m opinion_dynamics.tools.visualize_network` |
| `python benchmark_olmo.py` | `python -m opinion_dynamics.tools.benchmark_olmo` |
| `python llm_simulation.py` | `python -m opinion_dynamics.llm.simulation` |

The `llm_` prefix is replaced by the `opinion_dynamics.llm` package. `domain` belongs to `core`; the existing classical scheduling and observation modules belong to `classical`. Demo defaults now write below `runs/`, and HK reads the historical Deffuant example directory by default. Previous notebooks must update paths and module entry points. The existing JSONL analysis cells can be reused with the new log path. For historical documentation see [M11–M13 README](../history/README.md) and [M27 README](../history/README_M27.md); their commands and paths refer to the old layout.

## M32.1 — Analisi di una replica completa
Installare il gruppo analysis (o il requirements completo). Il comando non effettua nuove inferenze e non modifica il log originale. Per un pilot LLM già completo con T=1:

```bash
python -m opinion_dynamics.tools.analyze_run --model llm --input runs/pilot_01.jsonl --output runs/pilot_metrics.json --horizon 1 --width 1
```

Per una replica classica a T=20 usare `--model deffuant` o `--model hk`, `--input` con l'archivio JSON EventCollector e `--horizon 20 --width 5`. L'output non sovrascrive file esistenti. `--bandwidth` è riservato alle verifiche di sensibilità con valore comune all'interno di un blocco; default Scott sullo stato iniziale. Vedere `docs/research/M31_PROTOCOL.md` per convenzioni e limiti. L'analisi di una singola replica non è l'aggregazione finale delle 20 repliche.

## M32.2 — Orchestrazione della campagna (Colab o Linux remoto)

Dalla root del repository, con le dipendenze installate. Nessun Python locale richiesto.
Il comando `plan` crea una nuova directory e il manifest con popolazioni, seed,
parametri, bandwidth per blocco, versione dei prompt e hash del sorgente. Non
esegue inferenze. Non modificare manifest o sorgente durante una campagna.

Pilot separato con 50 agenti e T=1, **dopo** aver avviato Ollama e scaricato il modello
come in M28. Scegliere una directory persistente nuova, ad esempio su Drive montato:

```bash
python -m opinion_dynamics.tools.campaign plan --profile pilot --root /content/drive/MyDrive/OpinionDynamics/M32_pilot
python -u -m opinion_dynamics.tools.campaign run --model llm --root /content/drive/MyDrive/OpinionDynamics/M32_pilot
```

Il pilot usa una popolazione separata dalla campagna e non entra nelle 20 repliche.
Il file `replicas/r01/llm/complete.json` indica la directory `attempt-*` valida;
leggere `diagnostics.json` al suo interno: chiamate P0–P3, errori, token massimi
per fase, secondi server e wall-clock, dimensione del JSONL. I token riportati dal
server non garantiscono da soli l'assenza di troncamento dell'input. Non avviare
la campagna LLM prima di discutere esito e criteri di qualità del pilot.

Campagna definitiva (quando autorizzata):

```bash
python -m opinion_dynamics.tools.campaign plan --profile campaign --root runs/campaign_01
python -u -m opinion_dynamics.tools.campaign run --model classical --root runs/campaign_01
python -m opinion_dynamics.tools.campaign status --root runs/campaign_01
# dopo pilot e verifica dell'ambiente LLM:
python -u -m opinion_dynamics.tools.campaign run --model llm --limit 1 --root runs/campaign_01
```

Usare una directory su disco persistente (non solo `runs/` su Colab effimero),
e sostituire i percorsi coerentemente. Ripetendo il comando `run` si saltano
le simulazioni completate con marker e hash validi, e si riparte da quella
incompleta con la stessa inizializzazione e seed in una nuova directory di tentativo.
`--limit` conta solo nuove esecuzioni. Non usare più processi sulla stessa root;
non è previsto locking distribuito. Conservare tutti i tentativi e non eliminare
selettivamente repliche con esiti sociali inattesi. In caso di errore sollevato
il runner si ferma; esaminare `failure.json` e il log parziale prima di ripetere.
I fallimenti P1–P3 già gestiti dal motore restano registrati anche se il run
raggiunge l'orizzonte; il marker certifica completamento strutturale, non qualità.
Non c'è ancora una soglia di ammissione scientifica né uno stop automatico su
errori di comunicazione ripetuti gestiti dal motore; monitorare il pilot e le
prime repliche. Nessun checkpoint a metà replica. Se fallisce la post-analisi,
una nuova esecuzione del comando riparte dall'inizio della replica; il log grezzo
precedente resta disponibile per analisi manuale. Un marker corrotto blocca il
runner anziché far ripetere silenziosamente la replica.

Il manifest controlla l'hash del sorgente, non l'identità dell'intero ambiente;
ogni tentativo registra versioni Python e dipendenze. Prima delle repliche LLM
reali vengono interrogati tag/digest e versione Ollama, che devono rimanere
invariati nella stessa root. La GPU locale è registrata se `nvidia-smi` è disponibile
(non identifica una GPU remota dietro `--base-url`). Non si garantiscono identici
risultati LLM bit per bit su hardware o runtime diversi. La pubblicazione del marker
usa un file temporaneo e `os.replace`; su Drive montato la durabilità effettiva
 dipende anche dalla sincronizzazione remota. Fare backup e non terminare il
runtime prima del completamento del salvataggio.
