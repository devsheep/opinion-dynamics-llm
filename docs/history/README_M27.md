# M27 — Collaudo del simulatore LLM

Pacchetto completo: codice classico M13.4, componenti M22–M27, test e registri aggiornati. I dati demo classici sono esempi storici e non risultati della nuova campagna. I test usano risposte fittizie, non OLMo. Python 3.10+ per il codice; usare una versione compatibile con le dipendenze grafiche. Ambiente di test: Python 3.13.5.

## Offline

```sh
python -m pip install -r requirements-M27.txt
python -m pytest -q
```

## Pilot tecnico (non campagna sperimentale)

Con Ollama già in esecuzione e il modello scaricato (`ollama pull olmo-3:7b-instruct-q4_K_M`), dalla directory del progetto:

```sh
python llm_simulation.py --initial pilot_initial.json --output pilot_01.jsonl --master-seed 42 --horizon 1 --max-retries 1 --model olmo-3:7b-instruct-q4_K_M --temperature 0.7 --top-k 40 --top-p 0.9 --num-ctx 4096 --num-predict 256 --timeout 300
```

Quattro agenti, quattro attivazioni target; due scambi in assenza di errori, dieci inferenze totali incluse le quattro di inizializzazione. In presenza di errori, il conteggio può cambiare. Configurazione illustrativa, non valori finali. I log non si sovrascrivono; scegliere un nome nuovo per ogni esecuzione. Salvare i file JSONL e CSV su Drive o altro storage persistente. `pilot_01.csv` contiene solo misure descrittive. Il JSONL contiene anche tentativi e messaggi. Se l'inizializzazione fallisce, il JSONL resta disponibile ma non viene prodotto il CSV. Non è previsto resume.

Prima di una campagna: eseguire benchmark e verifiche di ammissione concordate; conservare output di `ollama --version`, `ollama list`, `ollama show`, `ollama ps`, `nvidia-smi`, versione Python e configurazione. Il tag del modello non è un digest immutabile. Non selezionare il modello sulla base della polarizzazione. Verificare anche la coerenza numerico-semantica a campione se si adotta tale audit; non modificare retroattivamente gli stati. Il CSV non misura echo chambers.
