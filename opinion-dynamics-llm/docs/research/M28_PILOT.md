# M28 — Collaudo tecnico (11 dicembre 2026)

Fonte: output del notebook Colab riportati dallo studente nella conversazione. I file grezzi JSONL/CSV e il JSON del benchmark non sono inclusi né ispezionati direttamente in questo pacchetto. Il salvataggio su Drive è stato proposto ma non confermato.

## Ambiente e benchmark

- Tesla T4, 15360 MiB, modello `olmo-3:7b-instruct-q4_K_M`, ID breve `ea72df8c85d7`, 7.3B parametri, Q4_K_M, 4.5 GB su disco, contesto attivo 4096, 100% GPU. VRAM osservata 6321 MiB. Driver 580.82.07; CUDA 13.0 supportata dal driver. Il breve ID non sostituisce il digest completo.
- Conflitto requests 2.32.5 con Colab, risolto installando 2.34.2; jedi installato per la dipendenza di IPython, non del simulatore. 291 test superati su Colab, secondo lo studente.
- Benchmark: 5/5 inferenze misurate, 3/3 micro-prove funzionali superate, zero errori. Throughput medio 41.2371 token/s, mediana 41.2676, min 40.9830, max 41.5435, pooled 41.2361. Latenza wall media 1.86817 s. Risposte identiche nelle cinque ripetizioni a temperature 0 e seed 42. Non dimostra determinismo generale.

## Pilot UBI

Quattro agenti, seed 42, T=1, temperature .7, top-k 40, top-p .9, contesto 4096, max output 256, un retry consentito per fase. Due scambi completi, quattro attivazioni, overshoot 0, dieci tentativi totali (4 P0 e 6 P1–P3), zero fallimenti/retry. 279.2 token medi in input, 51.2 generati, durata media riportata dal modello 1.69313 s, cumulativa 16.9313 s (non wall time end-to-end).

| t normalizzato | A1 | A2 | A3 | A4 |
|---|---:|---:|---:|---:|
| 0 | .2 | .4 | .6 | .8 |
| .5 | .2 | .6 | .6 | .85 |
| 1 | .2 | .8 | .6 | .87 |

Entrambi gli scambi sono iniziati da A2 e rivolti ad A4; ordine candidati [4,1,3] e [3,1,4]. A1 e A3 non attivati. Media .5 → .6175; varianza popolazione .05 → .06791875. Distanza A2–A4 .4 → .25 → .07. Indicatore illustrativo S (non approvato come metrica definitiva): -0.133333 e -0.033333, media -0.083333; selezioni più distanti della media delle alternative prima di ciascuno scambio.

## Interpretazione e limiti

A2 passa da favore condizionato a sostegno dell'incondizionalità e poi a forte sostegno, secondo le dichiarazioni riportate. A1 mostra la possibile ambiguità tra favore al sostegno economico e contrarietà alla specifica proposizione UBI. Convergenza locale, aumento della dispersione globale e ripetizione del partner coesistono in questa singola replica. Non sono prova di echo chambers, omofilia, persuasione cognitiva o bias generale. Non confondere aggiornamenti semantici con cambiamento di credenze. Le latenze del benchmark (wall) e del pilot (durata modello) non sono direttamente equivalenti. Nessuna modifica di prompt o baseline sulla base di questi dati.

La discussione sociologica personale dello studente è ancora aperta: non è stata inventata né aggiunta al registro delle riflessioni. Prima della campagna: definire metriche, criteri di ammissione, configurazione, repliche e confronto; conservare file grezzi e identificativi completi dell'ambiente.
