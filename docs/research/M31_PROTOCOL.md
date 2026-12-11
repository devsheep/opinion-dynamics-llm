# M29–M32.1 — Protocollo sperimentale di riferimento

## Ambito
Studio esplorativo per l'esame, non validazione di società umane. Configurazione concordata: 50 agenti, 20 blocchi appaiati con inizializzazione uniforme casuale in [0,1], topologia completa, T=20 in tempo A/N. Deffuant: ε ∈ {0.1,0.2,0.3,0.5}, μ ∈ {0.1,0.25,0.5}; HK: stessi ε; LLM: una configurazione OLMo 3 7B Instruct Q4_K_M, temperature 0.7, tema UBI, top-k 40, top-p 0.9, num_ctx 4096 e num_predict 256 come nel pilot (fattibilità con 50 agenti ancora da verificare). 17 configurazioni, 340 esecuzioni (240 D, 80 HK, 20 LLM); 31000 chiamate ideali LLM incluse P0, esclusi fallimenti/retry. Nessun acquisto ancora effettuato. Budget orientativo 20–40 euro, non garantito.

## Misurazione (M29–M30)
- DER: funzionale continuo applicato alla KDE gaussiana riflessa e normalizzata su [0,1], α=0.5. Scott h=s0*N^(-1/5), calcolato sullo snapshot numerico iniziale di ciascun blocco appaiato e invariato per tutte le configurazioni e tutti i tempi del blocco. s0 è deviazione standard campionaria (scelta implementativa); inizializzazione degenere rifiutata per la calibrazione. Confronti tra blocchi possono dipendere dalla loro bandwidth. Non è l'estimatore originale DER, non si assume campionamento i.i.d. di agenti.
- Quadratura trapezoidale su 1001 punti, con risoluzione minima rispetto a h; riflessioni in -xi e 2-xi, normalizzazione numerica di ogni kernel sul dominio. DER esatto per consenso empirico definito per convenzione a 0. La KDE con h positivo produce un livello non nullo vicino al consenso, e la convenzione introduce una discontinuità; non interpretare piccoli valori/variazioni della DER senza media, varianza e distribuzione osservata. Non è un indice normalizzato in [0,1].
- S = distanza media assoluta dai candidati non-self meno distanza media dagli interlocutori scelti. Misurata sullo stato pre-evento. Deffuant: un contributo per ciascun partecipante alla coppia estratta anche se incompatibile; HK: un contributo per agente con almeno un vicino compatibile, rispetto a tutti i candidati potenziali; LLM: un contributo per P1 valida anche se P2/P3 falliscono. Nessuna selezione valida/insieme compatibile vuoto = non definito, non zero. Media sui contributi disponibili, conteggi riportati. Non equivalenza fra queste nozioni di selezione.
- Q: modularità pesata non orientata, partizione greedy deterministica NetworkX (ordinamento nodi e archi), include tutti i nodi anche isolati. D: ogni coppia estratta; HK: ogni coppia compatibile una volta per batch; LLM: coppia con P2 valida e risposta prodotta (anche P3 fallita). Anteprime P1 non sono archi; nessun retry è un nuovo arco. Rete senza archi: Q non definita. Misure ausiliarie: nodi attivi, numero/peso archi, densità, comunità e distanza ideologica media interna alle comunità sullo snapshot di fine finestra. Q elevata non dimostra echo chambers, soprattutto con reti sparse e diverse quantità di esposizione.
- Finestre non sovrapposte (0,5], (5,10], (10,15], (15,20]. Ogni evento intero assegnato alla finestra del completamento; snapshot più recente non oltre il confine intermedio, nessuna interpolazione. Eventuale overshoot finale ammesso fino a 1/N incluso nell'ultima finestra; tempo effettivo riportato. Nessun reset di stato; rete ricostruita per finestra. N=50 implica nominalmente 250 attivazioni per finestra, non uguale volume di messaggi/esposizioni.

## Analisi prevista
Media, deviazione standard, mediana, IQR sulle 20 repliche; differenze appaiate e bootstrap esplorativo al 95% ricampionando interi blocchi. Tutte le configurazioni riportate, nessuna selezione post hoc di parametri; nessuna conclusione causale sul contributo isolato di selezione o influenza. Nessuna classificazione binaria automatica delle echo chambers. Il controllo generativo e quello della misurazione vanno esplicitati nella relazione d'esame e nella tesi.

## Verifica sintetica M32.1
50 opinioni iniziali da Random(42), h=0.13412243498. Dati illustrativi sintetici, non esiti delle simulazioni. α=0.5.

| Distribuzione | 0.5h | h | 1.5h |
|---|---:|---:|---:|
| Consenso esatto 0.5 | 0 | 0 | 0 |
| Quasi consenso, equispaziata [0.499,0.501] | 0.137567 | 0.194539 | 0.238793 |
| Uniforme equispaziata [0.01,0.99] | 0.333334 | 0.333333 | 0.333333 |
| 25+25, posizioni 0.2/0.8 | 0.471237 | 0.388072 | 0.368669 |
| 40+10, posizioni 0.2/0.8 | 0.337793 | 0.309148 | 0.311925 |
| 25+25, posizioni 0/1 | 0.939741 | 0.624909 | 0.480201 |

Gli ordinamenti dei casi sintetici scelti sono in larga parte stabili, non i livelli assoluti. Il quasi consenso rivela il limite della rappresentazione smussata; conservare il protocollo proposto senza dichiarare validità generale. Valutare sensibilità sui risultati effettivi con le stesse repliche, senza inferenze aggiuntive, prima di conclusioni.

## Stato
Metriche e adattatori implementati in M32.1. Orchestrazione, manifest dei seed, politica di ripresa e registrazione errori della campagna, verifica di contesto/latenza con 50 agenti e aggregazione statistica M33 ancora da implementare. Nessuna esecuzione reale nuova.

### M32.2 — Manifest ed esecuzione
Seed master 42 proposto dal tutor (modificabile solo alla creazione del manifest);
seed separati SHA-256 per inizializzazione, scheduling classico e master LLM per
blocco; stesso seed Deffuant fra le 12 configurazioni del blocco. Pilot con seed
namespace separato, N=50, T=1, una replica LLM, non incluso nella campagna.
Manifest e sorgente verificati prima della ripresa, digest modello e versione
Ollama costanti nella root LLM, metadati ambiente per tentativo. Ripresa a livello
di simulazione, conservazione dei tentativi falliti e marker di completamento con
hash dei dati grezzi, metriche e metadati. Il completamento strutturale non è un
criterio di qualità scientifica; errori e retry restano visibili. Criteri di qualità
LLM e fattibilità di contesto da verificare prima della campagna, nessuna nuova
regola di influenza o selezione introdotta.
