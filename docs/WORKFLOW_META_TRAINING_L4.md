# Meta-training di CE-MetaNCA su una NVIDIA L4

**Protocollo per Gemini Carbon v5 · griglie ARC 10×10 · 4 dicembre 2026.** La domanda sperimentale è se, a pesi congelati, tre esempi risolti di una **famiglia mai usata per aggiornare i pesi** permettano alla memoria cellulare di migliorare la soluzione di nuove griglie della stessa regola. L'unità di apprendimento è quindi l’episodio. L'unità principale di valutazione è la regola.

**Prima esecuzione consigliata.** Usare tutte le **5.106 regole di training** a ogni epoca, **1 episodio per regola**, **3 supporti + 3 query** per episodio. Profilare batch fisici di **16 e 32 episodi** sulla L4. Se 32 lascia margine, provare anche 64, il batch di riferimento del JSON locale. Scegliere il più produttivo tra quelli che completano training e validazione con margine. Pianificare **60 epoche da zero**, con validazione ogni **5** e una durata adattata alle misure della propria sessione prima dell'avvio. A batch 32 sono **9.600 aggiornamenti AdamW**. Le 120 epoche del JSON sono un secondo budget sperimentale. Né 60 né 120 costituiscono un optimum misurato.

## 1. Dati, campionamento e significato di un’epoca

La ricetta usa la release `arc-family-compositions-8470x200-v1`, seed di generazione `941071`, con 200 coppie per regola. Lo split è già assegnato per famiglia di operatore primario. Conservare quei confini lungo tutta la selezione del modello. Una composizione può condividere primitive con altre famiglie: il risultato misura trasferimento alle famiglie trattenute di questo corpus.

| Split | Famiglie | Regole | Coppie disponibili | Foreground input / target | Celle modificate |
|---|---:|---:|---:|---:|---:|
| Train | 6 | 5.106 | 1.021.200 | 67,65% / 69,65% | 17,20% |
| Validation | 2 | 1.662 | 332.400 | 67,66% / 69,64% | 10,95% |
| Test | 2 | 1.702 | 340.400 | 67,65% / 69,65% | 19,89% |

Ogni famiglia di train contribuisce 851 regole. Il train comprende 4.986 composizioni, 91 regole RE-ARC e 29 C-ARC. Validation comprende 1.634 composizioni e 28 RE-ARC, test 1.677 composizioni e 25 RE-ARC. Il bilanciamento del foreground lascia differenze importanti nella frequenza degli edit. Un modello che copia può ottenere un'alta accuratezza per cella. **Controllo calcolato sul pannello di validation del seed 1**: con il campionatore della revisione esaminata, seed di valutazione 5001, 320 episodi e 960 query, copiare l’input dà **89,23% di celle corrette e 0/960 griglie esatte**. Il pannello comprende 160 regole per ciascuna delle due famiglie, di cui soltanto 5 RE-ARC complessive. Ricontrollare il pannello se si cambia versione di PyTorch o seed.

Per costruire un’epoca il sampler mescola i 200 indici di ogni regola, ne prende 6 distinti, usa i primi 3 come supporti e i successivi 3 come query. Mescola poi gli episodi tra regole. Ogni episodio di training riceve una rotazione uniforme fra quattro orientamenti e una permutazione dei colori 1–9, comuni a tutte le sue coppie e ai rispettivi target. Il colore 0 resta fisso. Un'altra epoca estrae nuovi indici: una coppia può ricomparire e cambiare ruolo. Validation e test usano gli orientamenti e i colori memorizzati.

| Budget | Episodi | Presentazioni di supporti | Presentazioni di query | Aggiornamenti a B=16 / 32 / 64 |
|---|---:|---:|---:|---:|
| 1 epoca | 5.106 | 15.318 | 15.318 | 320 / 160 / 80 |
| 24 epoche | 122.544 | 367.632 | 367.632 | 7.680 / 3.840 / 1.920 |
| 60 epoche | 306.360 | 919.080 | 919.080 | 19.200 / 9.600 / 4.800 |
| 120 epoche | 612.720 | 1.838.160 | 1.838.160 | 38.400 / 19.200 / 9.600 |

Il batch finale contiene 2 episodi a B=16, 18 a B=32 e 50 a B=64. Con 6 estrazioni per regola e per epoca, dopo `E` epoche il numero atteso di coppie originali distinte viste per regola è `200 × [1 − (194/200)^E]`, circa 104 a 24 epoche, 168 a 60 e 195 a 120, contando insieme supporti e query. Gli aggiornamenti interni ripetuti sugli stessi tre supporti aumentano il calcolo ma non il numero di osservazioni indipendenti. Impostare esplicitamente `episodes_per_rule=1`: usare tutti i gruppi disgiunti da 6 darebbe 33 episodi per regola e cambierebbe l'esperimento.

## 2. Che cosa apprende ogni componente

Il riferimento operativo è `configs/reference_8470x200_families_v5.json` con `src/ce_metanca` nel checkout locale basato su `a9e15c5`, incluse le modifiche locali a NCA, energia e configurazione. La proposta e le tre figure in `proposta_e_schemi` aiutano a seguire il flusso. I valori qui sotto sono quelli del codice v5. Il modello configurato contiene **187.551 parametri**. Ogni episodio ha una propria memoria iniziale a zero e condivide con gli altri episodi soltanto i parametri del modello.

| Operazione | Dati letti e trasformazione | Che cosa arriva allo stadio successivo |
|---|---|---|
| 1. Sondare il supporto | Su ognuna delle 3 griglie `X_s`, Active-NCA esegue 10 passi leggendo il programma corrente. Le teste energetiche calcolano i campi locali condizionati sia a `Y_s` sia a `X_s`. | Due vettori di errore per pixel, ciascuno pari a `one_hot(Y_s) − softmax(−campi)`. Alla prima lettura il programma è zero. Questa operazione usa il supporto etichettato e non esegue ricerca discreta. |
| 2. Scrivere la memoria | L’encoder legge input, target, differenza one-hot, due errori e coordinate/bordo, 53 canali per pixel. Dopo 6 passi cellulari, le 36 celle della memoria interrogano i token dei pixel con attenzione. La norma media degli errori determina il peso η di ogni supporto. | I tre contributi pesati vengono mediati in uno stimolo spaziale per la Meta-NCA. I supporti formano un insieme, senza un ordine temporale di scrittura. |
| 3. Rielaborare la regola | Meta-NCA compie 6 aggiornamenti residui con lo stimolo del round su una griglia 6×6, con 32 canali di programma e 24 interni. Ciascun incremento dell’MLP è limitato da una tanh prima dell’addizione residua. | Il round seguente rilegge gli **stessi** tre supporti con la memoria aggiornata. In training si sorteggiano 3 o 4 round per minibatch. In valutazione se ne usano 3. |
| 4. Leggere una query | Per ogni nuovo `X_q` l’Active-NCA inizializza una griglia di 48 canali. A ogni passo ogni pixel legge i 36 registri con attenzione a 2 teste, modula l’MLP locale tramite FiLM e combina il messaggio con percezione locale e input. | Dopo 10 passi produce i potenziali unari con preferenza di copia, coppie orizzontali/verticali con termini Potts, copia e rango 4, e fattori globali P,Q di rango 8. Tre query condividono lo stesso programma, ciascuna ha i propri potenziali. |
| 5. Usare l’energia | In training si conosce `Y_q` e si differenziano i costi descritti sotto. In valutazione si costruisce l’energia da `X_q` e memoria e si cerca una configurazione a bassa energia. | Il target della query interviene nella loss e nelle metriche. Nessun aggiornamento della memoria deriva dal target di una query. |

La percezione usa identità, Sobel x/y e Laplaciano normalizzato per quattro a dilatazione 1. Prima del primo strato dell’MLP il vettore di percezione viene diviso per la radice di uno più il suo quadrato medio. Nell’Active-NCA anche il messaggio letto dalla memoria passa per una tanh. La testa globale divide ciascun fattore P e Q per √(N·r), con N=100 siti e r=8. Il firing rate è 0,5 e il dropout è 0,05. In `eval()` il dropout si disattiva e il residuo cellulare viene scalato con il firing rate atteso. La randomicità della ricerca Gibbs resta controllata dal seed. La scelta del batch deve tenere conto delle attivazioni lungo tutti i round: a B=32 ciascun round elabora 96 griglie di supporto e il passaggio fuso delle query supervisionate ne elabora 192.

### Algoritmo 1 · Aggiornamento dei pesi

```text
Per ogni minibatch di episodi indipendenti
    Azzera lo stato della regola per ciascun episodio.
    Estrai K in {3, 4}; esegui i K round di lettura e scrittura del supporto.
    Per il programma del primo round e quello finale:
        costruisci i potenziali delle tre query, con parametri condivisi;
        per ciascuna query e ogni cella valuta i dieci colori condizionati al contesto;
        calcola L_clean, L_bridge, L_init, L_hop e la penalità R.
        L_round = 0,30 L_clean + 0,20 L_bridge
                + 0,50 (L_init + L_hop)/2 + 0,0003 R.
    L_batch = 0,25 L_primo + 0,75 L_finale.
    Esegui un backward lungo lettura, energia, memoria e tutti i round.
    Limita la norma globale del gradiente a 1; esegui un passo AdamW.
```

Il campo `D_i(c | Z)` è il costo di assegnare il colore `c` nella cella `i` tenendo fisso il resto della griglia `Z`. Un costo basso dà alta probabilità condizionale `softmax(−D_i)`. **Clean PL** confronta i dieci colori nel contesto corretto `Z=Y_q`. **Bridge** usa una combinazione casuale di `X_q` e `Y_q`, con probabilità di conservare l’input estratta per query tra 0,25 e 1. **Init** supervisiona i campi all’input. **Hop** supervisiona l’esito di due passi continui differenziabili di rilassamento, con β=2 ed η=0,5. Ciascuna componente supervisionata pesa le celle da modificare 1,5 e le altre 1, normalizzando per la somma dei pesi. `R` somma i quadrati medi di unari, fattori globali e potenziali locali. Il peso della loss ausiliaria sul supporto è zero. Il backward attraversa i due passi continui. La ricerca Gibbs e la rifinitura greedy vengono eseguite durante la valutazione a pesi congelati.

## 3. Preparare una sessione su una sola L4

La L4 ha 24 GB nominali. I byte utilizzabili dall'allocatore PyTorch e quelli richiesti dal modello durante il backward si misurano sulla macchina assegnata. I log della precedente run 150×200 descrivono un'altra configurazione. [Specifiche NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/)

Su Kaggle selezionare una sola GPU, estrarre l’archivio su disco locale se necessario e individuare la cartella che contiene `splits.json` e `rules/`. Eseguire i blocchi dalla radice del checkout che contiene `pyproject.toml`, con l’interprete del notebook. Per installare il progetto nell'interprete corrente, in Jupyter usare `%pip install -e ".[dev]"`. Il pacchetto dichiara Python da 3.10 a 3.13, NumPy da 1.26 a prima di 3 e Torch da 2.2 a prima di 3. La suite del repository è documentata su CPU con Python 3.11.8 e Torch 2.15.0. Verificare che il runtime scelto supporti `torch.amp.GradScaler("cuda", ...)`. Le celle seguenti usano il filesystem locale della sessione e non richiedono credenziali.

```python
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import torch

repo = Path.cwd()
reference = repo / "configs/reference_8470x200_families_v5.json"
base = json.loads(reference.read_text())
# Set CE_DATASET if the extracted directory is on a different mount.
data = Path(os.environ.get(
    "CE_DATASET", "/kaggle/working/dataset_8470x200_families"
)).resolve()
assert torch.cuda.device_count() == 1
assert "L4" in torch.cuda.get_device_name(0)
assert (data / "rules").is_dir()
splits = json.loads((data / "splits.json").read_text())
assert [len(splits[k]) for k in ("train", "validation", "test")] == [5106, 1662, 1702]
work = Path(os.environ.get("CE_RUN_ROOT", "/kaggle/working/ce_l4"))
work.mkdir(parents=True, exist_ok=True)
print(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
for source in (reference, repo / "src/ce_metanca/nca.py", repo / "src/ce_metanca/energy.py"):
    print(source.name, hashlib.sha256(source.read_bytes()).hexdigest())
print(sys.version, torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print("BF16", torch.cuda.is_bf16_supported())
subprocess.run(["nvidia-smi"], check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
```

Conservare commit e impronte dei file. Per il checkout locale esaminato gli SHA-256 iniziano con `6371bdf49209` (JSON), `ceb6c0ef9862` (NCA) e `758eef51350b` (energia). Se su Kaggle differiscono, verificare quale revisione è stata trasferita prima di confrontare le run. Il solo hash del commit non identifica queste modifiche locali. Il loader mantiene in RAM CPU i banchi uint8 di tutti gli split, circa **323 MiB** di payload per input e target, oltre ai tensori temporanei e agli oggetti Python. Costruisce i batch dell’epoca in RAM e trasferisce un batch alla volta sulla GPU. La sola disponibilità in RAM dei banchi di test non li rende parte dell’ottimizzazione.

## 4. Profilare batch, precisione e durata prima di fissare il budget

**A. Profilo breve.** Usare 64 regole per ciascuna delle sei famiglie di train, per un totale di 384. Forzare quattro round durante la prova di memoria e includere un passaggio di valutazione nelle tre condizioni. Provare B=16 e B=32 in processi separati. Se 16 fallisce, provare 8, poi 4. In caso di esaurimento della memoria dimezzare il batch mantenendo invariate architettura e quantità di supporti e query.

```python
from copy import deepcopy

families = json.loads((data / "rule_families.json").read_text())
pick = random.Random(941071)
profile_ids = [
    rid for name in sorted(families["train"])
    for rid in pick.sample(sorted(families["train"][name]), 64)
]
panel = work / "profile_data"
panel.mkdir(exist_ok=True)
if not (panel / "rules").exists():
    (panel / "rules").symlink_to(data / "rules", target_is_directory=True)
assert (panel / "rules").resolve() == (data / "rules").resolve()
(panel / "splits.json").write_text(json.dumps({
    "train": profile_ids, "validation": splits["validation"], "test": []
}))

def train_run(label, dataset, batch, epochs, every, cap, *, amp, worst=False, seed=1):
    """Run one independent experiment and return its output directory."""
    out = work / label
    out.mkdir(exist_ok=False)
    cfg = deepcopy(base)
    steps = math.ceil((384 if dataset == panel else 5106) / batch)
    cfg["train"].update(
        seed=seed, batch_size=batch, epochs=epochs, episodes_per_rule=1,
        support_shots=3, queries_per_episode=3, eval_every=every,
        max_val_episodes=cap, use_amp=amp, compile_model=False,
        warmup_steps=min(3 * steps, max(1, steps * epochs // 4)),
    )
    if worst:
        cfg["model"].update(adaptation_rounds=4, jitter_max_rounds=4)
    conf = out / "requested.json"
    conf.write_text(json.dumps(cfg, indent=2))
    runner = (
        "import torch\n"
        "from ce_metanca.cli import main\n"
        "main()\n"
        "print('CUDA peak reserved GiB', torch.cuda.max_memory_reserved()/2**30)\n"
    )
    subprocess.run([
        sys.executable, "-c", runner, "train", "--config", str(conf),
        "--dataset", str(dataset), "--output", str(out), "--device", "cuda",
    ], check=True)
    return out

# Run each trial separately. A failed trial keeps its own diagnostic directory.
amp = torch.cuda.is_bf16_supported()
profile16 = train_run("profile_b16", panel, 16, 2, 2, 64, amp=amp, worst=True)
```

Ripetere l’ultima chiamata con `"profile_b32"` e `32`, quindi con `"profile_b64"` e `64` se la memoria lo consente. Mantenere il cap di validation a 64 per provare un batch di solver intero in tutti i casi. Come controllo numerico breve, ripetere a B=16 con `amp=False` in una nuova directory. La configurazione del repository parte in FP32. Il workflow propone AMP BF16 dove supportato, mantenendo le teste energetiche esplicitamente in FP32 e disattivando `torch.compile` nella prima run. Iniziare in FP32 se il runtime non supporta BF16. Confrontare tempi, valori finiti della loss e della norma del gradiente e ordini di grandezza di clean/trajectory con il controllo FP32. La coincidenza cifra per cifra tra i due percorsi non è attesa. [Automatic mixed precision in PyTorch](https://docs.pytorch.org/docs/stable/amp.html)

Scegliere il batch con più `episodes_per_sec` a regime, subordinatamente al completamento del caso da quattro round e del solver. Come margine operativo iniziale lasciare circa il 15% della memoria dispositivo libera al picco, tenendo conto anche delle allocazioni esterne a PyTorch (`nvidia-smi`). `peak_mem_mb` nell’history è il picco **allocato** cumulativo letto prima della validazione dell’epoca. Il valore **reserved** del processo stampato a fine prova include anche l’ultima validazione. Non esiste accumulo di gradienti nella CLI. A batch ridotto cambiano il numero di update e il rumore del gradiente: annotare il batch anche nei confronti a parità di epoche.

**B. Calibrazione sul corpus completo.** Fare due epoche indipendenti con il batch scelto, il jitter effettivo 3–4 e un’intera validazione periodica. Questa run serve a misurare la L4. Il training principale riparte da zero con un proprio scheduler. Eseguire in celle Python successive:

```python
batch = 16  # Replace with the measured choice.
cal = train_run("calibration", data, batch, 2, 2, 320, amp=amp)
records = [json.loads(s) for s in (cal / "history.jsonl").read_text().splitlines()]
train_s = max(row["train_sec"] for row in records)
# Includes sampling, solver probes and bookkeeping outside train_sec.
eval_s = max(records[-1]["eval_sec"],
             records[-1]["elapsed_sec"] - sum(r["train_sec"] for r in records))
for horizon in (12, 24, 60, 120):
    hours = (horizon * train_s + math.ceil(horizon / 5) * eval_s) / 3600
    print(horizon, "epochs:", round(hours, 2), "h before contingency")
```

**Scelta prima della partenza.** Usare 60 epoche se la previsione, maggiorata almeno del 15% e del tempo per salvare ed esportare i risultati, rientra nella sessione. In caso contrario scegliere 24 o 12. Se anche 12 superano la disponibilità, fissare un orizzonte inferiore sostenibile e dichiararlo come pilot. Per 120 epoche serve una sessione sufficiente oppure un trainer con ripresa verificata. La proiezione si basa su due epoche e un solo checkpoint: la quota di catene Gibbs che termina in anticipo può cambiare durante l’apprendimento.

## 5. Esecuzione di riferimento e sorveglianza

```python
epochs = 60  # Set once using the calibration above.
main = train_run(f"v5_b{batch}_e{epochs}_s1", data, batch, epochs, 5, 320, amp=amp)
```

La ricetta mantiene il picco LR **0,0015**, minimo **0,00015**, AdamW con weight decay **0,002** e clipping **1,0**. Il warmup principale copre tre epoche intere per i budget da 12 epoche in su, poi il coseno usa il numero totale di update del budget scelto. A B=64 sono 240 update di warmup, a B=32 sono 480, a B=16 sono 960. Nelle misure da due epoche il codice sopra accorcia esplicitamente il warmup. Conservare lo stesso seed e lo stesso orizzonte per confrontare due varianti. A budget disponibile replicare il protocollo congelato da zero con seed 2 e 3. Il trainer deriva dal seed anche il pannello interno di validation: per confrontare seed diversi usare inoltre il pannello esterno comune del §6.

| Segnale osservato | Interpretazione da verificare | Decisione operativa |
|---|---|---|
| `train_clean_pl` scende e `train_pl_exact` cresce, ma `train_traj_exact` e l’exact-grid decodificata restano basse | Il target è localmente stabile quando il contesto è corretto, ma la dinamica che parte dall’input può raggiungere un'altra configurazione. | Confrontare `best.pt` e `best_loss.pt` sulle identiche query di validation. Isolare la traiettoria o il budget del solver in una sola prova successiva. |
| Accuratezza per cella alta, `adapted_changed_accuracy` o `adapted_edit_recall` basse | La preferenza di copia spiega molte celle corrette. La precisione/richiamo degli edit misura la scelta dei siti; changed accuracy richiede anche il colore esatto. | Confrontare con copia e con i due controlli di memoria. Controllare le due famiglie separatamente prima di cambiare il peso degli edit. |
| `adapted_exact_grid` cresce ma i vantaggi su `empty` e `wrong_rule` restano prossimi a zero | Il lettore può sfruttare indizi presenti nella sola query. | Verificare il confronto appaiato sull’intera validation e la curva 1/2/3 supporti. Rimandare l’attribuzione del miglioramento alla memoria. |
| `train_rule_rms` resta quasi nullo, oppure η resta elevato per tutti i round | La scrittura può essere debole, oppure il programma può spiegare poco i supporti. | Controllare insieme `eta_first`, `eta_final`, changed accuracy e vantaggi causali. η misura il residuo del supporto; una sua discesa, da sola, non dimostra generalizzazione. |
| Loss o gradiente non finiti, instabilità ripetuta | Un passo dell’ottimizzatore può già avere compromesso i pesi. | Fermare la run interessata. Riprodurre il pilot con stesso seed e FP32. Se persiste in FP32 provare un solo cambiamento, ad esempio picco LR 0,001, su validation. |

La CLI salva `best.pt` alla migliore exact-grid macro per regola su validation (a parità, loss di validation più bassa), `best_loss.pt` alla minima loss e `last.pt` al termine. La EMA registrata ha funzione descrittiva. `train_loss` combina primo e ultimo round; `train_clean_pl`, `train_traj_pl` e le exact interne si riferiscono all’ultimo. Il probe `train_exact_grid` usa al massimo 64 episodi e cambia seed con l’epoca. Il pannello di validation periodico resta fisso entro la run. Un singolo calo tra due valutazioni non giustifica un cambio di iperparametri. Per spendere su un orizzonte più lungo richiedere un andamento favorevole di exact-grid **e** dei vantaggi causali su più valutazioni, oppure un miglioramento appaiato ripetibile sul pannello completo.

**Persistenza su Kaggle.** Usare una directory nuova per ogni prova. `train` azzera `history.jsonl` all’avvio. I due checkpoint migliori contengono i pesi e la configurazione, `last.pt` contiene anche l’ottimizzatore e compare solo alla fine. La CLI di questa revisione non implementa `--resume` e non salva gli stati dei generatori necessari alla continuazione esatta. Se la sessione si interrompe è possibile **valutare** un checkpoint già copiato. Per conservare gli artefatti, copiare una fotografia locale dei file chiusi dopo un checkpoint, oppure l’intera run a processo terminato, nella directory Drive dedicata. Per esempio, da terminale, con il remote `fmn:` già configurato:

```bash
# Set RUN to the completed run directory selected in the notebook.
rclone copy "$RUN" "fmn:CoupledEnergies-NCA/run/$(basename "$RUN")" --progress
```

## 6. Validazione, inferenza e test finale

**Validazione periodica.** Ogni cinque epoche il trainer usa il seed `seed_train + 5000` per estrarre un episodio da ciascuna regola di validation, mescola le regole e si ferma dopo 320 episodi. Decodifica le stesse 960 query nelle condizioni `adapted`, `empty` e `wrong_rule`. La terza condizione costruisce una memoria dai supporti di una **diversa** regola dello stesso split. Il solver riceve gli stessi seed nelle tre condizioni. Il confronto principale è appaiato. L’exact-grid è la frazione di query con tutte le 100 celle esatte, mediata prima per regola. Gli score registrati sono frazioni da 0 a 1. Per esempio, un guadagno di 0,04 equivale a 4 punti percentuali.

**Inferenza di una nuova regola.** Chiamare `model.eval()` in `torch.no_grad()`. Dare soltanto le tre coppie di supporto a `adapt_rule`, una volta. Per ogni nuova griglia dare `X_q` e il programma finale a `encode_query_energy`. Chiamare `solve_batch` con questi potenziali e `X_q`. Il solver valuta 10 passi di rilassamento continuo (β=2, η=0,5), poi 4 catene Gibbs inizializzate rispettivamente da input, rilassato, rilassato e minimo unario. Ogni catena dispone di 192 mosse, in blocchi da 16, temperatura relativa 0,25. Il controllo del margine 0,5 usa la scala dei campi della query e inizia dopo 16 tentativi. Si sceglie il miglior finalista secondo l’energia e si eseguono fino a 2 sweep greedy. L’output è la griglia trovata. Il solver offre una ricerca approssimata; il margine locale certifica stabilità rispetto a singole modifiche, senza garantire la soluzione ARC. In uso reale non serve `Y_q`. Nel log del trainer `solve_ms_per_query` include anche costruzione dei potenziali e calcolo della loss diagnostica, quindi per una latenza di servizio cronometrare direttamente la sequenza di inferenza appena descritta.

**Selezione.** Prendere `best.pt` come candidato primario e `best_loss.pt` come secondo candidato già definito. Confrontarli su tutte le 1.662 regole di validation con **1 episodio per regola, 4.986 query**, usando seed esterno 7101 e lo stesso batch per entrambi. A parità di budget del solver, selezionare la maggiore `adapted_exact_grid` e, a parità, la minore `eval_loss`. Riportare entrambi i delta `adapted−empty` e `adapted−wrong_rule` anche quando sono nulli o negativi. Lo stesso protocollo si applica ai seed di training replicati. La scelta dei pesi di ogni replica termina sulla validation.

```python
def evaluate(checkpoint, split, seed, label, episodes_per_rule=1):
    """Evaluate every rule in the selected split with a fixed episode budget."""
    target = checkpoint.parent / f"{label}_{split}_{seed}.json"
    subprocess.run([
        sys.executable, "-m", "ce_metanca.cli", "eval",
        "--checkpoint", str(checkpoint), "--dataset", str(data),
        "--device", "cuda", "--split", split, "--seed", str(seed),
        "--episodes-per-rule", str(episodes_per_rule),
        "--save-json", str(target), "--quiet",
    ], check=True)
    return json.loads(target.read_text())

scores = {}
for name in ("best", "best_loss"):
    scores[name] = evaluate(main / f"{name}.pt", "validation", 7101, name)
    print(name, {k: scores[name][k] for k in (
        "adapted_exact_grid", "causal_gain_vs_empty", "causal_gain_vs_wrong",
        "adapted_changed_accuracy", "eval_loss",
    )})
winner = max(scores, key=lambda n: (
    scores[n]["adapted_exact_grid"], -scores[n]["eval_loss"]
))
checkpoint = main / f"{winner}.pt"
```

Passare sempre `--episodes-per-rule` nell’evaluation completa. Senza cap globale e senza questo parametro, `eval` costruisce fino a 33 episodi per regola. I numeri di query e i tempi sarebbero 33 volte quelli del pannello da un episodio.

### Verifica che il modello impari dagli esempi

Dopo la selezione, misurare **0, 1, 2, 3 supporti sulle medesime query** e riportare anche `wrong_rule`. Variare il numero di supporti cambia la quantità di informazione, variare i round cambia il calcolo sullo stesso insieme: sono due esperimenti diversi. Il modello è stato addestrato a tre supporti; i risultati a uno e due misurano il trasferimento fuori da quella condizione. Con i soli argomenti CLI si ottengono i controlli standard a tre supporti. La cella seguente usa le API pubbliche per ottenere una riga per regola, includendo il controllo più severo con supporti errati **della stessa famiglia**. Conserva le query da 3-shot, usa supporti annidati e tiene fisso il seed Gibbs tra condizioni.

```python
import numpy as np
from ce_metanca.config import ProjectConfig, ModelConfig, SolverConfig, TrainConfig
from ce_metanca.data import load_rule_dataset, sample_episodic_batches
from ce_metanca.diagnostics import compute_grid_metrics
from ce_metanca.model import CEMetaNCA
from ce_metanca.solver import solve_batch

@torch.no_grad()
def paired_report(checkpoint, split, seed, output):
    """Score nested supports and a same-family control on matched queries."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    raw = payload["config"]
    cfg = ProjectConfig(model=ModelConfig(**raw["model"]),
                        solver=SolverConfig(**raw["solver"]),
                        train=TrainConfig(**raw["train"]))
    net = CEMetaNCA(cfg.model).to("cuda").eval()
    net.load_state_dict(payload["model_state"])
    bank = load_rule_dataset(data)
    with (data / "catalog.csv").open() as handle:
        meta = {r["rule"]: r for r in csv.DictReader(handle)}
    episodes = sample_episodic_batches(
        bank, split, support_shots=3, queries_per_episode=3,
        batch_size=cfg.train.batch_size, episodes_per_rule=1, augment=False,
        generator=torch.Generator().manual_seed(seed),
    )
    # A seeded cyclic permutation pairs each rule to a different family member.
    rng = random.Random(seed + 13)
    other = {}
    for members in families[split].values():
        ordered = sorted(members)
        rng.shuffle(ordered)
        other.update(zip(ordered, ordered[1:] + ordered[:1]))
    rows = []
    offset = 0
    for ep in episodes:
        sx, sy, qx, qy = (t.cuda() for t in (
            ep.support_inputs, ep.support_targets, ep.query_inputs, ep.query_targets
        ))
        b, q, h, w = qx.shape
        wrong_x, wrong_y = [], []
        for rid in ep.rule_ids:
            alt = other[rid]
            idx = rng.sample(range(len(bank.inputs[alt])), 3)
            wrong_x.append(bank.inputs[alt][idx].long())
            wrong_y.append(bank.outputs[alt][idx].long())
        programs = {"empty": net.empty_rule_program(b, device=qx.device)}
        for k in (1, 2, 3):
            programs[f"shot{k}"] = net.adapt_rule(sx[:, :k], sy[:, :k])[0]
        programs["wrong_family_member"] = net.adapt_rule(
            torch.stack(wrong_x).cuda(), torch.stack(wrong_y).cuda()
        )[0]
        for name, program in programs.items():
            potentials = net.encode_query_energy(
                qx.flatten(0, 1), program.repeat_interleave(q, dim=0)
            )
            result = solve_batch(potentials, qx.flatten(0, 1), cfg.solver,
                                 seed=seed + offset * 17)
            pred = result.grid.reshape(b, q, h, w)
            for i, rid in enumerate(ep.rule_ids):
                metrics = compute_grid_metrics(pred[i], qy[i], qx[i])
                rows.append(dict(rule=rid, family=meta[rid]["family"],
                                 source=meta[rid]["source"], condition=name,
                                 exact=metrics.exact_grid,
                                 changed=metrics.changed_accuracy))
        offset += b
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows

paired = paired_report(checkpoint, "validation", 7101, main / "paired_val.csv")
```

Riportare l’exact-grid media per ciascun numero di supporti. Separare le due famiglie e le fonti `RE-ARC` e `Project-ARC-composition` con il loro numero di regole. La stessa tabella mostra se i guadagni sono concentrati nella famiglia più facile o nelle sole composizioni. Per quantificare l’incertezza del confronto riusare i **medesimi ID di regola** tra condizioni. Esempio per il guadagno a tre supporti rispetto alla memoria sbagliata, con bootstrap stratificato sulle famiglie osservate:

```python
def paired_gain(rows, control, seed=941071):
    """Return a rule-macro gain and its within-family bootstrap interval."""
    table = {}
    for row in rows:
        key = (row["family"], row["rule"])
        table.setdefault(key, {})[row["condition"]] = float(row["exact"])
    groups = {}
    for (family, _), conditions in table.items():
        groups.setdefault(family, []).append(conditions["shot3"] - conditions[control])
    rng = np.random.default_rng(seed)
    sums = np.zeros(2000)
    for values in groups.values():
        values = np.asarray(values)
        draws = rng.choice(values, size=(len(sums), len(values)), replace=True)
        sums += draws.sum(axis=1)
    delta = np.mean([d for group in groups.values() for d in group])
    return delta, np.quantile(sums / len(table), [0.025, 0.975])

for control in ("empty", "wrong_family_member"):
    print(control, paired_gain(paired, control))
```

Un vantaggio su entrambi i controlli, replicato su nuovi episodi e seed di training, sostiene l’ipotesi di adattamento. La curva 1→3 indica quanto aiuta ogni dimostrazione aggiuntiva. L'intervallo descrive la variabilità tra le regole delle due famiglie osservate. Due famiglie trattenute non bastano a stimare la variabilità su tutte le possibili famiglie ARC. Il controllo intra-famiglia può talvolta fornire un indizio parzialmente valido, motivo per cui va nominato separatamente dal `wrong_rule` standard.

**Test finale.** Dopo aver fissato ricetta, checkpoint per seed, solver e metriche, eseguire il test sulle 1.702 regole. Con un episodio per regola sono **5.106 query per seed di valutazione**. Usare un pannello predefinito comune (8101). Se il budget misurato lo consente, dichiarare prima di vedere i risultati anche 8102 e 8103, poi riportare tutti i pannelli. Per separare variabilità dell’episodio e dell’addestramento, tenere distinte le repliche dei pesi e le repliche del campionamento. Con un solo seed di training riportare esplicitamente tale limite.

```python
test_metrics = evaluate(checkpoint, "test", 8101, winner)
print(test_metrics)
# Run once the experimental choices are frozen to obtain the per-rule test table.
test_rows = paired_report(checkpoint, "test", 8101, main / "paired_test.csv")
```

Il resoconto finale deve permettere di ricostruire **quale confronto** ha prodotto il numero riportato. Conservare commit, manifest e split della release, `config.json`, versione di Torch/CUDA, seed, batch e precisione, `history.jsonl`, pesi selezionati, JSON di valutazione e tabelle appaiate. Riportare exact-grid adattata, vuota e da regola errata, entrambi i guadagni in punti percentuali, accuratezza sugli edit, precisione/richiamo degli edit, secondi di training e validation, episodi/s e picco di memoria. La CLI `ce-metanca analyze --runs ...` aggrega run già terminate; i JSON del test e i CSV per regola restano la fonte per il risultato finale di generalizzazione.

## 7. Riferimenti nel progetto

| Per verificare | File |
|---|---|
| Parametri effettivi della v5 sul corpus esteso | [Configurazione 8.470×200](../configs/reference_8470x200_families_v5.json) |
| Confini degli episodi, copertura e augmentation | [Campionatore](../src/ce_metanca/data.py) e [geometria](../src/ce_metanca/geometry.py) |
| Adattamento, supervisione ai due round e cammino del gradiente | [Modello](../src/ce_metanca/model.py) e [NCA](../src/ce_metanca/nca.py) |
| Campi condizionali, loss, percorso di inferenza batch | [Energia](../src/ce_metanca/energy.py) e [solver](../src/ce_metanca/solver.py) |
| Scheduler, checkpoint, metriche, interfaccia di esecuzione | [Trainer](../src/ce_metanca/trainer.py), [diagnostica](../src/ce_metanca/diagnostics.py) e [CLI](../src/ce_metanca/cli.py) |
| Proposta, schemi originali e verifiche già documentate | [Proposta Gemini Carbon](../../proposta_e_schemi/GEMINI_CARBON_CE_METANCA_PROPOSTA.md), [schemi](../../proposta_e_schemi/schemi/) e [guida ai test](TESTING.md) |

Il conteggio dei parametri e la baseline di copia sul pannello di validation sono stati verificati localmente su CPU. I batch, i budget di epoche e la scelta BF16 sono proposte da sottoporre alla calibrazione descritta sopra. Non è stato eseguito un addestramento sulla L4 per redigere questo protocollo.
