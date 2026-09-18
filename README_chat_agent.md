# Chat-Agent – Architektur („Normaler Chat-Agent", kein Text→Gleichung-Agent)

Ziel: Ein winziges Language Model (~5M Parameter), das als **normaler Chat-Agent** auf einem
Taschenrechner läuft (< 32 MB RAM). Es führt freie Dialoge / Reasoning, es konvertiert **nicht**
Text in Gleichungen (dafür gibt es einen separaten Agenten).

Die Architektur kombiniert vier Ideen aus diesem Repo (`Calc_LMs/firsttry`, `Calc_LMs/secondtry`)
und erweitert sie:

1. **BitNet b1.58** – ternäre Gewichte {-1, 0, +1} mit STE (siehe `firsttry/model.py`)
2. **Recurrent Depth** – geteilte Blöcke, die geloopt werden (siehe `secondtry/model.py`)
3. **Rekurrentes MoE** – ein Router wählt pro Token & Loop, welcher Core verarbeitet
4. **Embedding-Offloading** – die große Input-Embedding-Matrix liegt auf CPU/Disk,
   nur der kleine LM-Head bleibt im Gerätespeicher

## Datenfluss

```
Eingabe (Chat-History, max. 512 Token)
   │
   ▼
Tokenizer (32k BPE) ──► Token-IDs
   │
   ▼
Embedding-Lookup  [32.000 × 192]  ◄── ausgelagert (CPU/Disk, memory-mapped)
   │
   ▼
┌─────────────────────────────┐
│ Prelude: 2 einzigartige     │   läuft genau einmal
│ Transformer-Blöcke          │
└─────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────┐
│ Rekurrente Schleife (max. 8–16 Loops)       │
│                                             │
│   Router (MLP 192→32→3, Softmax)            │
│     ├── Core A  (geteilter Block, + LoRA_t) │
│     ├── Core B  (geteilter Block, + LoRA_t) │
│     └── Early Exit ──────────────► aus der  │
│                                    Schleife │
│   Pro Loop t: eigener LoRA-Rank-4-Delta     │
└─────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────┐
│ Coda: 2 einzigartige        │   läuft genau einmal
│ Transformer-Blöcke          │
└─────────────────────────────┘
   │
   ▼
LM-Head [192 × ~1.500]  ──► Softmax über Output-Vokabular ──► Token
```

Effektive Tiefe: `2 (Prelude) + #Loops (bis Early Exit) + 2 (Coda)` → variable Tiefe,
maximal 2 + 16 + 2 = **20 Schichten**, mindestens 2 + 1 + 2 = 5.

## Komponenten im Detail

### Attention: Multi-Query Attention (MQA)
- 6 Query-Heads teilen sich **einen** KV-Head (Ratio 6:1).
- `head_dim = hidden_size / num_heads = 192 / 6 = 32` ✓
- Projektionen pro Block: `Wq 192×192`, `Wk 32×192`, `Wv 32×192`, `Wo 192×192`
  = 86.016 Parameter (statt ~131k bei MHA).
- KV-Cache: 6× kleiner als bei MHA mit 6 KV-Heads.

### Rekurrentes MoE (Core A + Core B)
- Beide Cores sind **vollständige Transformer-Blöcke** (MQA + FFN), deren Gewichte über
  alle Loops geteilt werden. Sie unterscheiden sich voneinander (2 verschiedene Blöcke)
  und pro Loop durch **loop-spezifische LoRA-Deltas** (Rank 4), damit die Iterationen
  nicht identisch sind.
- Der Router ist ein 1-Schicht-MLP (`192 → 32 → 3`) mit Softmax und entscheidet **pro
  Token und pro Loop**: Core A, Core B oder Early Exit. Das ist kein klassisches
  MoE-Load-Balancing über N parallele Experten, sondern ein
  **Adaptive-Computation-Time-Controller** (PonderNet/ACT-ähnlich): Ein Core wird pro
  Loop von allen noch aktiven Tokens genutzt, nicht von einem Subset.

### Verluste (Losses)
| Loss | Wert | Zweck |
|---|---|---|
| LM-Loss (Cross-Entropy) | — | Nächster-Token-Vorhersage, nur Assistant-Tokens maskiert (wie im Repo) |
| Balancing-Loss | 0.01–0.1 | Hält die Nutzung von Core A/B und der Loop-Tiefen ausgeglichen |
| Z-Loss (Router) | 1e-4 | Bestrafung großer Router-Logits → stabiles Routing |

### Quantisierung
- **Gewichte:** 1,58-Bit ternär {-1, 0, +1}, Skalierung per `absmean`, QAT mit
  Straight-Through Estimator ab **85 %** des Trainings (gleicher Mechanismus wie
  `TernaryQuant` in `firsttry/model.py`).
- **Aktivierungen:** INT8 (Standard für BitNet b1.58, W1.58 A8).

### Entkoppelte Vokabulare (Weight Tying deaktiviert)
- **Input-Vokabular:** 32.000 Token (groß, effiziente Tokenisierung) → Embedding-Matrix
  32.000 × 192 = 6.144.000 Parameter, **ausgelagert** (nur Lookup bei Bedarf).
- **Output-Vokabular:** ~1.500 Token (klein, bleibt im RAM) → LM-Head 192 × 1.500 =
  288.000 Parameter, muss bei **jedem** Schritt gerechnet werden.
- Konsequenz: Input- und Output-Raum sind getrennt. Es braucht ein festes
  **ID-Mapping** (Input-Token → Output-Token bzw. Subset-Maske) für Training und
  Inferenz (Softmax nur über den Output-Head; Eingabe-IDs werden 1:1 embedding-gesucht).

## Parameter-Budget (Annahme: FFN = 4×hidden = 768)

| Komponente | Rechnung | Parameter |
|---|---|---|
| Embedding-Matrix (ausgelagert) | 32.000 × 192 | 6.144.000 |
| LM-Head | 192 × 1.500 | 288.000 |
| Attention pro Block (MQA) | 192×192 + 2×(32×192) + 192×192 | 86.016 |
| FFN pro Block | 192×768 + 768×192 | 294.912 |
| Block gesamt (+ 2×RMSNorm) | — | ~381.300 |
| 4 Blöcke (2 Prelude + Core A + Core B) | 4 × ~381.300 | ~1.525.000 |
| Router | 192×32 + 32×3 | ~6.240 |
| LoRA-Deltas | 16 Loops × 2 Cores × 2 Matrizen × (192×4 + 4×192) | 98.304 |
| **On-Device-Summe** | | **~1,92 M** |
| **Gesamt inkl. Embedding** | | **~8,06 M** |

## Speicher-Budget

| Posten | Rechnung | Größe |
|---|---|---|
| On-Device-Gewichte (ternär) | 1,92 M × 1,58 bit / 8 | ~0,38 MB (+ Skalen, Router) |
| LM-Head (192 × 1.500, im RAM) | 288k × 1,58 bit / 8 | ~57 KB |
| Embedding auf Disk/CPU (ternär) | 6,14 M × 1,58 bit / 8 | ~1,21 MB (nicht im RAM) |
| KV-Cache (siehe unten) | variabel | 0,1–2 MB |
| **Gesamt im RAM** | | **< 32 MB ✓** (Ziel weit unterschritten) |

### KV-Cache bei geloopten Blöcken (wichtig!)
Da Core A/B pro Loop erneut auf die Sequenz attendieren, ändern sich K/V pro
Iteration. Zwei Optionen:
1. **Cache pro (Core, Loop):** 2 Cores × 16 Loops × 512 Token × 32 dim × 2 (K+V)
   ≈ 1,05 M Elemente → ~1 MB (INT8) bis ~2 MB (fp16). Passt, aber teuer.
2. **KV-Freeze (empfohlen):** K/V nach Loop 0 berechnen und in allen weiteren
   Loops wiederverwenden → Cache wie ein einzelner Block
   (512 × 32 × 2 ≈ 64 KB pro Core).

## Training

| Phase | Kontext | Hinweis |
|---|---|---|
| Vortraining | 4096 Token | Robuste Kontextverarbeitung |
| SFT | Hybrid: 60 % × 2048 / 40 % × 512 | Lange Dialoge + kurze Austausche |
| Inferenz | 512 Token | Finaler Betrieb auf dem Taschenrechner |

Ablauf: 0–85 % Training in voller Präzision (STE deaktiviert) → ab 85 % QAT
(ternäre Gewichte + INT8-Aktivierungen) → Feintuning der LoRA-Deltas und des Routers.

---

## ⚠️ Gefundene Fehler / Widersprüche in der Spezifikation

1. **Parameter-Widerspruch (größter Fehler):** Die Embedding-Matrix allein hat
   32.000 × 192 = **6,14 M Parameter** und liegt damit **über** dem
   Gesamtziel von ~5 M. Auch ausgelagert bleibt sie Teil der Modellgröße.
   → Optionen: (a) Input-Vokabular auf ~16.000 halbieren (3,07 M),
   (b) Gesamtziel auf ~8 M anheben, oder (c) „~5 M" explizit als
   *On-Device-Ziel* definieren — dann sind es mit den obigen Annahmen real
   nur ~1,9 M on-device (Ziel „~5 M" wird nicht ausgeschöpft; es sei denn,
   FFN/Tiefe wachsen).
2. **LoRA-Deltas + 1,58-Bit widersprechen sich:** LoRA-Korrekturen sind per
   Definition kleine, feine (hochauflösende) Werte. Runden auf {-1, 0, +1}
   löscht sie größtenteils (die meisten Werte werden zu 0 gerundet). →
   Deltas **nicht** ternär quantisieren: in INT8/fp16 halten (~98k
   Parameter ≈ 0,1–0,2 MB, passt ins Budget) oder pro Loop in den
   Skalierungsfaktor α falten.
3. **Router-Begriff:** Ein „MoE-Router, der Core A/B/Early-Exit wählt" ist
   kein klassisches MoE (keine N parallelen Experten, kein Token-Subset je
   Experte), sondern ACT-/PonderNet-artiges adaptives Loop-Halting. Der
   Balancing-Loss muss dann die **Nutzung über Loops/Tiefe** ausgleichen
   (Tiefen-/Halting-Entropie), nicht klassisches Expert-Load-Balancing.
4. **„Effektive Tiefe 12–20"** stimmt nur, wenn **alle** 8–16 Loops laufen.
   Mit Early Exit ist die Tiefe pro Token variabel (5–20); 12–20 ist der
   Erwartungsbereich, nicht die feste Struktur.
5. **Z-Loss:** Üblicherweise bezeichnet „Z-Loss" die LogSumExp-Strafe auf den
   **LM-Head-Logits** (Softmax-Stabilität). Auf Router-Logits ist es ein
   Logit-Norm-Penalty — funktioniert, sollte aber korrekt benannt werden.
6. **„KV-Cache um 6× reduziert"** stimmt nur im Vergleich zu MHA mit
   6 KV-Heads. Außerdem fehlt in der Tabelle, wie der Cache über die Loops
   geteilt wird — ohne KV-Freeze wächst er um Faktor ~16 (siehe oben).
7. **Fehlende Angabe FFN-Größe:** Die Tabelle nennt keine FFN-Dimension.
   Oben mit 4×hidden = 768 angenommen; ohne diese Angabe ist das
   Parameter-Budget nicht eindeutig.
8. **Speicher „~1,1–1,3 MB":** Diese Zahl passt nur zur On-Device-Summe
   (~0,4 MB ternär) **plus** ausgelagerte Embedding (~1,2 MB ternär auf
   Disk). Im RAM liegen aber nur ~0,4 MB + KV-Cache — die Zahl vermischt
   RAM und Disk.

## Beziehung zu den bestehenden Experimenten

| | `firsttry` | `secondtry` | **Chat-Agent (dieses Dokument)** |
|---|---|---|---|
| Architektur | BitNet Standard-Transformer | Recurrent + Attention Residuals | Recurrent MoE (Core A/B + Router) |
| Tiefe | 8 unique | 8 unique, 2 geloopt ×2 | 2 Prelude + 8–16 Loops + 2 Coda |
| Attention | MHA (4 Heads) | MHA (4 Heads) | MQA (6 Q / 1 KV) |
| Vokabular | 2.048 (BPE) | 2.048 (BPE) | 32.000 in / ~1.500 out (entkoppelt) |
| Kontext | 64 | 64 | 4.096 Train / 512 Inferenz |
| Quantisierung | b1.58 (STE ab Start) | b1.58 (STE ab Start) | b1.58, QAT ab 85 % |

## Inferenz (Demo, pure numpy) – `Calc_LMs/chat_agent/`

Lauffähige Referenz-Implementierung dieser Architektur mit **echtem Embedding-Offloading**
(gepackte Trits-Datei, 5 Trits/Byte ≈ 1,21 MB, per `np.memmap` Row-Lookup) und
Taschenrechner-Geschwindigkeits-Simulation:

```powershell
# Echte Geschwindigkeit (misst den Host, berichtet trotzdem die Calculator-Zeit)
python Calc_LMs/chat_agent/inference.py "Hallo" --speed real --verbose

# Simulierte Taschenrechner-Geschwindigkeit (echtes Throttling per Hardware-Profil)
python Calc_LMs/chat_agent/inference.py "Hallo" --speed calc --profile hp-prime-g2
python Calc_LMs/chat_agent/inference.py --speed calc --profile ti-nspire-cx2   # interaktiv

# Profile ansehen / HW-Werte ueberschreiben
python Calc_LMs/chat_agent/inference.py --list-profiles
python Calc_LMs/chat_agent/inference.py "Test" --speed calc --clock-mhz 200 --ram-mb 8

# Ohne KV-Freeze (Cache pro Core+Loop -> mehr RAM: 2,3 MB statt 0,4 MB)
python Calc_LMs/chat_agent/inference.py "Hallo" --no-kv-freeze

# Trainierten Zustand laden (NPZ aus train.py --export-npz)
python Calc_LMs/chat_agent/inference.py "Hallo" --ckpt checkpoints/chat_agent_state.npz
```

## Pretraining auf FineWeb-Edu (sample-10BT, 1 Epoche, Kaggle 2xT4)

Komplette Pipeline (alle Dateien in `Calc_LMs/chat_agent/`):

| Datei | Zweck |
|---|---|
| `tokenizer_train.py` | 32k Byte-BPE auf FineWeb-Slice; Specials auf IDs 0–5, alle 256 Byte-Tokens garantiert < 8192 (Output-Subset verlustfrei emitierbar) |
| `torch_model.py` | Trainings-Modell (hidden 256, MQA 8Q/1KV, Output 8192, Gumbel-STE-Routing, BitNet-STE) |
| `data.py` | Streaming + Tokenisierung + Packing auf 2048er-Blöcke, Worker-Sharding, Doc-Counter für Resume |
| `train.py` | AMP fp16, DataParallel, **fp16-Startphase 2000–10k Steps → danach durchgehend 1.58-bit QAT**, Resume-Checkpoints, NPZ-Export |
| `inference.py` + `model.py` (numpy) | Lädt `chat_agent_state.npz` + `embedding_offloaded_ternary.bin` + `tokenizer.json` |

### Ablauf auf Kaggle (GPU T4 x2)

```bash
# 1. Tokenizer (einmalig; lokal oder in der ersten Notebook-Zelle)
python tokenizer_train.py --max-docs 30000

# 2. Pretraining: 1 Epoche sample-10BT (~10B Tokens, mehrere Sessions wg. 12h-Limit)
python train.py --batch-size 32 --workers 4 --qat-start-step 4000 --save-every 2000

# 3. Session ausgelaufen? Einfach neu starten (Skip + Optimizer-Zustand im Checkpoint):
python train.py --batch-size 32 --workers 4 --qat-start-step 4000 --save-every 2000 \
    --resume checkpoints/model.pt

# 4. Export der npz + Embedding-Datei (passiert mit --export-npz auch automatisch am Ende)
python train.py --steps 1 --resume checkpoints/model.pt --export-npz
```

### Lokal (GTX 1060 6GB) – Smoke-Test

```bash
python tokenizer_train.py --max-docs 800
python train.py --max-docs 300 --steps 20 --batch-size 2 --seq-len 256 \
    --workers 2 --qat-start-step 10 --save-every 20 --log-every 5 --export-npz
python inference.py "Hello world" --speed real          # nutzt trainiertes NPZ + BPE
```

### Verlust-Berechnung (Output-Vokabular 8192)

Targets mit ID >= 8192 (seltene Input-Tokens) werden aus der CE-Loss maskiert;
die 256 Byte-Tokens liegen alle unter 8192, daher bleibt jede Zeichenfolge
prinzipiell emitierbar. On-Device-Budget: ~6,37M Parameter (~2,15 MB RAM),
Embedding 8,19M ausgelagert (~1,66 MB Disk).



### Simulationsmodell (realistisch)

Zeit/Token = `max(Berechnung, RAM-Streaming) + Flash-I/O` (Roofline):
- **Berechnung:** MACs / (Takt × MAC/Cycle × **Effizienz**, default 25 %) – Pipeline-,
  Cache-Miss- und OS-Overhead realer Geräte; interpretiertes Python auf dem
  Rechner wäre 10–100× langsamer (`--efficiency 0.01`)
- **RAM-Streaming:** pro Token werden alle aktiven Gewichte (ternär gepackt,
  ~0,4–2 MB je nach Loop-Tiefe) plus KV-Cache aus dem RAM gelesen
- **Flash-I/O:** Embedding-Lookups (Latenz pro Fetch + Bytes / Lese-Bandbreite)

Gemessene simulierte Werte (Ø ~6–10 Loops/Token): HP Prime G2 ≈ 18 Tokens/s,
TI-Nspire CX II ≈ 16, Casio fx-CG50 ≈ 2, TI-84 Plus CE ≈ 0,4 (Fit-Check: PASST NICHT).


Dateien: `model.py` (Architektur), `embedding_store.py` (Offloading),
`calculator_sim.py` (HW-Profile + Simulator), `tokenizer.py` (32k-Demo-Tokenizer,
Platzhalter bis der echte BPE-Tokenizer trainiert ist), `inference.py` (CLI).

Wichtig: Ohne `--ckpt` sind die Gewichte zufällig (nicht trainiert) – die Ausgabe ist
Sinnfreiheit, die Speed-/RAM-Messung ist trotzdem real. Der Fit-Check zeigt pro Lauf,
ob das Modell ins RAM-Profil passt (TI-84 Plus CE: PASST NICHT, HP Prime G2: PASST).


