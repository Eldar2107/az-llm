# az-qwen7b — Azərbaycanca kiçik dil modeli

Azərbaycan dilinə uyğunlaşdırılmış 7B parametrli açıq model: `Qwen2.5-7B-Instruct` + QLoRA. Bütün pipeline **pulsuz Kaggle GPU** (2x Tesla T4) üzərində qurulub — sintetik data generasiyası, train, GGUF export və Ollama ilə serve.

*A QLoRA fine-tune of Qwen2.5-7B-Instruct for Azerbaijani, trained on synthetic data from gemma3:27b on free Kaggle T4 GPUs.*

## Nəticələr

### v2 — 1000 cüt, 3 epoch (cari)

| Göstərici | Dəyər |
|---|---|
| Train nümunəsi | 1000 sual-cavab cütü (160 toxum sualdan) |
| Validation | 3% set (30 nümunə), hər 100 addımda eval |
| Baza model | Qwen2.5-7B-Instruct-bnb-4bit |
| LoRA | r=16, alpha=16, 0.53% trainable params |
| Train | 3 epoch, 729 addım, 1 saat 20 dəq 16 san |
| Train loss | 1.106 → 0.527 |
| Val loss | 1.151 → 0.971 (monoton enir — overfit yoxdur) |
| GGUF | Q4_K_M, 4.68 GB |
| Ollama modeli | `az-qwen7b-v2` |

### v1 — 300 cüt, 1 epoch (ilk iterasiya)

| Göstərici | Dəyər |
|---|---|
| Train nümunəsi | 300 sual-cavab cütü (60 toxum sualdan) |
| Baza model | Qwen2.5-7B-Instruct-bnb-4bit |
| LoRA | r=16, alpha=16, 0.53% trainable params |
| Train | 75 addım, 6 dəq 18 san |
| Loss | 1.667 → 1.236 |
| GGUF | Q4_K_M, ~4.7 GB |
| Ollama modeli | `az-qwen7b` |

## Pipeline

```
gemma3:27b (Ollama, 2x T4)
        │  160 toxum sual → 1000 sintetik cüt (v2; v1: 300)
        ▼
02_DataGen_AZ.ipynb ──────────► HF dataset: az-sft-v1
                                        │
                                        ▼
                              03_QLoRA_Train.ipynb
                              Qwen2.5-7B + QLoRA (Unsloth + TRL)
                                        │
              ┌─────────────────────────┼──────────────────────┐
              ▼                         ▼                      ▼
      az-qwen7b-v2-adapter      az-qwen7b-v2-ckpt       az-qwen7b-v2-gguf
      (LoRA adapter)            (hər 100 addımda)       (Q4_K_M, 4.68 GB)
                                                               │
                                                               ▼
                                                     Ollama: az-qwen7b-v2
```

Notebook-lar bir-biri ilə birbaşa əlaqə saxlamır — yeganə ötürmə kanalı **Hugging Face Hub**-dır.

## Repo strukturu

| Fayl | Nədir |
|---|---|
| `AzGPU_Kaggle.ipynb` | Sınaq notebook-u: Ollama + gemma3:27b + SDXL-Turbo (uğurla keçdi) |
| `02_DataGen_AZ.ipynb` | 160 toxum sualdan 1000 sintetik data (v2); dedupe; hər 50-də HF-a upload; resume |
| `03_QLoRA_Train.ipynb` | QLoRA train — 3 epoch, validation seti, checkpoint-resume, GGUF export, Ollama serve (v2) |
| `04_Export_GGUF.ipynb` | Adapter-dən GGUF bərpası və HF-a yükləmə (təkrar export üçün) |
| `ADIMLAR.md` | Addım-addım runbook (Kaggle UI daxil, hər mərhələnin gözlənilən çıxışı) |
| `docs/screenshots/` | İşin gedişatından ekran görüntüləri |

## Artefaktlar (Hugging Face)

Repolar Hugging Face-də açıqdır.

**v2 (cari model):**
- Dataset (1000 cüt): https://huggingface.co/datasets/Eldar21/az-sft-v1
- LoRA adapter: https://huggingface.co/Eldar21/az-qwen7b-v2-adapter
- Checkpoint-lər: https://huggingface.co/Eldar21/az-qwen7b-v2-ckpt
- GGUF Q4_K_M: https://huggingface.co/Eldar21/az-qwen7b-v2-gguf

**v1 (ilk iterasiya):**
- LoRA adapter: https://huggingface.co/Eldar21/az-qwen7b-adapter
- Checkpoint-lər: https://huggingface.co/Eldar21/az-qwen7b-ckpt
- GGUF Q4_K_M: https://huggingface.co/Eldar21/az-qwen7b-gguf

## Ekran görüntüləri

**v2 train** — 729 addım, eval loss hər 100 addımda (1.151 → 0.971):

![v2 train](docs/screenshots/v2-training.png)

**v2 modelinin cavabları** (train-dən sonra, 4-bit):

![v2 outputs](docs/screenshots/v2-model-outputs.png)

**GGUF-un HF-a yüklənməsi** (4.68 GB):

![v2 GGUF upload](docs/screenshots/v2-gguf-upload.png)

**v1 data generasiyası** (300/300) və nümunələr:

![300/300](docs/screenshots/datagen-300.png)

![Nümunələr](docs/screenshots/data-samples.png)

## Modelin çıxışı

v2 (1000 cüt, 3 epoch):

```
Sual:  Səhər yeməyi üçün sağlam 3 ideya ver.
Cavab: 1. İçici su və ya qoz: Səhər yeməyinə ilk sıxışdırdığınız şey hətta su ola bilər,
       qoz da çox yaxşıdır. ...
       2. Yumurta: ... 3. Quru meyvə və ya bitki: ... quru meyvələr (qaxaq, kivi ...)

Sual:  Faiz nədir? Sadə misalla izah et.
Cavab: Faiz, bir vəsaitin özündən artan hissəsidir. ...
       100 manatı banka qoyursan, 5% faiz → 100 + 5 = 105 manat.
       100 manatlı bir əşya, 5% endirim → 95 manat ödəyirsən.
```

v1 (300 cüt, 1 epoch) ilə müqayisədə cümlələr daha düzgün və strukturludur; texniki misallar (faiz hesabı) düz çıxır. Yenə də söz uydurmalarına rast gəlinir (məs. "asistentedəm") — model **1000 nümunəlik sintetik datasetin tavanında**dır, istehsal üçün hazır deyil.

Ölçülən sürət (Kaggle, yükləmə zamanı RAM sıxıntısı ilə, v2):

```
total duration:        2m31s
load duration:         1m7s
prompt eval rate:      1.25 tok/s
eval rate:             2.29 tok/s
```

## Test etmək

### Kaggle notebook-da

Yeni `+ Code` hüceyrəsi:

```python
!ollama run az-qwen7b-v2 'Bakıda 1 günlük gəzinti planı ver.'
```

Müqayisə üçün:

```python
!ollama run gemma3:27b 'Bakıda 1 günlük gəzinti planı ver.'
```

### Lokal (RTX 3050 6GB)

Q4_K_M (4.7 GB) 6 GB VRAM-a çətinliklə sığır — `num_ctx 2048` tövsiyə olunur, sürət ~5-10 tok/s.

```powershell
pip install -U huggingface_hub
hf download Eldar21/az-qwen7b-v2-gguf --local-dir "$env:USERPROFILE\models\az-qwen7b-v2"
```

v2 repo-sunda yalnız tək GGUF faylı var (`az-qwen7b-v2-Q4_K_M.gguf`, 4.68 GB).

`Modelfile`:

```
FROM ./az-qwen7b-v2-Q4_K_M.gguf
PARAMETER num_ctx 2048
PARAMETER temperature 0.7
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}<|im_end|>
"""
```

```powershell
ollama create az-qwen7b-v2 -f Modelfile
ollama run az-qwen7b-v2 "Salam! Özünü tanıt."
```

Model lokal Ollama API ilə də əlçatandır: `http://localhost:11434/api/chat` və OpenAI-uyğun `/v1/chat/completions`.

## Təkrar istehsal

1. Kaggle hesabı + telefon təsdiqi (GPU üçün məcburidir)
2. Hər notebook üçün ayrıca: **Add-ons → Secrets → `HF_TOKEN`** (Write token)
3. **Accelerator: GPU T4 x2**, **Internet: On**
4. Hüceyrələri sıra ilə işlət — detallı runbook: [`ADIMLAR.md`](ADIMLAR.md)
5. Bitəndə **Quick Save** və **⏻ (Stop Session)**

Kaggle limitləri: 30 saat/həftə GPU, 12 saat/sessiya, disk sessiya ilə silinir — ona görə bütün artefaktlar HF-a yazılır.

## Yolda rast gəlinən problemlər və həllər

| Problem | Səbəb | Həll |
|---|---|---|
| `No user secrets exist for kernel id ... HF_TOKEN` | Kaggle secret-ləri **hər notebook üçün ayrıca**dır | Hər notebook-da Add-ons → Secrets → yenidən əlavə et |
| `404 Client Error ... /api/chat` (125/300) | Yeni sessiyada `gemma3:27b` endirilməmişdi | Əvvəlcə `ollama pull` hüceyrəsini tam işlət; notebook-da preflight yoxlaması var |
| `IndexError ... *.gguf` | Export hüceyrəsi işləməmişdi | Əvvəlcə `save_pretrained_gguf` hüceyrəsini işlət (assert-larla qorunub) |
| `ollama run` → `EOF` / `could not connect` | Host RAM doldu (1.1 GiB boş); `trainer` modeli saxlayırdı (~6 GB GPU0-da); Ollama default `num_ctx 32768` | `trainer`+`model` sil, `gc.collect()` + `empty_cache()`, `ollama serve`-i yenidən qaldır; lazımsa Kernel → Restart |
| `ConcurrencyViolation` (Save Version) | Kaggle-un keçici xətası | Səhifəni yenilə və təkrar cəhd et; data HF-da təhlükəsizdir |
| `No files have been modified since last commit. Skipping...` | Fayllar artıq repo-da idi | Xəta deyil — normal bildirişdir |
| 02 dərhal bitir, data artmır | Kaggle notebooku köhnə v1 kodu saxlamaqda (`TARGET = 300`) | Yenilənmiş `.ipynb`-i yenidən import et; `TARGET = 1000` və `NEW_SEEDS` olduğunu yoxla |
| 03 köhnə train-ə "yapışır" | HF-də əvvəlki run-ın checkpoint-ləri var | `FRESH_RUN = True` — yeni run köhnə checkpoint-ləri nəzərə almır |

## Yol xəritəsi

- [x] Data: `TARGET = 1000`, 3 epoch, validation seti (v2 tamamlandı)
- [ ] Eval set (30–50 sual) və dövrdən-dövrəyə müqayisə
- [ ] Markdown artefaktlarının datadan təmizlənməsi
- [ ] RAG (Azərbaycanca Vikipediya)
- [ ] Sıfırdan kiçik model (30–50M) eksperimenti — RTX 3050-də

## Lisenziya

Baza model: [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) — Apache-2.0. Dataset sintetikdir (gemma3:27b ilə yaradılıb).
