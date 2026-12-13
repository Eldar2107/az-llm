# Kaggle pulsuz GPU — başlanğıc

Şəkildəki təlimatın işlək versiyası. Məqsəd: pulsuz 2x Tesla T4 ilə Azərbaycanca 27B modeli işə salmaq və şəkil generasiyasını yoxlamaq.

## Qovluqda nə var

| Fayl | Nədir |
|---|---|
| `AzGPU_Kaggle.ipynb` | Sınaq: gemma3:27b chat + SDXL-Turbo (işlədi ✅) |
| `02_DataGen_AZ.ipynb` | Sintetik Azərbaycan datası: gemma3:27b ilə 1000 sual-cavab (v2) |
| `03_QLoRA_Train.ipynb` | Öz model: Qwen 2.5 7B QLoRA, 3 epoch + checkpoint + GGUF + Ollama (v2) |
| `04_Export_GGUF.ipynb` | Adapter-dən GGUF bərpası və HF-a yükləmə (lazım olduqda) |
| `ADIMLAR.md` | Bu fayl — sənin manual addımların |

## SƏNİN ADDIMLARIN (yalnız bunlar)

### 1. Kaggle hesabı + telefon təsdiqi
1. `kaggle.com` → **Register** → **Sign up with Google**
2. Sağ yuxarı profil şəkli → **Settings** → **Phone Verification** → nömrəni yaz, SMS kodunu daxil et
3. Bu addım **məcburidir** — təsdiqsiz GPU verilmir

### 2. Notebook yarat
1. `kaggle.com/code` → **New Notebook** (və ya Create → Notebook)
2. Ad ver: `az-gpu-test`

### 3. Accelerator və interneti aç
Sağ paneldə ən üstdə "Notebook" bölməsi (Input / Output) görünür — **onun altına sürüşdür**, orada **"Session" (Session options)** bölməsi var:
1. **Session** bölməsi → **Accelerator** → **GPU T4 x2** seç → **Turn on** bas
2. **Session** bölməsi → **Internet** → **On**
   (İnternet olmasa Ollama və model endirilə bilməz)

Görmürsənsə: "Notebook" başlığına klikləyib bölməni yığ və ya pəncərəni tam ekran et. Telefon təsdiqi olmadan bu seçimlər aktiv olmaya bilər.

### 4. Notebook-u import et
1. Yuxarı menyu → **File** → **Import Notebook**
2. `C:\Users\user\Desktop\az-llm\AzGPU_Kaggle.ipynb` faylını seç
3. Alternativ: notebook-u açıb hüceyrələri əl ilə kopyala-yapışdır

### 5. Hüceyrələri sıra ilə işə sal
Hər hüceyrədə `Shift + Enter`. Gözlənilən vaxtlar:

| Hüceyrə | Nə edir | Vaxt |
|---|---|---|
| 1 | GPU yoxlaması (2x T4 görməlisən) | 2 san |
| 2 | Ollama quraşdırması | ~1 dəq |
| 3 | Serverin başladılması | ~10 san |
| 4 | `gemma3:27b` endirilməsi (~17 GB) | 3-10 dəq |
| 5 | Azərbaycanca test (ilk cavab) | 2-3 dəq |
| 6 | İkinci test | ~10 san |
| 7 | VRAM-ın boşaldılması | ~5 san |
| 8 | SDXL-Turbo şəkil | ~10 san (ilk dəfə +1-2 dəq model endirməsi) |

### 6. Bitirəndə
1. **Şəkli dərhal saxla**: sağ panel → **Output** → `/kaggle/working` → `baki_gece.png` → yüklə (download ikonu)
2. **Save Version** — yuxarı sağ küncdəki mavi düymə (Share-in yanında). Görünmürsə: **File** menyusu → **Save Version**, və ya pəncərəni böyüt / `Ctrl + -` ilə zoom-u azalt (düymə sağ kənardan çıxıb gedir).
   - **Quick Save** — yalnız kod, nəticəsiz
   - **Save & Run All (Commit)** — hər şeyi yenidən işlədir (15-25 dəq, GPU saatı xərclənir), nəticələr output kimi qalır
3. **Stop Session** — toolbar-dakı **⏻ (güc) ikonu** — GPU saatını boş yerə xərcləməmək üçün

## Gözlənilən nəticə

- Hüceyrə 5: model Azərbaycanca özünü tanıdır və Bakı gəzinti planı verir
- Hüceyrə 6: 3 atalar sözü + izah
- Hüceyrə 8: Bakının gecə şəkli (`baki_gece.png`) — sağ paneldə Output bölməsindən yüklə

## Problem olsa

| Problem | Həll |
|---|---|
| 2x T4 görünmür | Sağ panel → Accelerator → GPU T4 x2 → Turn on |
| `curl: (6) Could not resolve host` | Session options → Internet → On |
| `404 Client Error ... /api/chat` | Model endirilməyib: 4-cü hüceyrəni (`ollama pull gemma3:27b`) tam işlədin, sonra 7-ni işə sal |
| `ollama run` → `EOF` / `could not connect` | Host RAM/VRAM dolu: `trainer`/`model` sil, `gc`+`empty_cache`; lazımsa Kernel → Restart, sonra serve+run |
| `IndexError ... *.gguf` | GGUF export işləməyib — export hüceyrəsini tam işlədin, sonra Ollama hüceyrəsini |
| `No space left on device` | Session-ı yenidən başlat; 17GB model + 7GB SDXL yerdə qalır |
| Sessiya kəsildi, model itdi | Yeni sessiyada 2, 3, 4-cü hüceyrələri yenidən işə sal |
| Server qalxmadı | Hüceyrə 3-ün çıxışındakı `/tmp/ollama.log`-a bax, log-u mənə göndər |
| `pkill` xətası | Hüceyrə 7 artıq təhlükəsiz yazılıb (özünü öldürmür); davam et |

## Qaydalar

- Notebook-u **public etmə** və içinə heç bir API açarı/token yazma
- Həftədə 30 saat GPU limitin var — bitəndə həmişə **Stop Session**
- 12 saatdan uzun sessiya olmur; train edəndə checkpoint-resume istifadə edəcəyik

## Mərhələ 2: öz modelimiz (02 → 03)

### Hazırlıq (bir dəfə)
1. `huggingface.co` → **Sign up**
2. Sağ üstdə profil → **Settings** → **Access Tokens** → **New token** (Type: **Write**) → tokeni kopyala
3. Kaggle-da hər hansı notebook → **Add-ons** → **Secrets** → **Add secret**:
   - Name: `HF_TOKEN`
   - Value: (kopyaladığın token)
   (Secret **hər notebook üçün ayrıca** əlavə olunur — 02-də və 03-də də təkrar əlavə et)

### 02_DataGen_AZ.ipynb — sintetik data (≈6-8 saat, 1000 cüt)
1. Yeni notebook → **File → Import Notebook** → `02_DataGen_AZ.ipynb`
2. Accelerator GPU T4 x2 + Internet On
3. Hüceyrələri sıra ilə işə sal — data tədricən HF-a yüklənir
4. Sessiya kəsilsə: yenidən aç, 2-5-ci hüceyrələri işə sal → davam edir, təkrar yazmır
5. Bitəndə: **Quick Save** + **⏻**

### 03_QLoRA_Train.ipynb — train (≈80 dəq, 3 epoch, ~729 addım)
1. Yeni notebook → import `03_QLoRA_Train.ipynb`
2. Accelerator GPU T4 x2 + Internet On
3. Hüceyrələri sıra ilə işə sal
4. Checkpoint-lər hər 100 addımda HF-a gedir. **İlk 1000-data run-ında `FRESH_RUN = True` olmalıdır** (köhnə checkpoint-lərə yapışmasın); yeni run kəsilərsə `FRESH_RUN = False` edib davam et
5. Sonda `ollama run az-qwen7b-v2 ...` ilə **öz modelini** test et; 14-cü hüceyrə GGUF-u HF-a yükləyir
6. **Quick Save** + **⏻**

### Quota
30 saat/həftə: data ~6-8 saat + train ~1-1.5 saat → həftədə 2-3 cəhd sığır.

## Tam runbook (başdan sona)

### Bir dəfəlik hazırlıq
1. `huggingface.co` → qeydiyyat → Settings → Access Tokens → **New token (Write)** → tokeni kopyala
2. Kaggle-da **hər yeni notebook-da**: Add-ons → Secrets → **Add a new secret** → Label `HF_TOKEN`, Value = eyni token (eyni tokeni hər yerdə yazmaq olar)

### A. Data notebook-u (02) — 1-ci iş
| Addım | Harada | Nə et |
|---|---|---|
| 1 | kaggle.com/code | **New Notebook** → ad: `az-datagen` |
| 2 | Notebook menyusu | **File → Import Notebook** → `02_DataGen_AZ.ipynb` (replace draft) |
| 3 | Sağ panel | Accelerator = **GPU T4 x2** → Turn on; Internet = **On** |
| 4 | Add-ons | → **Secrets** → HF_TOKEN əlavə et |
| 5 | Hüceyrələr | 1→5 sıra ilə. Yoxla: 4-də `HF user: ...`, 5-də `Toxum sayı: 160 | Hədəf: 1000` |
| 6 | Hüceyrə 6 | Əsas iş (6-8 saat). Progress bar dolur, hər 50-də HF-a yükləyir |
| 7 | Hüceyrə 7-8 | HF linkini göstərir, Ollama dayanır |
| 8 | Bitəndə | **Quick Save** → **⏻** |

**Test (02):** HF linkini brauzerdə aç → `az_sft_v1.jsonl` görünməlidir. Notebook-da əlavə hüceyrədə:

```python
import random
for _ in range(3):
    r = random.choice(rows)
    print('S:', r['messages'][0]['content'][:120])
    print('C:', r['messages'][1]['content'][:200])
    print('-' * 50)
```

Cavablar Azərbaycancadırsa və suala uyğundursa — data hazırdır.

### B. Train notebook-u (03) — 02 bitəndən SONRA
| Addım | Harada | Nə et |
|---|---|---|
| 1 | kaggle.com/code | **New Notebook** → ad: `az-train` |
| 2 | Notebook menyusu | **File → Import Notebook** → `03_QLoRA_Train.ipynb` |
| 3 | Sağ panel + Add-ons | GPU T4 x2, Internet On, Secrets → HF_TOKEN |
| 4 | Hüceyrələr | Sıra ilə. Yoxla: 3-də `Nümunə sayı: 1000` (azdırsa xəbərdarlıq çıxır), 4-də `Resume: None` |
| 5 | Hüceyrə 8 | Train: loss azalır, eval loss da hesablanır, hər 100 addımda checkpoint HF-a gedir |
| 6 | Hüceyrə 9 | Eval: 3 suala Azərbaycanca cavab |
| 7 | Hüceyrə 10-11 | ~4.7GB `.gguf` faylı yaranır və `/kaggle/working`-ə kopyalanır |
| 8 | Hüceyrə 12-14 | Ollama ilə `az-qwen7b-v2` işə düşür, GGUF HF-a yüklənir |
| 9 | Bitəndə | **Quick Save** → **⏻** |

**Test (03):** 9-cu hüceyrədə cavablar Azərbaycancadırsa, 13-cü hüceyrədə `ollama run az-qwen7b-v2` cavab verirsə — model hazırdır. Müqayisə üçün eyni sualı `gemma3:27b`-yə də ver.

### Sessiya kəsilsə
- 02: yeni sessiyada hüceyrə 2→5 işə sal → qaldığı yerdən davam edir
- 03: yeni sessiyada 4-cü hüceyrədə `FRESH_RUN = False` et, hüceyrə 2→8 işə sal → `Resume: checkpoint-...` göstərib davam edir

## Nəticələr

### v2 — 13.12.2026 (cari model)

| Artefakt | Harada |
|---|---|
| 1000 sintetik sual-cavab | `Eldar21/az-sft-v1` (dataset) |
| LoRA adapter | `Eldar21/az-qwen7b-v2-adapter` |
| Checkpoint-lər (hər 100 addımda) | `Eldar21/az-qwen7b-v2-ckpt` |
| GGUF Q4_K_M (4.68GB) | `Eldar21/az-qwen7b-v2-gguf` |

Train: 970 train / 30 eval nümunəsi, 729 addım, 1:20:16. Train loss 1.106 → 0.527; val loss 1.151 → 0.971 (monoton enir — overfit yox). Ollama-da `az-qwen7b-v2` Azərbaycanca cavab verir; v1-dən nəzərəçarpan yaxşıdır, amma hələ istehsal səviyyəsi deyil.

### v1 — 12.12.2026 (ilk tam dövr)

| Artefakt | Harada |
|---|---|
| 300 sintetik sual-cavab | `Eldar21/az-sft-v1` (dataset) |
| LoRA adapter | `Eldar21/az-qwen7b-adapter` |
| Checkpoint-lər (50 addımda bir) | `Eldar21/az-qwen7b-ckpt` |
| GGUF Q4_K_M (~4.7GB) | `Eldar21/az-qwen7b-gguf` |

Train: 75 addım, loss 1.67 → 1.24, 6:18. Ollama-da `az-qwen7b` Azərbaycanca cavab verir; qrammatik səhvlər var idi.

## Sonra nə?

v2 bitdi. Növbəti: eval seti (30–50 sual) + insan qiymətləndirməsi, RAG, mini DPO, və Level 1 kiçik model (3050-də). Xəta/log olsa — mənə göndər, düzəldərəm.
