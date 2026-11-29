# MegaScience → Bangla Translation Pipeline

[MegaScience](https://huggingface.co/datasets/MegaScience/MegaScience) (1.25M science reasoning examples) কে বাংলায় translate করার pipeline।

License: CC-BY-NC-SA-4.0 (non-commercial use only, attribution required)।

## Setup

```bash
pip install -r requirements.txt
```

## Backend 1: CTranslate2 int8 (default — সবচেয়ে ফাস্ট)

NLLB-200-distilled-600M এর int8-quantized ctranslate2 ভার্সন (`JustFrederik/nllb-200-distilled-600M-ct2-int8`) — HF transformers থেকে ৫–২০ গুণ ফাস্ট। প্রথম run-এ model auto-download হয় (~৬২০MB)।

```bash
# ছোট টেস্ট
python translate.py --backend ct2 --n 200

# পুরো দরকারি অংশ (textbook_reasoning + natural_reasoning = 1,088,240)
python translate.py --backend ct2

# সব (1.25M)
python translate.py --backend ct2 --sources ""
```

মাপা গতি: দুর্বল 4-core CPU-তেই **~11 ex/s** (beam 1); ফ্রি GPU (RTX Pro 6000 Blackwell) তে beam 1-এ **~100–200 ex/s**, beam 4-এ **~40–80 ex/s** আশা করা যায় → beam 4 quality-তে 1.09M উদাহরণ **~4–8 ঘণ্টা**।

## Backend 2: HF transformers NLLB fp16 (fallback)

ctranslate2 কোথাও সমস্যা করলে:

```bash
python translate.py --backend nllb --batch-size 128
```

GPU fp16 batch 128-এ ~30–50 ex/s আশা করা যায় → 7.6–12 ঘণ্টা।

## Backend 3: API (better quality, paid)

যেকোনো OpenAI-compatible API (Gemini, GPT-4o-mini, DeepSeek ইত্যাদি)। Prompt-এ বলা থাকে LaTeX/math/unit অক্ষত রাখতে হবে।

```bash
export TRANSLATE_API_KEY="..."
export TRANSLATE_API_BASE="https://generativelanguage.googleapis.com/v1beta/openai/"
export TRANSLATE_MODEL="gemini-2.0-flash"

python translate.py --backend api --n 50000
```

## Options

| Flag | Default | মানে |
|---|---|---|
| `--backend` | `ct2` | `ct2` (ফাস্ট) / `nllb` (HF fp16) / `api` |
| `--ct2-repo` | `JustFrederik/nllb-200-distilled-600M-ct2-int8` | ctranslate2 model repo |
| `--n` | 0 (all) | কতগুলো example translate হবে |
| `--subjects` | all 7 | ফিল্টার: `physics,chemistry,biology,math,medicine,cs,economics` |
| `--sources` | `textbook_reasoning,natural_reasoning` | `nemotro_science` চাইলে যোগ করুন (সব চাইলে `""`) |
| `--max-chars` | 4000 | এর চেয়ে বড় field স্কিপ হবে |
| `--batch-size` | 8 | GPU তে 128–256 দিন |
| `--beam` | 4 | Beam search — বেশি হলে বাংলা আরও নির্ভুল/মসৃণ, স্পিড ~beam অনুযায়ী কমে (1 = ফাস্টেস্ট) |
| `--max-new-tokens` | 768 | NLLB output token limit |
| `--out` | `megascience_bangla.jsonl` | আউটপুট ফাইল |
| `--raw` | `raw_subset.jsonl` | English subset cache |

## Features

- **Resume:** বন্ধ করে আবার চালালে আগের কাজ থেকে শুরু হয় (output ফাইল থেকে id মিলিয়ে)।
- **Raw cache:** English subset একবার collect হলে `--raw` ফাইলে জমা থাকে, পরের run-এ dataset আবার download হয় না।
- **Quality filter:** বাংলা অক্ষর না থাকলে বা অনুপাতে বেশি Latin থাকলে example বাদ যায়।

## Output format (JSONL)

```json
{
  "id": "853994f2d9f306e9",
  "subject": "physics",
  "source": "textbook_reasoning",
  "question": "In a slab of material with variable thermal conductivity...",
  "answer": "No, the mid-plane temperature is not greater...",
  "answer_bn": "পরিবর্তিত তাপ পরিবাহিতা (তাপমাত্রার সাথে সাথে বৃদ্ধি) সহ একটি উপাদান প্লেটে..."
}
```

## molab (marimo notebook) দিয়ে চালানো

`megascience_bangla_translate.py` একটা [marimo](https://marimo.io) notebook — [molab.marimo.io](https://molab.marimo.io/notebooks)-এ ফ্রি চালানো যায় (ফ্রি RTX Pro 6000 Blackwell GPU, 12 ঘণ্টা session, idle হলে বন্ধ):

1. molab-এ login করে notebook upload করুন (বা GitHub repo mirror করুন)
2. notebook specs button → **GPU attach** করুন
3. UI থেকে model/subject/source/সংখ্যা বেছে সব cell run করুন — default model **NLLB CT2 int8 (সবচেয়ে ফাস্ট)**

**আগে smoke test:** `smoke_test.py` notebook-টা আলাদা — ২০০ example-এ speed + বাংলা quality মেপে দেয়, শেষে বলে দেয় মোট কত ঘণ্টা লাগবে (≥80 ex/s: এক দিনে শেষ; 40+: এক 12h session-এ; 20–40: ২–৩ দিন)।
4. প্রথমবার `n=5000` দিয়ে smoke test করে log-এর `ex/s` মাপুন
5. শেষে download button দিয়ে `megascience_bangla.jsonl` নামান

`opus-mt-en-to-bn` দ্রুত কিন্তু LaTeX-heavy text-এ ভেঙে যায় (শুধু সাধারণ prose-এর জন্য)। GPU-তে ctranslate2 CUDA লাইব্রেরি (cublas/cudnn) লাগে — notebook নিজেই install ও path সাজিয়ে নেয়।

**Blackwell GPU (molab-এর RTX Pro 6000) নোট:** CTranslate2-এর int8 কিছু Blackwell (sm_120) কার্ডে `CUBLAS_STATUS_NOT_SUPPORTED` দিতে পারে — notebook এখন প্রথমে ছোট warmup টেস্ট চালিয়ে দেখে, fail করলে স্বয়ংক্রিয়ভাবে **float16**-এ, সেটাও fail করলে CPU int8-এ চলে যায়। কিছুই করতে হয় না।

**molab লিমিট (যাচাইকৃত):** 12 ঘণ্টা session / 90 মিনিট idle শাটডাউন; বিরল ক্ষেত্রে GPU sandbox সময়ের আগে reclaim হওয়ার রিপোর্ট আছে (marimo issue #11058) — translate প্রতি batch-এ ফাইলে save করে, তবে session মরলে সেই ফাইলও যেতে পারে; তাই বড় run শুরুর আগে একবার ছোট টেস্টে যাচাই করা নিরাপদ।

## Hugging Face Hub-এ push

**Notebook-এ:** শেষ section-এ username, dataset id আর HF token (write permission) দিয়ে **Push** button চাপলেই dataset Hub-এ upload হবে (default: private repo)।

**CLI-তে:**
```bash
python translate.py --backend ct2 --n 5000 --push-repo username/megascience-bangla --push-token hf_...
```

Token: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — write permission দরকার।

## ৭ দিনের প্ল্যান (molab, দিনে ৩ ঘণ্টা, দরকারি অংশ = 1.09M)

| দিন | কাজ | সময় |
|---|---|---|
| ১ | GPU attach → `n=5000` smoke test (quality+speed মাপা, beam 4) → dataset collect শুরু | ৩ ঘণ্টা |
| ২–৪ | Translate চালান (CT2, batch 128, beam 4) — resume প্রতিদিন আগের জায়গা থেকে | দিনে ৩ ঘণ্টা |
| ৫ (reserve) | বাকি থাকলে চালান / `nemotro_science` চাইলে যোগ করুন | দিনে ৩ ঘণ্টা |

**Default scope:** `textbook_reasoning` (৬৫২K) + `natural_reasoning` (৪৩৬K) = **১০,৮৮,২৪০ examples** — `nemotro_science` (MCQ-ভারী, কম গুরুত্বপূর্ণ) বাদ, পরে চাইলে multiselect-এ যোগ করবেন।

টার্গেট speed (CT2 int8 GPU, beam 4): **~40–80 ex/s** → 1.09M শেষ **~4–8 GPU-ঘণ্টায়** — দিনে ৩ ঘণ্টা করে ২–৩ দিনেই শেষ (৭ দিনের বাজেটে ২১ ঘণ্টা, প্রচুর মার্জিন)।

**বাংলা quality:** beam 4 default — পুনরাবৃত্তি/ভাঙা বাক্য কমায়; quality filter ভাঙা output বাদ দেয়; LaTeX/math/unit অক্ষত থাকে। Speed কমে গেলে beam 1 করুন (slider) — স্পিড ~৪ গুণ, মান সামান্য কমে।
মনে রাখুন: log-এ `ex/s` দেখে হিসাব করুন → `মোট ঘণ্টা = 1,088,240 ÷ (ex/s × 3600)`
Speed কম হলে: batch 256 করুন, বা `max_new_tokens` 512 করুন (translate cell-এ এডিট)।
