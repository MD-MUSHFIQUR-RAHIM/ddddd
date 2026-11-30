import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        """
        # MegaScience → বাংলা Translation

        [MegaScience](https://huggingface.co/datasets/MegaScience/MegaScience) (1.25M science reasoning examples, CC-BY-NC-SA-4.0) কে বাংলায় অনুবাদ করার notebook।

        **কীভাবে চালাবেন:**
        1. উপরের notebook specs button থেকে **GPU attach** করুন (NLLB হলে জরুরি, opus-mt হলে CPU-ও চলবে)
        2. নিচে model, subject আর সংখ্যা বাছুন
        3. সব cell run করুন — শেষে download button থেকে JSONL নামিয়ে নিন

        Resume করা যায়: notebook বন্ধ করে আবার খুলে একই setting-এ run করলে আগের কাজের পর থেকে শুরু হবে।
        """
    )
    return


@app.cell
def _(mo):
    model_dropdown = mo.ui.dropdown(
        options={
            "NLLB CT2 int8 (সবচেয়ে ফাস্ট)": "ct2:JustFrederik/nllb-200-distilled-600M-ct2-int8",
            "NLLB-200-600M HF fp16 (LaTeX/physics ভালো, ধীর)": "facebook/nllb-200-distilled-600M",
            "opus-mt-en-to-bn (দ্রুত, শুধু সাধারণ prose)": "shhossain/opus-mt-en-to-bn",
        },
        value="NLLB CT2 int8 (সবচেয়ে ফাস্ট)",
        label="Translation model",
    )
    n_number = mo.ui.number(start=1, value=1000, label="কতগুলো example translate হবে")
    subject_multiselect = mo.ui.multiselect(
        options=["physics", "chemistry", "biology", "math", "medicine", "cs", "economics"],
        value=["physics"],
        label="Subjects (খালি রাখলে সব)",
    )
    source_multiselect = mo.ui.multiselect(
        options=["textbook_reasoning", "natural_reasoning", "nemotro_science"],
        value=["textbook_reasoning", "natural_reasoning"],
        label="Source subsets (nemotro_science বাদ — পরে দরকার হলে যোগ করবেন; সব চাইলে খালি রাখুন)",
    )
    batch_slider = mo.ui.slider(start=1, stop=256, value=128, label="Batch size (96GB GPU-তে 128-256 দিন)")
    beam_slider = mo.ui.slider(start=1, stop=8, value=4, label="Beam (বাংলা quality — 4 ভালো, 1 ফাস্টেস্ট)")
    mo.vstack([model_dropdown, subject_multiselect, source_multiselect, n_number, batch_slider, beam_slider])
    return batch_slider, beam_slider, model_dropdown, n_number, source_multiselect, subject_multiselect


@app.cell
def _(batch_slider, model_dropdown, n_number, source_multiselect, subject_multiselect):
    model_name = model_dropdown.value
    target_n = int(n_number.value)
    subjects = list(subject_multiselect.value)
    sources = list(source_multiselect.value)
    batch_size = int(batch_slider.value)
    beam = int(beam_slider.value)
    max_chars = 6000
    raw_path = "raw_subset.jsonl"
    out_path = "megascience_bangla.jsonl"
    return batch_size, beam, max_chars, model_name, out_path, raw_path, sources, subjects, target_n


@app.cell
def _(mo):
    import subprocess as _sp
    import sys as _sys

    import shutil as _shutil

    pkgs = ["datasets", "transformers", "sentencepiece", "sacremoses", "accelerate", "huggingface_hub", "ctranslate2"]
    if _shutil.which("nvidia-smi"):
        pkgs += ["nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
    _r = _sp.run([_sys.executable, "-m", "pip", "install", "-q", *pkgs], capture_output=True, text=True)
    if _r.returncode != 0:
        mo.md(f"**install failed:**\n```\n{_r.stderr[-2000:]}\n```")
    else:
        mo.md("packages ready ✅")
    return


@app.cell
def _():
    COLLECT_CODE = '''
import json, hashlib, re, sys
from datasets import load_dataset

DATASET = "MegaScience/MegaScience"
raw_path, target_n, max_chars = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
subjects = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] else None
sources = set(sys.argv[5].split(",")) if len(sys.argv) > 5 and sys.argv[5] else None

def example_id(ex):
    h = hashlib.sha256()
    h.update(ex["question"].encode("utf-8"))
    h.update(ex["reference_answer"].encode("utf-8"))
    return h.hexdigest()[:16]

done = set()
try:
    for line in open(raw_path, encoding="utf-8"):
        if line.strip():
            done.add(json.loads(line)["id"])
except FileNotFoundError:
    pass

stream = load_dataset(DATASET, split="train", streaming=True)
if subjects:
    stream = stream.filter(lambda ex: ex["subject"] in subjects)
if sources:
    stream = stream.filter(lambda ex: ex["source"] in sources)

seen = 0
with open(raw_path, "a", encoding="utf-8") as f:
    for ex in stream:
        if len(done) + seen >= target_n:
            break
        if max(len(ex["answer"]), len(ex["question"])) > max_chars:
            continue
        ex = dict(ex)
        ex["question"] = re.sub(r"\\s+", " ", ex["question"]).strip()
        ex["answer"] = re.sub(r"\\s+", " ", ex["answer"]).strip()
        ex["id"] = example_id(ex)
        if ex["id"] in done:
            continue
        f.write(json.dumps(ex, ensure_ascii=False) + "\\n")
        seen += 1
        if seen % 200 == 0:
            f.flush()
            print("collected", seen, flush=True)
print("collection done:", seen, flush=True)
'''

    TRANSLATE_CODE = '''
import json, re, sys, time
import torch
from transformers import AutoTokenizer

model_name, batch_size, max_new_tokens = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
raw_path, out_path = sys.argv[4], sys.argv[5]
beam = int(sys.argv[6]) if len(sys.argv) > 6 else 4

use_ct2 = model_name.startswith("ct2:")
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu" and batch_size > 4:
    batch_size = 4
    print("cpu detected: batch size reduced to 4", flush=True)
print(f"device: {device}", flush=True)

if use_ct2:
    import ctranslate2
    from huggingface_hub import snapshot_download

    ct2_repo = model_name.split(":", 1)[1]
    model_dir = snapshot_download(ct2_repo)
    inter_threads = 4 if device == "cpu" else 1
    tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="eng_Latn")

    def _warmup(t):
        _tk = [tokenizer.convert_ids_to_tokens(tokenizer.encode("The sun shines brightly."))]
        t.translate_batch(_tk, target_prefix=[["ben_Beng"]], max_decoding_length=8, beam_size=1)

    compute_type = "int8_float16" if device == "cuda" else "int8"
    try:
        translator = ctranslate2.Translator(model_dir, device=device, compute_type=compute_type,
                                            inter_threads=inter_threads)
        _warmup(translator)
        print(f"ctranslate2 {ctranslate2.__version__} ready ({device}, {compute_type})", flush=True)
    except Exception as e:
        print(f"{compute_type} failed ({str(e)[:150]}) — float16 দিয়ে চেষ্টা", flush=True)
        try:
            compute_type = "float16" if device == "cuda" else "float32"
            translator = ctranslate2.Translator(model_dir, device=device, compute_type=compute_type,
                                                inter_threads=inter_threads)
            _warmup(translator)
            print(f"ctranslate2 ready ({device}, {compute_type})", flush=True)
        except Exception as e2:
            print(f"GPU translation failed ({str(e2)[:150]}) — CPU int8-এ চলছে", flush=True)
            device = "cpu"
            batch_size = min(batch_size, 8)
            compute_type = "int8"
            translator = ctranslate2.Translator(model_dir, device="cpu", compute_type="int8", inter_threads=4)
            _warmup(translator)
            print("ctranslate2 ready (cpu, int8)", flush=True)
else:
    from transformers import AutoModelForSeq2SeqLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    is_nllb = "nllb" in model_name
    if is_nllb:
        tokenizer.src_lang = "eng_Latn"
        tokenizer.tgt_lang = "ben_Beng"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    forced_bos = tokenizer.convert_tokens_to_ids("ben_Beng") if is_nllb else None

done = set()
skip = set()
try:
    for line in open(out_path, encoding="utf-8"):
        if line.strip():
            done.add(json.loads(line)["id"])
except FileNotFoundError:
    pass
try:
    for line in open(out_path + ".skip", encoding="utf-8"):
        if line.strip():
            skip.add(line.strip())
except FileNotFoundError:
    pass

examples = []
for line in open(raw_path, encoding="utf-8"):
    if line.strip():
        ex = json.loads(line)
        if ex["id"] not in done and ex["id"] not in skip:
            examples.append(ex)
print(f"{len(examples)} examples to translate", flush=True)

def looks_broken(text):
    if not text or len(text.strip()) < 2:
        return True
    bangla = sum(1 for c in text if "\\u0980" <= c <= "\\u09FF")
    if bangla == 0:
        return True
    if re.search(r"([\\u0980-\\u09FF]{2,})( \\1){3,}", text):
        return True
    words_bn = re.findall(r"[\\u0980-\\u09FF]+", text)
    if len(words_bn) >= 8:
        counts_bn = {}
        for _wb in words_bn:
            counts_bn[_wb] = counts_bn.get(_wb, 0) + 1
        if max(counts_bn.values()) / len(words_bn) > 0.2:
            return True
    prose = re.sub(r"\\\\[(\\\\[].*?\\\\[)\\\\]]", " ", text, flags=re.S)
    prose = re.sub(r"\\\\[a-zA-Z]+", " ", prose)
    if re.search(r"(\\\\\\s+){5,}", text):
        return True
    latin = sum(1 for c in prose if c.isascii() and c.isalpha())
    if latin > bangla * 0.6:
        return True
    words = prose.split()
    if len(words) > 12:
        short = sum(1 for w in words if len(w) <= 2)
        if short / len(words) > 0.5:
            return True
    return False

def translate_texts(texts):
    if use_ct2:
        tokens = [tokenizer.convert_ids_to_tokens(tokenizer.encode(t)) for t in texts]
        results = translator.translate_batch(
            tokens, target_prefix=[["ben_Beng"]] * len(texts),
            max_batch_size=batch_size, beam_size=beam, max_decoding_length=max_new_tokens,
            repetition_penalty=1.15, no_repeat_ngram_size=6,
        )
        outs = [tokenizer.decode(tokenizer.convert_tokens_to_ids(r.hypotheses[0]), skip_special_tokens=True)
                for r in results]
        return outs, sum(len(r.hypotheses[0]) for r in results)
    max_len = 768 if is_nllb else 512
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    gen_kwargs = dict(max_new_tokens=max_new_tokens, num_beams=beam,
                      repetition_penalty=1.15, no_repeat_ngram_size=6)
    if is_nllb:
        gen_kwargs["forced_bos_token_id"] = forced_bos
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    return tokenizer.batch_decode(out, skip_special_tokens=True), int(out.shape[0]) * int(out.shape[1])

written = filtered = 0
gen_tokens = 0
start = time.time()
with open(out_path, "a", encoding="utf-8") as out_f, open(out_path + ".skip", "a", encoding="utf-8") as skip_f:
    for i in range(0, len(examples), batch_size):
        chunk = examples[i:i + batch_size]
        texts = [f"{ex['question']}\\n\\n{ex['answer']}" for ex in chunk]
        decoded, ntok = translate_texts(texts)
        gen_tokens += ntok
        for ex, translated in zip(chunk, decoded):
            if looks_broken(translated):
                filtered += 1
                skip_f.write(ex["id"] + "\\n")
                continue
            out_f.write(json.dumps({
                "id": ex["id"], "subject": ex["subject"], "source": ex["source"],
                "question": ex["question"], "answer": ex["answer"],
                "answer_bn": translated.strip(),
            }, ensure_ascii=False) + "\\n")
            written += 1
        out_f.flush()
        done_n = written + filtered
        rate = done_n / max(time.time() - start, 1)
        tps = gen_tokens / max(time.time() - start, 1)
        print(f"{done_n}/{len(examples)} done | {filtered} filtered | {rate:.1f} ex/s | {tps:.0f} tok/s", flush=True)
print(f"finished: {written} translated, {filtered} filtered", flush=True)
'''
    with open("_collect.py", "w", encoding="utf-8") as f:
        f.write(COLLECT_CODE)
    with open("_translate.py", "w", encoding="utf-8") as f:
        f.write(TRANSLATE_CODE)
    return (TRANSLATE_CODE,)


@app.cell
def _(max_chars, raw_path, sources, subjects, target_n):
    import subprocess as _sp
    import sys as _sys

    _cmd = [_sys.executable, "-u", "_collect.py", raw_path, str(target_n), str(max_chars)]
    if subjects:
        _cmd.append(",".join(subjects))
    if sources:
        _cmd.append(",".join(sources))
    print("collecting subset ...")
    _r = _sp.run(_cmd)
    _n = sum(1 for _l in open(raw_path, encoding="utf-8") if _l.strip())
    if _n > 0:
        print(f"collection OK: {_n} examples in {raw_path}")
    else:
        print(f"collection FAILED (exit {_r.returncode}, got {_n}/{target_n})")
    return


@app.cell
def _(batch_size, beam, model_name, mo, out_path, raw_path):
    import subprocess as _sp
    import sys as _sys

    import os as _os_tr

    _cmd = [_sys.executable, "-u", "_translate.py", model_name, str(batch_size), "768", raw_path, out_path, str(beam)]
    _env = dict(_os_tr.environ)
    try:
        import nvidia.cublas as _cublas
        import nvidia.cudnn as _cudnn

        _libdirs = []
        for _nvmod in (_cublas, _cudnn):
            _nvpaths = list(getattr(_nvmod, "__path__", None) or [])
            if _nvpaths:
                _libdirs.append(_os_tr.path.join(_nvpaths[0], "lib"))
        if _libdirs:
            _env["LD_LIBRARY_PATH"] = ":".join(_libdirs) + ":" + _env.get("LD_LIBRARY_PATH", "")
    except ImportError:
        pass
    _r = _sp.run(_cmd, env=_env)
    if _r.returncode != 0:
        mo.md(f"**translation failed** (exit {_r.returncode}) — উপরে log দেখুন")
    else:
        mo.md("**translation শেষ ✅** — নিচে preview আর download দেখুন")
    return


@app.cell
def _(mo):
    clean_button = mo.ui.run_button(label="🧹 Broken row (word-repeat) বাদ দাও")
    mo.vstack([
        mo.md("### Quality cleanup — download/push-এর আগে একবার চালান"),
        clean_button,
    ])
    return (clean_button,)


@app.cell
def _(clean_button, mo, out_path):
    import json as _json_c
    import os as _os_c
    import re as _re_c

    def _is_repetitive(_t):
        if not _t:
            return True
        _w = _t.split()
        if not any("\u0980" <= _ch <= "\u09FF" for _ch in _t):
            return True
        _run = 1
        for _i in range(1, len(_w)):
            _run = _run + 1 if _w[_i] == _w[_i - 1] else 1
            if _run >= 4:
                return True
        if len(_w) >= 12:
            for _n, _minc in ((2, 4), (3, 3), (4, 3), (5, 3)):
                _seen = {}
                for _j in range(len(_w) - _n + 1):
                    _g = tuple(_w[_j:_j + _n])
                    _seen[_g] = _seen.get(_g, 0) + 1
                if max(_seen.values()) >= _minc:
                    return True
            _bn = [x for x in _w if any("\u0980" <= _ch <= "\u09FF" for _ch in x)]
            if _bn:
                _counts = {}
                for x in _bn:
                    _counts[x] = _counts.get(x, 0) + 1
                if max(_counts.values()) / len(_bn) > 0.3:
                    return True
        return False

    if not clean_button.value:
        mo.md("button চাপলে output ফাইল থেকে ভাঙা (একই শব্দ বারবার) row বাদ যাবে — এরপর translate cell আবার চালালে ওগুলো নতুন করে translate হবে (repetition fix সহ)")
    elif not _os_c.path.exists(out_path):
        mo.md("output ফাইল এখনো নেই")
    else:
        _rows = [_json_c.loads(_l) for _l in open(out_path, encoding="utf-8") if _l.strip()]
        _good = [_r for _r in _rows if not _is_repetitive(_r.get("answer_bn", ""))]
        _removed = len(_rows) - len(_good)
        with open(out_path, "w", encoding="utf-8") as _f:
            for _r in _good:
                _f.write(_json_c.dumps(_r, ensure_ascii=False) + "\n")
        mo.md(f"**{_removed} broken row বাদ দেওয়া হলো** — বাকি {len(_good)} row ঠিক আছে। এখন translate cell আবার run করুন, তারপর download/push।")
    return


@app.cell
def _(mo, out_path):
    import json as _json

    rows = []
    for _line in open(out_path, encoding="utf-8"):
        if _line.strip():
            rows.append(_json.loads(_line))

    if rows:
        table = mo.ui.table(
            data=[
                {"subject": _r["subject"], "question": _r["question"][:120], "answer_bn": _r["answer_bn"][:200]}
                for _r in rows[:100]
            ],
            selection=None,
        )
        mo.vstack([mo.md(f"মোট **{len(rows)}** rows (প্রথম ১০০ দেখানো হচ্ছে)"), table])
    else:
        mo.md("এখনো কোনো output নেই — উপরের cell গুলো run করুন।")
    return


@app.cell
def _(mo, out_path):
    import os as _os

    _data = open(out_path, "rb").read() if _os.path.exists(out_path) else b""
    mo.download(data=_data, filename="megascience_bangla.jsonl", label="⬇️ megascience_bangla.jsonl download করুন")
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Hugging Face Hub-এ push

        Translation শেষ হলে এখানে আপনার **HF token**, **username** আর **dataset id** দিয়ে push করুন।
        Token নেই? [নতুন token বানান](https://huggingface.co/settings/tokens) (write permission লাগবে)।
        """
    )
    return


@app.cell
def _(mo):
    hf_username = mo.ui.text(label="HF username", placeholder="my-username")
    hf_name = mo.ui.text(label="Dataset id", placeholder="megascience-bangla")
    hf_token = mo.ui.text(kind="password", label="HF token (write permission)", placeholder="hf_...")
    hf_private = mo.ui.switch(value=True, label="Private repo হিসেবে push করুন")
    hf_push = mo.ui.run_button(label="⬆️ Push to Hugging Face Hub")
    mo.vstack([hf_username, hf_name, hf_token, hf_private, hf_push])
    return hf_name, hf_private, hf_push, hf_token, hf_username


@app.cell
def _(hf_name, hf_private, hf_push, hf_token, hf_username, mo, out_path):
    import os as _os

    _username = hf_username.value.strip().strip("/")
    _name = hf_name.value.strip().strip("/")
    _token = hf_token.value.strip()

    if not _os.path.exists(out_path) or _os.path.getsize(out_path) == 0:
        mo.md("output ফাইল এখনো খালি — আগে translate করুন।")
    elif not hf_push.value:
        mo.md("push করতে: username, dataset id, token দিয়ে **Push** button চাপুন।")
    elif not (_username and _name and _token):
        mo.md("⚠️ username, dataset id আর token তিনটাই দরকার।")
    else:
        _repo_id = f"{_username}/{_name}"
        try:
            from huggingface_hub import HfApi

            with mo.status.spinner(title=f"push হচ্ছে ... {_repo_id}"):
                _api = HfApi(token=_token)
                _api.create_repo(repo_id=_repo_id, repo_type="dataset", private=hf_private.value, exist_ok=True)
                _api.upload_file(
                    path_or_fileobj=out_path,
                    path_in_repo="megascience_bangla.jsonl",
                    repo_id=_repo_id,
                    repo_type="dataset",
                    commit_message="Add Bangla-translated MegaScience dataset",
                )
            _vis = "private" if hf_private.value else "public"
            mo.md(f"**push হয়ে গেছে ✅** ({_vis}) — [{_repo_id}](https://huggingface.co/datasets/{_repo_id})")
        except Exception as _e:
            mo.md(f"**push failed ❌**\n```\n{str(_e)[:1500]}\n```")
    return


if __name__ == "__main__":
    app.run()
