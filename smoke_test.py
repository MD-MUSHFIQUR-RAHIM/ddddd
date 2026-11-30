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
        # \U0001f9ea Smoke Test \u2014 MegaScience \u2192 \u09ac\u09be\u0982\u09b2\u09be

        \u099b\u09cb\u099f \u09b8\u09cd\u09af\u09be\u09ae\u09cd\u09aa\u09b2 \u09a6\u09bf\u09af\u09bc\u09c7 **speed + \u09ac\u09be\u0982\u09b2\u09be quality** \u09ae\u09be\u09aa\u09c1\u09a8\u0964
        1. Notebook specs \u2192 **GPU attach** \u0995\u09b0\u09c1\u09a8
        2. \u09a8\u09c0\u099a\u09c7 `n` (\u09e8\u09e6\u09e6 \u09a5\u09c7\u0995\u09c7 \u09eb\u09e6\u09e6\u09e6 \u09ad\u09be\u09b2\u09cb) \u09a6\u09bf\u09af\u09bc\u09c7 \u09b8\u09ac cell run \u0995\u09b0\u09c1\u09a8
        3. \u09b6\u09c7\u09b7\u09c7 table \u09a6\u09c7\u0996\u09c7 \u09ac\u09be\u0982\u09b2\u09be \u09a0\u09bf\u0995 \u0986\u099b\u09c7 \u0995\u09bf\u09a8\u09be \u0986\u09b0 verdict \u09a6\u09c7\u0996\u09c1\u09a8 \u2014 \u09a4\u09be\u09b0\u09aa\u09b0 \u09ae\u09c2\u09b2 notebook `megascience_bangla_translate.py` \u099a\u09be\u09b2\u09be\u09a8
        """
    )
    return


@app.cell
def _(mo):
    smoke_n = mo.ui.number(start=10, step=50, value=200, label="\u0995\u09a4 example \u099f\u09c7\u09b8\u09cd\u099f \u0995\u09b0\u09ac\u09c7\u09a8")
    smoke_batch = mo.ui.slider(start=1, stop=256, value=128, label="Batch size (GPU \u09a4\u09c7 128)")
    smoke_beam = mo.ui.slider(start=1, stop=8, value=4, label="Beam (\u09ac\u09be\u0982\u09b2\u09be quality \u2014 4 \u09ad\u09be\u09b2\u09cb, 1 \u09ab\u09be\u09b8\u09cd\u099f\u09c7\u09b8\u09cd\u099f)")
    mo.vstack([smoke_n, smoke_batch, smoke_beam])
    return smoke_batch, smoke_beam, smoke_n


@app.cell
def _(smoke_batch, smoke_beam, smoke_n):
    smoke_target = int(smoke_n.value)
    smoke_bs = int(smoke_batch.value)
    smoke_bm = int(smoke_beam.value)
    smoke_max_chars = 6000
    smoke_raw = "smoke_raw.jsonl"
    smoke_out = "smoke_out.jsonl"
    return smoke_bm, smoke_bs, smoke_max_chars, smoke_out, smoke_raw, smoke_target


@app.cell
def _(mo):
    import subprocess as _sp
    import sys as _sys

    pkgs = ["datasets", "transformers", "sentencepiece", "sacremoses", "accelerate", "huggingface_hub", "ctranslate2"]
    import shutil as _shutil

    if _shutil.which("nvidia-smi"):
        pkgs += ["nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
    _r = _sp.run([_sys.executable, "-m", "pip", "install", "-q", *pkgs], capture_output=True, text=True)
    if _r.returncode != 0:
        mo.md(f"**install failed:**\n```\n{_r.stderr[-2000:]}\n```")
    else:
        mo.md("packages ready \u2705")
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
print("collection done:", seen, flush=True)'''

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
print(f"finished: {written} translated, {filtered} filtered", flush=True)'''


    with open("_collect.py", "w", encoding="utf-8") as f:
        f.write(COLLECT_CODE)
    with open("_translate.py", "w", encoding="utf-8") as f:
        f.write(TRANSLATE_CODE)
    return


@app.cell
def _(smoke_max_chars, smoke_raw, smoke_target):
    import subprocess as _sp2

    _cmd2 = [_s if False else None]
    del _cmd2
    import sys as _sys2

    _cmd3 = [_sys2.executable, "-u", "_collect.py", smoke_raw, str(smoke_target), str(smoke_max_chars), "", "textbook_reasoning,natural_reasoning"]
    print("collecting smoke subset ...")
    _sp2.run(_cmd3)
    _cnt = sum(1 for _l in open(smoke_raw, encoding="utf-8") if _l.strip())
    print(f"collected: {_cnt}/{smoke_target}")
    return


@app.cell
def _(smoke_bm, smoke_bs, smoke_out, smoke_raw):
    import os as _os
    import subprocess as _sp
    import sys as _sys
    import time as _time

    _cmd = [_sys.executable, "-u", "_translate.py", "ct2:JustFrederik/nllb-200-distilled-600M-ct2-int8", str(smoke_bs), "768", smoke_raw, smoke_out, str(smoke_bm)]
    _env = dict(_os.environ)
    try:
        import nvidia.cublas as _cublas
        import nvidia.cudnn as _cudnn

        _libdirs = [
            _os.path.join(_os.path.dirname(_cublas.__file__), "lib"),
            _os.path.join(_os.path.dirname(_cudnn.__file__), "lib"),
        ]
        _env["LD_LIBRARY_PATH"] = ":".join(_libdirs) + ":" + _env.get("LD_LIBRARY_PATH", "")
    except ImportError:
        pass
    _t0 = _time.time()
    _r = _sp.run(_cmd, env=_env)
    _elapsed = _time.time() - _t0
    _rows = sum(1 for _l in open(smoke_out, encoding="utf-8") if _l.strip()) if _os.path.exists(smoke_out) else 0
    smoke_rate = _rows / max(_elapsed, 1)
    print(f"\n\u09ab\u09b2\u09be\u09ab\u09b2: {_rows} rows, {_elapsed:.0f} \u09b8\u09c7\u0995\u09c7\u09a8\u09cd\u09a1, {smoke_rate:.1f} ex/s")
    return (smoke_rate,)


@app.cell
def _(mo, smoke_out):
    import json as _json

    _rows = []
    try:
        for _line in open(smoke_out, encoding="utf-8"):
            if _line.strip():
                _rows.append(_json.loads(_line))
    except FileNotFoundError:
        pass

    if _rows:
        _table = mo.ui.table(
            data=[
                {"subject": _r["subject"], "question": _r["question"][:150], "\u09ac\u09be\u0982\u09b2\u09be \u0989\u09a4\u09cd\u09a4\u09b0": _r["answer_bn"]}
                for _r in _rows
            ],
            selection=None,
        )
        mo.vstack([mo.md(f"\u09ae\u09cb\u099f **{len(_rows)}** rows \u2014 \u09ac\u09be\u0982\u09b2\u09be \u09a0\u09bf\u0995 \u0986\u099b\u09c7 \u0995\u09bf\u09a8\u09be \u099a\u09c7\u0995 \u0995\u09b0\u09c1\u09a8:"), _table])
    else:
        mo.md("\u098f\u0996\u09a8\u09cb output \u09a8\u09c7\u0987 \u2014 \u0989\u09aa\u09b0\u09c7\u09b0 cell run \u0995\u09b0\u09c1\u09a8\u0964")
    return


@app.cell
def _(mo, smoke_rate):
    _est = 1_088_240 / max(smoke_rate * 3600, 0.01)
    if smoke_rate >= 80:
        _verdict = "\U0001f680 \u0985\u09b8\u09be\u09a7\u09be\u09b0\u09a3 \u2014 \u09aa\u09c1\u09b0\u09cb \u0995\u09be\u099c \u098f\u0995 \u09a6\u09bf\u09a8\u09c7\u09b0 12h session-\u098f\u0987 \u09b6\u09c7\u09b7 \u09b9\u09ac\u09c7!"
    elif smoke_rate >= 40:
        _verdict = "\u2705 \u098f\u0995 12h session-\u098f \u09b6\u09c7\u09b7 \u09b8\u09ae\u09cd\u09ad\u09ac \u2014 \u09b8\u09b0\u09be\u09b8\u09b0\u09bf \u099a\u09be\u09b2\u09be\u09a8"
    elif smoke_rate >= 20:
        _verdict = "\U0001f4c5 2\u20133 \u09a6\u09bf\u09a8 \u09b2\u09be\u0997\u09ac\u09c7 (\u09a6\u09bf\u09a8\u09c7 3 \u0998\u09a3\u09cd\u099f\u09be)"
    else:
        _verdict = "\u26a0\ufe0f \u09a7\u09c0\u09b0 \u2014 batch \u09ac\u09be\u09a1\u09bc\u09be\u09a8 \u09ac\u09be beam 1 \u0995\u09b0\u09c1\u09a8"
    mo.md(
        f"""
        ## \u09ad\u09c7\u09b0\u09cd\u09a1\u09bf\u0995\u09cd\u099f

        - Speed: **{smoke_rate:.1f} ex/s**
        - 10,88,240 example \u09b6\u09c7\u09b7 \u09b9\u09a4\u09c7 \u09b8\u09ae\u09af\u09bc: **~{_est:.1f} \u0998\u09a3\u09cd\u099f\u09be** (translate \u0985\u0982\u09b6)
        - {_verdict}

        \u09ac\u09be\u0982\u09b2\u09be \u09a0\u09bf\u0995 \u09a5\u09be\u0995\u09b2\u09c7 \u09ae\u09c2\u09b2 notebook `megascience_bangla_translate.py` run \u0995\u09b0\u09c1\u09a8 \u2014 \u098f\u0995\u0987 batch/beam \u09b8\u09c7\u099f\u09bf\u0982 \u09a6\u09bf\u09af\u09bc\u09c7\u0964
        """
    )
    return


if __name__ == "__main__":
    app.run()
