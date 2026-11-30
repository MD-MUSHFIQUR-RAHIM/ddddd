"""Translate the MegaScience dataset (or a subset) to Bangla.

Usage:
  python translate.py --backend nllb --n 5000
  python translate.py --backend ct2 --n 5000      # সবচেয়ে ফাস্ট (ctranslate2 int8)
  python translate.py --backend api --api-base https://api.example.com/v1 --model gemini-2.0-flash --n 50000
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DATASET = "MegaScience/MegaScience"
SUBJECTS = {"biology", "chemistry", "cs", "economics", "math", "medicine", "physics"}
SOURCES = {"textbook_reasoning", "natural_reasoning", "nemotro_science"}


def parse_args():
    p = argparse.ArgumentParser(description="Translate MegaScience to Bangla")
    p.add_argument("--backend", choices=["nllb", "ct2", "api"], default="ct2")
    p.add_argument("--ct2-repo", default="JustFrederik/nllb-200-distilled-600M-ct2-int8",
                   help="ctranslate2 model repo (int8; GPU-তে int8_float16 ব্যবহার হবে)")
    p.add_argument("--api-base", default=os.environ.get("TRANSLATE_API_BASE", ""))
    p.add_argument("--api-key", default=os.environ.get("TRANSLATE_API_KEY", ""))
    p.add_argument("--model", default=os.environ.get("TRANSLATE_MODEL", ""))
    p.add_argument("--n", type=int, default=0, help="max examples to translate (0 = all 1.25M)")
    p.add_argument("--subjects", default="", help="comma separated: physics,chemistry,biology,math,medicine,cs,economics")
    p.add_argument("--sources", default="textbook_reasoning,natural_reasoning",
                   help="comma separated (default: necessary ones; সব চাইলে --sources "" )")
    p.add_argument("--max-chars", type=int, default=4000, help="skip examples longer than this per field")
    p.add_argument("--out", default="megascience_bangla.jsonl")
    p.add_argument("--raw", default="raw_subset.jsonl", help="cache file for the collected English subset")
    p.add_argument("--report-every", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--beam", type=int, default=4, help="beam search width — বেশি হলে বাংলা ভালো হয়, স্পিড কমে (1 = ফাস্টেস্ট)")
    p.add_argument("--collect-only", action="store_true")
    p.add_argument("--push-repo", default="", help="username/dataset-name — translate শেষে HF Hub-এ push করবে")
    p.add_argument("--push-token", default=os.environ.get("HF_TOKEN", ""))
    p.add_argument("--push-private", action="store_true", default=True)
    return p.parse_args()


def example_id(ex):
    h = hashlib.sha256()
    h.update(ex["question"].encode("utf-8"))
    h.update(ex["reference_answer"].encode("utf-8"))
    return h.hexdigest()[:16]


def count_lines(path):
    path = Path(path)
    if not path.exists():
        return 0
    return sum(1 for line in open(path, "r", encoding="utf-8") if line.strip())


def collect(args):
    from datasets import load_dataset
    subject_filter = {s.strip() for s in args.subjects.split(",") if s.strip()} or None
    if args.subjects and subject_filter - SUBJECTS:
        sys.exit(f"valid subjects: {sorted(SUBJECTS)}")
    source_filter = {s.strip() for s in args.sources.split(",") if s.strip()} or None
    if args.sources and source_filter - SOURCES:
        sys.exit(f"valid sources: {sorted(SOURCES)}")

    done = set()
    if Path(args.raw).exists():
        for line in open(args.raw, "r", encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["id"])

    target = args.n if args.n else float("inf")
    stream = load_dataset(DATASET, split="train", streaming=True)
    if subject_filter:
        stream = stream.filter(lambda ex: ex["subject"] in subject_filter)
    if source_filter:
        stream = stream.filter(lambda ex: ex["source"] in source_filter)

    seen = count_lines(args.raw)
    if seen >= target:
        print(f"raw subset already has {seen} examples, skipping collection", flush=True)
        return

    out_f = open(args.raw, "a", encoding="utf-8")
    for ex in stream:
        if seen >= target:
            break
        if max(len(ex["answer"]), len(ex["question"])) > args.max_chars:
            continue
        ex = dict(ex)
        ex["question"] = re.sub(r"\s+", " ", ex["question"]).strip()
        ex["answer"] = re.sub(r"\s+", " ", ex["answer"]).strip()
        ex["id"] = example_id(ex)
        if ex["id"] in done:
            continue
        out_f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        seen += 1
        if seen % 500 == 0:
            out_f.flush()
            print(f"collected {seen}", flush=True)
    out_f.close()
    print(f"collection done: {seen} examples in {args.raw}", flush=True)


def load_done_ids(out_path):
    done = set()
    path = Path(out_path)
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as r:
        for line in r:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def make_translator(args):
    if args.backend == "api":
        if not (args.api_base and args.api_key and args.model):
            sys.exit("--api-base, --model and TRANSLATE_API_KEY are required for --backend api")
        from openai import OpenAI
        client = OpenAI(base_url=args.api_base, api_key=args.api_key)
        prompt = ("Translate the following scientific text into natural, fluent Bangla (Bengali). "
                  "Keep all LaTeX, math notation, chemical formulas, numbers, units and variable "
                  "names exactly as they are. Translate the prose only.\n\n{text}")

        def translate_api(texts):
            out = []
            for text in texts:
                for attempt in range(5):
                    try:
                        resp = client.chat.completions.create(
                            model=args.model,
                            messages=[{"role": "user", "content": prompt.format(text=text)}],
                            temperature=0,
                        )
                        out.append(resp.choices[0].message.content.strip())
                        break
                    except Exception as e:
                        if attempt == 4:
                            out.append("")
                            print(f"api failed: {e}", file=sys.stderr)
                        else:
                            time.sleep(2 ** attempt)
            return out

        return translate_api

    if args.backend == "ct2":
        os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
        import ctranslate2
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        model_dir = snapshot_download(args.ct2_repo)
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        if device == "cpu" and args.batch_size > 4:
            args.batch_size = 4
        inter_threads = os.cpu_count() or 4 if device == "cpu" else 1
        tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="eng_Latn")

        def _warmup(translator):
            tokens = [tokenizer.convert_ids_to_tokens(tokenizer.encode("The sun shines brightly."))]
            translator.translate_batch(tokens, target_prefix=[["ben_Beng"]], max_decoding_length=8, beam_size=1)

        compute_type = "int8_float16" if device == "cuda" else "int8"
        try:
            translator = ctranslate2.Translator(model_dir, device=device, compute_type=compute_type,
                                                inter_threads=inter_threads)
            _warmup(translator)
            print(f"translation device: {device} (ctranslate2 {ctranslate2.__version__}, {compute_type})", flush=True)
        except Exception as e:
            print(f"{compute_type} failed ({str(e)[:150]}) — float16 দিয়ে চেষ্টা", flush=True)
            try:
                compute_type = "float16" if device == "cuda" else "float32"
                translator = ctranslate2.Translator(model_dir, device=device, compute_type=compute_type,
                                                    inter_threads=inter_threads)
                _warmup(translator)
                print(f"translation device: {device} ({compute_type})", flush=True)
            except Exception as e2:
                print(f"GPU translation failed ({str(e2)[:150]}) — CPU int8-এ চলছে", flush=True)
                device = "cpu"
                args.batch_size = min(args.batch_size, 8)
                compute_type = "int8"
                translator = ctranslate2.Translator(model_dir, device="cpu", compute_type="int8",
                                                    inter_threads=os.cpu_count() or 4)
                _warmup(translator)
                print(f"translation device: cpu (int8)", flush=True)

        def translate_ct2(texts):
            tokens = [tokenizer.convert_ids_to_tokens(tokenizer.encode(t)) for t in texts]
            results = translator.translate_batch(
                tokens, target_prefix=[["ben_Beng"]] * len(texts),
                max_batch_size=args.batch_size, beam_size=args.beam,
                max_decoding_length=args.max_new_tokens,
                repetition_penalty=1.15, no_repeat_ngram_size=6,
            )
            return [tokenizer.decode(tokenizer.convert_tokens_to_ids(r.hypotheses[0]), skip_special_tokens=True)
                    for r in results]

        return translate_ct2

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_name = "facebook/nllb-200-distilled-600M"
    tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn", tgt_lang="ben_Beng")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"translation device: {device}", flush=True)
    model = model.to(device).eval()

    def translate_nllb(texts):
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=768)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids("ben_Beng"),
                                       max_new_tokens=args.max_new_tokens, num_beams=args.beam,
                                       repetition_penalty=1.15, no_repeat_ngram_size=6)
        return tokenizer.batch_decode(generated, skip_special_tokens=True)

    return translate_nllb


def looks_broken(text):
    if not text or len(text.strip()) < 2:
        return True
    bangla = sum(1 for c in text if "\u0980" <= c <= "\u09FF")
    if bangla == 0:
        return True
    if re.search(r"([\u0980-\u09FF]{2,})( \1){3,}", text):
        return True
    words_bn = re.findall(r"[\u0980-\u09FF]+", text)
    if len(words_bn) >= 8:
        counts_bn = {}
        for _wb in words_bn:
            counts_bn[_wb] = counts_bn.get(_wb, 0) + 1
        if max(counts_bn.values()) / len(words_bn) > 0.2:
            return True
    prose = re.sub(r"\\[(\[].*?\\[)\]]", " ", text, flags=re.S)
    prose = re.sub(r"\\[a-zA-Z]+", " ", prose)
    if re.search(r"(\\\s+){5,}", text):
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


def main():
    args = parse_args()

    if args.collect_only:
        collect(args)
        return

    if not Path(args.raw).exists() or count_lines(args.raw) == 0:
        print(f"collecting subset into {args.raw} ...", flush=True)
        child = [sys.executable, __file__, "--collect-only", "--raw", args.raw,
                 "--n", str(args.n), "--max-chars", str(args.max_chars)]
        if args.subjects:
            child += ["--subjects", args.subjects]
        r = subprocess.run(child)
        if count_lines(args.raw) == 0:
            sys.exit(f"collection failed (exit {r.returncode}) and {args.raw} is empty")

    done = load_done_ids(args.out)
    print(f"resuming: {len(done)} examples already translated in {args.out}", flush=True)
    out_f = open(args.out, "a", encoding="utf-8")

    translate = make_translator(args)

    batch, batch_meta = [], []
    written = filtered = 0
    start = time.time()

    def flush():
        nonlocal batch, batch_meta, written, filtered
        if not batch:
            return
        results = translate(batch)
        for ex, translated in zip(batch_meta, results):
            if looks_broken(translated):
                filtered += 1
                continue
            record = {
                "id": ex["id"],
                "subject": ex["subject"],
                "source": ex["source"],
                "question": ex["question"],
                "answer": ex["answer"],
                "answer_bn": translated,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
        out_f.flush()
        batch, batch_meta = [], []

    for line in open(args.raw, "r", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        if args.n and written + filtered >= args.n:
            break
        ex = json.loads(line)
        if ex["id"] in done:
            continue
        batch.append(f"{ex['question']}\n\n{ex['answer']}")
        batch_meta.append(ex)
        if len(batch) >= args.batch_size:
            flush()
            seen = written + filtered
            if seen and seen % args.report_every < args.batch_size:
                rate = seen / max(time.time() - start, 1)
                print(f"{seen} done | {written} written | {filtered} filtered | {rate:.1f} ex/s", flush=True)

    flush()
    out_f.close()
    print(f"finished: {written} translated, {filtered} filtered", flush=True)

    if args.push_repo and args.push_token:
        push_to_hub(args.push_repo, args.push_token, args.out, args.push_private)


def push_to_hub(repo_id, token, out_path, private):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
        sys.exit("--push-repo must be username/dataset-name")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=out_path,
        path_in_repo="megascience_bangla.jsonl",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Add Bangla-translated MegaScience dataset",
    )
    print(f"pushed: https://huggingface.co/datasets/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
