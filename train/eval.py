#!/usr/bin/env python3
"""Ask build/gemma QA questions from held-out and trained chapters, and count correct answers.

  python train/eval.py --data ../guji-data --weights train/out/weights_qa.bin
"""
import argparse, glob, hashlib, json, os, random, re, subprocess

from prep import chapter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="path of the guji-data clone")
ap.add_argument("--weights", required=True)
ap.add_argument("--out", default=os.path.join(ROOT, "train", "out"))
ap.add_argument("--n", type=int, default=40, help="questions per kind")
args = ap.parse_args()
GEMMA = os.path.join(ROOT, "build", "gemma")
web = os.path.join(args.data, "webdata")


def ask(q):
    r = subprocess.run([GEMMA, "--weights_path", args.weights, "--tok_path", os.path.join(args.out, "tokenizer.bin"),
                        "--prompt", q, "--chat_format", "1", "--terminate_on_eos", "1", "--n_dec", "120"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def book(a):
    m = re.match(r"出自《([^·》]*)", a)
    return m.group(1) if m else None


rng = random.Random(4)
val = [json.loads(line) for line in open(os.path.join(args.out, "val_qa.jsonl"), encoding="utf-8")]
books = [b for b in json.load(open(os.path.join(web, "books_index.json"), encoding="utf-8"))["books"]
         if b["variant"] == "simplified" and int(b["articles"]) > 0]
trained = []
for b in books:
    fs = [f for f in glob.glob(os.path.join(web, b["file_name"], "a_[0-9]*.json"))
          if int(hashlib.md5(os.path.relpath(f, web).replace(os.sep, "/").encode()).hexdigest(), 16) % 50]
    if fs:
        trained += [dict(q=q, a=a) for q, a in chapter(rng.choice(fs), b["name"], random.Random(0))[1]]

for name, pool in [("held-out chapters", val), ("trained chapters", trained)]:
    src = rng.sample([x for x in pool if "出自" in x["q"]], args.n)
    outs = [ask(x["q"]) for x in src]
    bk = sum(book(o) == book(x["a"]) for o, x in zip(outs, src))
    full = sum(o == x["a"] for o, x in zip(outs, src))
    gl = rng.sample([x for x in pool if "是什么意思" in x["q"]], args.n)
    em = sum(ask(x["q"]) == x["a"] for x in gl)
    print(f"{name}: source book {bk}/{args.n}  book+chapter {full}/{args.n}  gloss exact {em}/{args.n}", flush=True)

for q in ["「温故而知新，可以为师矣。」中的「故」是什么意思？", "「学而时习之，不亦说乎？」出自哪里？",
          "五月甲子朔。戊辰，以太常少卿韦伦为太常卿，复使吐蕃。", "天下兴亡，匹夫有责。"]:
    print(f"Q: {q}\nA: {ask(q)[:100]}")
