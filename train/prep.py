#!/usr/bin/env python3
"""Build the tokenizer and the training data from a guji-data clone (simplified books only).

Usage: python train/prep.py --data /path/to/guji-data [--out train/out]

Output in --out (the data is private: keep it local, do not commit it):
  tokenizer.bin              GMT1 char-level tokenizer (control + 256 byte + CJK chars)
  train.u16 / val.u16        translation rows of T tokens
  train_qa.u16 / val_qa.u16  QA rows (word gloss, source, author) mixed with translation
  val_pairs.jsonl / val_qa.jsonl  held-out samples for evaluation
Sample format = the engine's --chat_format template, eos = <end_of_turn>:
  <bos><start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n{answer}<end_of_turn>
Validation = 2% of chapters, chosen by a hash of the path relative to webdata.
"""
import argparse, collections, glob, hashlib, json, os, random, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py"))
from common import write_tokenizer  # noqa: E402
from reference_model import TokenizerRef  # noqa: E402

T = 512             # row length (= model max_seq_len)
MAX_CHARS = 8000    # CJK/other non-ASCII chars in the vocab
MAX_ORIG = 120      # max original chars in one sample
CONTROL = ["<pad>", "<bos>", "<end_of_turn>", "<unk>", "<start_of_turn>"]
PAD, BOS, EOT, UNK, SOT = range(5)
TEMPLATES = ["{x}", "翻译：{x}", "把这句古文翻译成白话：{x}", "「{x}」是什么意思？", "{x} 怎么翻译？"]


def seg_text(seg):
    if isinstance(seg, str):
        return seg
    word, _, prefix = seg
    return prefix + ("" if word == "*" else word)


def group(pairs, rng):
    """Merge consecutive (orig, translation) clauses into samples of 1-4 sentences."""
    i = 0
    while i < len(pairs):
        want = rng.randint(1, 4)
        o, t, n = "", "", 0
        while i < len(pairs) and len(o) + len(pairs[i][0]) <= MAX_ORIG:
            o += pairs[i][0]
            t += pairs[i][1]
            i += 1
            if o[-1] in "。！？；”" and (n := n + 1) >= want:
                break
        if not o:  # one clause longer than MAX_ORIG: skip it
            i += 1
            continue
        yield o, t


def chapter(path, book, rng):
    """Return (translation pairs, QA pairs) of one chapter."""
    d = json.load(open(path, encoding="utf-8"))
    notes, title, author = d.get("notes") or [], d["title"].strip(), (d.get("author") or "").strip()
    tr, qa = [], []
    if author:
        qa.append((f"《{title}》的作者是谁？", f"《{title}》的作者是{author}。"))
    for para in d.get("processed") or []:
        pairs = []
        for s in para:
            if not isinstance(s, dict):
                continue
            clause = "".join(seg_text(x) for x in s["segments"]).strip()
            for x in s["segments"]:
                if isinstance(x, list) and x[0] != "*" and 0 <= x[1] < len(notes):
                    gloss = str(notes[x[1]][3]).strip()
                    if gloss and len(clause) <= 60:
                        qa.append((f"「{clause}」中的「{x[0]}」是什么意思？", gloss))
            t = (s.get("translated") or "").strip()
            if clause and t:
                pairs.append((clause, t))
        for o, t in group(pairs, rng):
            tr.append((o, t))
            if 6 <= len(o) <= 40 and rng.random() < 0.3:
                qa.append((f"「{o}」出自哪里？", f"出自《{book}·{title}》。"))
    return tr, qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path of the guji-data clone")
    ap.add_argument("--out", default=os.path.join(ROOT, "train", "out"))
    args = ap.parse_args()
    web = os.path.join(args.data, "webdata")
    os.makedirs(args.out, exist_ok=True)

    rng = random.Random(1234)
    books = [b for b in json.load(open(os.path.join(web, "books_index.json"), encoding="utf-8"))["books"]
             if b["variant"] == "simplified" and int(b["articles"]) > 0]
    train, val, tqa, vqa = [], [], [], []
    for b in books:
        for f in sorted(glob.glob(os.path.join(web, b["file_name"], "a_[0-9]*.json"))):
            rel = os.path.relpath(f, web).replace(os.sep, "/")
            is_val = int(hashlib.md5(rel.encode()).hexdigest(), 16) % 50 == 0
            tr, qa = chapter(f, b["name"], rng)
            (val if is_val else train).extend(tr)
            (vqa if is_val else tqa).extend(qa)
    print(f"books {len(books)}  translation train {len(train)} val {len(val)}  qa train {len(tqa)} val {len(vqa)}")

    # Char vocab from training text (ASCII goes through the byte tokens).
    cnt = collections.Counter()
    for o, t in train:
        cnt.update(o)
        cnt.update(t)
    for q, a in tqa:
        cnt.update(q)
        cnt.update(a)
    for tpl in TEMPLATES + ["user\nmodel\n"]:
        cnt.update(tpl)
    chars = [c for c, _ in cnt.most_common() if ord(c) >= 128][:MAX_CHARS]
    entries = [(p.encode(), 2, 0.0) for p in CONTROL]
    entries += [(bytes([i]), 1, 0.0) for i in range(256)]
    entries += [(c.encode(), 0, 0.0) for c in chars]
    tok_path = os.path.join(args.out, "tokenizer.bin")
    write_tokenizer(tok_path, entries, dict(bos=BOS, eos=EOT, unk=UNK, pad=PAD))
    char2id = {c: i + len(CONTROL) + 256 for i, c in enumerate(chars)}
    print(f"vocab_size {len(entries)}  (model.py CFG must match)")

    def enc(s):  # equals greedy longest match: every piece is one whole char
        ids = []
        for c in s:
            i = char2id.get(c)
            ids.extend([i] if i is not None else [len(CONTROL) + b for b in c.encode()])
        return ids

    def sample(q, a):
        return ([BOS, SOT] + enc("user\n" + q) + [EOT] + enc("\n") + [SOT] + enc("model\n")
                + enc(a) + [EOT])

    def tr_sample(o, t):
        return sample(rng.choice(TEMPLATES).format(x=o), t)

    def pack(samples, name):
        rows, cur = [], []
        for s in samples:
            s = s[:T]
            if len(cur) + len(s) > T:
                rows.append(cur + [PAD] * (T - len(cur)))
                cur = []
            cur += s
        if cur:
            rows.append(cur + [PAD] * (T - len(cur)))
        np.array(rows, np.uint16).tofile(os.path.join(args.out, f"{name}.u16"))
        print(f"{name}: {len(rows)} rows x {T}")

    rng.shuffle(train)
    pack([tr_sample(o, t) for o, t in train], "train")
    pack([tr_sample(o, t) for o, t in val], "val")
    # QA mix: all QA samples plus translation samples (half as many) to keep that skill.
    mix = [sample(q, a) for q, a in tqa] + [tr_sample(o, t) for o, t in rng.sample(train, len(tqa) // 2)]
    rng.shuffle(mix)
    pack(mix, "train_qa")
    rng.shuffle(vqa)
    pack([sample(q, a) for q, a in vqa[:3000]], "val_qa")
    for name, rows in [("val_pairs", [dict(o=o, t=t) for o, t in val]), ("val_qa", [dict(q=q, a=a) for q, a in vqa])]:
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Self-check: fast encoder == the reference greedy longest-match encoder.
    ref = TokenizerRef(tok_path)
    for o, t in rng.sample(train, 2000) + [("a<b>ｇ\x01😀", "x")]:
        assert enc(o + t) == ref.encode(o + t), (o, t)
    print("encoder matches TokenizerRef on 2000 samples")


if __name__ == "__main__":
    main()
