# Train a small model on guji-data

These scripts train a small model on the guji-data corpus. The model has the same
architecture as the engine. The scripts then export it as GMW1/GMT1 files for `build/gemma`.
The training device is CUDA, Apple MPS or CPU. The scripts select the device automatically.

**The guji-data text is copyrighted and private.** All output goes to `train/out/`.
Git ignores this folder. Do not commit, upload or share it.

## Setup

```
git clone git@github.com:hashibit/cpp20gemma.git
git clone git@github.com:hashibit/guji-data.git
cd cpp20gemma
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install numpy torch     # for CUDA, use the install command from pytorch.org
```

## Run

```
python train/prep.py --data ../guji-data             # about 10 s: tokenizer + packed data
python train/train.py --minutes 55                   # translation model, from scratch
python train/export.py                               # -> train/out/weights.bin
python train/train.py --minutes 45 --task qa --init train/out/ckpt.pt   # QA fine-tune
python train/export.py --task qa                     # -> train/out/weights_qa.bin
```

Options for `train.py`:
- `--batch N`: the batch size (default 32). On a 16 GB GPU you can use 64 or more.
- `--compile`: use `torch.compile`. This works best with CUDA on Linux.

The model size is in `CFG` in `train/model.py`. `vocab_size` must equal the value that `prep.py` prints.

## Use the model

```
make
build/gemma --weights_path train/out/weights_qa.bin --tok_path train/out/tokenizer.bin \
  --prompt "「温故而知新，可以为师矣。」中的「故」是什么意思？" --chat_format 1 --terminate_on_eos 1
```

`--chat_format` and `--terminate_on_eos` need the value `1`.

Supported prompt forms:
- A classical sentence, or `翻译：…`: translate it into the vernacular.
- `「句子」中的「词」是什么意思？`: give the gloss of the word.
- `「句子」出自哪里？`: give the book and the chapter.
- `《篇名》的作者是谁？`: give the author.

Result of a 24M model on an M4 Pro (55 + 45 min):
- Validation loss: 2.27 for translation and 1.88 for QA.
- INT8 adds less than 0.005 to the loss.
- The translations are readable but often contain errors.
- The source questions often give the correct book, but rarely the correct chapter.
- The model invents answers to questions outside these forms.
