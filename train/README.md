# Train a small model on guji-data

These scripts train a small model on the guji-data corpus. The model has the same
architecture as the engine. The scripts export it as GMW1/GMT1 files for `build/gemma`.
The model translates classical Chinese into the vernacular. It also answers four fixed
question forms.

**The guji-data text is copyrighted and private.** All output goes to `train/out/`.
Git ignores this folder. Do not commit, upload or share it. Train only on your own
machine. Do not use a rented cloud GPU or a public file share.

## Files

| File | Purpose |
|---|---|
| `prep.py` | Reads guji-data. Writes the tokenizer and the packed training data. |
| `model.py` | PyTorch model. It has the same math as the engine. `CFG` sets the model size. |
| `train.py` | Trains for a fixed time. Selects CUDA, then MPS, then CPU. |
| `export.py` | Writes GMW1 weights. Measures the INT8 loss on the validation rows. |
| `eval.py` | Asks `build/gemma` 40 questions of each kind and counts the correct answers. |

## Setup

Clone the two repositories side by side:

```
git clone git@github.com:hashibit/cpp20gemma.git
git clone git@github.com:hashibit/guji-data.git
cd cpp20gemma
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install numpy torch
```

For an NVIDIA GPU, install the CUDA build of torch. Get the install command from
pytorch.org. To check the device, run this command:

```
python -c "import torch; print(torch.cuda.is_available())"
```

## Run

```
python train/prep.py --data ../guji-data                # about 10 s
python train/train.py --minutes 55                      # translation model, from scratch
python train/export.py                                  # -> train/out/weights.bin
python train/train.py --minutes 45 --task qa --init train/out/ckpt.pt   # QA fine-tune
python train/export.py --task qa                        # -> train/out/weights_qa.bin
make && python train/eval.py --data ../guji-data --weights train/out/weights_qa.bin
```

`train.py` prints the device on the first line. Make sure it shows `cuda` on a GPU machine.

Options for `train.py`:
- `--minutes N`: the time budget. The learning rate follows a cosine curve over this time.
- `--size 24m|70m`: the model size from `CONFIGS` in `model.py` (default 24m). Other sizes add
  a suffix to the file names, for example `ckpt_70m.pt` and `weights_70m_qa.bin`.
  Give the same `--size` to `export.py`.
- `--batch N`: the batch size (default 32).
- `--compile`: use `torch.compile`. This works best with CUDA on Linux.
- `--task qa --init <ckpt>`: fine-tune on the QA data, from a checkpoint.

`train.py` measures the validation loss every 500 steps. It saves the checkpoint only when
the loss is lower than before. Thus the kept checkpoint is the best one, also after overfitting.

## Training on an RTX 4080 Super (16 GB)

- Speed: expect 5 to 10 times the speed of an M4 Pro GPU.
- Batch: use `--batch 64` or more.
- Precision: the scripts use bf16 autocast. Ada GPUs support bf16.
- Model size: 16 GB is enough for a model of 100M to 200M parameters. Start with `--size 70m`.
  To add a size, add an entry to `CONFIGS` in `model.py`: `n_layers`, `dim`, `n_heads`,
  `n_kv_heads`, `mlp_dim`. A size other than 24m uses the peak LR 8e-4.
  `head_dim` must equal `dim / n_heads`. `vocab_size` must equal the value that `prep.py` prints.
  A checkpoint of one size cannot be the `--init` of another size.
- Data: the corpus has about 34M tokens. A larger model learns more only with more epochs.
- Status: the CUDA path has not run on real hardware yet. It uses the same code as the MPS path.

On Windows, the Python scripts run directly. To build the C++ engine, use WSL, because it
uses a Makefile. You can also copy `train/out/weights*.bin` and `tokenizer.bin` to a Mac
and run them there.

## Use the model

```
make
build/gemma --weights_path train/out/weights_qa.bin --tok_path train/out/tokenizer.bin \
  --prompt "「温故而知新，可以为师矣。」中的「故」是什么意思？" --chat_format 1 --terminate_on_eos 1
```

`--chat_format` and `--terminate_on_eos` need the value `1`. Without the value, the
next flag becomes the value, and both options stay off.

Supported prompt forms:

| Prompt | Answer |
|---|---|
| A classical sentence, or `翻译：…` | The vernacular translation |
| `「句子」中的「词」是什么意思？` | The gloss of the word |
| `「句子」出自哪里？` | `出自《书名·篇名》。` |
| `《篇名》的作者是谁？` | The author (only about 30% of chapters have an author) |

## Data

- Source: all simplified-Chinese books in `webdata/books_index.json` (65 books).
  The scripts skip the traditional-Chinese folders (`*_t`).
- Translation samples: 1 to 4 consecutive sentences, up to 120 original characters.
  They use five prompt templates.
- QA samples:
  - Word gloss: from `notes`, through the note index in `processed` segments.
  - Source: 30% of the short samples.
  - Author: from the `author` field.
- The QA set also contains translation samples. Their number is half the number of QA
  samples, so the model keeps the translation skill.
- Validation: 2% of chapters, chosen by an MD5 hash of the path relative to `webdata`.
  The split is the same on all machines.
- Tokenizer: the 8000 most frequent non-ASCII characters, 256 byte tokens, and 5 control tokens.
  It covers 99.986% of the characters. Other characters use the byte tokens.
- Sample format: the engine's `--chat_format` template. `<end_of_turn>` is the EOS token.

## Results (M4 Pro GPU)

| Model | Run | Time | Validation loss | INT8 loss increase |
|---|---|---|---|---|
| 24M | Translation | 55 min, 3103 steps, 1.2 epochs | 2.27 | +0.004 |
| 24M | QA fine-tune | 45 min, 2333 steps | 1.88 | +0.004 |
| 70M | Translation | 270 min, 8770 steps, 3.5 epochs | 2.14 | +0.003 |
| 70M | QA fine-tune | 150 min, 4939 steps, 6.4 epochs | 2.24 (best 1.82 at step 2000) | +0.004 |
| 70M | QA fine-tune | 45 min, 889 steps, 1.15 epochs | 1.74 | +0.002 |

The 70M QA loss rose after about 2.5 epochs: the model overfits. The validation split of the
70M runs is a little different from the 24M runs, so compare the losses only approximately.

The C++ greedy output is identical to the PyTorch output with the same INT8 weights (5 of 5 prompts).

QA accuracy (40 questions per cell, greedy, `eval.py`):

| Question | 24M | 70M, 6.4 epochs | 70M, 1.15 epochs |
|---|---|---|---|
| Held-out chapters: correct book | 23 | 25 | 21 |
| Trained chapters: correct book | 27 | 21 | 22 |
| Trained chapters: correct book and chapter | 14 | 8 | 2 |
| Held-out chapters: correct book and chapter | 0 | 0 | 0 |
| Word gloss: exact match (both chapter sets) | 2 | 3 | 3 |

- With 40 questions, a difference of 3 or 4 can be noise.
- The model must see a chapter name many times to remember it. Thus the run with the
  fewest epochs is the worst at "book and chapter".
- The validation loss measures the held-out chapters only. It does not measure memory of the
  trained chapters.
- The 70M model translates better than the 24M model. QA is not reliable with any of the three models.

The exact-match rate for glosses is low partly because the reference notes often explain
more words than the question asks about.

## Known limits

- The translations are readable but often have errors. Example: "天下兴亡，匹夫有责" →
  "天下人民都兴亡，一般人有责备".
- The model invents sources and authors. Example: it gives 《庄子·天地》 as the source of "学而时习之".
- For questions outside the four forms, the model rewrites the question or invents an answer.
- A larger model or more training helps, but memory stays unreliable. For reliable answers, use
  retrieval: find the text, the notes and the translation in guji-data, then give them to the model.
