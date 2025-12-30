import json
from pathlib import Path
import sentencepiece as spm
import os

paths = [
    "data/datasets/librispeech/train-clean-100_index.json",
    "data/datasets/librispeech/train-clean-360_index.json",
    "data/datasets/librispeech/train-other-500_index.json"
]

output_text_file = "librispeech_all.txt"

print("Getting texts")
with open(output_text_file, "w", encoding="utf-8") as out_f:
    for path in paths:
        if not Path(path).exists():
            print(f"File {path} not found, skip")
            continue
            
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for entry in data:
                text = entry["text"].strip().lower()
                out_f.write(text + "\n")

print(f"Got texts {output_text_file}")

vocab_size = 5000
os.makedirs("saved", exist_ok=True)
print(f"Training SentencePiece (vocab={vocab_size})...")
spm.SentencePieceTrainer.train(
    input=output_text_file,
    model_prefix="saved/bpe",
    vocab_size=vocab_size,
    model_type="unigram",
    character_coverage=1.0,
    num_threads=8,
    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3
)

print("Done")

sp = spm.SentencePieceProcessor()
sp.load("saved/bpe.model")
print(f"Example encode: {sp.encode('automatic speech recognition', out_type=str)}")