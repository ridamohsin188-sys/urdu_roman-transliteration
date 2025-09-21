# preprocess_tokenize.py
import os
import pickle
from sklearn.model_selection import train_test_split

# ✅ Paths
input_file = r"C:\NLP-PROJ1(MSDS-25F-8008)\urdu_roman_pairs_updated.txt"
output_file = r"C:\Users\ridam\PycharmProjects\PythonProject1\data\processed_data.pkl"

if not os.path.exists(input_file):
    print(f"❌ Input file not found: {input_file}")
    exit()

# =========================
# 1️⃣ Read and split dataset
# =========================
src_sentences = []  # Roman
tgt_sentences = []  # Urdu

with open(input_file, "r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split("||")
        if len(parts) != 2:
            print(f"⚠️ Skipping malformed line {line_no}: {line}")
            continue
        urdu, roman = parts
        src_sentences.append(list(roman.strip()))  # split into characters
        tgt_sentences.append(list(urdu.strip()))

print(f"✅ Total samples: {len(src_sentences)}")

# =========================
# 2️⃣ Build char vocabularies
# =========================
src_chars = set(char for sent in src_sentences for char in sent)
tgt_chars = set(char for sent in tgt_sentences for char in sent)

src_vocab = {char: i+1 for i, char in enumerate(sorted(src_chars))}
tgt_vocab = {char: i+1 for i, char in enumerate(sorted(tgt_chars))}

# Add special tokens
src_vocab["<sos>"] = len(src_vocab) + 1
src_vocab["<eos>"] = len(src_vocab) + 1
tgt_vocab["<sos>"] = len(tgt_vocab) + 1
tgt_vocab["<eos>"] = len(tgt_vocab) + 1

print(f"✅ Src vocab size: {len(src_vocab)}, Tgt vocab size: {len(tgt_vocab)}")

# =========================
# 3️⃣ Encode sentences
# =========================
def encode_sentence(sentence, vocab):
    return [vocab.get(char, 0) for char in sentence]

encoded_data = [
    (encode_sentence(src, src_vocab), encode_sentence(tgt, tgt_vocab))
    for src, tgt in zip(src_sentences, tgt_sentences)
]

# =========================
# 4️⃣ Split train/val
# =========================
train_data, val_data = train_test_split(encoded_data, test_size=0.1, random_state=42)
print(f"✅ Training samples: {len(train_data)}, Validation samples: {len(val_data)}")

# =========================
# 5️⃣ Save processed data
# =========================
os.makedirs(os.path.dirname(output_file), exist_ok=True)
with open(output_file, "wb") as f:
    pickle.dump({
        "train": train_data,
        "val": val_data,
        "src_vocab": src_vocab,
        "tgt_vocab": tgt_vocab
    }, f)

print(f"✅ Preprocessing done! Saved to: {output_file}")
