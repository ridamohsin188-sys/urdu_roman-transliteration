import torch
import torch.nn as nn
import pickle
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "seq2seq_model.pt"
DATA_PATH = "data/processed_data.pt"
INPUT_FILE = "urdu_roman_pair.py"  # your input file containing Roman sentences
OUTPUT_FILE = "predictions.csv"
MAX_LEN = 50

# -----------------------------
# LOAD DATA
# -----------------------------
with open(DATA_PATH, "rb") as f:
    data = pickle.load(f)

src_vocab = data['src_vocab']
tgt_vocab = data['tgt_vocab']
src_inv_vocab = {idx: tok for tok, idx in src_vocab.items()}
tgt_inv_vocab = {idx: tok for tok, idx in tgt_vocab.items()}

SRC_VOCAB_SIZE = len(src_vocab)
TGT_VOCAB_SIZE = len(tgt_vocab)

# -----------------------------
# MODEL CLASSES
# -----------------------------
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, enc_hid, enc_layers=1, dropout=0.5, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim, padding_idx=pad_idx)
        self.rnn = nn.LSTM(
            emb_dim, enc_hid, num_layers=enc_layers, batch_first=True,
            dropout=dropout if enc_layers>1 else 0.0
        )

    def forward(self, src, src_len):
        embedded = self.embedding(src)
        if src_len is not None:
            packed = nn.utils.rnn.pack_padded_sequence(embedded, src_len.cpu(), batch_first=True, enforce_sorted=False)
            packed_outputs, (hidden, cell) =_
