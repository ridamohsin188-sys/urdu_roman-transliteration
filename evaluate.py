import torch
import torch.nn as nn
import pickle
import pandas as pd
import urdu_roman_pair  # your input sentences file

# -----------------------------
# CONFIG
# -----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "seq2seq_model.pt"
DATA_PATH = "data/processed_data.pt"
OUTPUT_CSV = "predictions.csv"  # CSV with Roman and predicted Urdu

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
            emb_dim, enc_hid, num_layers=enc_layers, batch_first=True, dropout=dropout if enc_layers>1 else 0.0
        )
        self.enc_layers = enc_layers
        self.enc_hid = enc_hid

    def forward(self, src, src_len=None):
        embedded = self.embedding(src)
        if src_len is not None:
            packed = nn.utils.rnn.pack_padded_sequence(embedded, src_len.cpu(), batch_first=True, enforce_sorted=False)
            packed_outputs, (hidden, cell) = self.rnn(packed)
            outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        else:
            outputs, (hidden, cell) = self.rnn(embedded)
        return outputs, (hidden, cell)

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, dec_hid, dec_layers=1, dropout=0.1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim, padding_idx=pad_idx)
        self.rnn = nn.LSTM(
            emb_dim, dec_hid, num_layers=dec_layers, batch_first=True,
            dropout=dropout if dec_layers>1 else 0.0
        )
        self.fc_out = nn.Linear(dec_hid, output_dim)
        self.dec_layers = dec_layers
        self.dec_hid = dec_hid

    def forward(self, input_tok, hidden, cell):
        embedded = self.embedding(input_tok).unsqueeze(1)
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        prediction = self.fc_out(output.squeeze(1))
        return prediction, hidden, cell

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.0):
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        src_len = torch.tensor([src.shape[1]]*batch_size).to(self.device)
        encoder_outputs, (hidden, cell) = self.encoder(src, src_len)

        input_tok = trg[:,0]
        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(input_tok, hidden, cell)
            outputs[:, t] = output
            teacher_force = False
            input_tok = trg[:, t] if teacher_force else output.argmax(1)
        return outputs

# -----------------------------
# INSTANTIATE MODEL
# -----------------------------
EMB_DIM = 256
HID_DIM = 512
NUM_LAYERS = 2
DROPOUT = 0.5
PAD_IDX = 0

encoder = Encoder(SRC_VOCAB_SIZE, EMB_DIM, HID_DIM, enc_layers=NUM_LAYERS, dropout=DROPOUT)
decoder = Decoder(TGT_VOCAB_SIZE, EMB_DIM, HID_DIM, dec_layers=NUM_LAYERS, dropout=DROPOUT)
model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

# -----------------------------
# LOAD MODEL
# -----------------------------
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
new_state_dict = {}
for k, v in state_dict.items():
    if k in model.state_dict() and model.state_dict()[k].shape == v.shape:
        new_state_dict[k] = v
model.load_state_dict(new_state_dict, strict=False)
model.eval()

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def encode_sentence(sentence):
    indices = [src_vocab.get(tok, src_vocab.get('<unk>', 0)) for tok in sentence.strip().split()]
    if len(indices) == 0:
        indices = [src_vocab.get('<unk>', 0)]
    return torch.tensor([indices], dtype=torch.long, device=DEVICE)

def decode_output(output_tensor):
    tokens = []
    for idx in output_tensor:
        tok = tgt_inv_vocab.get(idx.item(), '<unk>')
        if tok == '<eos>':
            break
        tokens.append(tok)
    return ' '.join(tokens)

# -----------------------------
# EVALUATION TO CSV
# -----------------------------
def evaluate_to_csv(input_sentences, output_csv):
    roman_list = []
    predicted_urdu_list = []

    for roman_sentence in input_sentences:
        src_tensor = encode_sentence(roman_sentence)
        trg_tensor = torch.zeros((1, 50), dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            output = model(src_tensor, trg_tensor, teacher_forcing_ratio=0)
        pred_indices = output.argmax(2).squeeze(0)
        transliteration = decode_output(pred_indices)

        roman_list.append(roman_sentence)
        predicted_urdu_list.append(transliteration)

    df = pd.DataFrame({
        "Roman": roman_list,
        "Predicted_Urdu": predicted_urdu_list
    })
    df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"✅ Evaluation completed. CSV saved at '{output_csv}'.")

# -----------------------------
# RUN EVALUATION
# -----------------------------
# urdu_roman_pair.py should have: roman_sentences = ["tum mere", "hain hum", ...]
evaluate_to_csv(urdu_roman_pair.roman_sentences, OUTPUT_CSV)
