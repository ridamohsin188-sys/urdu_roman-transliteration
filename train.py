# train.py
import torch
import torch.nn as nn
import torch.optim as optim
import pickle
from torch.utils.data import DataLoader, Dataset
from model import Encoder, Decoder, Seq2Seq

# -----------------------
# CONFIG
# -----------------------
DATA_PATH = "data/processed_data.pt"
MODEL_PATH = "seq2seq_model.pt"
ENC_EMB_DIM = 256
DEC_EMB_DIM = 256
HID_DIM = 512
ENC_LAYERS = 2
DEC_LAYERS = 4
DROPOUT = 0.3
BATCH_SIZE = 32
EPOCHS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TEACHER_FORCING_RATIO = 0.5
MAX_LEN = 50  # max target sequence length

# -----------------------
# LOAD DATA
# -----------------------
print("🚀 Loading processed data...")
with open(DATA_PATH, "rb") as f:
    data = pickle.load(f)

train_data = data['train']   # list of (src_seq, tgt_seq)
val_data = data['val']
src_vocab = data['src_vocab']
tgt_vocab = data['tgt_vocab']
PAD_IDX = 0
SOS_IDX = tgt_vocab.get("<sos>", 1)
EOS_IDX = tgt_vocab.get("<eos>", 2)

SRC_VOCAB_SIZE = len(src_vocab) + 1
TGT_VOCAB_SIZE = len(tgt_vocab) + 1

# -----------------------
# DATASET & DATALOADER
# -----------------------
class Seq2SeqDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src, tgt = self.data[idx]
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)

def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_lens = torch.tensor([len(s) for s in src_batch])
    tgt_lens = torch.tensor([len(t) for t in tgt_batch])
    src_pad = nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=PAD_IDX)
    tgt_pad = nn.utils.rnn.pad_sequence(tgt_batch, batch_first=True, padding_value=PAD_IDX)
    return src_pad, tgt_pad, src_lens, tgt_lens

train_loader = DataLoader(Seq2SeqDataset(train_data), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(Seq2SeqDataset(val_data), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# -----------------------
# BUILD MODEL
# -----------------------
print("✅ Building model...")
encoder = Encoder(SRC_VOCAB_SIZE, ENC_EMB_DIM, HID_DIM, ENC_LAYERS, DROPOUT, PAD_IDX)
decoder = Decoder(TGT_VOCAB_SIZE, DEC_EMB_DIM, HID_DIM, DEC_LAYERS, DROPOUT, PAD_IDX)
model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

# -----------------------
# TRAINING LOOP
# -----------------------
print("🏋️ Starting training...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0

    for src, tgt, src_lens, tgt_lens in train_loader:
        src, tgt = src.to(DEVICE), tgt.to(DEVICE)
        optimizer.zero_grad()
        output = model(src, src_lens, tgt, teacher_forcing_ratio=TEACHER_FORCING_RATIO, max_len=MAX_LEN, sos_idx=SOS_IDX)
        # output: [batch, tgt_len, vocab]
        output_dim = output.shape[-1]
        loss = criterion(output.view(-1, output_dim), tgt.view(-1))
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    avg_train_loss = epoch_loss / len(train_loader)
    print(f"Epoch {epoch}/{EPOCHS} - Training Loss: {avg_train_loss:.4f}")

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for src, tgt, src_lens, tgt_lens in val_loader:
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            output = model(src, src_lens, tgt, teacher_forcing_ratio=0.0, max_len=MAX_LEN, sos_idx=SOS_IDX)
            output_dim = output.shape[-1]
            loss = criterion(output.view(-1, output_dim), tgt.view(-1))
            val_loss += loss.item()
    avg_val_loss = val_loss / len(val_loader)
    print(f"Epoch {epoch}/{EPOCHS} - Validation Loss: {avg_val_loss:.4f}")

# -----------------------
# SAVE MODEL
# -----------------------
torch.save(model.state_dict(), MODEL_PATH)
print(f"✅ Model saved to {MODEL_PATH}")
