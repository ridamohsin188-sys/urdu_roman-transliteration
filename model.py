# model.py
import torch
import torch.nn as nn
import random

# ---------------- Encoder ----------------
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, enc_hid, enc_layers=2, dropout=0.1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim, padding_idx=pad_idx)
        self.rnn = nn.LSTM(
            emb_dim,
            enc_hid,
            num_layers=enc_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if enc_layers > 1 else 0.0
        )
        self.enc_layers = enc_layers
        self.enc_hid = enc_hid

    def forward(self, src, src_len):
        embedded = self.embedding(src)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, src_len.cpu(), batch_first=True, enforce_sorted=False)
        packed_outputs, (h_n, c_n) = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        return outputs, (h_n, c_n)

# ---------------- Decoder ----------------
class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, dec_hid, dec_layers=4, dropout=0.1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim, padding_idx=pad_idx)
        self.rnn = nn.LSTM(
            emb_dim,
            dec_hid,
            num_layers=dec_layers,
            batch_first=True,
            dropout=dropout if dec_layers > 1 else 0.0
        )
        self.fc_out = nn.Linear(dec_hid, output_dim)
        self.dec_layers = dec_layers
        self.dec_hid = dec_hid

    def forward_step(self, input_token, hidden, cell):
        emb = self.embedding(input_token).unsqueeze(1)
        output, (hidden, cell) = self.rnn(emb, (hidden, cell))
        pred = self.fc_out(output.squeeze(1))
        return pred, hidden, cell

# ---------------- Seq2Seq ----------------
class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.enc_hid = encoder.enc_hid
        self.enc_layers = encoder.enc_layers
        self.h_proj = nn.Linear(self.enc_hid * 2, decoder.dec_hid)
        self.c_proj = nn.Linear(self.enc_hid * 2, decoder.dec_hid)

    def init_decoder_state(self, h_n, c_n):
        batch = h_n.size(1)
        enc_layers = self.enc_layers
        dec_layers = self.decoder.dec_layers
        enc_hid = self.enc_hid
        h_n = h_n.view(enc_layers, 2, batch, enc_hid)
        c_n = c_n.view(enc_layers, 2, batch, enc_hid)
        hidden_list, cell_list = [], []
        use_layers = min(enc_layers, dec_layers)
        for i in range(use_layers):
            fh, bh = h_n[i, 0], h_n[i, 1]
            combined = torch.cat([fh, bh], dim=1)
            hidden_list.append(torch.tanh(self.h_proj(combined)).unsqueeze(0))
            fc, bc = c_n[i, 0], c_n[i, 1]
            combc = torch.cat([fc, bc], dim=1)
            cell_list.append(torch.tanh(self.c_proj(combc)).unsqueeze(0))
        if dec_layers > use_layers:
            zeros_h = torch.zeros(dec_layers - use_layers, batch, self.decoder.dec_hid, device=h_n.device)
            zeros_c = torch.zeros(dec_layers - use_layers, batch, self.decoder.dec_hid, device=h_n.device)
            hidden = torch.cat(hidden_list + [zeros_h], dim=0) if hidden_list else zeros_h
            cell = torch.cat(cell_list + [zeros_c], dim=0) if cell_list else zeros_c
        else:
            hidden = torch.cat(hidden_list, dim=0)
            cell = torch.cat(cell_list, dim=0)
        return hidden, cell

    def forward(self, src, src_len, tgt=None, teacher_forcing_ratio=0.5, max_len=100, sos_idx=1):
        batch_size = src.size(0)
        encoder_outputs, (h_n, c_n) = self.encoder(src, src_len)
        dec_hidden, dec_cell = self.init_decoder_state(h_n, c_n)
        input_tok = torch.LongTensor([sos_idx] * batch_size).to(self.device)
        if tgt is not None:
            tgt_len = tgt.size(1)
            outputs = torch.zeros(batch_size, tgt_len, self.decoder.fc_out.out_features).to(self.device)
            for t in range(tgt_len):
                pred, dec_hidden, dec_cell = self.decoder.forward_step(input_tok, dec_hidden, dec_cell)
                outputs[:, t, :] = pred
                use_tf = random.random() < teacher_forcing_ratio
                input_tok = tgt[:, t] if use_tf and t < tgt_len else pred.argmax(dim=1)
            return outputs
        else:
            outputs = []
            for _ in range(max_len):
                pred, dec_hidden, dec_cell = self.decoder.forward_step(input_tok, dec_hidden, dec_cell)
                outputs.append(pred.unsqueeze(1))
                input_tok = pred.argmax(dim=1)
            return torch.cat(outputs, dim=1)

    def generate(self, src, src_len, sos_idx=1, eos_idx=2, max_len=100):
        self.eval()
        with torch.no_grad():
            out_logits = self.forward(src, src_len, tgt=None, teacher_forcing_ratio=0.0, max_len=max_len, sos_idx=sos_idx)
            preds = out_logits.argmax(dim=-1).cpu().tolist()
        results = []
        for seq in preds:
            seq_out = []
            for idx in seq:
                if idx == eos_idx:
                    break
                seq_out.append(idx)
            results.append(seq_out)
        return results
