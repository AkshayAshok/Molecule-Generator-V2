import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch.nn.functional as F
import numpy as np

# ================================================================
# CONFIG (ADJUSTED FOR BETTER TRAINING)
# ================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")

protein_path = "C:\\Users\\vinee\\OneDrive\\Desktop\\Mini project\\train_protein_embeddings.json"
latent_path  = "C:\\Users\\vinee\\OneDrive\\Desktop\\Mini project\\latent_vectors.json"
smiles_path  = "C:\\Users\\vinee\\OneDrive\\Desktop\\Mini project\\ligand_smiles.json"

EMB_PROT_DIM = 64
EMB_LAT_DIM  = 128
EMB_TOTAL_DIM = EMB_PROT_DIM + EMB_LAT_DIM

MAX_LEN = 100           # Reduced to minimize padding
BATCH_SIZE = 32         # Increased batch size
EPOCHS = 50
LR = 3e-4               # Lower learning rate for stability
D_MODEL = 256           # Reduced model size for faster convergence
FF_DIM = 512            # Reduced FFN size
NHEAD = 8
N_LAYERS = 3            # Fewer layers initially

# ================================================================
# LOAD & MERGE DATA
# ================================================================
def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

print("Loading data...")
proteins = load_json(protein_path)
latents  = load_json(latent_path)
smileses = load_json(smiles_path)

protein_map = {(p["uniprot"], p["pdb"]): p["embedding"] for p in proteins}
latent_map  = {(l["uniprot"], l["pdb"]): l["z"][0] for l in latents}

merged = []
for s in smileses:
    key = (s["uniprot"], s["pdb"])
    if key in protein_map and key in latent_map:
        smi = s.get("smiles", "")
        if not smi or len(smi) < 3:  # Filter very short SMILES
            continue
        if len(smi) > (MAX_LEN - 2):
            smi = smi[: (MAX_LEN - 2)]
        merged.append({
            "uniprot": s["uniprot"],
            "pdb": s["pdb"],
            "smiles": smi,
            "protein": protein_map[key],
            "latent": latent_map[key]
        })

print(f"✅ Prepared {len(merged)} merged entries.")
if len(merged) == 0:
    raise RuntimeError("No merged entries found — check your JSONs and keys.")

# ================================================================
# TOKENIZER
# ================================================================
class SimpleTokenizer:
    def __init__(self, smiles_list):
        chars = sorted(list(set("".join(smiles_list))))
        self.char2idx = {c: i+4 for i, c in enumerate(chars)}
        self.char2idx.update({"<pad>":0, "<start>":1, "<end>":2, "<unk>":3})
        self.idx2char = {i: c for c, i in self.char2idx.items()}

    def encode(self, text, max_len=MAX_LEN):
        seq = [self.char2idx["<start>"]] + \
              [self.char2idx.get(c, 3) for c in text] + \
              [self.char2idx["<end>"]]
        seq = seq[:max_len]
        if len(seq) < max_len:
            seq = seq + [self.char2idx["<pad>"]] * (max_len - len(seq))
        return seq

    def decode(self, seq):
        chars = [self.idx2char.get(i, "") for i in seq if i > 3]
        return "".join(chars)

tokenizer = SimpleTokenizer([s["smiles"] for s in merged])
VOCAB_SIZE = max(tokenizer.char2idx.values()) + 1
PAD_IDX = tokenizer.char2idx["<pad>"]
print(f"🔠 Vocab size: {VOCAB_SIZE} | PAD_IDX: {PAD_IDX}")

# ================================================================
# DATASET
# ================================================================
class LigandDataset(torch.utils.data.Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        smi = torch.tensor(self.tokenizer.encode(item["smiles"]), dtype=torch.long)
        prot = torch.tensor(item["protein"], dtype=torch.float)
        lat  = torch.tensor(item["latent"], dtype=torch.float)
        return smi, prot, lat

dataset = LigandDataset(merged, tokenizer)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

# ================================================================
# MODEL
# ================================================================
class TransformerDecoderModel(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, nhead=8, nlayers=3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        
        # Sinusoidal positional encoding (more stable than learned)
        self.register_buffer('pos_enc', self._get_sinusoidal_encoding(MAX_LEN, emb_dim))

        layer = nn.TransformerDecoderLayer(
            d_model=emb_dim, 
            nhead=nhead, 
            dim_feedforward=hidden_dim,
            dropout=0.15,  # Slightly higher dropout
            activation="relu",  # Changed from gelu
            batch_first=False
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=nlayers)
        self.fc_out = nn.Linear(emb_dim, vocab_size)

        # Conditioning projection
        self.cond_proj = nn.Sequential(
            nn.Linear(EMB_TOTAL_DIM, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.Dropout(0.1)
        )
        
    def _get_sinusoidal_encoding(self, seq_len, d_model):
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, seq_len, d_model)

    def forward(self, smiles_in, protein_emb, latent_z):
        B, T = smiles_in.size()
        
        # Condition encoding
        cond = torch.cat([protein_emb, latent_z], dim=1)
        cond_proj = self.cond_proj(cond).unsqueeze(0)  # (1, B, emb_dim)

        # Target embedding with positional encoding
        tgt = self.emb(smiles_in) + self.pos_enc[:, :T, :].to(smiles_in.device)
        tgt = tgt.transpose(0, 1)  # (T, B, emb_dim)

        # Causal mask
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(T).to(smiles_in.device)
        
        # Padding mask
        tgt_key_padding_mask = (smiles_in == PAD_IDX)

        # Decode
        out = self.decoder(
            tgt, 
            cond_proj, 
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        out = self.fc_out(out)
        return out.transpose(0, 1)  # (B, T, vocab_size)

# ================================================================
# ACCURACY HELPER (FIXED)
# ================================================================
def calculate_accuracy(logits, targets, pad_idx):
    """Calculate both token and sequence accuracy, ignoring padding tokens."""
    with torch.no_grad():
        predictions = logits.argmax(dim=-1)
        mask = targets != pad_idx
        
        # Avoid division by zero
        if mask.sum() == 0:
            return 0.0, 0.0
        
        # Token accuracy
        correct_tokens = (predictions == targets) & mask
        token_acc = correct_tokens.sum().float() / mask.sum().float()
        
        # Sequence accuracy - only check non-padded positions
        batch_size = targets.size(0)
        seq_correct = []
        for i in range(batch_size):
            seq_mask = mask[i]
            if seq_mask.sum() > 0:
                seq_correct.append(torch.all(correct_tokens[i][seq_mask]).item())
        
        seq_acc = sum(seq_correct) / len(seq_correct) if seq_correct else 0.0
        
    return token_acc.item(), seq_acc

# ================================================================
# TRAINING
# ================================================================
model = TransformerDecoderModel(VOCAB_SIZE, D_MODEL, FF_DIM, NHEAD, N_LAYERS).to(device)

# Better initialization
def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight, gain=0.5)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0, std=0.02)

model.apply(_init_weights)

# Weight tying
model.fc_out.weight = model.emb.weight

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5, betas=(0.9, 0.98))
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.0)  # No label smoothing initially

# Warmup + Cosine schedule
from torch.optim.lr_scheduler import LambdaLR

def lr_lambda(current_step):
    warmup_steps = len(loader) * 3  # 3 epochs warmup
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, len(loader) * EPOCHS - warmup_steps))
    return max(0.1, 0.5 * (1.0 + np.cos(np.pi * progress)))

scheduler = LambdaLR(optimizer, lr_lambda)

print(f"🧠 Model Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

sample_smi, sample_prot, sample_lat = dataset[0]
print("Sample SMILES tokenized (first 16):", sample_smi[:16].tolist())
print("Sample decoded:", tokenizer.decode(sample_smi.tolist()))

global_step = 0
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    total_tokens = 0
    epoch_token_acc = 0.0
    epoch_seq_acc = 0.0
    num_batches = 0
    
    for batch_idx, (smiles, prot, lat) in enumerate(tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")):
        smiles, prot, lat = smiles.to(device), prot.to(device), lat.to(device)
        
        optimizer.zero_grad()

        logits = model(smiles[:, :-1], prot, lat)
        targets = smiles[:, 1:]

        B, Tm1, V = logits.shape
        logits_flat = logits.reshape(-1, V)
        targets_flat = targets.reshape(-1)

        loss = criterion(logits_flat, targets_flat)

        if torch.isnan(loss) or torch.isinf(loss):
            print("⚠️ Numerical issue: skipping batch")
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        scheduler.step()

        # Track metrics
        mask = targets_flat != PAD_IDX
        nonpad = mask.sum().item()
        if nonpad > 0:
            total_loss += loss.item() * nonpad
            total_tokens += nonpad
        
        # Calculate accuracies
        token_acc, seq_acc = calculate_accuracy(logits, targets, PAD_IDX)
        epoch_token_acc += token_acc
        epoch_seq_acc += seq_acc
        num_batches += 1
        global_step += 1

        if epoch == 0 and batch_idx == 0:
            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                print("\n🔍 First batch examples:")
                print("Target    :", tokenizer.decode(targets[0].cpu().tolist()))
                print("Predicted :", tokenizer.decode(preds[0].cpu().tolist()))
                print(f"Batch Token Acc: {token_acc:.4f}")
                print(f"Batch Seq Acc  : {seq_acc:.4f}\n")

    # Calculate epoch metrics
    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
    avg_token_acc = epoch_token_acc / num_batches if num_batches > 0 else 0.0
    avg_seq_acc = epoch_seq_acc / num_batches if num_batches > 0 else 0.0
    
    print(f"\n📊 Epoch {epoch+1}/{EPOCHS}")
    print(f"    Loss: {avg_loss:.4f}")
    print(f"    Token Accuracy: {avg_token_acc*100:.2f}%")
    print(f"    Sequence Accuracy: {avg_seq_acc*100:.2f}%")
    print(f"    Learning Rate: {optimizer.param_groups[0]['lr']:.2e}\n")

    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, f"checkpoint_epoch_{epoch+1}.pth")

# Final evaluation
print("\n" + "="*50)
print("FINAL EVALUATION")
print("="*50)
model.eval()
final_token_acc = 0.0
final_seq_acc = 0.0
num_eval_batches = 0

with torch.no_grad():
    for smiles, prot, lat in tqdm(loader, desc="Evaluating"):
        smiles, prot, lat = smiles.to(device), prot.to(device), lat.to(device)
        logits = model(smiles[:, :-1], prot, lat)
        targets = smiles[:, 1:]
        
        token_acc, seq_acc = calculate_accuracy(logits, targets, PAD_IDX)
        final_token_acc += token_acc
        final_seq_acc += seq_acc
        num_eval_batches += 1

final_token_acc /= num_eval_batches
final_seq_acc /= num_eval_batches

print("\n✅ FINAL MODEL PERFORMANCE")
print(f"Token Accuracy: {final_token_acc*100:.2f}%")
print(f"Sequence Accuracy: {final_seq_acc*100:.2f}%")

torch.save({
    'model_state_dict': model.state_dict(),
    'token_accuracy': final_token_acc,
    'sequence_accuracy': final_seq_acc,
    'vocab_size': VOCAB_SIZE,
    'tokenizer': tokenizer,
}, "transformer_decoder_final.pth")

print("\n✅ Training finished successfully!")


