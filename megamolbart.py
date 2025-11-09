# ==============================================================
# ✔️ CONDITION C (Best): Protein + Latent fusion + Contrastive loss
#    Model: BART (seq2seq), inject fused condition into encoder inputs,
#    add InfoNCE loss between decoder pooled state & latent z.
# ==============================================================

import os, json, math, random, numpy as np, torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers.optimization import get_cosine_schedule_with_warmup

# -----------------------------
# CONFIG
# -----------------------------
PROT_JSON   = "train_protein_embeddings.json"
LATENT_JSON = "latent_vectors.json"
SMILES_JSON = "ligand_smiles_cleaned.json"   # cleaned is OK too

OUTPUT_DIR  = "finetuned_condC"
BASE_MODEL  = "facebook/bart-base"          # use this; MegaMolBART works similarly but heavier

# dims
EMB_PROT_DIM = 64
EMB_LAT_DIM  = 128
D_MODEL      = 768     # bart-base hidden size
PROJ_OUT_DIM = 128     # contrastive proj dim

# train
EPOCHS       = 10
BATCH_SIZE   = 8
LR           = 3e-4
WEIGHT_DECAY = 1e-6
WARMUP_STEPS = 1000
GRAD_CLIP    = 1.0
MAX_ENC_LEN  = 16
MAX_DEC_LEN  = 160
VAL_SPLIT    = 0.1
SEED         = 42
LAMBDA_CONTR = 0.2      # weight for contrastive loss
TEMP         = 0.07     # InfoNCE temperature

# device
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {DEVICE}")

# reproducibility
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# -----------------------------
# IO Helpers
# -----------------------------
def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)

def to_map(lst, val_key):
    m = {}
    for it in lst:
        key = (it.get("uniprot"), it.get("pdb"))
        val = it.get(val_key)
        # latent sometimes nested as z[[...]]
        if val_key == "z" and isinstance(val, list) and len(val) and isinstance(val[0], list):
            val = val[0]
        m[key] = val
    return m

def clean_vec(x):
    x = np.array(x, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(x, -1e6, 1e6, out=x)
    return x

# -----------------------------
# Merge data
# -----------------------------
prot_list   = load_json(PROT_JSON)   # [{uniprot,pdb,embedding:[...]}]
latent_list = load_json(LATENT_JSON) # [{uniprot,pdb,z:[[...]] or [...]}]
smiles_list = load_json(SMILES_JSON) # [{uniprot,pdb,smiles:"..."}]

prot_map   = to_map(prot_list, "embedding")
latent_map = to_map(latent_list,"z")

examples = []
for s in smiles_list:
    key = (s.get("uniprot"), s.get("pdb"))
    sm  = s.get("smiles")
    if not sm: 
        continue
    if key not in prot_map or key not in latent_map: 
        continue
    p = clean_vec(prot_map[key]); z = clean_vec(latent_map[key])
    if p.shape[0] != EMB_PROT_DIM or z.shape[0] != EMB_LAT_DIM:
        # skip inconsistent dims
        continue
    examples.append({
        "uniprot": key[0],
        "pdb": key[1],
        "protein": p,
        "latent": z,
        "smiles": sm
    })

print(f"✅ Merged examples: {len(examples)}")
if len(examples) == 0:
    raise RuntimeError("No merged examples — check JSON paths/keys/dimensions")

# -----------------------------
# Tokenizer / Model
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token  # safety

# One helper token to mark generation (optional)
ADDED_TOKENS = ["<gen_ligand>"]
tokenizer.add_tokens(ADDED_TOKENS)

base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
base.resize_token_embeddings(len(tokenizer))
base.to(DEVICE)

# -----------------------------
# Condition-Fused Wrapper
# -----------------------------
class CondBart(torch.nn.Module):
    """
    Injects fused (protein+latent) into encoder inputs via additive bias
    and adds an InfoNCE contrastive loss between decoder pooled state and latent z.
    """
    def __init__(self, model, d_model=768, emb_prot=64, emb_lat=128, proj_out=128):
        super().__init__()
        self.model = model
        # projectors for inputs
        self.proj_prot = torch.nn.Linear(emb_prot, d_model)
        self.proj_lat  = torch.nn.Linear(emb_lat,  d_model)
        self.fuse_ln   = torch.nn.LayerNorm(d_model)
        # contrastive projections
        self.proj_dec  = torch.nn.Linear(d_model, proj_out)
        self.proj_z    = torch.nn.Linear(emb_lat, proj_out)

    def forward(self, input_ids, attention_mask, labels, protein, latent):
        # 1) Build fused condition
        #    cond = LN( Wp(prot) + Wz(lat) )  → (B, d_model)
        cond = self.fuse_ln(self.proj_prot(protein) + self.proj_lat(latent))  # (B, d)

        # 2) Build encoder inputs: embed + add cond bias across time
        enc_embeds = self.model.model.encoder.embed_tokens(input_ids)  # (B, Tenc, d)
        enc_embeds = enc_embeds + cond.unsqueeze(1)                    # broadcast add

        # 3) Forward with labels (teacher forcing); need return_dict + hidden states
        outputs = self.model(
            inputs_embeds=enc_embeds,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True
        )
        ce_loss = outputs.loss  # cross-entropy on decoder

        # 4) Contrastive: pool last decoder hidden → (B, d)
        last_dec = outputs.decoder_hidden_states[-1]  # (B, Tdec, d)
        # mask pads from labels: labels == -100 are ignored
        mask = (labels != -100).float()               # (B, Tdec)
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (last_dec * mask.unsqueeze(-1)).sum(dim=1) / denom  # (B, d)

        # project both sides
        q = F.normalize(self.proj_dec(pooled), dim=-1)      # (B, proj_out)
        k = F.normalize(self.proj_z(latent),    dim=-1)     # (B, proj_out)

        # 5) InfoNCE with in-batch negatives
        logits = (q @ k.t()) / TEMP            # (B, B)
        targets = torch.arange(q.size(0), device=q.device)  # diagonal are positives
        nce_loss = F.cross_entropy(logits, targets)

        loss = ce_loss + LAMBDA_CONTR * nce_loss
        return loss, ce_loss.detach(), nce_loss.detach(), outputs.logits

# -----------------------------
# Dataset
# -----------------------------
class LigandDataset(Dataset):
    def __init__(self, data, tokenizer, max_enc=16, max_dec=160):
        self.data = data
        self.tok  = tokenizer
        self.max_enc = max_enc
        self.max_dec = max_dec
        self.prefix_ids = self.tok("<gen_ligand>", truncation=True, padding='max_length',
                                   max_length=self.max_enc, return_tensors="pt")["input_ids"][0]

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        it = self.data[idx]
        # encoder prompt = "<gen_ligand>" (could be empty, but this helps)
        input_ids = self.prefix_ids.clone()
        attention = (input_ids != self.tok.pad_token_id).long()

        # decoder labels: tokenized SMILES with padding; set pad → -100
        dec = self.tok(it["smiles"], truncation=True, padding='max_length',
                       max_length=self.max_dec, return_tensors="pt")["input_ids"][0]
        labels = dec.clone()
        labels[labels == self.tok.pad_token_id] = -100

        prot = torch.tensor(it["protein"], dtype=torch.float32)
        lat  = torch.tensor(it["latent"],  dtype=torch.float32)

        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "labels": labels,
            "protein": prot,
            "latent":  lat
        }

# -----------------------------
# DataLoaders
# -----------------------------
full_ds = LigandDataset(examples, tokenizer, MAX_ENC_LEN, MAX_DEC_LEN)
n_total = len(full_ds)
n_val   = max(1, int(VAL_SPLIT * n_total))
n_train = n_total - n_val
train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(SEED))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

# -----------------------------
# Model / Optim / Sched
# -----------------------------
model = CondBart(base, d_model=D_MODEL, emb_prot=EMB_PROT_DIM, emb_lat=EMB_LAT_DIM, proj_out=PROJ_OUT_DIM).to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
total_steps = len(train_loader) * EPOCHS
scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=WARMUP_STEPS, num_training_steps=total_steps)

pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

def token_accuracy(logits, labels, pad_id):
    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        mask  = labels != -100
        correct = (preds[mask] == labels[mask]).sum().item()
        total   = mask.sum().item()
        return correct / total if total > 0 else 0.0

@torch.no_grad()
def eval_epoch():
    model.eval()
    tot_loss=tot_ce=tot_nce=tot_acc= n=0
    for batch in tqdm(val_loader, desc="Valid", leave=False):
        for k in batch: batch[k] = batch[k].to(DEVICE)
        loss, ce, nce, logits = model(**batch)
        acc = token_accuracy(logits, batch["labels"], pad_id)
        bs = batch["labels"].size(0)
        tot_loss += loss.item()*bs
        tot_ce   += ce.item()*bs
        tot_nce  += nce.item()*bs
        tot_acc  += acc*bs
        n += bs
    return tot_loss/max(1,n), tot_ce/max(1,n), tot_nce/max(1,n), tot_acc/max(1,n)

def train_epoch():
    model.train()
    tot_loss=tot_ce=tot_nce=tot_acc= n=0
    for batch in tqdm(train_loader, desc="Train", leave=False):
        for k in batch: batch[k] = batch[k].to(DEVICE)
        loss, ce, nce, logits = model(**batch)
        acc = token_accuracy(logits, batch["labels"], pad_id)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step(); scheduler.step(); optimizer.zero_grad()

        bs = batch["labels"].size(0)
        tot_loss += loss.item()*bs
        tot_ce   += ce.item()*bs
        tot_nce  += nce.item()*bs
        tot_acc  += acc*bs
        n += bs
    return tot_loss/max(1,n), tot_ce/max(1,n), tot_nce/max(1,n), tot_acc/max(1,n)

# -----------------------------
# Train
# -----------------------------
for ep in range(1, EPOCHS+1):
    tr_loss, tr_ce, tr_nce, tr_acc = train_epoch()
    va_loss, va_ce, va_nce, va_acc = eval_epoch()
    print(f"📉 Epoch {ep}/{EPOCHS} | "
          f"Train: loss={tr_loss:.4f} (ce={tr_ce:.4f}, nce={tr_nce:.4f}) acc={tr_acc:.4f} | "
          f"Val: loss={va_loss:.4f} (ce={va_ce:.4f}, nce={va_nce:.4f}) acc={va_acc:.4f}")

# save
os.makedirs(OUTPUT_DIR, exist_ok=True)
base.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "condC_head.pt"))
print(f"✅ Saved to: {OUTPUT_DIR}")

# -----------------------------
# Quick sanity generation
# -----------------------------
@torch.no_grad()
def generate_for(uniprot: str, pdb: str, num_return_sequences=4):
    # find one matching example
    ex = None
    for e in examples:
        if e["uniprot"] == uniprot and e["pdb"] == pdb:
            ex = e; break
    if ex is None:
        print("Pair not in merged dataset.")
        return []

    # build encoder inputs with fused cond
    enc_ids = tokenizer("<gen_ligand>", return_tensors="pt",
                        padding="max_length", max_length=MAX_ENC_LEN)["input_ids"].to(DEVICE)
    cond = model.fuse_ln(model.proj_prot(torch.tensor(ex["protein"], device=DEVICE)) +
                         model.proj_lat(torch.tensor(ex["latent"],  device=DEVICE)))  # (d,)
    enc_emb = base.model.encoder.embed_tokens(enc_ids) + cond.unsqueeze(0).unsqueeze(1)

    gen_ids = base.generate(
        inputs_embeds=enc_emb,
        attention_mask=(enc_ids != pad_id).long(),
        num_beams=4, max_new_tokens=200, no_repeat_ngram_size=3, early_stopping=True,
        num_return_sequences=num_return_sequences, do_sample=False
    )
    return [tokenizer.decode(g, skip_special_tokens=True) for g in gen_ids]

# Example (comment/uncomment):
# outs = generate_for("O14757","1NVQ", num_return_sequences=4)
# print("\n🧪 Sample generations:")
# for s in outs: print(s)
