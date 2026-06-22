import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_blocks import Block

print("=" * 60)
print("EKSPERIMEN 1: Character-Level Tokenizer")
print("=" * 60)
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

# ============================================================
# TOKENIZER: Character-Level
# ============================================================
with open("corpus.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Buat vocabulary dari semua karakter unik
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"\n[Tokenizer] Character-Level")
print(f"[Tokenizer] Vocab size: {vocab_size} karakter unik")
print(f"[Tokenizer] Contoh vocab: {chars[:20]}")

# Mapping karakter <-> integer
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Encode seluruh teks
ids = encode(text)
data = torch.tensor(ids, dtype=torch.long)
print(f"[Tokenizer] Total token: {len(data)}")

# ============================================================
# Hyperparameters
# ============================================================
block_size = 32
embedding_dim = 64
n_heads = 4
n_layers = 3
lr = 1e-3
epochs = 1500
batch_size = 32

def get_batch():
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

# ============================================================
# Model
# ============================================================
class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

# ============================================================
# Training
# ============================================================
model = TinyGPT()
total_params = sum(p.numel() for p in model.parameters())
print(f"\n[Model] Total parameters: {total_params:,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

print(f"\n[Training] Mulai training {epochs} epoch...")
losses = []
for step in range(epochs):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    if step % 300 == 0 or step == epochs - 1:
        print(f"  Step {step:4d}/{epochs} | Loss = {loss.item():.4f}")

print(f"\n[Hasil] Training Loss Akhir: {losses[-1]:.4f}")
print(f"[Hasil] Training Loss Awal:  {losses[0]:.4f}")
print(f"[Hasil] Penurunan Loss: {losses[0] - losses[-1]:.4f}")

# ============================================================
# Generate Text
# ============================================================
print("\n" + "=" * 60)
print("GENERATED TEXT (Character-Level):")
print("=" * 60)

start_str = "oil"
context = torch.tensor([encode(start_str)], dtype=torch.long)
out = model.generate(context, max_new_tokens=200)
generated_ids = out[0].tolist()
generated_text = decode(generated_ids)
print(generated_text)
print("=" * 60)
