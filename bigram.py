import torch
import torch.nn as nn
from torch.nn import functional as F
from tokens import chars
from data import get_batch
from tokens import chars, decode

vocab_size = len(chars)


class BigramModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx


model = BigramModel()
xb, yb = get_batch("train")
logits, loss = model(xb, yb)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = BigramModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

for step in range(3000):
    xb, yb = get_batch("train")
    xb, yb = xb.to(device), yb.to(device)
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 500 == 0:
        print(step, loss.item())

start = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(start, 300)[0].tolist()))
