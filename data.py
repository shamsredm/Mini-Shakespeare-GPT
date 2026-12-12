import torch
from tokens import text, encode, decode

data = torch.tensor(encode(text), dtype=torch.long)

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

block_size = 8
batch_size = 32

torch.manual_seed(1337)


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y


if __name__ == "__main__":
    xb, yb = get_batch("train")
    print(xb.shape, yb.shape)
    print(decode(xb[0].tolist()))
