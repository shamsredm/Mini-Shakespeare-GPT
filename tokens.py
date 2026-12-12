from pathlib import Path

text = Path("input.txt").read_text(encoding="utf-8")


chars = sorted(set(text))

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


def encode(s):
    return [stoi[c] for c in s]


def decode(ids):
    return "".join(itos[i] for i in ids)


if __name__ == "__main__":
    print(len(text))
    print(text[:200])
    print(len(chars))
    print("".join(chars))
    print(encode("hello"))
    print(decode(encode("hello")))
