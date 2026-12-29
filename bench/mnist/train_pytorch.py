# Trains a model on MNIST with PyTorch: train_maurograd.rb, line for line.
# Needs torch and numpy.
#
#   python bench/mnist/train_pytorch.py mlp|lenet cpu|mps|cuda [eager|compiled] [EPOCHS]
import json, os, sys, time

# As in ../threads.rb, before torch loads.
threads = os.environ.get("THREADS", "1")
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    if threads == "default":
        os.environ.pop(var, None)
    else:
        os.environ[var] = str(int(threads))

import numpy as np
import torch
from torch import nn

name, device = sys.argv[1:3]
mode = sys.argv[3] if len(sys.argv) > 3 else "eager"
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
batch = 128
inputs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tmp", "mnist")

available = {"cpu": True, "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available()}
if not available.get(device):
    print(f"PyTorch has no {device} here", file=sys.stderr)
    sys.exit(3)  # not available here: compare.rb skips it


# By default PyTorch's CUDA convolutions round their inputs to TF32 (10 bits
# of mantissa, not 23), for speed. The others compute in float32: so does this.
torch.backends.cudnn.allow_tf32 = False


# A safetensors file: the header's size, the header (JSON), the values.
def load_tensors(path):
    with open(path, "rb") as f:
        data = f.read()
    size = int.from_bytes(data[:8], "little")
    tensors = {}
    for key, t in json.loads(data[8:8 + size]).items():
        start, stop = t["data_offsets"]
        dtype = {"F32": np.float32, "I32": np.int32}[t["dtype"]]
        values = np.frombuffer(data[8 + size + start:8 + size + stop], dtype=dtype)
        tensors[key] = torch.from_numpy(values.reshape(t["shape"]).copy())
    return tensors


if name == "mlp":
    model = nn.Sequential(
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 10),
    )
else:
    model = nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(),
        nn.MaxPool2d(2, stride=2),
        nn.Conv2d(6, 16, 5), nn.ReLU(),
        nn.MaxPool2d(2, stride=2),
        nn.Flatten(),
        nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
        nn.Linear(120, 84), nn.ReLU(),
        nn.Linear(84, 10),
    )
model.load_state_dict(load_tensors(os.path.join(inputs, f"{name}.safetensors")))
model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3) if name == "mlp" else torch.optim.SGD(model.parameters(), lr=0.1)

# The batches, on the device before the clock starts.
data = load_tensors(os.path.join(inputs, "data.safetensors"))
shape = [784] if name == "mlp" else [1, 28, 28]


def batches(x, y, size):
    return [
        (x[i:i + size].reshape(size, *shape).to(device), y[i:i + size].to(torch.int64).to(device))
        for i in range(0, x.shape[0] - size + 1, size)
    ]


train = batches(data["x_train"], data["y_train"], batch)
test = batches(data["x_test"], data["y_test"], 500)

# torch.compile covers the forward and backward passes; the optimizer's
# step stays eager, as in PyTorch's own tutorials.
forward = torch.compile(model) if mode == "compiled" else model


def step(x, y):
    optimizer.zero_grad()
    loss = nn.functional.cross_entropy(forward(x), y)
    loss.backward()
    optimizer.step()
    return loss


losses, seconds, accuracies = [], [], []
for _ in range(epochs):
    model.train()
    start = time.perf_counter()
    # Reading the losses waits for the device, so once, at the end.
    losses += [loss.item() for loss in [step(x, y).detach() for x, y in train]]
    seconds.append(time.perf_counter() - start)

    model.eval()
    with torch.no_grad():
        correct = sum((model(x).argmax(1) == y).sum().item() for x, y in test)
    accuracies.append(100.0 * correct / 10_000)

print(json.dumps({
    "framework": f"pytorch {torch.__version__}", "model": name, "device": device, "mode": mode,
    "threads": threads, "steps": len(train), "seconds": seconds, "accuracies": accuracies, "losses": losses,
}))
