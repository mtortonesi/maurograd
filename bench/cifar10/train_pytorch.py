# Trains a residual network on CIFAR-10 with PyTorch: train_maurograd.rb, line for line.
# Needs torch and numpy.
#
#   python bench/cifar10/train_pytorch.py resnet20|resnet56 cpu|mps|cuda [eager|compiled] [EPOCHS]
import json, math, os, sys, time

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
inputs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tmp", "cifar10")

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


class ResidualBlock(nn.Module):
    def __init__(self, channels_in, channels_out, stride):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, stride=stride, padding=1),
            nn.BatchNorm2d(channels_out), nn.ReLU(),
            nn.Conv2d(channels_out, channels_out, 3, padding=1),
            nn.BatchNorm2d(channels_out),
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or channels_in != channels_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(channels_in, channels_out, 1, stride=stride),
                nn.BatchNorm2d(channels_out),
            )

    def forward(self, x):
        return nn.functional.relu(self.f(x) + self.shortcut(x))


class ResNet(nn.Module):
    def __init__(self, depth):
        super().__init__()
        per_stage = (depth - 2) // 6
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU())
        self.blocks = nn.Sequential(
            *[ResidualBlock(16, 16, 1) for _ in range(per_stage)],
            *[ResidualBlock(16 if i == 0 else 32, 32, 2 if i == 0 else 1) for i in range(per_stage)],
            *[ResidualBlock(32 if i == 0 else 64, 64, 2 if i == 0 else 1) for i in range(per_stage)],
        )
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        return self.classifier(self.blocks(self.stem(x)).mean((2, 3)))


model = ResNet(int(name.removeprefix("resnet")))
missing, unexpected = model.load_state_dict(load_tensors(os.path.join(inputs, f"{name}.safetensors")), strict=False)
# PyTorch's batch normalization also counts the batches; it doesn't use the count here.
assert not unexpected and all(key.endswith("num_batches_tracked") for key in missing)
model.to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

# The batches, on the device before the clock starts.
data = load_tensors(os.path.join(inputs, "data.safetensors"))


def batches(x, y, size):
    return [
        (x[i:i + size].to(device), y[i:i + size].to(torch.int64).to(device))
        for i in range(0, x.shape[0] - size + 1, size)
    ]


train = batches(data["x_train"], data["y_train"], batch)
test = batches(data["x_test"], data["y_test"], 500)

# torch.compile covers the forward and backward passes; the optimizer's
# step stays eager, as in PyTorch's own tutorials.
forward = torch.compile(model) if mode == "compiled" else model


# The learning rate rises to 0.1 in the first epoch, then falls to 0 along
# a cosine.
def learning_rate(t):
    warmup = len(train)
    if t < warmup:
        return 0.1 * (t + 1) / warmup
    return 0.1 * (1 + math.cos(math.pi * (t - warmup) / ((epochs - 1) * warmup))) / 2


steps_done = 0


def step(x, y):
    global steps_done
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(steps_done)
    steps_done += 1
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

# The size of all the weights: weight decay, momentum and learning rate
# show in it, while the losses hardly tell.
weight_norm = math.sqrt(sum((p.detach() ** 2).sum().item() for p in model.parameters()))

print(json.dumps({
    "framework": f"pytorch {torch.__version__}", "model": name, "device": device, "mode": mode,
    "threads": threads, "steps": len(train), "seconds": seconds, "accuracies": accuracies, "losses": losses,
    "weight_norm": weight_norm,
}))
