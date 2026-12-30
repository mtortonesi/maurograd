# Where the time of a training step goes in PyTorch, operation by operation:
# profile_maurograd.rb's counterpart, with the same model, batch and
# stopwatch. Eager mode only. Needs torch.
#
#   python bench/profile_pytorch.py mlp|lenet|resnet20|resnet56 cpu|mps|cuda [STEPS]
import os, statistics, sys, time

# As in threads.rb, before torch loads.
threads = os.environ.get("THREADS", "1")
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    if threads == "default":
        os.environ.pop(var, None)
    else:
        os.environ[var] = str(int(threads))

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

if len(sys.argv) < 3 or sys.argv[1] not in ("mlp", "lenet", "resnet20", "resnet56") or sys.argv[2] not in ("cpu", "mps", "cuda"):
    sys.exit("usage: profile_pytorch.py mlp|lenet|resnet20|resnet56 cpu|mps|cuda [STEPS]")
name, device = sys.argv[1:3]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
torch.backends.cudnn.allow_tf32 = False  # as in the train_pytorch.py
wait = {"cpu": lambda: None, "mps": torch.mps.synchronize, "cuda": torch.cuda.synchronize}[device]


def now():
    return time.perf_counter() * 1000.0


# As in cifar10/train_pytorch.py.
class ResidualBlock(nn.Module):
    def __init__(self, channels_in, channels_out, stride):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, stride=stride, padding=1), nn.BatchNorm2d(channels_out), nn.ReLU(),
            nn.Conv2d(channels_out, channels_out, 3, padding=1), nn.BatchNorm2d(channels_out),
        )
        self.shortcut = nn.Sequential()
        if channels_in != channels_out:
            self.shortcut = nn.Sequential(nn.Conv2d(channels_in, channels_out, 1, stride=stride), nn.BatchNorm2d(channels_out))

    def forward(self, x):
        return nn.functional.relu(self.f(x) + self.shortcut(x))


class ResNet(nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU())
        blocks = []
        for channels_in, channels_out, stride in ((16, 16, 1), (16, 32, 2), (32, 64, 2)):
            blocks.append(ResidualBlock(channels_in, channels_out, stride))
            blocks += [ResidualBlock(channels_out, channels_out, 1) for _ in range((depth - 2) // 6 - 1)]
        self.blocks = nn.Sequential(*blocks)
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        return self.classifier(self.blocks(self.stem(x)).mean((2, 3)))


torch.manual_seed(1)
if name == "mlp":
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
elif name == "lenet":
    model = nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2, stride=2),
        nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2, stride=2),
        nn.Flatten(), nn.Linear(400, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10),
    )
else:
    model = ResNet(int(name.removeprefix("resnet")))
model.to(device)
if name == "mlp":
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
elif name == "lenet":
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
else:
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
x = torch.randn(128, *{"mlp": [784], "lenet": [1, 28, 28]}.get(name, [3, 32, 32]), device=device)
y = (torch.arange(128) % 10).to(device)


def step():
    optimizer.zero_grad()
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()


# Times every operation PyTorch runs, those of the backward pass included.
class Stopwatch(TorchDispatchMode):
    def __init__(self, waits):
        super().__init__()
        self.waits, self.calls = waits, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        start = now()
        result = func(*args, **(kwargs or {}))
        if self.waits:
            wait()
        elapsed = now() - start
        shapes = tuple(tuple(a.shape) for a in tree_flatten(args)[0] if isinstance(a, torch.Tensor))
        self.calls.append((func.name().removeprefix("aten::"), shapes, elapsed))
        return result


def profile(waits):
    runs = []
    for _ in range(steps // 2):
        with Stopwatch(waits) as watch:
            step()
        wait()
        runs.append(watch.calls)
    # The same operations at every step: the median of each.
    return [(*calls[0][:2], statistics.median(c[2] for c in calls)) for calls in zip(*runs)]


print(f"{name} on {device}, pytorch {torch.__version__}, batch 128, threads: {threads}")
for _ in range(20):
    step()
wait()
in_a_row = []
for _ in range(5):
    start = now()
    for _ in range(steps // 5):
        step()
    wait()
    in_a_row.append((now() - start) / (steps // 5))
launch = []
for _ in range(steps // 4):
    start = now()
    step()
    launch.append(now() - start)
    wait()
print("\nWhole step, ms        in a row     launch")
print(f"{'eager':18} {statistics.median(in_a_row):11.3f} {'-' if device == 'cpu' else format(statistics.median(launch), '.3f'):>10}")

alone, launched = profile(True), profile(False)
total = sum(c[2] for c in alone)
rows, kinds = {}, {}
for (label, shapes, ms), (_, _, launch_ms) in zip(alone, launched):
    for row in (rows.setdefault((label, shapes), [0.0, 0.0, 0]), kinds.setdefault(label, [0.0, 0.0, 0])):
        row[0] += ms
        row[1] += launch_ms
        row[2] += 1
rows = sorted(rows.items(), key=lambda r: -r[1][0])
shown = 24


def launch_column(ms):
    return "-" if device == "cpu" else f"{ms:.3f}"


print("\nKinds of operations                 ms       %     launch  calls")
for label, (ms, launch_ms, calls) in sorted(kinds.items(), key=lambda r: -r[1][0])[:16]:
    print(f"{label[:32]:32} {ms:7.3f} {100 * ms / total:6.1f}% {launch_column(launch_ms):>9} {calls:6d}")

print("\nOperations of the eager step        ms       %     launch  calls  on")
for (label, shapes), (ms, launch_ms, calls) in rows[:shown]:
    on = ", ".join("x".join(map(str, s)) for s in shapes[:3])
    print(f"{label[:32]:32} {ms:7.3f} {100 * ms / total:6.1f}% {launch_column(launch_ms):>9} {calls:6d}  {on}")
rest = [r[1] for r in rows[shown:]]
if rest:
    ms = sum(r[0] for r in rest)
    print(f"{'the others':32} {ms:7.3f} {100 * ms / total:6.1f}% {launch_column(sum(r[1] for r in rest)):>9} {sum(r[2] for r in rest):6d}")
print(f"{'all':32} {total:7.3f} {100:6.1f}% {launch_column(sum(c[2] for c in launched)):>9} {len(alone):6d}")
if device == "cuda":
    idle = []
    for _ in range(1000):
        start = now()
        wait()
        idle.append(now() - start)
    print(f"\nWaiting for an idle GPU takes {statistics.median(idle):.4f} ms, which is in each call above.")
    print(f"GPU: {torch.cuda.get_device_name()}, cuDNN {torch.backends.cudnn.version()}")
