# Where the time of a training step goes in PyTorch, operation by operation:
# profile_maurograd.rb's counterpart, with the same model, batch and
# stopwatch. Eager mode only. Needs torch.
#
#   python bench/mnist/profile_pytorch.py mlp|lenet cpu|mps|cuda [STEPS]
import os, statistics, sys, time

# As in ../threads.rb, before torch loads.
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

if len(sys.argv) < 3 or sys.argv[1] not in ("mlp", "lenet") or sys.argv[2] not in ("cpu", "mps", "cuda"):
    sys.exit("usage: profile_pytorch.py mlp|lenet cpu|mps|cuda [STEPS]")
name, device = sys.argv[1:3]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
torch.backends.cudnn.allow_tf32 = False  # as in train_pytorch.py
wait = {"cpu": lambda: None, "mps": torch.mps.synchronize, "cuda": torch.cuda.synchronize}[device]


def now():
    return time.perf_counter() * 1000.0


torch.manual_seed(1)
if name == "mlp":
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
else:
    model = nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2, stride=2),
        nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2, stride=2),
        nn.Flatten(), nn.Linear(400, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10),
    )
model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3) if name == "mlp" else torch.optim.SGD(model.parameters(), lr=0.01)
x = torch.randn(128, *([784] if name == "mlp" else [1, 28, 28]), device=device)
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
rows = {}
for (label, shapes, ms), (_, _, launch_ms) in zip(alone, launched):
    row = rows.setdefault((label, shapes), [0.0, 0.0, 0])
    row[0] += ms
    row[1] += launch_ms
    row[2] += 1
rows = sorted(rows.items(), key=lambda r: -r[1][0])
shown = 24


def launch_column(ms):
    return "-" if device == "cpu" else f"{ms:.3f}"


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
