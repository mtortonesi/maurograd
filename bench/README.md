# Benchmarks

Three scripts time the same thing on the CPU, one 2D convolution's forward
and backward pass, on three implementations, so they can be compared
directly:

| Script | Implementation |
|---|---|
| `bench_maurograd_conv.rb` | Maurograd's own `Tensor#conv2d` (GEMM in the C extension, with OpenBLAS or Accelerate), always on the `:cpu` backend |
| `bench_pytorch_conv.py` | PyTorch's `torch.nn.Conv2d` |
| `bench_torchrb_conv.rb` | [torch-rb](https://github.com/ankane/torch.rb)'s `Torch::NN::Conv2d` (libtorch bindings) |

Each one builds one conv layer, runs a warmup, then times `iters` iterations
of forward + backward separately, and prints a single-line result:

```
{impl: "maurograd_cpu", threads: "1", n: 32, cin: 1, cout: 8, h: 28, w: 28,
 kh: 3, kw: 3, stride: 1, pad: 1, iters: 20, fwd_ms_avg: ..., bwd_ms_avg: ...,
 total_ms_avg: ...}
```

`fwd_ms_avg` / `bwd_ms_avg` / `total_ms_avg` are milliseconds, averaged
across `iters` (after `warmup` untimed iterations to let things settle).

## Running them

All three scripts read the same set of environment variables, with matching
defaults, so the conv shape is apples-to-apples by default:

| Var | Meaning | Default |
|---|---|---|
| `N` | batch size | 32 |
| `CIN` | input channels | 1 |
| `H`, `W` | input height/width | 28, 28 |
| `COUT` | output channels | 8 |
| `KH`, `KW` | kernel height/width | 3, 3 |
| `STRIDE` | convolution stride | 1 |
| `PAD` | zero-padding | 1 |
| `THREADS` | CPU threads, or `default` for each library's own choice | 1 |
| `ITERS` | timed iterations | differs per script - see below |
| `WARMUP` | untimed iterations before timing starts | differs per script - see below |

`ITERS`/`WARMUP` default differently per script (maurograd: 20/5, torch-rb:
50/10, PyTorch: 200/50) since each implementation needs a different number
of iterations to get a stable reading. Set them explicitly to the same
values on all three if you want a strictly matched comparison.

```bash
# Maurograd (needs only the extension: bin/build_ext)
bundle exec ruby bench/bench_maurograd_conv.rb

# torch-rb (needs the :bench Gemfile group: bundle install, no --without bench)
bundle exec ruby bench/bench_torchrb_conv.rb

# PyTorch (needs a Python environment with torch installed)
python bench/bench_pytorch_conv.py

# Same shape, explicit iteration counts, across all three:
N=64 COUT=16 ITERS=50 WARMUP=10 bundle exec ruby bench/bench_maurograd_conv.rb
N=64 COUT=16 ITERS=50 WARMUP=10 bundle exec ruby bench/bench_torchrb_conv.rb
N=64 COUT=16 ITERS=50 WARMUP=10 python bench/bench_pytorch_conv.py
```

### Versions

Compare torch-rb with the PyTorch of the same version as its LibTorch
(torch-rb 0.27: 2.15). PyTorch 2.16's convolutions take about half the time
of 2.15's on an M5's CPU, on one thread: with it, the difference from
torch-rb is LibTorch's, not Ruby's. Time the latest PyTorch as well, to see
where Maurograd stands today:

```bash
python -m venv tmp/torch-2.15 && tmp/torch-2.15/bin/pip install torch==2.15.0 numpy
tmp/torch-2.15/bin/python bench/bench_pytorch_conv.py
```

### Threads

All three run on one thread unless `THREADS` says otherwise, and print the
value they ran with. Compare results with the same value only:

```bash
THREADS=8 bundle exec ruby bench/bench_torchrb_conv.rb
THREADS=default python bench/bench_pytorch_conv.py
```

The scripts set the variables that BLAS and OpenMP read when they load
(`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and, for
Accelerate, `VECLIB_MAXIMUM_THREADS`; the Ruby scripts through
`threads.rb`), replacing any value they had. torch-rb has no
`Torch.set_num_threads`, so this is the one way that works for all three.

`THREADS=default` doesn't mean the same for each: LibTorch uses several
threads, while Maurograd limits OpenBLAS and OpenMP to one by itself (see
the main README). Only its matrix products can use more, through the BLAS;
the loops around them have one thread.

`env_openblas.sh` sets the same variables to 1 for any other command, such
as the benchmarks below. On Linux Maurograd's defaults already do; on
macOS it also limits Accelerate:

```bash
bench/env_openblas.sh bundle exec ruby bench/bench_baseline.rb
```

## MNIST with three frameworks: `mnist/`

Trains the same models, an MLP with Adam and LeNet-5 with SGD, with
Maurograd, torch-rb and PyTorch. Each framework has a plain program of its
own, written to be read side by side: `train_maurograd.rb`,
`train_torchrb.rb` and `train_pytorch.py`.

```bash
bundle exec ruby bench/mnist/prepare.rb    # once: downloads MNIST, writes tmp/mnist (220 MB)
bundle exec ruby bench/mnist/compare.rb --devices cpu,mlx,mps \
  --python tmp/torch-2.15/bin/python,tmp/torch-latest/bin/python
bundle exec ruby bench/mnist/compare.rb --devices cpu,cuda --python tmp/torch-latest/bin/python
```

`prepare.rb` writes the initial weights and the shuffled images, and all
three programs start from these files. `compare.rb` then checks that they
learned the same thing: equal losses in the first steps, close average
losses in each epoch, close accuracies. Only a program that did gets a
time. `--python` names one interpreter for each version of PyTorch to
compare (see Versions above); without it, PyTorch is left out. torch-rb is
skipped where it isn't installed (it is in the Gemfile's `bench` group),
and on a device its LibTorch doesn't have.

What is timed is training alone: the batches are on the device before the
clock starts, and the losses are read once, at the end of an epoch, so that
a GPU isn't made to wait at every step. `train_maurograd.rb`'s compiled mode
compiles the whole step, optimizer included; PyTorch's compiles the forward
and backward passes, as its tutorials do. torch-rb has no compiled mode.

On CUDA, PyTorch's convolutions use TF32 by default, which is faster and
less precise than float32. `train_pytorch.py` turns that off, for all to
compute the same thing: PyTorch as installed may be faster than here.

## CIFAR-10 with three frameworks: `cifar10/`

The same comparison with a deeper network, the residual network of
`examples/cifar10_resnet.rb`: `resnet20`, or `resnet56` with 56 layers.
The programs work as MNIST's do, and share their `compare_training.rb`.

```bash
bundle exec ruby bench/cifar10/prepare.rb    # once: downloads CIFAR-10 (170 MB), writes tmp/cifar10 (740 MB)
bundle exec ruby bench/cifar10/compare.rb --devices cuda --python tmp/torch-latest/bin/python
bundle exec ruby bench/cifar10/compare.rb --models resnet56 --devices cuda --python tmp/torch-latest/bin/python
```

Training is SGD with momentum and weight decay, on a learning rate that
rises in the first epoch and falls to 0 by the last. Unlike the example, it
always sees the same images, neither moved nor mirrored: what is timed is
the network, not the preparation of the data.

An epoch is 390 steps, which take minutes on a CPU. `prepare.rb 12800`
keeps fewer images, for epochs of 100 steps. Use that with `resnet20` only:
`resnet56` learns too erratically in so few steps for the check to pass
every time.

The check is looser than MNIST's, as rounding errors grow faster in this
network, but it also compares the norm of the final weights. It shows a
different weight decay, for example, which the losses don't.

torch-rb doesn't tell Ruby how much memory its tensors hold, so Ruby's
garbage collector runs too rarely, and this network took tens of gigabytes.
`train_torchrb.rb` runs the collector before every batch, and its times
include that.

## Where a step's time goes: `profile_*`

Two programs show where the time of a step goes, on random data:

```bash
bundle exec ruby bench/profile_maurograd.rb lenet cuda   # or mlp, resnet20, resnet56; or cpu
python bench/profile_pytorch.py lenet cuda
```

They time each kernel of Maurograd's compiled step, and each operation of
PyTorch's eager one, waiting for the GPU after every call. So they compare
kernels, not steps: the times add up to more than a step takes. The
"launch" column is the time the CPU spends on the call without waiting.

## Baseline of the whole framework

`bench_baseline.rb` times Maurograd as a whole, on every available backend,
to compare against while its internals change (CUDA only when `BACKENDS`
names it). Its workloads are in `workloads.rb`:

| Workload | What it times |
|---|---|
| `ops` | per-op eager overhead: a chain of 301 elementwise ops on 8x8 tensors, forward + backward (also in µs per op) |
| `ops_fwd` | the same chain, forward only |
| `mlp` | one training step of a 784-256-256-10 MLP with Adam, batch 128 |
| `lenet` | one training step of LeNet-5 (as in `examples/mnist.rb`) with SGD, batch 128 |
| `toy2d` | one training step of maurograd-dgm's flow matching on 2D toy data (TimeMLP 64x3, batch 256, Adam): small tensors, where per-op overhead dominates |
| `toy2d_sample` | sampling 256 points from that model, 20 Heun steps (40 network evaluations), without gradients |
| `unet` | one DDPM training step of maurograd-dgm's UNet 32/64/128, batch 128 of 28x28 |

`toy2d`, `toy2d_sample` and `unet` need a maurograd-dgm checkout (`DGM=`,
default `../maurograd-dgm/lib`). Data is synthetic, and each figure is the
median of several steps after a warmup.

```bash
bundle exec ruby bench/bench_baseline.rb
BACKENDS=cpu,cuda bundle exec ruby bench/bench_baseline.rb   # default: cpu, and mlx if it loads
BACKENDS=cpu ONLY=ops,mlp bundle exec ruby bench/bench_baseline.rb
DGM=../maurograd-dgm/lib OUT=baseline.json bundle exec ruby bench/bench_baseline.rb
STEPS=1 bundle exec ruby bench/bench_baseline.rb     # only to see that they run
COMPILE=1 bundle exec ruby bench/bench_baseline.rb   # the workloads compiled
```

With `COMPILE=1`, each workload's step runs compiled (`Maurograd.compile`,
with the model and optimizer as its state), after at least three warm-up
steps: a training step with Adam traces twice, before and after its first
step makes the optimizer's state. `toy2d`'s and `unet`'s steps draw their
times on the backend (maurograd-dgm after 0.1.0), so compiled ones draw new
times at every call, as eager ones do, with the same results. That
maurograd-dgm needs `sin` and `cos` on the backend, which Maurograd has
since 0.4: to time those two workloads on an older Maurograd with `ab.rb`,
point `DGM` at a maurograd-dgm of 0.1.0.

`bundle exec bake benchmarks` runs Maurograd's benchmarks with as few
steps as they take, to check that they still work. A weekly GitHub workflow
does so too. It doesn't measure: time on a machine you know.

## Comparing two versions: `ab.rb`

A single run of `bench_baseline.rb` varies by a few percent from run to run,
and more from day to day, so comparing it with numbers saved earlier can't
tell a 5% slowdown from noise. `ab.rb` compares two versions in one session
instead, and says whether the second is within a slowdown budget:

```bash
bundle exec ruby bench/ab.rb                         # HEAD vs the working tree
bundle exec ruby bench/ab.rb --base v0.3.0 --backends cpu,mlx
bundle exec ruby bench/ab.rb --base HEAD~3 --head HEAD --only toy2d --rounds 30
bundle exec ruby bench/ab.rb --base worktree --compile head    # compiled vs eager
bundle exec ruby bench/ab.rb --base worktree --compile head --backends mlx --only unet --rounds 5
```

`--compile base`, `head` or `both` runs that side's workloads compiled
(the version must have `Maurograd.compile`), and `worktree` names the
working tree as either side: the last line compares the working tree's
compiled steps with its eager ones. Compiled steps on the CPU run
generated kernels; `MAUROGRAD_FUSE=0` in the environment runs both sides'
compiled steps without them.

- Each version runs from a source tree of its own: the working tree, or a
  commit exported into `tmp/ab/<sha>` (kept for later runs) with its native
  extensions built there. Every run is a fresh process, which reports the
  files it loaded; a run that loaded another tree's code stops the
  comparison.
- Rounds (`--rounds`, default 10) alternate the two versions in a random
  order, so that the machine's drifts (heat, background work) hit both.
- A run's time is the median of its steps; the head/base ratio is taken per
  round, and the result is the median ratio with a 95% bootstrap interval.
- With the budget b (`--budget`, default 0.10): **within** if the interval's
  upper end is at most 1 + b, **OVER** if its lower end is above 1 + b,
  **unclear** otherwise (more rounds narrow the interval). The exit status
  is 1 if any workload is OVER.

On an M5, two identical versions give ratios within about ±3% in 10
rounds, and a slowdown injected on purpose was measured within 1.5 points
of its size (5% and 20%). `--out` writes every time and verdict as JSON.
