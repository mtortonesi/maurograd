# Benchmarks

Three scripts that all time the same thing — one 2D convolution's forward
and backward pass — on three different implementations, so they can be
compared directly:

| Script | Implementation |
|---|---|
| `bench_maurograd_conv.rb` | Maurograd's own `Tensor#conv2d` (im2col + GEMM via the C extension, OpenBLAS or Accelerate) |
| `bench_pytorch_conv.py` | PyTorch's `torch.nn.Conv2d` |
| `bench_torchrb_conv.rb` | [torch-rb](https://github.com/ankane/torch.rb)'s `Torch::NN::Conv2d` (libtorch bindings) |

Each one builds one conv layer, runs a warmup, then times `iters` iterations
of forward + backward separately, and prints a single-line result:

```
{impl: "maurograd_numo", n: 32, cin: 1, cout: 8, h: 28, w: 28, kh: 3, kw: 3,
 stride: 1, pad: 1, iters: 20, fwd_ms_avg: ..., bwd_ms_avg: ..., total_ms_avg: ...}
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
| `ITERS` | timed iterations | differs per script - see below |
| `WARMUP` | untimed iterations before timing starts | differs per script - see below |

`ITERS`/`WARMUP` default differently per script (maurograd: 20/5, torch-rb:
50/10, PyTorch: 200/50) since each implementation needs a different number
of iterations to get a stable reading. Set them explicitly to the same
values on all three if you want a strictly matched comparison.

```bash
# Maurograd (always available - no extra setup beyond the main Gemfile)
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

## Reproducible comparisons: `env_openblas.sh`

By default, Maurograd lets OpenBLAS use as many threads as it wants (see
the roadmap's Phase 0 fix removing the old hardcoded single-thread pin) -
which is what you want in real use, but makes run-to-run timings noisier
and not directly comparable to single-threaded baselines. `env_openblas.sh`
pins OpenBLAS/OMP/MKL/vecLib to a single thread for the duration of a
command:

```bash
bench/env_openblas.sh bundle exec ruby bench/bench_maurograd_conv.rb
```

Use it on both sides of a comparison (or neither) - mixing a pinned run
against an unpinned one isn't a fair comparison.

## Baseline of the whole framework

`bench_baseline.rb` times Maurograd as a whole, on every available backend,
to compare against while its internals change. Its workloads are in
`workloads.rb`:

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
BACKENDS=cpu ONLY=ops,mlp bundle exec ruby bench/bench_baseline.rb
DGM=../maurograd-dgm/lib OUT=baseline.json bundle exec ruby bench/bench_baseline.rb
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
