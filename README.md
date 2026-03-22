# QNNKD

This repository is a MindSpore + MindQuantum implementation of Quantum Neural Networks for Knowledge Distillation (QNNKD).

## Environment

- Use the project virtual environment at `.venv`.
- Dependencies are listed in `requirements.txt`.
- Keep `numpy==1.26.4` for compatibility with MindQuantum `0.11.0` and MindSpore `2.7.1`.

Setup (if using uv):

```bash
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Runtime

`qnnkd.py` prefers GPU when both of the following are available:

- MindSpore GPU runtime
- MindQuantum GPU simulator backend `mqvector_gpu`

Otherwise it falls back to CPU automatically.

You can force the runtime with:

```bash
QNNKD_DEVICE=CPU .venv/bin/python qnnkd.py
QNNKD_DEVICE=GPU .venv/bin/python qnnkd.py
QNNKD_DEVICE=AUTO .venv/bin/python qnnkd.py
```

## What `qnnkd.py` Contains

- phase encoder
- cluster-state encoder
- hardware-efficient QNN ansatz
- QNN classifier built with MindQuantum `MQLayer`
- cross-entropy and KD loss
- MindSpore-native training loop
- checkpoint save/load helpers
- a benchmark CLI

## Benchmark

The repo includes a native benchmark path in `qnnkd.py`.

It generates a deterministic periodic binary classification task directly in NumPy, trains:

- a teacher `qnn(4,4)`
- a plain student `qnn(4,2)`
- a KD student `qnn(4,2) <- qnn(4,4)`

without relying on any external datasets or sample experiment folders.

Run the default benchmark:

```bash
.venv/bin/python qnnkd.py
```

Run with explicit settings:

```bash
.venv/bin/python qnnkd.py \
  --nqubits 4 \
  --teacher-layers 4 \
  --student-layers 2 \
  --iters 300 \
  --batch-size 64 \
  --lr 0.05 \
  --temperature 1.5 \
  --alpha 0.4 \
  --train-size 100 \
  --test-size 20 \
  --seed 73
```
