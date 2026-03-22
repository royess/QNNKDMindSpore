"""
Quantum Neural Network Knowledge Distillation (QNNKD) using MindQuantum.
Adapted from TensorCircuit implementation.
"""

import argparse
import os
import time
import numpy as np
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from mindquantum.core.circuit import Circuit
from mindquantum.core.gates import RX, RY, RZ, CNOT, H, Z
from mindquantum.core.operators import Hamiltonian, QubitOperator
from mindquantum.framework import MQLayer
from mindquantum.simulator import Simulator


def _configure_runtime():
    """
    Prefer GPU when both MindSpore and the MindQuantum GPU simulator are available.
    Falls back to CPU otherwise.
    """
    requested = os.getenv("QNNKD_DEVICE", "AUTO").strip().upper()
    if requested not in {"AUTO", "CPU", "GPU"}:
        raise ValueError("QNNKD_DEVICE must be one of AUTO, CPU, or GPU")

    if requested == "CPU":
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        return "CPU", "mqvector"

    try:
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="GPU")
        # Verify the GPU simulator exists in the current MindQuantum install.
        Simulator("mqvector_gpu", 1)
        return "GPU", "mqvector_gpu"
    except Exception:
        if requested == "GPU":
            raise
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        return "CPU", "mqvector"


DEVICE_TARGET, SIMULATOR_BACKEND = _configure_runtime()


# ── Encoders ──────────────────────────────────────────────────────────────────

def phase_encoder(nqubits: int) -> Circuit:
    """RX rotation encoding: one RX gate per qubit."""
    circ = Circuit()
    for i in range(nqubits):
        circ += RX(f"x{i}").on(i)
    return circ.as_encoder()


def cluster_state_encoder(nqubits: int) -> Circuit:
    """Cluster-state encoding: H + ring CZ + RX rotations."""
    circ = Circuit()
    for i in range(nqubits):
        circ += H.on(i)
    for i in range(nqubits):
        # CZ via CNOT sandwich: CZ(a,b) = H(b) CNOT(a,b) H(b)
        circ += H.on((i + 1) % nqubits)
        circ += CNOT.on((i + 1) % nqubits, i)
        circ += H.on((i + 1) % nqubits)
    for i in range(nqubits):
        circ += RX(f"x{i}").on(i)
    return circ.as_encoder()


# ── Ansatz ────────────────────────────────────────────────────────────────────

def hardware_efficient_ansatz(nqubits: int, nlayers: int, prefix: str = "t") -> Circuit:
    """
    Hardware-efficient ansatz: (nlayers+1) rotation blocks interleaved with
    nlayers CNOT entangling layers (alternating even/odd ring topology).
    Weight shape: (nlayers+1, nqubits, 3).
    """
    circ = Circuit()
    for layer in range(nlayers + 1):
        for q in range(nqubits):
            circ += RX(f"{prefix}_l{layer}_q{q}_0").on(q)
            circ += RY(f"{prefix}_l{layer}_q{q}_1").on(q)
            circ += RZ(f"{prefix}_l{layer}_q{q}_2").on(q)
        if layer < nlayers:
            for i in range(layer % 2, nqubits, 2):
                circ += CNOT.on((i + 1) % nqubits, i)
    return circ


# ── QNN Classifier ────────────────────────────────────────────────────────────

class QNNClassifier(nn.Cell):
    """
    Hardware-efficient QNN classifier.

    Measures <Z> on the last n_cats qubits as logits.
    Encoder parameters are fed as input; ansatz parameters are trainable.

    Args:
        nqubits:  number of qubits
        nlayers:  number of entangling layers
        n_cats:   number of output classes (must be <= nqubits)
        encoder:  encoder circuit (must be marked as_encoder())
    """

    def __init__(self, nqubits: int, nlayers: int, n_cats: int = 2, encoder: Circuit = None):
        super().__init__()
        assert n_cats <= nqubits
        if encoder is None:
            encoder = phase_encoder(nqubits)

        ansatz = hardware_efficient_ansatz(nqubits, nlayers)
        circ = encoder + ansatz

        hams = [Hamiltonian(QubitOperator(f"Z{i}")) for i in range(nqubits - n_cats, nqubits)]
        sim = Simulator(SIMULATOR_BACKEND, nqubits)
        grad_ops = sim.get_expectation_with_grad(hams, circ)
        self.qlayer = MQLayer(grad_ops)

    def construct(self, x):
        """x: (batch, n_encoder_params) → logits: (batch, n_cats)"""
        return self.qlayer(x)


# ── Loss ──────────────────────────────────────────────────────────────────────

class KDLoss(nn.Cell):
    """
    Knowledge-distillation loss:
        L = alpha * T^2 * KL(student||teacher) + (1-alpha) * CE(student, labels)
    Falls back to plain cross-entropy when teacher_logits is None.
    """

    def __init__(self, temperature: float = 1.0, alpha: float = 0.5):
        super().__init__()
        self.T = temperature
        self.alpha = alpha
        self.ce = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
        self.kl = nn.KLDivLoss(reduction="batchmean")
        self.softmax = nn.Softmax(axis=1)
        self.log_softmax = nn.LogSoftmax(axis=1)

    def construct(self, student_logits, labels, teacher_logits=None):
        ce_loss = self.ce(student_logits, labels)
        if teacher_logits is None:
            return ce_loss
        kd_loss = self.kl(
            self.log_softmax(student_logits / self.T),
            self.softmax(teacher_logits / self.T),
        )
        return self.alpha * self.T * self.T * kd_loss + (1.0 - self.alpha) * ce_loss


# ── Training step cells ───────────────────────────────────────────────────────

class _TrainStep(nn.Cell):
    def __init__(self, net, loss_fn, optimizer):
        super().__init__()
        self.net = net
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.grad_fn = ms.value_and_grad(self._forward, None, optimizer.parameters)

    def _forward(self, x, y):
        return self.loss_fn(self.net(x), y)

    def construct(self, x, y):
        loss, grads = self.grad_fn(x, y)
        self.optimizer(grads)
        return loss


class _KDTrainStep(nn.Cell):
    def __init__(self, student, teacher, loss_fn, optimizer):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.grad_fn = ms.value_and_grad(self._forward, None, optimizer.parameters)
        for p in teacher.get_parameters():
            p.requires_grad = False

    def _forward(self, x, y, tx):
        return self.loss_fn(self.student(x), y, self.teacher(tx))

    def construct(self, x, y, tx):
        loss, grads = self.grad_fn(x, y, tx)
        self.optimizer(grads)
        return loss


# ── Trainer ───────────────────────────────────────────────────────────────────

class QNNTrainer:
    """
    Trains a QNNClassifier with optional knowledge distillation.

    Args:
        student:       student QNNClassifier
        teacher:       (optional) frozen teacher QNNClassifier
        lr:            learning rate
        temperature:   KD temperature T
        alpha:         KD mixing coefficient
    """

    def __init__(
        self,
        student: QNNClassifier,
        teacher: QNNClassifier = None,
        lr: float = 0.1,
        temperature: float = 1.0,
        alpha: float = 0.5,
    ):
        self.student = student
        self.teacher = teacher
        loss_fn = KDLoss(temperature, alpha)
        optimizer = nn.Adam(student.trainable_params(), learning_rate=lr)

        if teacher is not None:
            self._step = _KDTrainStep(student, teacher, loss_fn, optimizer)
        else:
            self._step = _TrainStep(student, loss_fn, optimizer)

    def train(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        teacher_x: np.ndarray = None,
        n_iters: int = 500,
        batch_size: int = 64,
        log_every: int = 50,
    ):
        """
        Train the student model.

        Args:
            train_x:    student training inputs  (N, n_features)
            train_y:    integer labels            (N,)
            teacher_x:  teacher training inputs  (N, n_teacher_features), required when teacher is set
            n_iters:    number of gradient steps
            batch_size: samples per step
            log_every:  print loss every this many iterations

        Returns:
            list of per-iteration loss values
        """
        n = len(train_y)
        if batch_size > n:
            raise ValueError(f"batch_size={batch_size} exceeds dataset size {n}")
        losses = []
        t0 = time.time()

        for it in range(n_iters):
            idx = np.random.choice(n, batch_size, replace=False)
            x = Tensor(train_x[idx], ms.float32)
            y = Tensor(train_y[idx], ms.int32)

            if self.teacher is not None:
                assert teacher_x is not None, "teacher_x required when using KD"
                tx = Tensor(teacher_x[idx], ms.float32)
                loss = self._step(x, y, tx)
            else:
                loss = self._step(x, y)

            losses.append(float(loss.asnumpy()))
            if (it + 1) % log_every == 0 or it == 0:
                print(f"iter {it+1}/{n_iters}  loss={losses[-1]:.6f}")

        print(f"Training done in {time.time()-t0:.1f}s")
        return losses

    def evaluate(self, x: np.ndarray, y: np.ndarray, batch_size: int = 64) -> float:
        """Return classification accuracy on (x, y)."""
        self.student.set_train(False)
        correct = 0
        for i in range(0, len(y), batch_size):
            bx = Tensor(x[i:i+batch_size], ms.float32)
            logits = self.student(bx).asnumpy()
            correct += np.sum(np.argmax(logits, axis=1) == y[i:i+batch_size])
        self.student.set_train(True)
        return correct / len(y)


# ── Persistence ───────────────────────────────────────────────────────────────

def save_model(model: QNNClassifier, path: str):
    ms.save_checkpoint(model, path)

def load_model(model: QNNClassifier, path: str) -> QNNClassifier:
    ms.load_param_into_net(model, ms.load_checkpoint(path))
    return model


# ── Self-contained benchmark ──────────────────────────────────────────────────

def generate_periodic_demo_data(
    nqubits: int = 4,
    train_size: int = 100,
    test_size: int = 20,
    seed: int = 73,
):
    """
    Generate a deterministic periodic binary classification task that fits the
    RX-based encoder setting and keeps the repo self-contained.
    """
    rng = np.random.default_rng(seed)

    def make_split(size: int):
        x = rng.uniform(-np.pi, np.pi, size=(size, nqubits)).astype(np.float32)
        score = np.zeros(size, dtype=np.float32)
        score += np.cos(x[:, 0])
        if nqubits > 1:
            score += 0.8 * np.sin(x[:, 1])
        if nqubits > 2:
            score -= 0.6 * np.cos(x[:, 2])
        if nqubits > 3:
            score += 0.5 * np.sin(x[:, 0] - x[:, 3])
        if nqubits > 4:
            score += 0.3 * np.cos(np.sum(x[:, 4:], axis=1))
        y = (score > 0.0).astype(np.int32)
        return x, y

    train_x, train_y = make_split(train_size)
    test_x, test_y = make_split(test_size)
    return train_x, train_y, test_x, test_y


def run_self_contained_benchmark(
    nqubits: int = 4,
    teacher_layers: int = 4,
    student_layers: int = 2,
    n_iters: int = 300,
    batch_size: int = 64,
    lr: float = 0.05,
    temperature: float = 1.5,
    alpha: float = 0.4,
    train_size: int = 100,
    test_size: int = 20,
    seed: int = 73,
):
    """
    Run a fully self-contained QNNKD benchmark on a native synthetic task.
    """
    np.random.seed(seed)
    train_x, train_y, test_x, test_y = generate_periodic_demo_data(
        nqubits=nqubits,
        train_size=train_size,
        test_size=test_size,
        seed=seed,
    )

    teacher = QNNClassifier(nqubits, teacher_layers, 2, phase_encoder(nqubits))
    teacher_trainer = QNNTrainer(teacher, lr=lr)
    teacher_trainer.train(train_x, train_y, n_iters=n_iters, batch_size=batch_size, log_every=max(1, n_iters // 4))
    teacher_acc = teacher_trainer.evaluate(test_x, test_y, batch_size=batch_size)

    np.random.seed(seed)
    student = QNNClassifier(nqubits, student_layers, 2, phase_encoder(nqubits))
    student_trainer = QNNTrainer(student, lr=lr)
    student_trainer.train(train_x, train_y, n_iters=n_iters, batch_size=batch_size, log_every=max(1, n_iters // 4))
    plain_acc = student_trainer.evaluate(test_x, test_y, batch_size=batch_size)

    np.random.seed(seed)
    student_kd = QNNClassifier(nqubits, student_layers, 2, phase_encoder(nqubits))
    kd_trainer = QNNTrainer(student_kd, teacher=teacher, lr=lr, temperature=temperature, alpha=alpha)
    kd_trainer.train(train_x, train_y, teacher_x=train_x, n_iters=n_iters, batch_size=batch_size, log_every=max(1, n_iters // 4))
    kd_acc = kd_trainer.evaluate(test_x, test_y, batch_size=batch_size)

    return {
        "device_target": DEVICE_TARGET,
        "simulator_backend": SIMULATOR_BACKEND,
        "train_size": train_size,
        "test_size": test_size,
        "nqubits": nqubits,
        "teacher_layers": teacher_layers,
        "student_layers": student_layers,
        "n_iters": n_iters,
        "batch_size": batch_size,
        "lr": lr,
        "temperature": temperature,
        "alpha": alpha,
        "seed": seed,
        "teacher_acc": teacher_acc,
        "plain_acc": plain_acc,
        "kd_acc": kd_acc,
    }


def _parse_args():
    parser = argparse.ArgumentParser(description="Self-contained QNNKD benchmark.")
    parser.add_argument("--nqubits", type=int, default=4)
    parser.add_argument("--teacher-layers", type=int, default=4)
    parser.add_argument("--student-layers", type=int, default=2)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--train-size", type=int, default=100)
    parser.add_argument("--test-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=73)
    return parser.parse_args()


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = _parse_args()
    result = run_self_contained_benchmark(
        nqubits=args.nqubits,
        teacher_layers=args.teacher_layers,
        student_layers=args.student_layers,
        n_iters=args.iters,
        batch_size=args.batch_size,
        lr=args.lr,
        temperature=args.temperature,
        alpha=args.alpha,
        train_size=args.train_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    print("\n=== Self-contained benchmark summary ===")
    print(f"device_target={result['device_target']}")
    print(f"simulator_backend={result['simulator_backend']}")
    print(f"teacher_test_acc={result['teacher_acc']:.4f}")
    print(f"plain_student_test_acc={result['plain_acc']:.4f}")
    print(f"kd_student_test_acc={result['kd_acc']:.4f}")
