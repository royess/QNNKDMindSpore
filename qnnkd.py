"""
Quantum Neural Network Knowledge Distillation (QNNKD) using MindQuantum.
Adapted from TensorCircuit implementation.
"""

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

ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")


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
        sim = Simulator("mqvector", nqubits)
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


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(42)
    nqubits, nlayers, n_cats = 6, 2, 2
    N = 200

    # Synthetic dataset
    train_x = (np.random.randn(N, nqubits) * np.pi).astype(np.float32)
    train_y = np.random.randint(0, n_cats, N).astype(np.int32)
    test_x  = (np.random.randn(40, nqubits) * np.pi).astype(np.float32)
    test_y  = np.random.randint(0, n_cats, 40).astype(np.int32)

    # ── Standalone training ──
    print("=== Standalone training ===")
    student = QNNClassifier(nqubits, nlayers, n_cats, phase_encoder(nqubits))
    trainer = QNNTrainer(student, lr=0.05)
    trainer.train(train_x, train_y, n_iters=100, batch_size=32, log_every=25)
    print(f"Test accuracy: {trainer.evaluate(test_x, test_y):.4f}")

    # ── Knowledge distillation ──
    print("\n=== Knowledge distillation ===")
    teacher = QNNClassifier(nqubits + 2, nlayers + 1, n_cats, phase_encoder(nqubits + 2))
    # Pre-train teacher briefly
    teacher_train_x = (np.random.randn(N, nqubits + 2) * np.pi).astype(np.float32)
    teacher_test_x  = (np.random.randn(40, nqubits + 2) * np.pi).astype(np.float32)
    t_trainer = QNNTrainer(teacher, lr=0.05)
    t_trainer.train(teacher_train_x, train_y, n_iters=50, batch_size=32, log_every=25)

    student_kd = QNNClassifier(nqubits, nlayers, n_cats, phase_encoder(nqubits))
    kd_trainer = QNNTrainer(student_kd, teacher=teacher, lr=0.05, temperature=2.0, alpha=0.5)
    kd_trainer.train(train_x, train_y, teacher_x=teacher_train_x, n_iters=100, batch_size=32, log_every=25)
    print(f"KD student test accuracy: {kd_trainer.evaluate(test_x, test_y):.4f}")
