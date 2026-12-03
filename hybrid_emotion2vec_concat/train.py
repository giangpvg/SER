"""Fixed validation search with early stopping and no test access."""

import copy
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import torch
from torch import nn

from emotion2vec_baseline.classifier import compute_metrics
from emotion2vec_experiments.common import selection_key, training_mask
from hybrid_emotion2vec_concat.model import ConcatMLP, predict_proba


@dataclass(frozen=True)
class HeadConfig:
    train_policy: str
    projection_dim: int
    weight_decay: float
    dropout: float = 0.3
    learning_rate: float = 0.001
    label_smoothing: float = 0.05
    seed: int = 42


def candidates():
    return [HeadConfig(policy, dimension, decay) for policy, dimension, decay in
            product(("originals", "all"), (64, 128), (0.001, 0.01))]


def train_candidate(config, training, validation, args):
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    features, labels, frame = training
    mask = training_mask(frame, config.train_policy)
    selected = tuple(values[mask] for values in features)
    model = ConcatMLP(config.projection_dim, config.dropout)
    model.fit_scalers(selected)
    model.to(args.device)
    tensors = [torch.as_tensor(values, dtype=torch.float32, device=args.device) for values in selected]
    targets = torch.as_tensor(labels[mask], dtype=torch.long, device=args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    loss_function = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    generator = torch.Generator().manual_seed(config.seed)
    best_metrics, best_state, best_epoch = None, None, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(targets), generator=generator).to(args.device)
        total_loss = 0.0
        for indices in permutation.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(*(values[indices] for values in tensors)), targets[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * len(indices)
        probabilities = predict_proba(model, validation[0], args.device)
        metrics = compute_metrics(validation[1], probabilities.argmax(axis=1))
        history.append({"epoch": epoch, "train_loss": total_loss / len(targets), **metrics})
        if best_metrics is None or selection_key(metrics) > selection_key(best_metrics):
            best_metrics, best_epoch = metrics, epoch
            best_state = copy.deepcopy({key: value.cpu() for key, value in model.state_dict().items()})
        if epoch == 1 or epoch % 10 == 0:
            print(f"    epoch {epoch}: val={metrics['accuracy']:.4f}; "
                  f"best={best_metrics['accuracy']:.4f} @ {best_epoch}", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    return model, {"config": asdict(config), "best_epoch": best_epoch,
                   "training_samples": int(mask.sum()), **best_metrics}, history
