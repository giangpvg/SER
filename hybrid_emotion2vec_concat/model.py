"""Two projections, feature concatenation, one four-class MLP."""

import torch
from torch import nn


class ConcatMLP(nn.Module):
    def __init__(self, projection_dim=128, dropout=0.3):
        super().__init__()
        self.register_buffer("hybrid_mean", torch.zeros(288))
        self.register_buffer("hybrid_scale", torch.ones(288))
        self.register_buffer("emotion_mean", torch.zeros(1024))
        self.register_buffer("emotion_scale", torch.ones(1024))
        self.hybrid_projection = self._projection(288, projection_dim, dropout)
        self.emotion_projection = self._projection(1024, projection_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(2 * projection_dim, projection_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(projection_dim, 4),
        )

    @staticmethod
    def _projection(input_dim, output_dim, dropout):
        return nn.Sequential(nn.Linear(input_dim, output_dim), nn.LayerNorm(output_dim),
                             nn.ReLU(), nn.Dropout(dropout))

    def fit_scalers(self, features):
        """Call once using only the selected training rows."""
        from sklearn.preprocessing import StandardScaler

        for name, values in zip(("hybrid", "emotion"), features):
            scaler = StandardScaler().fit(values)
            getattr(self, f"{name}_mean").copy_(torch.as_tensor(scaler.mean_, dtype=torch.float32))
            getattr(self, f"{name}_scale").copy_(torch.as_tensor(scaler.scale_, dtype=torch.float32))

    def forward(self, hybrid, emotion):
        hybrid = self.hybrid_projection((hybrid - self.hybrid_mean) / self.hybrid_scale)
        emotion = self.emotion_projection((emotion - self.emotion_mean) / self.emotion_scale)
        return self.classifier(torch.cat((hybrid, emotion), dim=1))


def predict_proba(model, features, device="cpu"):
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(features[0]), 512):
            batch = [torch.as_tensor(values[start:start + 512], dtype=torch.float32, device=device)
                     for values in features]
            probabilities.append(model(*batch).softmax(dim=1).cpu())
    return torch.cat(probabilities).numpy()
