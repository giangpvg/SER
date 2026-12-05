"""Three tokens: learned CLS, projected Hybrid and projected Emotion2Vec."""

import torch
from torch import nn


class BranchTransformer(nn.Module):
    def __init__(self, dimension=128, layers=1, heads=4, dropout=0.3):
        super().__init__()
        if dimension <= 0 or heads <= 0 or layers <= 0 or dimension % heads:
            raise ValueError("Positive dimensions/layers required; dimension must divide by heads.")
        for name, size in (("hybrid", 288), ("emotion", 1024)):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_scale", torch.ones(size))
        self.hybrid_projection = nn.Sequential(nn.Linear(288, dimension), nn.LayerNorm(dimension))
        self.emotion_projection = nn.Sequential(nn.Linear(1024, dimension), nn.LayerNorm(dimension))
        self.cls_token = nn.Parameter(torch.empty(1, 1, dimension))
        self.type_embedding = nn.Parameter(torch.empty(1, 3, dimension))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.type_embedding, std=0.02)
        self.input_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dimension, nhead=heads, dim_feedforward=dimension * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(dimension),
                                             enable_nested_tensor=False)
        # TransformerEncoder clones its initial layer; initialize each layer independently.
        for block in self.encoder.layers:
            for parameter in block.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(dimension, 4))

    def fit_scalers(self, features):
        from sklearn.preprocessing import StandardScaler

        for name, values in zip(("hybrid", "emotion"), features):
            scaler = StandardScaler().fit(values)
            getattr(self, f"{name}_mean").copy_(torch.as_tensor(scaler.mean_, dtype=torch.float32))
            getattr(self, f"{name}_scale").copy_(torch.as_tensor(scaler.scale_, dtype=torch.float32))

    def branch_tokens(self, hybrid, emotion):
        hybrid = self.hybrid_projection((hybrid - self.hybrid_mean) / self.hybrid_scale)
        emotion = self.emotion_projection((emotion - self.emotion_mean) / self.emotion_scale)
        cls = self.cls_token.expand(len(hybrid), -1, -1)
        tokens = torch.cat((cls, hybrid[:, None], emotion[:, None]), dim=1)
        # These embeddings identify feature sources, rather than audio time positions.
        return self.input_dropout(tokens + self.type_embedding)

    def forward(self, hybrid, emotion):
        encoded = self.encoder(self.branch_tokens(hybrid, emotion))
        return self.classifier(encoded[:, 0])
