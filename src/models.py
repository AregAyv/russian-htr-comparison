import math

import torch
from torch import nn


# Convolutional part shared by all models: (B, 1, H, W) -> (B, 512, H/16, W/4)
def conv_backbone():
    return nn.Sequential(
        # Conv layer with 3x3 Kernel and padding=1

        #channels 1 -> 64, size -> H/2, W/2
        nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),

        # channels 64 -> 128, size -> H/4, W/4
        nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),

        # channels 128 -> 256, size -> H/8
        nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.MaxPool2d((2, 1), (2, 1)),

        # channels 256 -> 512, size -> H/16
        nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(512),
        nn.ReLU(inplace=True),
        nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(512),
        nn.ReLU(inplace=True),
        nn.MaxPool2d((2, 1), (2, 1)),

        # channels same, size same
        nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(512),
        nn.ReLU(inplace=True),
    )


# (B, 512, h, w) -> (B, w, 512 * h): one feature vector per column
def columns(f):
    b, c, h, w = f.shape
    f = f.permute(0, 3, 1, 2)
    return f.reshape(b, w, c * h)


# CRNN (Shi et al., 2015): CNN -> 2-layer BiLSTM -> linear layer, trained with CTC.
# Input (B, 1, H, W) -> logits (B, W/4, num_classes)
class CRNN(nn.Module):
    downsample = 4  # width reduction factor

    def __init__(self, num_classes, height=64, hidden=256, dropout=0.2):
        super().__init__()

        if height % 16 != 0:
            raise ValueError("height must be divisible by 16")

        self.cnn = conv_backbone()

        # two Dense layers
        feat_h = height // 16

        # size 512 * 4 = 2048 -> 256
        self.proj = nn.Linear(512 * feat_h, hidden)

        # size 256 -> 2 * 256 = 512
        self.rnn = nn.LSTM(hidden, hidden, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

        # size 512 -> 107
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):
        f = self.cnn(x)
        f = columns(f)

        f = self.proj(f)
        f = self.dropout(f)
        f, _ = self.rnn(f)
        f = self.dropout(f)

        return self.fc(f)

    def output_lengths(self, widths):
        return torch.clamp(widths // self.downsample, min=1)


# Fully convolutional model: the same CNN, then 1D convolutions along the width
# instead of the BiLSTM. Each step sees only its neighbours, no long context
class CNN(nn.Module):
    downsample = 4  # width reduction factor

    def __init__(self, num_classes, height=64, hidden=256, layers=8, kernel=5, dropout=0.2):
        super().__init__()

        if height % 16 != 0:
            raise ValueError("height must be divisible by 16")

        self.cnn = conv_backbone()

        # size 512 * 4 = 2048 -> 256
        feat_h = height // 16
        self.proj = nn.Linear(512 * feat_h, hidden)

        # 1D conv blocks, size stays 256
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.Sequential(
                nn.Conv1d(hidden, hidden, kernel_size=kernel, padding=kernel // 2, bias=False),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ))

        # size 256 -> 107
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        f = self.cnn(x)
        f = columns(f)
        f = self.proj(f)

        # Conv1d wants (B, channels, steps)
        f = f.transpose(1, 2)

        for block in self.blocks:
            f = f + block(f)  # residual: easier to train deep stacks

        f = f.transpose(1, 2)

        return self.fc(f)

    def output_lengths(self, widths):
        return torch.clamp(widths // self.downsample, min=1)


def positional_encoding(max_len, dim):
    position = torch.arange(max_len).unsqueeze(1)
    freq = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))

    pe = torch.zeros(max_len, dim)
    pe[:, 0::2] = torch.sin(position * freq)
    pe[:, 1::2] = torch.cos(position * freq)

    return pe


# Every step can look at all other steps at once (self-attention)
class Transformer(nn.Module):
    downsample = 4  # width reduction factor

    def __init__(self, num_classes, height=64, hidden=256, layers=4, heads=4, ff=768,
                 dropout=0.2, max_steps=512):
        super().__init__()

        if height % 16 != 0:
            raise ValueError("height must be divisible by 16")

        self.cnn = conv_backbone()

        # size 512 * 4 = 2048 -> 256
        feat_h = height // 16
        self.proj = nn.Linear(512 * feat_h, hidden)

        
        self.register_buffer("pe", positional_encoding(max_steps, hidden), persistent=False)
        self.dropout = nn.Dropout(dropout)

        
        layer = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=ff, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(hidden),
                                             enable_nested_tensor=False)

        # size 256 -> 107
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        f = self.cnn(x)
        f = columns(f)
        f = self.proj(f)

        steps = f.shape[1]
        f = f + self.pe[:steps]
        f = self.dropout(f)

        f = self.encoder(f)

        return self.fc(f)

    def output_lengths(self, widths):
        return torch.clamp(widths // self.downsample, min=1)


MODELS = {
    "crnn": CRNN,
    "cnn": CNN,
    "transformer": Transformer,
}


def build_model(name, num_classes, **kwargs):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}, available: {sorted(MODELS)}")

    model_class = MODELS[name]
    return model_class(num_classes, **kwargs)


def count_parameters(model):
    total = 0

    for p in model.parameters():
        if p.requires_grad:
            total += p.numel()

    return total