import torch
from torch import nn


# CRNN (Shi et al., 2015): CNN -> 2-layer BiLSTM -> linear layer, trained with CTC.
# Input (B, 1, H, W) -> logits (B, W/4, num_classes)
class CRNN(nn.Module):
    # width reduction factor
    downsample = 4  

    def __init__(self, num_classes, height=64, hidden=256, dropout=0.2):
        super().__init__()

        if height % 16 != 0:
            raise ValueError("height must be divisible by 16")

        self.cnn = nn.Sequential(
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

        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2)
        f = f.reshape(b, w, c * h)

        f = self.proj(f)
        f = self.dropout(f)
        f, _ = self.rnn(f)
        f = self.dropout(f)

        return self.fc(f)

    def output_lengths(self, widths):
        return torch.clamp(widths // self.downsample, min=1)


MODELS = {
    "crnn": CRNN,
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