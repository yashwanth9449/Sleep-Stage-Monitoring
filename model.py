"""Model definition. Must be IDENTICAL to the SleepCNN class in the training notebook."""
import torch
import torch.nn as nn

N_CLASSES = 5


def conv_block(c_in, c_out, k, stride=1, pad=0):
    return [nn.Conv1d(c_in, c_out, k, stride=stride, padding=pad, bias=False),
            nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]


class SleepCNN(nn.Module):
    def __init__(self, dropout=0.5, n_classes=N_CLASSES):
        super().__init__()
        self.small = nn.Sequential(                       # fast rhythms
            *conv_block(1, 64, 50, stride=6, pad=24), nn.MaxPool1d(8, 8), nn.Dropout(dropout),
            *conv_block(64, 128, 8, pad=4),
            *conv_block(128, 128, 8, pad=4),
            nn.AdaptiveAvgPool1d(4))
        self.large = nn.Sequential(                       # slow rhythms
            *conv_block(1, 64, 400, stride=50, pad=200), nn.MaxPool1d(4, 4), nn.Dropout(dropout),
            *conv_block(64, 128, 6, pad=3),
            *conv_block(128, 128, 6, pad=3),
            nn.AdaptiveAvgPool1d(4))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(2 * 128 * 4, 128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, n_classes))

    def forward(self, x):                                 # x: (B, 1, 3000)
        return self.head(torch.cat([self.small(x), self.large(x)], dim=1))
