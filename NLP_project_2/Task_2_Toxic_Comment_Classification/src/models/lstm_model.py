import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.config import DROPOUT


class LSTM(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_size,
        num_layers,
        output_size
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=DROPOUT if num_layers > 1 else 0,
            bidirectional=True
        )

        self.dropout = nn.Dropout(DROPOUT)

        self.fc = nn.Linear(
            hidden_size * 2,
            output_size
        )

    def forward(self, x):

        lengths = (x != 0).sum(dim=1)

        x = self.embedding(x)

        x = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(x)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        out = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        out = self.dropout(out)

        out = self.fc(out)

        return out
