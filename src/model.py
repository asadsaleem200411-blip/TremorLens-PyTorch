import torch
from torch import nn


class EarthquakeDepthNet(nn.Module):
    """Feedforward neural network for earthquake depth regression."""

    def __init__(
        self,
        input_size: int,
        hidden_layers: list[int] | None = None,
    ):
        super().__init__()

        if input_size <= 0:
            raise ValueError("input_size must be positive.")

        if hidden_layers is None:
            hidden_layers = [64, 32]

        if not hidden_layers or any(size <= 0 for size in hidden_layers):
            raise ValueError("Hidden layer sizes must be positive.")

        layers = []
        previous_size = input_size

        for hidden_size in hidden_layers:
            layers.append(nn.Linear(previous_size, hidden_size))
            layers.append(nn.ReLU())
            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
