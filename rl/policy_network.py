from torch import nn
from rl.encoding import ACTION_SIZE


class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(19 * 8 * 8, 64),
            nn.Tanh(),
            nn.Linear(64, ACTION_SIZE),
        )

    def forward(self, observations):
        return self.network(observations)