import torch
from torch.distributions import Categorical
from rl.encoding import encode_action
from rl.policy_network import PolicyNetwork


class PolicyAgent:
    def __init__(self):
        self.policy = PolicyNetwork()

    def action_distribution(self, observation, legal_actions):
        if not legal_actions:
            raise ValueError("There are no legal actions to choose from.")

        action_ids = torch.tensor(
            [encode_action(action) for action in legal_actions],
            dtype=torch.long,
        )

        logits = self.policy(observation.unsqueeze(0))[0]
        legal_logits = logits[action_ids]
        
        return Categorical(logits=legal_logits)

    def choose_action(self, observation, legal_actions):
        with torch.no_grad():
            distribution = self.action_distribution(
                observation,
                legal_actions,
            )
            chosen_index = distribution.sample().item()

        return legal_actions[chosen_index]

    def policy_loss(self, decisions, reward):
        if reward is None:
            raise ValueError("A terminal reward is required.")

        if not decisions or reward == 0:
            return None

        losses = []

        for decision in decisions:
            legal_actions = decision["legal_actions"]

            distribution = self.action_distribution(
                decision["observation"],
                legal_actions,
            )

            chosen_index = legal_actions.index(decision["action"])

            log_probability = distribution.log_prob(
                torch.tensor(chosen_index, dtype=torch.long)
            )

            losses.append(-reward * log_probability)

        return torch.stack(losses).sum()