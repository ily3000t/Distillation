"""A CPU-only deployment boundary, identical for PPO teachers and students."""
import torch
from torch import nn

from .observations import ACTIONS, DIM


def actor(width):
    return nn.Sequential(nn.Linear(DIM, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, len(ACTIONS))).eval().requires_grad_(False)


def extract(model):
    policy = model.policy
    policy.set_training_mode(False)
    net = policy.mlp_extractor.policy_net
    result = actor(net[0].out_features)
    for target, source in ((result[0], net[0]), (result[2], net[2]), (result[4], policy.action_net)):
        target.load_state_dict(source.state_dict())
    with torch.inference_mode():
        probe = torch.linspace(-1, 1, DIM * 16).reshape(16, DIM)
        expected = policy.get_distribution(probe).distribution.logits
        torch.testing.assert_close(result(probe).log_softmax(-1), expected)
    return result


def load_actor(path, width):
    policy = actor(width)
    policy.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return policy


def greedy(policy, observation):
    return int(policy(torch.from_numpy(observation).unsqueeze(0)).argmax(dim=1).item())
