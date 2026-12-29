import torch
import torch.nn as nn
from torch.distributions.normal import Normal

class ActorCritic(nn.Module):
    def __init__(self, obs_dim=31, act_dim=10, hidden_dim=256):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        # Shared feature representation
        self.shared_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )

        # Actor head (outputs mean action in [-1, 1])
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, act_dim),
            nn.Tanh()
        )
        self.actor_log_std = nn.Parameter(torch.ones(act_dim) * -0.5)

        # Critic head (outputs scalar value V(s))
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
        # Small gain on output layers
        nn.init.orthogonal_(self.actor_head[-2].weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head[-1].weight, gain=1.0)

    def forward(self, obs):
        feat = self.shared_net(obs)
        action_mean = self.actor_head(feat)
        value = self.critic_head(feat)
        return action_mean, value

    def get_action_and_value(self, obs, action=None):
        feat = self.shared_net(obs)
        action_mean = self.actor_head(feat)
        value = self.critic_head(feat).squeeze(-1)

        std = self.actor_log_std.exp().expand_as(action_mean)
        dist = Normal(action_mean, std)

        if action is None:
            action = dist.rsample()
            action = torch.clamp(action, -1.0, 1.0)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return action, log_prob, entropy, value

    def get_deterministic_action(self, obs):
        feat = self.shared_net(obs)
        return self.actor_head(feat)


class ActorInference(nn.Module):
    def __init__(self, actor_critic: ActorCritic):
        super().__init__()
        self.shared_net = actor_critic.shared_net
        self.actor_head = actor_critic.actor_head

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        feat = self.shared_net(observation)
        action = self.actor_head(feat)
        return action


def export_to_onnx(model: ActorCritic, output_path: str):
    model.eval()
    inference_net = ActorInference(model).cpu().eval()
    dummy_input = torch.zeros(1, model.obs_dim, dtype=torch.float32)

    torch.onnx.export(
        inference_net,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=['observation'],
        output_names=['action']
    )
    print(f"Successfully exported ONNX model to {output_path}")
