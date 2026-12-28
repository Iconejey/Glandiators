import torch
import torch.nn as nn
import torch.nn.functional as F

class ActorCritic(nn.Module):
    def __init__(self, obs_dim=41, act_dim=10, hidden_dim=256):
        super(ActorCritic, self).__init__()

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )

        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh()
        )
        self.actor_log_std = nn.Parameter(torch.full((act_dim,), -0.5))

        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, obs):
        feat = self.backbone(obs)
        mean = self.actor_mean(feat)
        value = self.critic(feat)
        return mean, self.actor_log_std, value

    def get_action_and_value(self, obs, action=None):
        feat = self.backbone(obs)
        mean = self.actor_mean(feat)
        value = self.critic(feat)

        log_std = torch.clamp(self.actor_log_std, -5.0, 2.0)
        std = torch.exp(log_std).expand_as(mean)

        dist = torch.distributions.Normal(mean, std, validate_args=False)

        if action is None:
            action = dist.sample()
            action = torch.clamp(action, -1.0, 1.0)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, value.squeeze(-1)

class ActorOnly(nn.Module):
    """Wrapper for ONNX export: takes observation, returns deterministic action mean."""
    def __init__(self, actor_critic):
        super(ActorOnly, self).__init__()
        self.backbone = actor_critic.backbone
        self.actor_mean = actor_critic.actor_mean

    def forward(self, obs):
        feat = self.backbone(obs)
        action = self.actor_mean(feat)
        return action

def export_to_onnx(actor_critic_model, output_file_path):
    actor_critic_model.eval()
    actor_only = ActorOnly(actor_critic_model).to('cpu')
    actor_only.eval()

    dummy_input = torch.randn(1, 41, dtype=torch.float32, device='cpu')

    torch.onnx.export(
        actor_only,
        dummy_input,
        output_file_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=['obs'],
        output_names=['action'],
        dynamic_axes={
            'obs': {0: 'batch_size'},
            'action': {0: 'batch_size'}
        }
    )
    print(f"ONNX model successfully exported to: {output_file_path}")

def load_from_onnx(actor_critic_model, onnx_filepath):
    """Loads matching actor and backbone weights from an existing exported ONNX file."""
    import onnx
    from onnx import numpy_helper
    onnx_model = onnx.load(onnx_filepath)
    state_dict = actor_critic_model.state_dict()
    loaded_keys = []
    for init in onnx_model.graph.initializer:
        if init.name in state_dict:
            arr = numpy_helper.to_array(init).copy()
            state_dict[init.name].copy_(torch.from_numpy(arr))
            loaded_keys.append(init.name)
    actor_critic_model.load_state_dict(state_dict)
    print(f"Successfully loaded {len(loaded_keys)} weight tensors from ONNX file: {onnx_filepath}")
    return loaded_keys

