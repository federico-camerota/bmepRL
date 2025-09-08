import torch

from agent.agent import SPRPolicy


class AdaptiveSPRPolicy(SPRPolicy):
    def __init__(self, policy_cfg, net_cfg):
        super().__init__(policy_cfg, net_cfg)

    def eas_params(self):
        return self.policy_network.eas_params()

    def reset_eas(self):
        self.policy_network.reset_eas()

    def load_checkpoint(self, checkpoint_file):
        self.policy_network.load_state_dict(torch.load(checkpoint_file), strict=False)
