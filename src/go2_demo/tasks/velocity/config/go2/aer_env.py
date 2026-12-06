import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardManager


class AERRewardManager(RewardManager):
    main_terms = (
        "track_lin_vel_xy_exp",
        "track_ang_vel_z_exp",
        "energy_new_actual",
    )
    sigma_aux = 0.02

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        self._main_cols = [self.active_terms.index(name) for name in self.main_terms]
        self._aux_cols = [i for i, name in enumerate(self.active_terms) if name not in self.main_terms]

    def compute(self, dt: float) -> torch.Tensor:
        reward = super().compute(dt)

        main = self._step_reward[:, self._main_cols].sum(dim=1)
        aux = self._step_reward[:, self._aux_cols].sum(dim=1)

        aer_reward = (main * dt) * torch.exp((aux * dt) / self.sigma_aux)
        return reward.copy_(aer_reward)

class AERManagerBasedRLEnv(ManagerBasedRLEnv):
    def load_managers(self):
        super().load_managers()
        self.reward_manager = AERRewardManager(self.cfg.rewards, self)
        print("[INFO] AERRewardManager enabled")