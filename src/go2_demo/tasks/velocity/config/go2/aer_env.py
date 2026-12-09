import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardManager


class AERRewardManager(RewardManager):
    positive_terms = (
        "track_lin_vel_xy_exp",
        "track_ang_vel_z_exp",
        "energy_new_actual",
    )
    sigma_aux = 0.02

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        self._main_cols = [self.active_terms.index(name) for name in self.positive_terms]
        self._aux_cols = [i for i, name in enumerate(self.active_terms) if name not in self.positive_terms]

    def compute(self, dt: float) -> torch.Tensor:
        reward = super().compute(dt)

        main = self._step_reward[:, self._main_cols].sum(dim=1)
        aux = self._step_reward[:, self._aux_cols].sum(dim=1)

        aer_reward = (main * dt) * torch.exp((aux * dt) / self.sigma_aux)
        return reward.copy_(aer_reward)
    
    # def compute(self, dt: float) -> torch.Tensor:
    #     self._reward_buf[:] = 0.0
    #     positive_reward = torch.zeros_like(self._reward_buf)
    #     negative_reward = torch.zeros_like(self._reward_buf)
    #     for term_idx, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs)):
    #         if term_cfg.weight == 0.0:
    #             self._step_reward[:, term_idx] = 0.0
    #             continue

    #         value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight * dt
    #         self._episode_sums[name] += value 
    #         self._step_reward[:, term_idx] = value / dt

    #         if name in self.positive_terms:
    #             positive_reward += value
    #         else:
    #             negative_reward += value

    #     self._reward_buf[:] = positive_reward * torch.exp(negative_reward / self.sigma_aux)
    #     return self._reward_buf

class AERManagerBasedRLEnv(ManagerBasedRLEnv):
    def load_managers(self):
        super().load_managers()
        self.reward_manager = AERRewardManager(self.cfg.rewards, self)
        print("[INFO] AERRewardManager enabled")