"""Explicit experiment configuration; values mirror the supplied notebook."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path

@dataclass
class ExperimentConfig:
    seed: int = 42
    n_vehicles: int = 6
    dt_s: float = 0.1
    max_episode_steps: int = 500
    max_communication_delay_s: float = 0.5
    sac_gamma: float = 0.99
    sac_tau: float = 0.005
    sac_learning_rate: float = 3e-4
    sac_batch_size: int = 256
    replay_capacity: int = 200000
    maml_epochs: int = 20
    maml_inner_lr: float = 1e-4
    maml_inner_steps: int = 2
    maml_meta_lr: float = 1e-4
    maml_batch_size: int = 128
    delay_control_episodes: int = 10
    delay_control_max_steps: int = 300
    action_delta: float = 0.5

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path
