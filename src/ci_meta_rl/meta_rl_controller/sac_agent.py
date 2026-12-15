"""
Soft Actor-Critic implementation extracted and refactored from the
CI-Meta-RL research notebook.

Architecture preserved from the notebook:
- Actor: state_dim -> 256 -> 256 -> mean/log_std heads
- Critic: (state_dim + action_dim) -> 256 -> 256 -> 1
- Twin critics and target critics
- Automatic entropy-temperature adjustment
- Replay buffer capacity default: 200,000
- gamma=0.99, tau=0.005, learning_rate=3e-4

The notebook actor used tanh(action) * 2.0. The implementation retains
that as the default for compatibility, while allowing explicit per-dimension
action bounds. For the supplied MixedPlatoonEnv, action bounds are [-3, 2],
so callers should pass env.action_space.low/high if full range is intended.
"""

from __future__ import annotations

import random
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def get_device(device: Optional[str | torch.device] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float = 2.0,
        action_low: Optional[np.ndarray] = None,
        action_high: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)

        self.network = nn.Sequential(
            nn.Linear(self.state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.mean = nn.Linear(256, self.action_dim)
        self.log_std = nn.Linear(256, self.action_dim)

        if action_low is None or action_high is None:
            low = np.full(self.action_dim, -float(max_action), dtype=np.float32)
            high = np.full(self.action_dim, float(max_action), dtype=np.float32)
        else:
            low = np.asarray(action_low, dtype=np.float32).reshape(-1)
            high = np.asarray(action_high, dtype=np.float32).reshape(-1)
            if low.shape != (self.action_dim,) or high.shape != (self.action_dim,):
                raise ValueError("Action bounds must match action_dim.")
            if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
                raise ValueError("Action bounds must be finite.")
            if np.any(high <= low):
                raise ValueError("Each action_high must exceed action_low.")

        self.register_buffer("action_scale", torch.tensor((high - low) / 2.0))
        self.register_buffer("action_bias", torch.tensor((high + low) / 2.0))

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.network(state)
        mean = self.mean(features)
        log_std = torch.clamp(self.log_std(features), -20.0, 2.0)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)

        raw_action = normal.rsample()
        squashed = torch.tanh(raw_action)
        action = squashed * self.action_scale + self.action_bias

        # Tanh correction plus affine action-scale correction.
        log_prob = normal.log_prob(raw_action)
        log_prob -= torch.log(1.0 - squashed.pow(2) + 1e-6)
        log_prob -= torch.log(self.action_scale.abs() + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob

    def deterministic(self, state: torch.Tensor) -> torch.Tensor:
        features = self.network(state)
        squashed = torch.tanh(self.mean(features))
        return squashed * self.action_scale + self.action_bias


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(int(state_dim) + int(action_dim), 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([state, action], dim=1)
        return self.network(combined)


class ReplayBuffer:
    def __init__(self, capacity: int = 200_000, seed: Optional[int] = None) -> None:
        if capacity <= 0:
            raise ValueError("Replay-buffer capacity must be positive.")
        self.buffer = deque(maxlen=int(capacity))
        self._rng = random.Random(seed)

    def add(self, state, action, reward, next_state, done) -> None:
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        next_state = np.asarray(next_state, dtype=np.float32).reshape(-1)
        if state.shape != next_state.shape:
            raise ValueError("state and next_state dimensions must match.")
        if not np.isfinite(state).all() or not np.isfinite(next_state).all():
            raise ValueError("State contains non-finite values.")
        if not np.isfinite(action).all() or not np.isfinite(float(reward)):
            raise ValueError("Action/reward contains non-finite values.")
        self.buffer.append((state, action, float(reward), next_state, float(bool(done))))

    def sample(self, batch_size: int, device: torch.device):
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"Replay buffer has {len(self.buffer)} transitions; "
                f"{batch_size} required."
            )
        batch = self._rng.sample(list(self.buffer), int(batch_size))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(actions), dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(rewards), dtype=torch.float32, device=device).unsqueeze(1),
            torch.as_tensor(np.asarray(next_states), dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(dones), dtype=torch.float32, device=device).unsqueeze(1),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class SACAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        gamma: float = 0.99,
        tau: float = 0.005,
        learning_rate: float = 3e-4,
        max_action: float = 2.0,
        action_low: Optional[np.ndarray] = None,
        action_high: Optional[np.ndarray] = None,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        if self.state_dim <= 0 or self.action_dim <= 0:
            raise ValueError("state_dim and action_dim must be positive.")
        if not (0.0 < gamma <= 1.0):
            raise ValueError("gamma must be in (0, 1].")
        if not (0.0 < tau <= 1.0):
            raise ValueError("tau must be in (0, 1].")

        self.device = get_device(device)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.actor = Actor(
            self.state_dim, self.action_dim, max_action,
            action_low=action_low, action_high=action_high
        ).to(self.device)
        self.critic1 = Critic(self.state_dim, self.action_dim).to(self.device)
        self.critic2 = Critic(self.state_dim, self.action_dim).to(self.device)
        self.target_critic1 = Critic(self.state_dim, self.action_dim).to(self.device)
        self.target_critic2 = Critic(self.state_dim, self.action_dim).to(self.device)

        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=learning_rate)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=learning_rate)

        self.target_entropy = -float(self.action_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=learning_rate)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _state_tensor(self, state) -> torch.Tensor:
        array = np.asarray(state, dtype=np.float32)
        if array.shape != (self.state_dim,):
            raise ValueError(
                f"Expected state shape ({self.state_dim},), got {array.shape}. "
                "Check that the policy and environment observation dimensions match."
            )
        if not np.isfinite(array).all():
            raise ValueError("State contains NaN or infinite values.")
        return torch.as_tensor(array, dtype=torch.float32, device=self.device).unsqueeze(0)

    def select_action(self, state, evaluate: bool = False) -> np.ndarray:
        state_tensor = self._state_tensor(state)
        with torch.no_grad():
            if evaluate:
                action = self.actor.deterministic(state_tensor)
            else:
                action, _ = self.actor(state_tensor)
        return action.cpu().numpy()[0].astype(np.float32)

    def update(self, replay_buffer: ReplayBuffer, batch_size: int = 256) -> dict[str, float]:
        states, actions, rewards, next_states, dones = replay_buffer.sample(
            batch_size, self.device
        )
        if states.shape[1] != self.state_dim or next_states.shape[1] != self.state_dim:
            raise ValueError("Replay-buffer state dimension does not match SACAgent.")
        if actions.shape[1] != self.action_dim:
            raise ValueError("Replay-buffer action dimension does not match SACAgent.")

        with torch.no_grad():
            next_actions, next_log_prob = self.actor(next_states)
            target_q1 = self.target_critic1(next_states, next_actions)
            target_q2 = self.target_critic2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha.detach() * next_log_prob
            target_value = rewards + (1.0 - dones) * self.gamma * target_q

        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)
        critic1_loss = F.mse_loss(current_q1, target_value)
        critic2_loss = F.mse_loss(current_q2, target_value)

        self.critic1_optimizer.zero_grad(set_to_none=True)
        critic1_loss.backward()
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad(set_to_none=True)
        critic2_loss.backward()
        self.critic2_optimizer.step()

        new_actions, log_prob = self.actor(states)
        min_q = torch.min(
            self.critic1(states, new_actions),
            self.critic2(states, new_actions)
        )
        actor_loss = (self.alpha.detach() * log_prob - min_q).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = -(
            self.log_alpha * (log_prob.detach() + self.target_entropy)
        ).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            for target, source in (
                (self.target_critic1, self.critic1),
                (self.target_critic2, self.critic2),
            ):
                for target_param, source_param in zip(target.parameters(), source.parameters()):
                    target_param.mul_(1.0 - self.tau).add_(self.tau * source_param)

        return {
            "actor_loss": float(actor_loss.detach().cpu()),
            "critic1_loss": float(critic1_loss.detach().cpu()),
            "critic2_loss": float(critic2_loss.detach().cpu()),
            "alpha_loss": float(alpha_loss.detach().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
        }

    def save_checkpoint(
        self,
        path: str | Path,
        replay_buffer: Optional[ReplayBuffer] = None,
        extra: Optional[dict] = None,
    ) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "gamma": self.gamma,
            "tau": self.tau,
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic1_optimizer": self.critic1_optimizer.state_dict(),
            "critic2_optimizer": self.critic2_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "extra": extra or {},
        }
        torch.save(checkpoint, destination)
        return destination

    def load_checkpoint(self, path: str | Path, load_optimizers: bool = True) -> dict:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if checkpoint["state_dim"] != self.state_dim or checkpoint["action_dim"] != self.action_dim:
            raise ValueError(
                "Checkpoint dimensions do not match this agent: "
                f"checkpoint=({checkpoint['state_dim']}, {checkpoint['action_dim']}), "
                f"agent=({self.state_dim}, {self.action_dim})."
            )
        for name in ("actor", "critic1", "critic2", "target_critic1", "target_critic2"):
            getattr(self, name).load_state_dict(checkpoint[name])
        with torch.no_grad():
            self.log_alpha.copy_(checkpoint["log_alpha"].to(self.device))
        if load_optimizers:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
            self.critic1_optimizer.load_state_dict(checkpoint["critic1_optimizer"])
            self.critic2_optimizer.load_state_dict(checkpoint["critic2_optimizer"])
            self.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer"])
        return checkpoint.get("extra", {})
