"""Communication-delay-aware observation wrapper and control utilities."""
from __future__ import annotations
from collections import deque
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:
    gym = None
    spaces = None
    _GYM_ERROR = exc
else:
    _GYM_ERROR = None

def _require_gymnasium():
    if gym is None:
        raise ImportError("Install gymnasium with `pip install gymnasium`.") from _GYM_ERROR

class DelayAwarePlatoonEnv(gym.Env if gym is not None else object):
    """Fixed per-episode observation delay with appended previous action."""
    def __init__(self, base_env, max_delay=0.5):
        _require_gymnasium()
        super().__init__()
        self.base_env = base_env
        self.dt = float(base_env.dt)
        self.max_delay = float(max_delay)
        if self.max_delay < 0:
            raise ValueError("max_delay cannot be negative.")
        self.max_delay_steps = int(round(self.max_delay / self.dt))
        self.history = deque(maxlen=self.max_delay_steps + 1)
        self.previous_action = np.zeros(base_env.action_space.shape, dtype=np.float32)
        self.action_space = base_env.action_space
        augmented_dim = base_env.observation_space.shape[0] + base_env.action_space.shape[0]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(augmented_dim,), dtype=np.float32
        )
        self.delay_steps = 0

    def _get_delayed_observation(self):
        history_list = list(self.history)
        delayed_state = history_list[-(self.delay_steps + 1)]
        return np.concatenate([delayed_state, self.previous_action]).astype(np.float32)

    def reset(self, seed=None, options=None):
        observation, info = self.base_env.reset(seed=seed, options=options)
        super().reset(seed=seed)
        self.delay_steps = int(self.np_random.integers(0, self.max_delay_steps + 1))
        self.history.clear()
        for _ in range(self.max_delay_steps + 1):
            self.history.append(observation.copy())
        self.previous_action = np.zeros(self.action_space.shape, dtype=np.float32)
        info = dict(info)
        info["communication_delay_s"] = self.delay_steps * self.dt
        return self._get_delayed_observation(), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.base_env.step(action)
        self.history.append(observation.copy())
        self.previous_action = np.asarray(action, dtype=np.float32).copy()
        info = dict(info)
        info["communication_delay_s"] = self.delay_steps * self.dt
        return self._get_delayed_observation(), reward, terminated, truncated, info

def enforce_temporal_consistency(current_action, previous_action, delta=0.5,
                                 action_low=-3.0, action_high=2.0):
    """Limit the Euclidean norm of the action change, then apply bounds."""
    current = np.asarray(current_action, dtype=np.float32)
    previous = np.asarray(previous_action, dtype=np.float32)
    if current.shape != previous.shape:
        raise ValueError("current_action and previous_action shapes must match.")
    if delta <= 0:
        raise ValueError("delta must be positive.")
    difference = current - previous
    norm = float(np.linalg.norm(difference))
    if norm > delta:
        difference = difference * (float(delta) / (norm + 1e-8))
    return np.clip(previous + difference, action_low, action_high).astype(np.float32)

def collect_delay_aware_episodes(env, agent, episodes=10, max_steps=300,
                                 action_delta=0.5, seed=7000):
    """Run online control and return episode summaries plus transitions."""
    episode_results, transitions = [], []
    for episode in range(episodes):
        state, info = env.reset(seed=seed + episode)
        total_reward, actions, delays = 0.0, [], []
        terminated = truncated = False
        steps = 0
        while not (terminated or truncated) and steps < max_steps:
            proposed = agent.select_action(state)
            action = enforce_temporal_consistency(
                proposed, env.previous_action, delta=action_delta,
                action_low=env.action_space.low, action_high=env.action_space.high
            )
            next_state, reward, terminated, truncated, step_info = env.step(action)
            transitions.append({
                "state": np.asarray(state, dtype=np.float32).copy(),
                "action": action.copy(),
                "reward": float(reward),
                "next_state": np.asarray(next_state, dtype=np.float32).copy(),
                "done": bool(terminated or truncated),
                "delay_s": float(step_info["communication_delay_s"]),
            })
            total_reward += float(reward)
            actions.append(action.copy())
            delays.append(float(step_info["communication_delay_s"]))
            state = next_state
            steps += 1
        variations = (
            np.linalg.norm(np.diff(np.asarray(actions), axis=0), axis=1)
            if len(actions) > 1 else np.array([0.0])
        )
        episode_results.append({
            "episode": episode + 1,
            "total_reward": total_reward,
            "steps": steps,
            "mean_delay_s": float(np.mean(delays)) if delays else float("nan"),
            "max_action_variation": float(np.max(variations)),
        })
    return episode_results, transitions
