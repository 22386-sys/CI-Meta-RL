"""Source extraction from the original CI-Meta-RL Colab notebook.

IMPORTANT: This first-pass extraction preserves the notebook code and its
cell order. It is not yet a standalone importable implementation: some
cells depend on variables, classes, and trained objects created in earlier
cells. See docs/NOTEBOOK_EXECUTION_ORDER.md before running or refactoring.
"""


# ========================================================================
# ORIGINAL NOTEBOOK CELL 65
# ========================================================================

# ==========================================
# STEP 2F.1: DELAY-AWARE PLATOONING ENVIRONMENT
# ==========================================

import numpy as np
import gymnasium as gym
from collections import deque

class DelayAwarePlatoonEnv(gym.Env):

    def __init__(self, base_env, max_delay=0.5):

        super().__init__()

        self.base_env = base_env
        self.dt = base_env.dt

        self.max_delay = max_delay

        self.max_delay_steps = int(
            round(max_delay / self.dt)
        )

        self.history = deque(
            maxlen=self.max_delay_steps + 1
        )

        self.previous_action = np.zeros(
            base_env.action_space.shape,
            dtype=np.float32
        )

        self.action_space = base_env.action_space

        # Delayed physical state + previous control action
        augmented_dim = (
            base_env.observation_space.shape[0]
            + base_env.action_space.shape[0]
        )

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(augmented_dim,),
            dtype=np.float32
        )

        self.delay_steps = 0

    def _get_delayed_observation(self):

        history_list = list(self.history)

        delayed_state = history_list[
            -(self.delay_steps + 1)
        ]

        return np.concatenate([
            delayed_state,
            self.previous_action
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):

        observation, info = self.base_env.reset(
            seed=seed,
            options=options
        )

        # Random delay between 0 and 0.5 seconds
        self.delay_steps = self.np_random.integers(
            0,
            self.max_delay_steps + 1
        )

        # Initialise observation history
        self.history.clear()

        for _ in range(self.max_delay_steps + 1):
            self.history.append(observation.copy())

        self.previous_action = np.zeros(
            self.action_space.shape,
            dtype=np.float32
        )

        info = dict(info)
        info["communication_delay_s"] = (
            self.delay_steps * self.dt
        )

        return self._get_delayed_observation(), info

    def step(self, action):

        observation, reward, terminated, truncated, info = (
            self.base_env.step(action)
        )

        # Store the newly received physical observation
        self.history.append(observation.copy())

        # Retain the preceding control action
        self.previous_action = np.asarray(
            action, dtype=np.float32
        ).copy()

        info = dict(info)
        info["communication_delay_s"] = (
            self.delay_steps * self.dt
        )

        delayed_observation = (
            self._get_delayed_observation()
        )

        return (
            delayed_observation,
            reward,
            terminated,
            truncated,
            info
        )


print("Delay-aware environment class created.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 67
# ========================================================================

# ==========================================
# INITIALISE DELAY-AWARE ENVIRONMENT
# ==========================================

if "env" not in globals():
    raise NameError("Complete Step 2A first.")

delay_env = DelayAwarePlatoonEnv(
    base_env=env,
    max_delay=0.5
)

state, info = delay_env.reset(seed=42)

print("DELAY-AWARE ENVIRONMENT INITIALISED")
print("------------------------------------")

print("Original state dimensions:",
      env.observation_space.shape)

print("Delay-aware state dimensions:",
      delay_env.observation_space.shape)

print("Action dimensions:",
      delay_env.action_space.shape)

print("Communication delay:",
      info["communication_delay_s"], "seconds")

print("\nInitial observation:")
print(state)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 68
# ========================================================================

# ==========================================
# COMMUNICATION DELAY VERIFICATION
# ==========================================

delay_results = []

for episode in range(20):

    state, info = delay_env.reset(
        seed=100 + episode
    )

    delay_results.append(
        info["communication_delay_s"]
    )

print("COMMUNICATION DELAY TEST")
print("-------------------------")

print("Minimum delay:",
      min(delay_results), "seconds")

print("Maximum delay:",
      max(delay_results), "seconds")

print("Observed delay values:",
      sorted(set(delay_results)))

print("\nDelay distribution:")
print(
    np.unique(
        delay_results,
        return_counts=True
    )
)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 69
# ========================================================================

# ==========================================
# COMMUNICATION DELAY VERIFICATION
# ==========================================

delay_results = []

for episode in range(20):

    state, info = delay_env.reset(
        seed=100 + episode
    )

    delay_results.append(
        info["communication_delay_s"]
    )

print("COMMUNICATION DELAY TEST")
print("-------------------------")

print("Minimum delay:",
      min(delay_results), "seconds")

print("Maximum delay:",
      max(delay_results), "seconds")

print("Observed delay values:",
      sorted(set(delay_results)))

print("\nDelay distribution:")
print(
    np.unique(
        delay_results,
        return_counts=True
    )
)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 70
# ========================================================================

# ==========================================
# INITIALISE DELAY-AWARE SAC AGENT
# ==========================================

delay_state_dim = (
    delay_env.observation_space.shape[0]
)

delay_action_dim = (
    delay_env.action_space.shape[0]
)

delay_sac_agent = SACAgent(
    state_dim=delay_state_dim,
    action_dim=delay_action_dim
)

delay_replay_buffer = ReplayBuffer(
    capacity=200000
)

print("DELAY-AWARE SAC AGENT INITIALISED")
print("---------------------------------")

print("State dimensions:", delay_state_dim)
print("Action dimensions:", delay_action_dim)

# Test action generation
test_state, _ = delay_env.reset(seed=42)

test_action = delay_sac_agent.select_action(
    test_state
)

print("\nGenerated acceleration commands:")
print(test_action)

print("Action shape:", test_action.shape)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 71
# ========================================================================

# ==========================================
# TEMPORAL CONSISTENCY ENFORCEMENT
# ==========================================

def enforce_temporal_consistency(
    current_action,
    previous_action,
    delta=0.5
):

    current_action = np.asarray(
        current_action, dtype=np.float32
    )

    previous_action = np.asarray(
        previous_action, dtype=np.float32
    )

    action_difference = (
        current_action - previous_action
    )

    difference_norm = np.linalg.norm(
        action_difference
    )

    if difference_norm > delta:

        action_difference = (
            action_difference
            * delta / (difference_norm + 1e-8)
        )

    constrained_action = (
        previous_action + action_difference
    )

    return np.clip(
        constrained_action,
        -3.0,
        2.0
    )


# Test the constraint
previous_action = np.array([0.0, 0.0, 0.0])

proposed_action = np.array([2.0, -2.0, 1.5])

constrained_action = enforce_temporal_consistency(
    proposed_action,
    previous_action,
    delta=0.5
)

print("Proposed action:", proposed_action)
print("Constrained action:", constrained_action)

print(
    "Action variation:",
    np.linalg.norm(
        constrained_action - previous_action
    )
)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 73
# ========================================================================

# ==========================================
# STEP 2G.1: ONLINE CONTROL CONFIGURATION
# ==========================================

import numpy as np
import pandas as pd

if "delay_env" not in globals():
    raise NameError("Complete Step 2F.2 first.")

if "delay_sac_agent" not in globals():
    raise NameError("Complete Step 2F.4 first.")

if "enforce_temporal_consistency" not in globals():
    raise NameError("Complete Step 2F.5 first.")

NUM_EPISODES = 10
MAX_STEPS = 300
ACTION_DELTA = 0.5

delay_training_data = []
delay_episode_results = []

print("ONLINE CONTROL CONFIGURATION")
print("-----------------------------")
print("Episodes:", NUM_EPISODES)
print("Maximum steps:", MAX_STEPS)
print("Maximum action variation:", ACTION_DELTA)
print("Maximum communication delay: 0.5 seconds")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 75
# ========================================================================

# ==========================================
# STEP 2G.2: DELAY-AWARE ONLINE CONTROL LOOP
# ==========================================

for episode in range(NUM_EPISODES):

    state, info = delay_env.reset(
        seed=7000 + episode
    )

    episode_reward = 0.0
    episode_steps = 0
    episode_actions = []
    episode_delays = []

    terminated = False
    truncated = False

    while not (terminated or truncated):

        # 1. Generate SAC control action
        proposed_action = delay_sac_agent.select_action(state)

        proposed_action = np.asarray(
            proposed_action,
            dtype=np.float32
        ).reshape(delay_env.action_space.shape)

        # 2. Retrieve previous action
        previous_action = delay_env.previous_action.copy()

        # 3. Enforce temporal consistency
        action = enforce_temporal_consistency(
            proposed_action,
            previous_action,
            delta=ACTION_DELTA
        )

        # 4. Apply physical action-space limits
        action = np.clip(
            action,
            delay_env.action_space.low,
            delay_env.action_space.high
        ).astype(np.float32)

        # 5. Interact with environment
        next_state, reward, terminated, truncated, info = (
            delay_env.step(action)
        )

        # 6. Store transition
        transition = {
            "state": np.asarray(state).copy(),
            "action": action.copy(),
            "reward": float(reward),
            "next_state": np.asarray(next_state).copy(),
            "done": bool(terminated or truncated),
            "delay_s": float(info["communication_delay_s"])
        }

        delay_training_data.append(transition)

        episode_reward += float(reward)
        episode_steps += 1

        episode_actions.append(action.copy())
        episode_delays.append(
            info["communication_delay_s"]
        )

        state = next_state

        if episode_steps >= MAX_STEPS:
            break

    # 7. Record episode performance
    action_array = np.asarray(episode_actions)

    action_variations = (
        np.linalg.norm(
            np.diff(action_array, axis=0),
            axis=1
        )
        if len(action_array) > 1
        else np.array([0.0])
    )

    result = {
        "episode": episode + 1,
        "total_reward": episode_reward,
        "steps": episode_steps,
        "mean_delay_s": np.mean(episode_delays),
        "max_action_variation": np.max(action_variations)
    }

    delay_episode_results.append(result)

    print(
        f"Episode {episode + 1}/{NUM_EPISODES} | "
        f"Reward: {episode_reward:.3f} | "
        f"Steps: {episode_steps} | "
        f"Mean delay: {np.mean(episode_delays):.3f}s"
    )

print("\nONLINE CONTROL DATA COLLECTION COMPLETED.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 77
# ========================================================================

# ==========================================================
# STEP 2H: DELAY-AWARE SOFT ACTOR-CRITIC TRAINING
# ==========================================================

import numpy as np
import torch
import torch.nn.functional as F
import random
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------

DEVICE = device
BATCH_SIZE = 128
TRAINING_UPDATES = 1000
GAMMA = 0.99
TAU = 0.005
ALPHA = 0.2

agent = delay_sac_agent

# ----------------------------------------------------------
# 2. CHECK REQUIRED COMPONENTS
# ----------------------------------------------------------

required_attributes = [
    "actor",
    "critic1",
    "critic2",
    "target_critic1",
    "target_critic2"
]

missing = [
    name for name in required_attributes
    if not hasattr(agent, name)
]

if missing:
    raise AttributeError(
        "Your SACAgent is missing: "
        + ", ".join(missing)
        + ". Please share your SACAgent class before training."
    )

# Locate critic optimizers
optimizer1 = getattr(agent, "critic1_optimizer", None)
optimizer2 = getattr(agent, "critic2_optimizer", None)

combined_optimizer = getattr(
    agent, "critic_optimizer", None
)

if optimizer1 is None or optimizer2 is None:
    if combined_optimizer is None:
        raise AttributeError(
            "Critic optimizers were not found. "
            "Please share your SACAgent class."
        )

# Locate actor optimizer
actor_optimizer = getattr(
    agent, "actor_optimizer", None
)

if actor_optimizer is None:
    raise AttributeError(
        "Actor optimizer not found. "
        "Please share your SACAgent class."
    )

# ----------------------------------------------------------
# 3. VALIDATE COLLECTED TRANSITIONS
# ----------------------------------------------------------

if "delay_training_data" not in globals():
    raise NameError("Run Step 2G.2 first.")

if len(delay_training_data) < BATCH_SIZE:
    raise ValueError(
        f"Only {len(delay_training_data)} transitions available. "
        f"At least {BATCH_SIZE} are required."
    )

print("Delay-aware SAC components verified.")
print("Collected transitions:", len(delay_training_data))

# ----------------------------------------------------------
# 4. CONVERT TRANSITIONS INTO TENSORS
# ----------------------------------------------------------

def sample_delay_batch(batch_size):

    samples = random.sample(
        delay_training_data,
        batch_size
    )

    states = torch.as_tensor(
        np.asarray([x["state"] for x in samples]),
        dtype=torch.float32,
        device=DEVICE
    )

    actions = torch.as_tensor(
        np.asarray([x["action"] for x in samples]),
        dtype=torch.float32,
        device=DEVICE
    )

    rewards = torch.as_tensor(
        np.asarray([x["reward"] for x in samples]),
        dtype=torch.float32,
        device=DEVICE
    ).reshape(-1, 1)

    next_states = torch.as_tensor(
        np.asarray([x["next_state"] for x in samples]),
        dtype=torch.float32,
        device=DEVICE
    )

    dones = torch.as_tensor(
        np.asarray([x["done"] for x in samples]),
        dtype=torch.float32,
        device=DEVICE
    ).reshape(-1, 1)

    return states, actions, rewards, next_states, dones


# ----------------------------------------------------------
# 5. SOFT TARGET NETWORK UPDATE
# ----------------------------------------------------------

def soft_update(target, source, tau):

    with torch.no_grad():

        for target_param, source_param in zip(
            target.parameters(),
            source.parameters()
        ):

            target_param.mul_(1.0 - tau)
            target_param.add_(tau * source_param)


# ----------------------------------------------------------
# 6. TRAINING HISTORY
# ----------------------------------------------------------

critic1_losses = []
critic2_losses = []
actor_losses = []
training_rewards = []

print("\nSTARTING DELAY-AWARE SAC TRAINING")
print("----------------------------------")

# ----------------------------------------------------------
# 7. SAC OPTIMISATION LOOP
# ----------------------------------------------------------

for update in range(TRAINING_UPDATES):

    states, actions, rewards, next_states, dones = (
        sample_delay_batch(BATCH_SIZE)
    )

    # ----------------------------------
    # A. TARGET Q-VALUE
    # ----------------------------------

    with torch.no_grad():

        next_actions, next_log_prob = (
            agent.actor(next_states)
        )

        target_q1 = agent.target_critic1(
            next_states, next_actions
        )

        target_q2 = agent.target_critic2(
            next_states, next_actions
        )

        minimum_target_q = torch.minimum(
            target_q1, target_q2
        )

        target_q = rewards + GAMMA * (
            1.0 - dones
        ) * (
            minimum_target_q - ALPHA * next_log_prob
        )

    # ----------------------------------
    # B. UPDATE CRITIC NETWORKS
    # ----------------------------------

    current_q1 = agent.critic1(
        states, actions
    )

    current_q2 = agent.critic2(
        states, actions
    )

    loss_q1 = F.mse_loss(
        current_q1, target_q
    )

    loss_q2 = F.mse_loss(
        current_q2, target_q
    )

    if optimizer1 is not None and optimizer2 is not None:

        optimizer1.zero_grad()
        loss_q1.backward()
        optimizer1.step()

        optimizer2.zero_grad()
        loss_q2.backward()
        optimizer2.step()

    else:

        combined_optimizer.zero_grad()
        (loss_q1 + loss_q2).backward()
        combined_optimizer.step()

    # ----------------------------------
    # C. UPDATE ACTOR NETWORK
    # ----------------------------------

    for parameter in agent.critic1.parameters():
        parameter.requires_grad_(False)

    for parameter in agent.critic2.parameters():
        parameter.requires_grad_(False)

    new_actions, log_prob = agent.actor(states)

    q1_policy = agent.critic1(
        states, new_actions
    )

    q2_policy = agent.critic2(
        states, new_actions
    )

    minimum_q = torch.minimum(
        q1_policy, q2_policy
    )

    actor_loss = (
        ALPHA * log_prob - minimum_q
    ).mean()

    actor_optimizer.zero_grad()
    actor_loss.backward()
    actor_optimizer.step()

    for parameter in agent.critic1.parameters():
        parameter.requires_grad_(True)

    for parameter in agent.critic2.parameters():
        parameter.requires_grad_(True)

    # ----------------------------------
    # D. UPDATE TARGET CRITICS
    # ----------------------------------

    soft_update(
        agent.target_critic1,
        agent.critic1,
        TAU
    )

    soft_update(
        agent.target_critic2,
        agent.critic2,
        TAU
    )

    # ----------------------------------
    # E. RECORD TRAINING METRICS
    # ----------------------------------

    critic1_losses.append(loss_q1.item())
    critic2_losses.append(loss_q2.item())
    actor_losses.append(actor_loss.item())

    if update % 100 == 0:

        print(
            f"Update {update:04d}/{TRAINING_UPDATES} | "
            f"Q1: {loss_q1.item():.5f} | "
            f"Q2: {loss_q2.item():.5f} | "
            f"Actor: {actor_loss.item():.5f}"
        )

print("\nDELAY-AWARE SAC TRAINING COMPLETED.")

# ----------------------------------------------------------
# 8. PLOT TRAINING CONVERGENCE
# ----------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(critic1_losses)
axes[0].set_title("Critic 1 Loss")
axes[0].set_xlabel("Training Update")
axes[0].set_ylabel("MSE Loss")

axes[1].plot(critic2_losses)
axes[1].set_title("Critic 2 Loss")
axes[1].set_xlabel("Training Update")
axes[1].set_ylabel("MSE Loss")

axes[2].plot(actor_losses)
axes[2].set_title("Actor Loss")
axes[2].set_xlabel("Training Update")
axes[2].set_ylabel("Actor Loss")

for ax in axes:
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# 9. FINAL TRAINING SUMMARY
# ----------------------------------------------------------

print("\nFINAL TRAINING SUMMARY")
print("----------------------")

print("Training updates:", TRAINING_UPDATES)
print("Replay transitions:", len(delay_training_data))

print("Final Critic 1 Loss:", critic1_losses[-1])
print("Final Critic 2 Loss:", critic2_losses[-1])
print("Final Actor Loss:", actor_losses[-1])

print("\nStep 2H training execution finished.")
