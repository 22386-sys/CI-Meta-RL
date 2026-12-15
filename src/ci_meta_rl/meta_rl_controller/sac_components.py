"""Source extraction from the original CI-Meta-RL Colab notebook.

IMPORTANT: This first-pass extraction preserves the notebook code and its
cell order. It is not yet a standalone importable implementation: some
cells depend on variables, classes, and trained objects created in earlier
cells. See docs/NOTEBOOK_EXECUTION_ORDER.md before running or refactoring.
"""


# ========================================================================
# ORIGINAL NOTEBOOK CELL 22
# ========================================================================

# ==========================================
# STEP 2B: SAC LIBRARY SETUP
# ==========================================


import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import numpy as np
import random
from collections import deque

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("PyTorch version:", torch.__version__)
print("Training device:", device)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 24
# ========================================================================

# ==========================================
# SAC ACTOR AND CRITIC NETWORKS
# ==========================================

class Actor(nn.Module):

    def __init__(self, state_dim, action_dim, max_action=2.0):

        super().__init__()

        self.max_action = max_action

        self.network = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )

        self.mean = nn.Linear(256, action_dim)
        self.log_std = nn.Linear(256, action_dim)

    def forward(self, state):

        features = self.network(state)

        mean = self.mean(features)

        log_std = torch.clamp(
            self.log_std(features), -20, 2
        )

        std = log_std.exp()

        normal = torch.distributions.Normal(mean, std)

        raw_action = normal.rsample()

        squashed_action = torch.tanh(raw_action)

        action = squashed_action * self.max_action

        log_prob = normal.log_prob(raw_action)

        log_prob -= torch.log(
            1 - squashed_action.pow(2) + 1e-6
        )

        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob


class Critic(nn.Module):

    def __init__(self, state_dim, action_dim):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, state, action):

        combined = torch.cat(
            [state, action], dim=1
        )

        return self.network(combined)


print("Actor and critic architectures created.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 26
# ========================================================================

# ==========================================
# EXPERIENCE REPLAY BUFFER
# ==========================================

class ReplayBuffer:

    def __init__(self, capacity=200000):

        self.buffer = deque(maxlen=capacity)

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.buffer.append((
            np.asarray(state, dtype=np.float32),
            np.asarray(action, dtype=np.float32),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            float(done)
        ))

    def sample(self, batch_size):

        batch = random.sample(
            self.buffer, batch_size
        )

        states, actions, rewards, next_states, dones = zip(
            *batch
        )

        return (
            torch.tensor(np.array(states), dtype=torch.float32, device=device),
            torch.tensor(np.array(actions), dtype=torch.float32, device=device),
            torch.tensor(np.array(rewards), dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32, device=device),
            torch.tensor(np.array(dones), dtype=torch.float32, device=device).unsqueeze(1)
        )

    def __len__(self):

        return len(self.buffer)


print("Replay buffer created.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 28
# ========================================================================

# ==========================================
# SAC AGENT
# ==========================================

class SACAgent:

    def __init__(
        self,
        state_dim,
        action_dim,
        gamma=0.99,
        tau=0.005,
        learning_rate=3e-4
    ):

        self.gamma = gamma
        self.tau = tau

        self.actor = Actor(
            state_dim, action_dim
        ).to(device)

        self.critic1 = Critic(
            state_dim, action_dim
        ).to(device)

        self.critic2 = Critic(
            state_dim, action_dim
        ).to(device)

        self.target_critic1 = Critic(
            state_dim, action_dim
        ).to(device)

        self.target_critic2 = Critic(
            state_dim, action_dim
        ).to(device)

        self.target_critic1.load_state_dict(
            self.critic1.state_dict()
        )

        self.target_critic2.load_state_dict(
            self.critic2.state_dict()
        )

        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=learning_rate
        )

        self.critic1_optimizer = optim.Adam(
            self.critic1.parameters(),
            lr=learning_rate
        )

        self.critic2_optimizer = optim.Adam(
            self.critic2.parameters(),
            lr=learning_rate
        )

        # Automatic entropy adjustment
        self.target_entropy = -float(action_dim)

        self.log_alpha = torch.zeros(
            1, requires_grad=True, device=device
        )

        self.alpha_optimizer = optim.Adam(
            [self.log_alpha],
            lr=learning_rate
        )

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, state, evaluate=False):

        state = torch.tensor(
            state, dtype=torch.float32,
            device=device
        ).unsqueeze(0)

        with torch.no_grad():

            if evaluate:
                features = self.actor.network(state)
                action = torch.tanh(
                    self.actor.mean(features)
                ) * self.actor.max_action

            else:
                action, _ = self.actor(state)

        return action.cpu().numpy()[0]

    def update(self, replay_buffer, batch_size=256):

        states, actions, rewards, next_states, dones = (
            replay_buffer.sample(batch_size)
        )

        # Update twin critics
        with torch.no_grad():

            next_actions, next_log_prob = (
                self.actor(next_states)
            )

            target_q1 = self.target_critic1(
                next_states, next_actions
            )

            target_q2 = self.target_critic2(
                next_states, next_actions
            )

            target_q = torch.min(
                target_q1, target_q2
            ) - self.alpha.detach() * next_log_prob

            target_value = rewards + (
                1 - dones
            ) * self.gamma * target_q

        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)

        critic1_loss = F.mse_loss(
            current_q1, target_value
        )

        critic2_loss = F.mse_loss(
            current_q2, target_value
        )

        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()

        # Update actor
        new_actions, log_prob = self.actor(states)

        q1_new = self.critic1(states, new_actions)
        q2_new = self.critic2(states, new_actions)

        min_q = torch.min(q1_new, q2_new)

        actor_loss = (
            self.alpha.detach() * log_prob - min_q
        ).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update entropy coefficient
        alpha_loss = -(
            self.log_alpha * (
                log_prob.detach() + self.target_entropy
            )
        ).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # Soft update target critics
        with torch.no_grad():

            for target, source in [
                (self.target_critic1, self.critic1),
                (self.target_critic2, self.critic2)
            ]:

                for target_param, source_param in zip(
                    target.parameters(),
                    source.parameters()
                ):

                    target_param.data.mul_(
                        1 - self.tau
                    ).add_(
                        self.tau * source_param.data
                    )

        return {
            "actor_loss": actor_loss.item(),
            "critic1_loss": critic1_loss.item(),
            "critic2_loss": critic2_loss.item(),
            "alpha": self.alpha.item()
        }


print("SAC agent implementation completed.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 30
# ========================================================================

# ==========================================
# SAC AGENT INITIALISATION
# ==========================================

if "env" not in globals():
    raise NameError("Please execute Step 2A first.")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

sac_agent = SACAgent(
    state_dim=state_dim,
    action_dim=action_dim
)

replay_buffer = ReplayBuffer(
    capacity=200000
)

print("SAC AGENT INITIALISED")
print("----------------------")
print("State dimensions:", state_dim)
print("Action dimensions:", action_dim)
print("Replay buffer capacity:", 200000)

# Test action generation
state, _ = env.reset(seed=42)

action = sac_agent.select_action(state)

print("\nTest acceleration commands:")
print(action)

print("\nAction dimensions:", action.shape)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 32
# ========================================================================

# ==========================================
# SAC INITIAL TRAINING TEST
# ==========================================

state, _ = env.reset(seed=42)

for step in range(600):

    action = sac_agent.select_action(state)

    next_state, reward, terminated, truncated, info = (
        env.step(action)
    )

    done = terminated or truncated

    replay_buffer.add(
        state,
        action,
        reward,
        next_state,
        done
    )

    state = next_state

    if done:
        state, _ = env.reset()

print("Experiences collected:", len(replay_buffer))

# Perform one initial SAC update
if len(replay_buffer) >= 256:

    losses = sac_agent.update(
        replay_buffer,
        batch_size=256
    )

    print("\nINITIAL SAC UPDATE SUCCESSFUL")

    for name, value in losses.items():
        print(name, ":", round(value, 6))

else:
    print("More experiences are required.")
