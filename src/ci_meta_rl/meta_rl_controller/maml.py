"""MAML-style adaptation for the SAC actor, following notebook cells 34-49.

This is the actor-only meta-objective used in the notebook: SAC critics are
held fixed during the inner/outer MAML update; task losses are the SAC actor
objective evaluated on support and query observations. It is not full
meta-learning of the complete SAC actor-critic system.
"""
from __future__ import annotations
import random
import numpy as np
import torch
from torch.func import functional_call

DEFAULT_TRAFFIC_TASKS = [
    {"name": "Low-density traffic", "initial_speed": 15.0, "leader_speed": 16.0, "spacing": 30.0},
    {"name": "Moderate-density traffic", "initial_speed": 20.0, "leader_speed": 21.0, "spacing": 20.0},
    {"name": "High-density traffic", "initial_speed": 24.0, "leader_speed": 25.0, "spacing": 12.0},
    {"name": "Variable-speed traffic", "initial_speed": 18.0, "leader_speed": 25.0, "spacing": 18.0},
]

def configure_traffic_task(env, task, seed=None):
    """Reset and set task-specific initial speed and spacing as in notebook."""
    env.reset(seed=seed)
    env.velocity[:] = float(task["initial_speed"])
    env.leader_velocity = float(task["leader_speed"])
    env.position = np.array(
        [-float(task["spacing"]) * (i + 1) for i in range(env.N)],
        dtype=float
    )
    return env._get_observation()

def collect_task_experiences(env, agent, task, episodes=2, seed=100, max_steps=300):
    """Collect alternating episodes into disjoint support and query sets."""
    if episodes < 2:
        raise ValueError("At least two episodes are required for support/query split.")
    support_data, query_data = [], []
    for episode in range(episodes):
        state = configure_traffic_task(env, task, seed=seed + episode)
        episode_data = []
        for _ in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            episode_data.append((
                np.asarray(state, dtype=np.float32).copy(),
                np.asarray(action, dtype=np.float32).copy(),
                float(reward),
                np.asarray(next_state, dtype=np.float32).copy(),
                float(done)
            ))
            state = next_state
            if done:
                break
        if episode % 2 == 0:
            support_data.extend(episode_data)
        else:
            query_data.extend(episode_data)
    return support_data, query_data

def build_meta_dataset(env, agent, tasks=None, episodes=2, seed=1000, max_steps=300):
    tasks = DEFAULT_TRAFFIC_TASKS if tasks is None else tasks
    dataset = {}
    for index, task in enumerate(tasks):
        support, query = collect_task_experiences(
            env, agent, task, episodes=episodes,
            seed=seed + index * 100, max_steps=max_steps
        )
        dataset[task["name"]] = {"support": support, "query": query}
    return dataset

def prepare_transition_batch(transitions, device):
    if not transitions:
        raise ValueError("Cannot prepare a batch from empty transitions.")
    states, actions, rewards, next_states, dones = zip(*transitions)
    return (
        torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device),
        torch.as_tensor(np.asarray(actions), dtype=torch.float32, device=device),
        torch.as_tensor(np.asarray(rewards), dtype=torch.float32, device=device).reshape(-1, 1),
        torch.as_tensor(np.asarray(next_states), dtype=torch.float32, device=device),
        torch.as_tensor(np.asarray(dones), dtype=torch.float32, device=device).reshape(-1, 1),
    )

def sample_transitions(transitions, batch_size, device, rng=None):
    rng = random if rng is None else rng
    selected = rng.sample(list(transitions), min(int(batch_size), len(transitions)))
    return prepare_transition_batch(selected, device)

def differentiable_actor_loss(actor, actor_parameters, states, critic1, critic2, alpha):
    actions, log_prob = functional_call(actor, actor_parameters, (states,))
    q1 = critic1(states, actions)
    q2 = critic2(states, actions)
    return (alpha.detach() * log_prob - torch.minimum(q1, q2)).mean()

def maml_inner_adaptation(agent, support_data, inner_lr=1e-4,
                          inner_steps=2, batch_size=128, first_order=False):
    """Create task-specific fast actor parameters without mutating base actor."""
    if not support_data:
        raise ValueError("support_data is empty.")
    fast_parameters = {
        name: parameter for name, parameter in agent.actor.named_parameters()
    }
    states, _, _, _, _ = sample_transitions(
        support_data, batch_size, agent.device
    )
    losses = []
    for _ in range(int(inner_steps)):
        loss = differentiable_actor_loss(
            agent.actor, fast_parameters, states,
            agent.critic1, agent.critic2, agent.alpha
        )
        gradients = torch.autograd.grad(
            loss, tuple(fast_parameters.values()),
            create_graph=not first_order,
            retain_graph=not first_order
        )
        if first_order:
            gradients = tuple(g.detach() for g in gradients)
        fast_parameters = {
            name: param - float(inner_lr) * grad
            for (name, param), grad in zip(fast_parameters.items(), gradients)
        }
        losses.append(float(loss.detach().cpu()))
    return fast_parameters, losses

def maml_meta_update(agent, meta_dataset, meta_optimizer,
                     inner_lr=1e-4, inner_steps=2,
                     batch_size=128, first_order=False):
    """Apply outer-loop query loss averaged across valid tasks."""
    meta_optimizer.zero_grad(set_to_none=True)
    query_losses, support_losses = [], []
    for task_name, task_data in meta_dataset.items():
        support, query = task_data["support"], task_data["query"]
        if not support or not query:
            continue
        fast_params, task_support_losses = maml_inner_adaptation(
            agent, support, inner_lr, inner_steps, batch_size, first_order
        )
        query_states, _, _, _, _ = sample_transitions(
            query, batch_size, agent.device
        )
        query_loss = differentiable_actor_loss(
            agent.actor, fast_params, query_states,
            agent.critic1, agent.critic2, agent.alpha
        )
        query_losses.append(query_loss)
        support_losses.extend(task_support_losses)
    if not query_losses:
        raise ValueError("No traffic task has both support and query transitions.")
    meta_loss = torch.stack(query_losses).mean()
    meta_loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), max_norm=1.0)
    meta_optimizer.step()
    return {
        "meta_loss": float(meta_loss.detach().cpu()),
        "mean_support_loss": float(np.mean(support_losses)),
        "number_of_tasks": len(query_losses),
    }

def create_meta_optimizer(agent, meta_lr=1e-4):
    return torch.optim.Adam(agent.actor.parameters(), lr=meta_lr)

def evaluate_actor_policy(env, agent, task, parameters=None, seed=2026, max_steps=300):
    """Evaluate the base or fast-adapted actor on a seeded task episode."""
    state = configure_traffic_task(env, task, seed=seed)
    total_reward, spacing_errors = 0.0, []
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated) and steps < max_steps:
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=agent.device
        ).unsqueeze(0)
        with torch.no_grad():
            if parameters is None:
                action = agent.actor.deterministic(state_tensor)
            else:
                # functional_call uses the fast weights without changing base weights.
                action_sample, _ = functional_call(
                    agent.actor, parameters, (state_tensor,)
                )
                action = action_sample
        action_np = action.detach().cpu().numpy()[0]
        next_state, reward, terminated, truncated, info = env.step(action_np)
        total_reward += float(reward)
        spacing_errors.extend(np.asarray(info["spacing_errors_m"]).tolist())
        state = next_state
        steps += 1
    errors = np.asarray(spacing_errors, dtype=float)
    return {
        "total_reward": total_reward,
        "mean_spacing_error": float(np.mean(np.abs(errors))) if errors.size else float("nan"),
        "spacing_rmse": float(np.sqrt(np.mean(errors ** 2))) if errors.size else float("nan"),
        "completed_steps": steps,
    }
