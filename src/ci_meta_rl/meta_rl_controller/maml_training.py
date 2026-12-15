"""Source extraction from the original CI-Meta-RL Colab notebook.

IMPORTANT: This first-pass extraction preserves the notebook code and its
cell order. It is not yet a standalone importable implementation: some
cells depend on variables, classes, and trained objects created in earlier
cells. See docs/NOTEBOOK_EXECUTION_ORDER.md before running or refactoring.
"""


# ========================================================================
# ORIGINAL NOTEBOOK CELL 34
# ========================================================================

# ==========================================
# STEP 2C: META-LEARNING TASK GENERATION
# ==========================================

import numpy as np

traffic_tasks = [
    {
        "name": "Low-density traffic",
        "initial_speed": 15.0,
        "leader_speed": 16.0,
        "spacing": 30.0
    },
    {
        "name": "Moderate-density traffic",
        "initial_speed": 20.0,
        "leader_speed": 21.0,
        "spacing": 20.0
    },
    {
        "name": "High-density traffic",
        "initial_speed": 24.0,
        "leader_speed": 25.0,
        "spacing": 12.0
    },
    {
        "name": "Variable-speed traffic",
        "initial_speed": 18.0,
        "leader_speed": 25.0,
        "spacing": 18.0
    }
]

print("META-LEARNING TASKS CREATED")
print("--------------------------------")

for task in traffic_tasks:
    print(task["name"], task)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 36
# ========================================================================

# ==========================================
# TASK-SPECIFIC ENVIRONMENT CONFIGURATION
# ==========================================

def configure_traffic_task(env, task, seed=None):

    observation, info = env.reset(seed=seed)

    env.velocity[:] = task["initial_speed"]

    env.leader_velocity = task["leader_speed"]

    # Maintain the selected initial spacing
    env.position = np.array([
        -task["spacing"] * (i + 1)
        for i in range(env.N)
    ], dtype=float)

    return env._get_observation()


print("Task configuration function created.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 38
# ========================================================================

# ==========================================
# SUPPORT AND QUERY DATA COLLECTION
# ==========================================

def collect_task_experiences(
    env,
    agent,
    task,
    episodes=2,
    seed=100
):

    support_data = []
    query_data = []

    for episode in range(episodes):

        state = configure_traffic_task(
            env,
            task,
            seed=seed + episode
        )

        episode_data = []

        for step in range(300):

            action = agent.select_action(state)

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            done = terminated or truncated

            transition = (
                state.copy(),
                action.copy(),
                float(reward),
                next_state.copy(),
                float(done)
            )

            episode_data.append(transition)

            state = next_state

            if done:
                break

        # Alternate independent episodes
        if episode % 2 == 0:
            support_data.extend(episode_data)
        else:
            query_data.extend(episode_data)

    return support_data, query_data


print("Support/query collection function created.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 40
# ========================================================================

# ==========================================
# META-LEARNING DATASET GENERATION
# ==========================================

if "sac_agent" not in globals():
    raise NameError("Complete Step 2B first.")

meta_dataset = {}

for index, task in enumerate(traffic_tasks):

    print("\nProcessing:", task["name"])

    support, query = collect_task_experiences(
        env=env,
        agent=sac_agent,
        task=task,
        episodes=2,
        seed=1000 + index * 100
    )

    meta_dataset[task["name"]] = {
        "support": support,
        "query": query
    }

    print("Support transitions:", len(support))
    print("Query transitions:", len(query))

print("\nMETA-LEARNING DATASET GENERATED")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 42
# ========================================================================

# ==========================================
# META-DATASET VALIDATION
# ==========================================

print("META-LEARNING DATASET SUMMARY")
print("--------------------------------")

for task_name, data in meta_dataset.items():

    support = data["support"]
    query = data["query"]

    print("\nTask:", task_name)
    print("Support samples:", len(support))
    print("Query samples:", len(query))

    assert len(support) > 0
    assert len(query) > 0

    assert support is not query

print("\nAll task datasets passed basic validation.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 43
# ========================================================================

# ==========================================
# STEP 2D: MAML PRE-TRAINING VALIDATION
# ==========================================

required_objects = [
    "sac_agent",
    "meta_dataset",
    "traffic_tasks",
    "env"
]

for name in required_objects:
    if name not in globals():
        raise NameError(
            f"{name} is missing. Complete the previous step first."
        )

print("All required MAML components are available.")

for task_name, data in meta_dataset.items():
    print(
        task_name,
        "| Support:", len(data["support"]),
        "| Query:", len(data["query"])
    )


# ========================================================================
# ORIGINAL NOTEBOOK CELL 44
# ========================================================================

# ==========================================
# DIFFERENTIABLE SAC ACTOR OBJECTIVE
# ==========================================

import torch
import torch.nn.functional as F
from torch.func import functional_call

def prepare_transition_batch(transitions):

    states, actions, rewards, next_states, dones = zip(
        *transitions
    )

    return (
        torch.tensor(
            np.array(states),
            dtype=torch.float32,
            device=device
        ),
        torch.tensor(
            np.array(actions),
            dtype=torch.float32,
            device=device
        ),
        torch.tensor(
            np.array(rewards),
            dtype=torch.float32,
            device=device
        ).unsqueeze(1),
        torch.tensor(
            np.array(next_states),
            dtype=torch.float32,
            device=device
        ),
        torch.tensor(
            np.array(dones),
            dtype=torch.float32,
            device=device
        ).unsqueeze(1)
    )


def differentiable_actor_loss(
    actor,
    actor_parameters,
    states,
    critic1,
    critic2,
    alpha
):

    actions, log_prob = functional_call(
        actor,
        actor_parameters,
        (states,)
    )

    q1 = critic1(states, actions)
    q2 = critic2(states, actions)

    min_q = torch.minimum(q1, q2)

    loss = (
        alpha.detach() * log_prob - min_q
    ).mean()

    return loss


# ========================================================================
# ORIGINAL NOTEBOOK CELL 45
# ========================================================================

# ==========================================
# MAML INNER-LOOP ADAPTATION
# ==========================================

INNER_LR = 1e-4
INNER_STEPS = 2
META_BATCH_SIZE = 128

def sample_transitions(transitions, batch_size=128):

    selected = random.sample(
        transitions,
        min(batch_size, len(transitions))
    )

    return prepare_transition_batch(selected)


def maml_inner_adaptation(
    agent,
    support_data,
    inner_lr=INNER_LR,
    inner_steps=INNER_STEPS
):

    # Start from the shared SAC actor parameters
    fast_parameters = {
        name: parameter
        for name, parameter in agent.actor.named_parameters()
    }

    states, actions, rewards, next_states, dones = (
        sample_transitions(support_data)
    )

    adaptation_losses = []

    for step in range(inner_steps):

        support_loss = differentiable_actor_loss(
            agent.actor,
            fast_parameters,
            states,
            agent.critic1,
            agent.critic2,
            agent.alpha
        )

        gradients = torch.autograd.grad(
            support_loss,
            tuple(fast_parameters.values()),
            create_graph=True
        )

        fast_parameters = {
            name: parameter - inner_lr * gradient
            for (name, parameter), gradient
            in zip(fast_parameters.items(), gradients)
        }

        adaptation_losses.append(
            support_loss.detach().item()
        )

    return fast_parameters, adaptation_losses


print("MAML inner-loop function created.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 47
# ========================================================================

# ==========================================
# MAML OUTER-LOOP META-OPTIMISATION
# ==========================================

META_LR = 1e-4

meta_optimizer = torch.optim.Adam(
    sac_agent.actor.parameters(),
    lr=META_LR
)

def maml_meta_update(
    agent,
    meta_dataset,
    meta_optimizer,
    batch_size=META_BATCH_SIZE
):

    meta_optimizer.zero_grad()

    task_losses = []
    task_support_losses = []

    valid_tasks = 0

    for task_name, data in meta_dataset.items():

        support_data = data["support"]
        query_data = data["query"]

        if len(support_data) == 0 or len(query_data) == 0:
            continue

        # Inner-loop adaptation
        fast_parameters, support_losses = (
            maml_inner_adaptation(
                agent,
                support_data
            )
        )

        # Separate query observations
        query_batch = sample_transitions(
            query_data,
            batch_size
        )

        query_states = query_batch[0]

        # Evaluate adapted policy
        query_loss = differentiable_actor_loss(
            agent.actor,
            fast_parameters,
            query_states,
            agent.critic1,
            agent.critic2,
            agent.alpha
        )

        # Accumulate task-specific meta-loss
        task_losses.append(query_loss)

        task_support_losses.extend(support_losses)

        valid_tasks += 1

    if valid_tasks == 0:
        raise ValueError(
            "No valid traffic tasks available for meta-learning."
        )

    # Average query loss across tasks
    meta_loss = torch.stack(task_losses).mean()

    # Outer-loop gradient update
    meta_loss.backward()

    torch.nn.utils.clip_grad_norm_(
        sac_agent.actor.parameters(),
        max_norm=1.0
    )

    meta_optimizer.step()

    return {
        "meta_loss": meta_loss.detach().item(),
        "mean_support_loss": float(
            np.mean(task_support_losses)
        ),
        "number_of_tasks": valid_tasks
    }


print("MAML outer-loop function created.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 49
# ========================================================================

# ==========================================
# MAML META-TRAINING
# ==========================================

MAML_EPOCHS = 20

maml_history = []

print("STARTING MAML META-TRAINING")
print("--------------------------------")

for epoch in range(MAML_EPOCHS):

    results = maml_meta_update(
        agent=sac_agent,
        meta_dataset=meta_dataset,
        meta_optimizer=meta_optimizer
    )

    maml_history.append(results)

    print(
        f"Epoch {epoch + 1:02d}/{MAML_EPOCHS} | "
        f"Meta Loss: {results['meta_loss']:.6f} | "
        f"Support Loss: {results['mean_support_loss']:.6f} | "
        f"Tasks: {results['number_of_tasks']}"
    )

print("\nMAML META-TRAINING COMPLETED")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 51
# ========================================================================

# ==========================================
# MAML TRAINING LOSS VISUALISATION
# ==========================================

import matplotlib.pyplot as plt

meta_losses = [
    item["meta_loss"]
    for item in maml_history
]

support_losses = [
    item["mean_support_loss"]
    for item in maml_history
]

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(meta_losses) + 1),
    meta_losses,
    marker="o",
    label="Meta-training query loss"
)

plt.plot(
    range(1, len(support_losses) + 1),
    support_losses,
    marker="s",
    label="Inner-loop support loss"
)

plt.xlabel("Meta-training iteration")
plt.ylabel("SAC actor loss")
plt.title("MAML Meta-Training Convergence")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ========================================================================
# ORIGINAL NOTEBOOK CELL 53
# ========================================================================

# ==========================================
# STEP 2E: UNSEEN TRAFFIC SCENARIO
# ==========================================

unseen_task = {
    "name": "Unseen mixed-density traffic",
    "initial_speed": 22.0,
    "leader_speed": 17.0,
    "spacing": 16.0
}

print("UNSEEN TRAFFIC SCENARIO")
print("-----------------------")

for key, value in unseen_task.items():
    print(f"{key}: {value}")

# Verify that this task was not used in meta-training
assert unseen_task["name"] not in meta_dataset

print("\nUnseen task verified.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 55
# ========================================================================

# ==========================================
# COLLECT UNSEEN-TASK SUPPORT EXPERIENCES
# ==========================================

support_unseen, query_unseen = collect_task_experiences(
    env=env,
    agent=sac_agent,
    task=unseen_task,
    episodes=2,
    seed=5000
)

print("UNSEEN TASK DATA COLLECTION")
print("---------------------------")
print("Support transitions:", len(support_unseen))
print("Query transitions:", len(query_unseen))

assert len(support_unseen) > 0
assert len(query_unseen) > 0

print("\nSupport and query data collected.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 57
# ========================================================================

# ==========================================
# UNSEEN-TASK POLICY ADAPTATION
# ==========================================

adapted_parameters, unseen_support_losses = (
    maml_inner_adaptation(
        agent=sac_agent,
        support_data=support_unseen,
        inner_lr=INNER_LR,
        inner_steps=INNER_STEPS
    )
)

print("UNSEEN TASK ADAPTATION COMPLETED")
print("--------------------------------")

for i, loss in enumerate(unseen_support_losses):
    print(f"Adaptation step {i+1}: {loss:.6f}")

print("\nOriginal actor parameters preserved.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 59
# ========================================================================

# ==========================================
# EVALUATION BEFORE AND AFTER ADAPTATION
# ==========================================

from torch.func import functional_call

def evaluate_policy(
    env,
    task,
    parameters=None,
    seed=2026,
    max_steps=300
):

    state = configure_traffic_task(
        env, task, seed=seed
    )

    total_reward = 0.0
    spacing_errors = []
    completed_steps = 0

    for step in range(max_steps):

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=device
        ).unsqueeze(0)

        with torch.no_grad():

            if parameters is None:
                action, _ = sac_agent.actor(state_tensor)

            else:
                action, _ = functional_call(
                    sac_agent.actor,
                    parameters,
                    (state_tensor,)
                )

        action = action.cpu().numpy()[0]

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward
        completed_steps += 1

        # Calculate actual spacing error
        for i in range(env.N):

            previous_position = (
                env.leader_position if i == 0
                else env.position[i-1]
            )

            spacing = (
                previous_position - env.position[i] - 4.5
            )

            desired_spacing = (
                5.0 + 1.5 * env.velocity[i]
            )

            spacing_errors.append(
                spacing - desired_spacing
            )

        state = next_state

        if terminated or truncated:
            break

    spacing_errors = np.asarray(spacing_errors)

    return {
        "total_reward": total_reward,
        "mean_spacing_error": np.mean(
            np.abs(spacing_errors)
        ),
        "spacing_rmse": np.sqrt(
            np.mean(spacing_errors ** 2)
        ),
        "completed_steps": completed_steps
    }


# Evaluate original policy
original_results = evaluate_policy(
    env,
    unseen_task,
    parameters=None,
    seed=2026
)

# Evaluate adapted policy using identical initial conditions
adapted_results = evaluate_policy(
    env,
    unseen_task,
    parameters=adapted_parameters,
    seed=2026
)

print("ORIGINAL POLICY")
print(original_results)

print("\nADAPTED POLICY")
print(adapted_results)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 61
# ========================================================================

# ==========================================
# PERFORMANCE COMPARISON
# ==========================================

comparison_df = pd.DataFrame(
    [
        {
            "Policy": "Original SAC",
            **original_results
        },
        {
            "Policy": "MAML-adapted SAC",
            **adapted_results
        }
    ]
)

display(comparison_df.round(4))

reward_change = (
    adapted_results["total_reward"]
    - original_results["total_reward"]
)

spacing_improvement = (
    original_results["spacing_rmse"]
    - adapted_results["spacing_rmse"]
)

print("\nADAPTATION PERFORMANCE")
print("----------------------")

print(
    "Reward change:",
    round(reward_change, 4)
)

print(
    "Spacing RMSE improvement:",
    round(spacing_improvement, 4)
)

if spacing_improvement > 0:
    print("Spacing RMSE improved after adaptation.")
elif spacing_improvement < 0:
    print("Spacing RMSE worsened after adaptation.")
else:
    print("No change in spacing RMSE.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 63
# ========================================================================

# ==========================================
# POLICY ADAPTATION COMPARISON GRAPH
# ==========================================

import matplotlib.pyplot as plt

labels = ["Original SAC", "MAML-adapted SAC"]

rewards = [
    original_results["total_reward"],
    adapted_results["total_reward"]
]

spacing_rmse = [
    original_results["spacing_rmse"],
    adapted_results["spacing_rmse"]
]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].bar(labels, rewards)
axes[0].set_title("Cumulative Reward")
axes[0].set_ylabel("Reward")

axes[1].bar(labels, spacing_rmse)
axes[1].set_title("Spacing RMSE")
axes[1].set_ylabel("Spacing RMSE (m)")

for ax in axes:
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.show()
