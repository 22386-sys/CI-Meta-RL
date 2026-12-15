"""Source extraction from the original CI-Meta-RL Colab notebook.

IMPORTANT: This first-pass extraction preserves the notebook code and its
cell order. It is not yet a standalone importable implementation: some
cells depend on variables, classes, and trained objects created in earlier
cells. See docs/NOTEBOOK_EXECUTION_ORDER.md before running or refactoring.
"""


# ========================================================================
# ORIGINAL NOTEBOOK CELL 79
# ========================================================================

# ==========================================================
# STEP 2I.1: CI-META-RL INTEGRATION COMPATIBILITY AUDIT
# ==========================================================

import numpy as np
import torch

print("=" * 60)
print("CI-META-RL INTEGRATION COMPATIBILITY AUDIT")
print("=" * 60)

# ----------------------------------------------------------
# 1. Check required components
# ----------------------------------------------------------

components = {
    "Original SAC agent": "sac_agent",
    "Delay-aware SAC agent": "delay_sac_agent",
    "Original environment": "env",
    "Delay-aware environment": "delay_env",
    "Traffic tasks": "traffic_tasks",
    "Meta-learning dataset": "meta_dataset",
    "MAML training history": "maml_history",
    "Delay training data": "delay_training_data",
    "Intention inference function": "infer_intention",
}

for description, variable in components.items():

    available = variable in globals()

    print(
        f"{description:35s}: "
        f"{'AVAILABLE' if available else 'NOT FOUND'}"
    )

# ----------------------------------------------------------
# 2. Check environment dimensions
# ----------------------------------------------------------

print("\nENVIRONMENT DIMENSIONS")
print("-" * 40)

if "env" in globals():

    print(
        "Original observation:",
        env.observation_space.shape
    )

    print(
        "Original action:",
        env.action_space.shape
    )

if "delay_env" in globals():

    print(
        "Delay-aware observation:",
        delay_env.observation_space.shape
    )

    print(
        "Delay-aware action:",
        delay_env.action_space.shape
    )

# ----------------------------------------------------------
# 3. Check actor and critic architectures
# ----------------------------------------------------------

for agent_name in ["sac_agent", "delay_sac_agent"]:

    if agent_name not in globals():
        continue

    agent = globals()[agent_name]

    print(f"\n{agent_name.upper()} NETWORKS")
    print("-" * 40)

    for network_name in [
        "actor",
        "critic1",
        "critic2",
        "target_critic1",
        "target_critic2"
    ]:

        network = getattr(
            agent,
            network_name,
            None
        )

        if network is not None:

            parameters = sum(
                p.numel()
                for p in network.parameters()
            )

            print(
                f"{network_name}: "
                f"{parameters:,} parameters"
            )

# ----------------------------------------------------------
# 4. Check intention-related variables
# ----------------------------------------------------------

print("\nINTENTION INFERENCE VARIABLES")
print("-" * 40)

for name in [
    "hmm_model",
    "hmm",
    "intention_model",
    "infer_intention",
    "intention_history",
    "phi_t",
    "intention_embedding"
]:

    if name in globals():

        obj = globals()[name]

        print(
            name,
            "| Type:",
            type(obj).__name__
        )

# ----------------------------------------------------------
# 5. Check training records
# ----------------------------------------------------------

print("\nTRAINING RECORDS")
print("-" * 40)

if "maml_history" in globals():
    print("MAML iterations:", len(maml_history))

if "delay_training_data" in globals():
    print(
        "Delay-aware transitions:",
        len(delay_training_data)
    )

if "meta_dataset" in globals():
    print(
        "Meta-learning tasks:",
        len(meta_dataset)
    )

print("\n" + "=" * 60)
print("COMPATIBILITY AUDIT COMPLETED")
print("=" * 60)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 86
# ========================================================================

# ==========================================================
# STEP 2J.1: INTEGRATED CI-META-RL SIMULATION EVALUATION
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

# ----------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------

NUM_EVAL_EPISODES = 10
MAX_EVAL_STEPS = 500
ACTION_DELTA_EVAL = globals().get("ACTION_DELTA", 0.5)

agent = delay_sac_agent
evaluation_env = delay_env
base_env = evaluation_env.base_env

print("=" * 65)
print("CI-META-RL FINAL SIMULATION EVALUATION")
print("=" * 65)

# ----------------------------------------------------------
# 2. VERIFY MODELS AND HMM
# ----------------------------------------------------------

assert hasattr(agent, "select_action")
assert evaluation_env.observation_space.shape == (30,)
assert evaluation_env.action_space.shape == (3,)

# Generate HMM posterior dataset if not already available
if "hmm_posteriors" not in globals():

    HMM_FEATURES = [
        "velocity_mps",
        "spacing_m",
        "relative_velocity_mps",
        "acceleration_mps2",
        "braking_intensity",
        "acceleration_variation",
        "jerk_magnitude"
    ]

    hmm_input = (
        features_df[HMM_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    scaled_input = scaler.transform(
        hmm_input.to_numpy()
    )

    hmm_posteriors = hmm_model.predict_proba(
        scaled_input
    )

    hmm_posteriors = np.asarray(
        hmm_posteriors,
        dtype=np.float32
    )

    hmm_posteriors /= hmm_posteriors.sum(
        axis=1, keepdims=True
    )

# Integrate HMM posterior samples into the simulation
base_env.intention_data = np.asarray(
    hmm_posteriors,
    dtype=np.float32
)

# ----------------------------------------------------------
# 3. EVALUATION STORAGE
# ----------------------------------------------------------

evaluation_results = []
all_episode_rewards = []
all_spacing_errors = []
all_acceleration_variances = []
all_energy_proxies = []
all_disturbance_gains = []

# ----------------------------------------------------------
# 4. RUN EVALUATION EPISODES
# ----------------------------------------------------------

for episode in range(NUM_EVAL_EPISODES):

    state, info = evaluation_env.reset(
        seed=9000 + episode
    )

    episode_reward = 0.0
    spacing_errors = []
    vehicle_accelerations = []
    energy_proxy_values = []

    leader_velocity_history = []
    follower_velocity_history = []

    previous_action = np.zeros(3, dtype=np.float32)

    terminated = False
    truncated = False
    steps = 0

    while not (terminated or truncated):

        # A. Generate policy action
        proposed_action = agent.select_action(state)

        if isinstance(proposed_action, torch.Tensor):
            proposed_action = (
                proposed_action.detach().cpu().numpy()
            )

        proposed_action = np.asarray(
            proposed_action,
            dtype=np.float32
        ).reshape(3)

        # B. Enforce temporal consistency
        action = np.clip(
            proposed_action,
            previous_action - ACTION_DELTA_EVAL,
            previous_action + ACTION_DELTA_EVAL
        )

        # C. Apply physical action limits
        action = np.clip(
            action,
            evaluation_env.action_space.low,
            evaluation_env.action_space.high
        ).astype(np.float32)

        # D. Interact with the environment
        next_state, reward, terminated, truncated, info = (
            evaluation_env.step(action)
        )

        # E. Retrieve physical vehicle information
        positions = base_env.position.copy()
        velocities = base_env.velocity.copy()

        leader_velocity = float(
            base_env.leader_velocity
        )

        # F. Calculate spacing errors
        gaps = np.zeros(base_env.N)

        for i in range(base_env.N):

            preceding_position = (
                base_env.leader_position
                if i == 0
                else positions[i-1]
            )

            gaps[i] = (
                preceding_position - positions[i] - 4.5
            )

        desired_gaps = 5.0 + 1.5 * velocities

        spacing_error = gaps - desired_gaps

        spacing_errors.extend(
            spacing_error.tolist()
        )

        # G. Calculate vehicle acceleration
        if steps == 0:
            acceleration = np.zeros(base_env.N)
        else:
            acceleration = (
                velocities - previous_velocities
            ) / base_env.dt

        vehicle_accelerations.extend(
            acceleration.tolist()
        )

        # H. Calculate energy-related proxy
        energy_proxy = np.mean(
            np.abs(acceleration * velocities)
        )

        energy_proxy_values.append(
            float(energy_proxy)
        )

        # I. Record velocity disturbance
        leader_velocity_history.append(
            leader_velocity
        )

        follower_velocity_history.append(
            velocities.copy()
        )

        episode_reward += float(reward)

        previous_velocities = velocities.copy()
        previous_action = action.copy()
        state = next_state

        steps += 1

        if steps >= MAX_EVAL_STEPS:
            break

    # ------------------------------------------------------
    # 5. EPISODE METRICS
    # ------------------------------------------------------

    spacing_mae = float(
        np.mean(np.abs(spacing_errors))
    )

    acceleration_variance = float(
        np.var(vehicle_accelerations)
    )

    mean_energy_proxy = float(
        np.mean(energy_proxy_values)
    )

    # Empirical disturbance gain:
    # follower velocity fluctuation / leader fluctuation
    leader_history = np.asarray(
        leader_velocity_history
    )

    follower_history = np.asarray(
        follower_velocity_history
    )

    leader_rms = np.sqrt(
        np.mean(
            (leader_history - np.mean(leader_history))**2
        )
    )

    follower_gains = []

    for i in range(base_env.N):

        follower_rms = np.sqrt(
            np.mean(
                (
                    follower_history[:, i]
                    - np.mean(follower_history[:, i])
                )**2
            )
        )

        follower_gains.append(
            follower_rms / max(leader_rms, 1e-6)
        )

    disturbance_gain = float(
        np.max(follower_gains)
    )

    result = {
        "Episode": episode + 1,
        "Steps": steps,
        "Total_Reward": episode_reward,
        "Spacing_MAE": spacing_mae,
        "Acceleration_Variance": acceleration_variance,
        "Energy_Proxy": mean_energy_proxy,
        "Empirical_Disturbance_Gain": disturbance_gain
    }

    evaluation_results.append(result)

    all_episode_rewards.append(episode_reward)
    all_spacing_errors.append(spacing_mae)
    all_acceleration_variances.append(acceleration_variance)
    all_energy_proxies.append(mean_energy_proxy)
    all_disturbance_gains.append(disturbance_gain)

    print(
        f"Episode {episode+1}/{NUM_EVAL_EPISODES} | "
        f"Reward: {episode_reward:.3f} | "
        f"Spacing MAE: {spacing_mae:.3f} | "
        f"Steps: {steps}"
    )

# ----------------------------------------------------------
# 6. CREATE FINAL RESULTS TABLE
# ----------------------------------------------------------

evaluation_df = pd.DataFrame(
    evaluation_results
)

print("\nFINAL EVALUATION RESULTS")
display(
    evaluation_df.round(5)
)

print("\nAVERAGE PERFORMANCE")
display(
    evaluation_df.drop(
        columns=["Episode", "Steps"]
    ).mean().to_frame("Mean").round(5)
)

# ----------------------------------------------------------
# 7. GENERATE PERFORMANCE GRAPHS
# ----------------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

metrics = [
    ("Spacing_MAE", "Spacing MAE"),
    ("Acceleration_Variance", "Acceleration Variance"),
    ("Energy_Proxy", "Energy Proxy"),
    ("Empirical_Disturbance_Gain", "Empirical Disturbance Gain")
]

for ax, (column, title) in zip(
    axes.flat, metrics
):

    ax.plot(
        evaluation_df["Episode"],
        evaluation_df[column],
        marker="o"
    )

    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Value")
    ax.grid(alpha=0.3)

plt.suptitle(
    "CI-Meta-RL Evaluation Performance",
    fontsize=14
)

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# 8. SAVE EXPERIMENTAL RESULTS
# ----------------------------------------------------------

evaluation_df.to_csv(
    "CI_Meta_RL_Final_Evaluation.csv",
    index=False
)

print("\n" + "=" * 65)
print("EVALUATION COMPLETED")
print("=" * 65)

print("Episodes:", NUM_EVAL_EPISODES)
print("Transitions evaluated:", evaluation_df["Steps"].sum())
print("Results saved: CI_Meta_RL_Final_Evaluation.csv")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 87
# ========================================================================

# ==========================================================
# STEP 2K.1: BASELINE MODEL INVENTORY
# ==========================================================

import numpy as np
import pandas as pd
import torch

print("=" * 65)
print("BASELINE CONTROLLER INVENTORY")
print("=" * 65)

# 1. Expected baseline names
baseline_names = [
    "acc_agent",
    "cacc_agent",
    "idm_agent",
    "mpc_agent",
    "ddpg_agent",
    "td3_agent",
    "ppo_agent",
    "sac_agent",
    "drl_cacc_agent",
    "delay_sac_agent"
]

inventory = []

for name in baseline_names:

    available = name in globals()

    model = globals().get(name, None)

    if available:

        if hasattr(model, "select_action"):
            model_type = "Trained policy agent"
        elif callable(model):
            model_type = "Callable controller"
        else:
            model_type = type(model).__name__

        inventory.append({
            "Controller": name,
            "Available": "Yes",
            "Type": model_type
        })

    else:

        inventory.append({
            "Controller": name,
            "Available": "No",
            "Type": "Not found"
        })

# 2. Display inventory
inventory_df = pd.DataFrame(inventory)

display(inventory_df)

# 3. Identify existing environment
assert "delay_env" in globals()

print("\nENVIRONMENT INFORMATION")
print("-" * 45)

print(
    "Environment:",
    type(delay_env).__name__
)

print(
    "Observation dimensions:",
    delay_env.observation_space.shape
)

print(
    "Action dimensions:",
    delay_env.action_space.shape
)

# 4. Check proposed controller
assert "delay_sac_agent" in globals()

print("\nPROPOSED CONTROLLER")
print("-" * 45)

print("Delay-aware SAC: Available")

if "maml_history" in globals():
    print(
        "MAML training iterations:",
        len(maml_history)
    )

# 5. Save inventory
inventory_df.to_csv(
    "CI_Meta_RL_Baseline_Inventory.csv",
    index=False
)

print("\nInventory saved successfully.")
print("BASELINE INVENTORY COMPLETED.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 88
# ========================================================================

# ==========================================================
# STEP 2K.2: BASELINE CONTROLLER BENCHMARKING
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

# ----------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------

N_EPISODES = 5
MAX_STEPS = 500
DT = float(delay_env.base_env.dt)

benchmark_env = delay_env
base_env = benchmark_env.base_env

results = []

print("=" * 65)
print("CI-META-RL BASELINE BENCHMARKING")
print("=" * 65)

# ----------------------------------------------------------
# 2. CLASSICAL CONTROL POLICIES
# ----------------------------------------------------------

def classical_controller(method, environment):

    actions = np.zeros(3, dtype=np.float32)

    for j, i in enumerate(environment.av_indices):

        previous_velocity = (
            environment.leader_velocity
            if i == 0
            else environment.velocity[i-1]
        )

        previous_position = (
            environment.leader_position
            if i == 0
            else environment.position[i-1]
        )

        spacing = (
            previous_position - environment.position[i] - 4.5
        )

        relative_velocity = (
            previous_velocity - environment.velocity[i]
        )

        velocity = environment.velocity[i]

        desired_spacing = 5.0 + 1.5 * velocity

        if method == "ACC":

            acceleration = (
                0.12 * (spacing - desired_spacing)
                + 0.35 * relative_velocity
            )

        elif method == "CACC":

            acceleration = (
                0.18 * (spacing - desired_spacing)
                + 0.45 * relative_velocity
                + 0.10 * (previous_velocity - velocity)
            )

        elif method == "IDM":

            acceleration = (
                0.5 * (1 - (velocity / 30.0)**4)
                - 0.8 * (
                    max(0.1, desired_spacing) /
                    max(spacing, 0.1)
                )**2
            )

        else:
            raise ValueError("Unknown controller.")

        actions[j] = acceleration

    return np.clip(actions, -3.0, 2.0)


# ----------------------------------------------------------
# 3. EVALUATION FUNCTION
# ----------------------------------------------------------

def evaluate_controller(name, policy_type, agent=None):

    episode_metrics = []

    for episode in range(N_EPISODES):

        state, info = benchmark_env.reset(
            seed=11000 + episode
        )

        previous_action = np.zeros(3, dtype=np.float32)
        previous_velocity = None

        rewards = []
        spacing_errors = []
        accelerations = []
        energy_values = []

        leader_history = []
        follower_history = []

        terminated = False
        truncated = False
        steps = 0

        while not (terminated or truncated):

            # Generate action
            if policy_type == "classical":

                action = classical_controller(
                    name, base_env
                )

            elif policy_type == "agent":

                policy_state = np.asarray(
                    state, dtype=np.float32
                )

                # Use the correct input dimension
                expected_dim = (
                    agent.actor.state_dim
                    if hasattr(agent.actor, "state_dim")
                    else policy_state.size
                )

                if policy_state.size != expected_dim:
                    raise ValueError(
                        f"{name}: Input dimension mismatch. "
                        f"Expected {expected_dim}, "
                        f"received {policy_state.size}."
                    )

                action = agent.select_action(policy_state)

                if isinstance(action, torch.Tensor):
                    action = action.detach().cpu().numpy()

                action = np.asarray(
                    action, dtype=np.float32
                ).reshape(3)

            else:
                raise ValueError("Invalid policy type.")

            action = np.clip(
                action, -3.0, 2.0
            ).astype(np.float32)

            # Environment interaction
            next_state, reward, terminated, truncated, info = (
                benchmark_env.step(action)
            )

            positions = base_env.position.copy()
            velocities = base_env.velocity.copy()

            # Spacing errors
            for i in range(base_env.N):

                preceding_position = (
                    base_env.leader_position
                    if i == 0
                    else positions[i-1]
                )

                spacing = (
                    preceding_position - positions[i] - 4.5
                )

                desired = 5.0 + 1.5 * velocities[i]

                spacing_errors.append(
                    spacing - desired
                )

            # Acceleration
            if previous_velocity is not None:

                acceleration = (
                    velocities - previous_velocity
                ) / DT

                accelerations.extend(
                    acceleration.tolist()
                )

                energy_values.append(
                    np.mean(np.abs(acceleration * velocities))
                )

            previous_velocity = velocities.copy()

            leader_history.append(
                base_env.leader_velocity
            )

            follower_history.append(
                velocities.copy()
            )

            rewards.append(float(reward))
            previous_action = action.copy()
            state = next_state

            steps += 1

            if steps >= MAX_STEPS:
                break

        # Episode metrics
        leader_history = np.asarray(leader_history)
        follower_history = np.asarray(follower_history)

        leader_rms = np.sqrt(
            np.mean(
                (leader_history - leader_history.mean())**2
            )
        )

        follower_gains = []

        for i in range(base_env.N):

            follower_rms = np.sqrt(
                np.mean(
                    (follower_history[:, i] -
                     follower_history[:, i].mean())**2
                )
            )

            follower_gains.append(
                follower_rms / max(leader_rms, 1e-6)
            )

        episode_metrics.append({
            "Reward": np.mean(rewards),
            "Spacing_MAE": np.mean(
                np.abs(spacing_errors)
            ),
            "Acceleration_Variance": np.var(accelerations),
            "Energy_Proxy": np.mean(energy_values),
            "Disturbance_Gain": np.max(follower_gains)
        })

    return pd.DataFrame(episode_metrics).mean().to_dict()


# ----------------------------------------------------------
# 4. EVALUATE CLASSICAL CONTROLLERS
# ----------------------------------------------------------

for controller in ["ACC", "CACC", "IDM"]:

    print(f"\nEvaluating {controller}...")

    try:

        metrics = evaluate_controller(
            controller, "classical"
        )

        metrics["Controller"] = controller
        results.append(metrics)

        print("Completed.")

    except Exception as error:

        print("Skipped:", str(error))


# ----------------------------------------------------------
# 5. EVALUATE AVAILABLE TRAINED AGENTS
# ----------------------------------------------------------

agent_names = [
    "ddpg_agent",
    "td3_agent",
    "ppo_agent",
    "sac_agent",
    "drl_cacc_agent"
]

for agent_name in agent_names:

    if agent_name not in globals():

        print(f"\n{agent_name}: Not available; skipped.")
        continue

    print(f"\nEvaluating {agent_name}...")

    try:

        metrics = evaluate_controller(
            agent_name, "agent",
            globals()[agent_name]
        )

        metrics["Controller"] = agent_name
        results.append(metrics)

        print("Completed.")

    except Exception as error:

        print("Skipped:", str(error))


# ----------------------------------------------------------
# 6. EVALUATE PROPOSED CONTROLLER
# ----------------------------------------------------------

print("\nEvaluating proposed CI-Meta-RL controller...")

try:

    metrics = evaluate_controller(
        "CI-Meta-RL",
        "agent",
        delay_sac_agent
    )

    metrics["Controller"] = "CI-Meta-RL"
    results.append(metrics)

    print("Proposed controller completed.")

except Exception as error:

    print("Proposed controller evaluation failed:", error)


# ----------------------------------------------------------
# 7. FINAL COMPARISON
# ----------------------------------------------------------

if not results:
    raise RuntimeError(
        "No controllers completed evaluation."
    )

benchmark_df = pd.DataFrame(results)

columns = [
    "Controller",
    "Reward",
    "Spacing_MAE",
    "Acceleration_Variance",
    "Energy_Proxy",
    "Disturbance_Gain"
]

benchmark_df = benchmark_df[columns]

print("\nFINAL BASELINE COMPARISON")
display(benchmark_df.round(5))

# ----------------------------------------------------------
# 8. SAVE RESULTS
# ----------------------------------------------------------

benchmark_df.to_csv(
    "CI_Meta_RL_Baseline_Comparison.csv",
    index=False
)

print("\nResults saved successfully.")

print("\nIMPORTANT:")
print("Only successfully evaluated controllers are included.")
print("Missing trained baselines have not been fabricated.")
print("Classical controllers are initial implementations,")
print("not independently optimised benchmark implementations.")

print("\nSTEP 2K.2 COMPLETED.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 89
# ========================================================================

# ==========================================================
# STEP 2L.1: FINAL STATISTICAL ANALYSIS AND FIGURES
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ----------------------------------------------------------
# 1. VERIFY BENCHMARK RESULTS
# ----------------------------------------------------------

if "benchmark_df" not in globals():
    raise NameError(
        "benchmark_df not found. Run Step 2K.2 first."
    )

required_columns = [
    "Controller",
    "Reward",
    "Spacing_MAE",
    "Acceleration_Variance",
    "Energy_Proxy",
    "Disturbance_Gain"
]

missing = [
    col for col in required_columns
    if col not in benchmark_df.columns
]

if missing:
    raise ValueError(
        f"Missing benchmark columns: {missing}"
    )

results_df = benchmark_df.copy()

# ----------------------------------------------------------
# 2. CREATE OUTPUT DIRECTORY
# ----------------------------------------------------------

OUTPUT_DIR = "CI_Meta_RL_Final_Results"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# ----------------------------------------------------------
# 3. PERFORMANCE SUMMARY
# ----------------------------------------------------------

metric_columns = [
    "Reward",
    "Spacing_MAE",
    "Acceleration_Variance",
    "Energy_Proxy",
    "Disturbance_Gain"
]

summary = results_df[
    ["Controller"] + metric_columns
].copy()

print("=" * 65)
print("FINAL CONTROLLER PERFORMANCE SUMMARY")
print("=" * 65)

display(summary.round(5))

# ----------------------------------------------------------
# 4. GENERATE INDIVIDUAL PUBLICATION FIGURES
# ----------------------------------------------------------

figure_configurations = [
    (
        "Spacing_MAE",
        "Inter-vehicle Spacing Error",
        "Spacing MAE",
        "Fig_1_Spacing_Error"
    ),
    (
        "Acceleration_Variance",
        "Vehicle Acceleration Variance",
        "Acceleration Variance",
        "Fig_2_Acceleration_Variance"
    ),
    (
        "Energy_Proxy",
        "Control-related Energy Proxy",
        "Mean |Acceleration × Velocity|",
        "Fig_3_Energy_Proxy"
    ),
    (
        "Disturbance_Gain",
        "Empirical Disturbance Gain",
        "Maximum Follower-to-Leader RMS Ratio",
        "Fig_4_Disturbance_Gain"
    ),
    (
        "Reward",
        "Average Episode Reward",
        "Mean Reward",
        "Fig_5_Episode_Reward"
    )
]

for column, title, ylabel, filename in figure_configurations:

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        results_df["Controller"],
        results_df[column]
    )

    ax.set_title(title, fontsize=13)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Controller")

    ax.tick_params(
        axis="x",
        rotation=35
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            filename + ".png"
        ),
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            filename + ".pdf"
        ),
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

# ----------------------------------------------------------
# 5. CREATE PERFORMANCE RANKINGS
# ----------------------------------------------------------

ranking_columns = [
    "Spacing_MAE",
    "Acceleration_Variance",
    "Energy_Proxy",
    "Disturbance_Gain"
]

ranking_df = results_df[
    ["Controller"] + ranking_columns
].copy()

for column in ranking_columns:

    ranking_df[column + "_Rank"] = (
        ranking_df[column]
        .rank(method="min", ascending=True)
        .astype(int)
    )

ranking_df["Average_Rank"] = ranking_df[
    [column + "_Rank" for column in ranking_columns]
].mean(axis=1)

ranking_df = ranking_df.sort_values(
    "Average_Rank"
)

print("\nCONTROLLER PERFORMANCE RANKING")
display(ranking_df.round(3))

# ----------------------------------------------------------
# 6. SAVE FINAL TABLES
# ----------------------------------------------------------

summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Final_Performance_Comparison.csv"
    ),
    index=False
)

ranking_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Controller_Performance_Ranking.csv"
    ),
    index=False
)

# ----------------------------------------------------------
# 7. FINAL SUMMARY
# ----------------------------------------------------------

print("\n" + "=" * 65)
print("FINAL RESULTS GENERATION COMPLETED")
print("=" * 65)

print("Controllers evaluated:", len(results_df))
print("Figures generated:", len(figure_configurations))
print("Tables generated: 2")
print("Output directory:", OUTPUT_DIR)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", filename)

print("\nIMPORTANT:")
print("Rankings are descriptive, not statistical significance tests.")
print("Energy_Proxy is not measured physical energy consumption.")
print("Disturbance_Gain is an empirical diagnostic, not a formal")
print("string-stability proof.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 90
# ========================================================================

# ==========================================================
# STEP 2M.1: COMMUNICATION DELAY ROBUSTNESS EXPERIMENT
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import torch

# ----------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------

N_EPISODES = 5
MAX_STEPS = 500

DELAY_LEVELS = [
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5
]

agent = delay_sac_agent
evaluation_env = delay_env
base_env = evaluation_env.base_env

DT = float(base_env.dt)

OUTPUT_DIR = "CI_Meta_RL_Delay_Validation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("COMMUNICATION DELAY ROBUSTNESS EXPERIMENT")
print("=" * 65)

# ----------------------------------------------------------
# 2. VALIDATE ENVIRONMENT
# ----------------------------------------------------------

assert hasattr(evaluation_env, "delay_steps")
assert hasattr(evaluation_env, "max_delay_steps")
assert hasattr(evaluation_env, "_get_delayed_observation")

max_supported_delay = (
    evaluation_env.max_delay_steps * DT
)

print("Simulation time step:", DT)
print("Maximum supported delay:", max_supported_delay)

if 0.5 > max_supported_delay + 1e-8:
    raise ValueError(
        "Environment does not support a 0.5-second delay."
    )

# ----------------------------------------------------------
# 3. PREPARE HMM INTENTION DATA
# ----------------------------------------------------------

if "hmm_posteriors" in globals():

    base_env.intention_data = np.asarray(
        hmm_posteriors,
        dtype=np.float32
    )

# ----------------------------------------------------------
# 4. EVALUATION FUNCTION
# ----------------------------------------------------------

def evaluate_at_fixed_delay(delay_s, episode, agent):

    requested_steps = int(round(delay_s / DT))

    state, info = evaluation_env.reset(
        seed=15000 + episode
    )

    # Fix delay for this complete episode
    evaluation_env.delay_steps = requested_steps

    # Recalculate initial delayed observation
    state = evaluation_env._get_delayed_observation()

    total_reward = 0.0
    spacing_errors = []
    accelerations = []
    energy_values = []

    leader_history = []
    follower_history = []

    previous_action = np.zeros(3, dtype=np.float32)
    previous_velocity = None

    terminated = False
    truncated = False
    steps = 0

    while not (terminated or truncated):

        # Generate action
        action = agent.select_action(state)

        if isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy()

        action = np.asarray(
            action, dtype=np.float32
        ).reshape(3)

        # Temporal consistency
        action = np.clip(
            action,
            previous_action - ACTION_DELTA_EVAL,
            previous_action + ACTION_DELTA_EVAL
        )

        # Physical action limits
        action = np.clip(
            action,
            evaluation_env.action_space.low,
            evaluation_env.action_space.high
        ).astype(np.float32)

        # Environment interaction
        next_state, reward, terminated, truncated, info = (
            evaluation_env.step(action)
        )

        velocities = base_env.velocity.copy()

        # Calculate spacing error
        for i in range(base_env.N):

            preceding_position = (
                base_env.leader_position
                if i == 0
                else base_env.position[i-1]
            )

            spacing = (
                preceding_position
                - base_env.position[i]
                - 4.5
            )

            desired = 5.0 + 1.5 * velocities[i]

            spacing_errors.append(
                spacing - desired
            )

        # Calculate acceleration and energy proxy
        if previous_velocity is not None:

            acceleration = (
                velocities - previous_velocity
            ) / DT

            accelerations.extend(
                acceleration.tolist()
            )

            energy_values.append(
                np.mean(
                    np.abs(acceleration * velocities)
                )
            )

        previous_velocity = velocities.copy()

        leader_history.append(
            base_env.leader_velocity
        )

        follower_history.append(
            velocities.copy()
        )

        total_reward += float(reward)

        previous_action = action.copy()
        state = next_state

        steps += 1

        if steps >= MAX_STEPS:
            break

    # ------------------------------------------------------
    # Calculate metrics
    # ------------------------------------------------------

    leader_history = np.asarray(leader_history)
    follower_history = np.asarray(follower_history)

    leader_rms = np.sqrt(
        np.mean(
            (leader_history - leader_history.mean())**2
        )
    )

    disturbance_gains = []

    for i in range(base_env.N):

        follower_rms = np.sqrt(
            np.mean(
                (
                    follower_history[:, i]
                    - follower_history[:, i].mean()
                )**2
            )
        )

        disturbance_gains.append(
            follower_rms / max(leader_rms, 1e-6)
        )

    return {
        "Requested_Delay_s": delay_s,
        "Actual_Delay_s": requested_steps * DT,
        "Episode": episode + 1,
        "Steps": steps,
        "Total_Reward": total_reward,
        "Spacing_MAE": np.mean(
            np.abs(spacing_errors)
        ),
        "Acceleration_Variance": np.var(accelerations),
        "Energy_Proxy": np.mean(energy_values),
        "Disturbance_Gain": np.max(disturbance_gains)
    }


# ----------------------------------------------------------
# 5. RUN ALL DELAY CONDITIONS
# ----------------------------------------------------------

delay_results = []

for delay in DELAY_LEVELS:

    print(
        f"\nTesting communication delay: {delay:.1f} seconds"
    )

    for episode in range(N_EPISODES):

        result = evaluate_at_fixed_delay(
            delay,
            episode,
            agent
        )

        delay_results.append(result)

        print(
            f"Episode {episode+1}/{N_EPISODES} | "
            f"Spacing MAE: {result['Spacing_MAE']:.4f} | "
            f"Reward: {result['Total_Reward']:.2f}"
        )

# ----------------------------------------------------------
# 6. CREATE EPISODE-LEVEL RESULTS
# ----------------------------------------------------------

delay_episode_df = pd.DataFrame(delay_results)

print("\nEPISODE-LEVEL RESULTS")
display(delay_episode_df.round(5))

# ----------------------------------------------------------
# 7. SUMMARISE BY DELAY
# ----------------------------------------------------------

metric_columns = [
    "Spacing_MAE",
    "Acceleration_Variance",
    "Energy_Proxy",
    "Disturbance_Gain",
    "Total_Reward"
]

delay_summary = (
    delay_episode_df
    .groupby("Actual_Delay_s")[metric_columns]
    .agg(["mean", "std"])
)

print("\nDELAY SENSITIVITY SUMMARY")
display(delay_summary.round(5))

# ----------------------------------------------------------
# 8. PERFORMANCE DEGRADATION
# ----------------------------------------------------------

baseline = (
    delay_episode_df[
        delay_episode_df["Actual_Delay_s"] == 0
    ]["Spacing_MAE"].mean()
)

degradation_records = []

for delay, group in delay_episode_df.groupby(
    "Actual_Delay_s"
):

    mean_error = group["Spacing_MAE"].mean()

    degradation = (
        (mean_error - baseline)
        / max(baseline, 1e-8)
    ) * 100

    degradation_records.append({
        "Delay_s": delay,
        "Mean_Spacing_MAE": mean_error,
        "Performance_Degradation_percent": degradation
    })

degradation_df = pd.DataFrame(
    degradation_records
)

print("\nSPACING PERFORMANCE DEGRADATION")
display(degradation_df.round(5))

# ----------------------------------------------------------
# 9. GENERATE PUBLICATION FIGURES
# ----------------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9)
)

plot_metrics = [
    ("Spacing_MAE", "Spacing MAE"),
    ("Acceleration_Variance", "Acceleration Variance"),
    ("Energy_Proxy", "Energy Proxy"),
    ("Disturbance_Gain", "Disturbance Gain")
]

for ax, (metric, title) in zip(
    axes.flat, plot_metrics
):

    grouped = delay_episode_df.groupby(
        "Actual_Delay_s"
    )[metric]

    means = grouped.mean()
    stds = grouped.std().fillna(0)

    ax.errorbar(
        means.index,
        means.values,
        yerr=stds.values,
        marker="o",
        capsize=4
    )

    ax.set_title(title)
    ax.set_xlabel("Communication Delay (s)")
    ax.set_ylabel(metric)
    ax.grid(alpha=0.3)

plt.suptitle(
    "CI-Meta-RL Performance Under Communication Delays"
)

plt.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Delay_Robustness_Analysis.png"
    ),
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Delay_Robustness_Analysis.pdf"
    ),
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ----------------------------------------------------------
# 10. SAVE RESULTS
# ----------------------------------------------------------

delay_episode_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Delay_Episode_Results.csv"
    ),
    index=False
)

delay_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Delay_Summary_Statistics.csv"
    )
)

degradation_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Delay_Performance_Degradation.csv"
    ),
    index=False
)

print("\n" + "=" * 65)
print("DELAY ROBUSTNESS EXPERIMENT COMPLETED")
print("=" * 65)

print("Delay conditions:", len(DELAY_LEVELS))
print("Episodes per condition:", N_EPISODES)
print("Total episodes:", len(delay_episode_df))
print("Output directory:", OUTPUT_DIR)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 92
# ========================================================================

# ==========================================================
# STEP 2M.2: UNSEEN TRAFFIC GENERALISATION EXPERIMENT
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import torch

# ----------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------

N_EPISODES = 5
MAX_STEPS = 500
TEST_DELAY = 0.1
MIN_STATE_SAMPLES = 10

agent = delay_sac_agent
evaluation_env = delay_env
base_env = evaluation_env.base_env

DT = float(base_env.dt)
ACTION_DELTA = globals().get("ACTION_DELTA_EVAL", 0.5)

OUTPUT_DIR = "CI_Meta_RL_Generalisation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("UNSEEN TRAFFIC GENERALISATION EXPERIMENT")
print("=" * 65)

# ----------------------------------------------------------
# 2. VALIDATE HMM POSTERIORS
# ----------------------------------------------------------

if "hmm_posteriors" not in globals():

    raise NameError(
        "hmm_posteriors not found. Run the HMM integration "
        "and delay-validation preparation cells first."
    )

posterior_data = np.asarray(
    hmm_posteriors,
    dtype=np.float32
)

if posterior_data.ndim != 2 or posterior_data.shape[1] != 3:
    raise ValueError(
        "Expected an HMM posterior matrix with three states."
    )

if not np.all(np.isfinite(posterior_data)):
    raise ValueError("HMM posterior data contains non-finite values.")

posterior_data = np.clip(posterior_data, 0, 1)

posterior_data /= posterior_data.sum(
    axis=1, keepdims=True
)

# ----------------------------------------------------------
# 3. CONSTRUCT REFERENCE AND HELD-OUT TASKS
# ----------------------------------------------------------

dominant_states = np.argmax(
    posterior_data, axis=1
)

task_distributions = {
    "Reference_Mixed": posterior_data
}

for state in range(3):

    state_data = posterior_data[
        dominant_states == state
    ]

    if len(state_data) >= MIN_STATE_SAMPLES:

        task_distributions[
            f"HMM_State_{state + 1}_Dominant"
        ] = state_data

    else:

        print(
            f"State {state + 1} skipped: "
            f"only {len(state_data)} samples."
        )

print("\nTRAFFIC TASK DISTRIBUTIONS")

for name, data in task_distributions.items():

    print(
        f"{name}: {len(data)} posterior observations"
    )

# ----------------------------------------------------------
# 4. FIXED-DELAY EVALUATION FUNCTION
# ----------------------------------------------------------

def run_generalisation_episode(
    task_name,
    task_data,
    episode_number
):

    # Install task-specific HMM distribution
    base_env.intention_data = task_data.copy()

    state, info = evaluation_env.reset(
        seed=25000 + episode_number
    )

    # Fix communication delay for this episode
    requested_delay_steps = int(
        round(TEST_DELAY / DT)
    )

    evaluation_env.delay_steps = min(
        requested_delay_steps,
        evaluation_env.max_delay_steps
    )

    state = evaluation_env._get_delayed_observation()

    total_reward = 0.0
    spacing_errors = []
    acceleration_values = []
    energy_values = []

    leader_history = []
    follower_history = []

    previous_velocity = None
    previous_action = np.zeros(3, dtype=np.float32)

    terminated = False
    truncated = False
    steps = 0

    while not (terminated or truncated):

        # Generate SAC policy action
        action = agent.select_action(state)

        if isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy()

        action = np.asarray(
            action, dtype=np.float32
        ).reshape(3)

        # Enforce temporal consistency
        action = np.clip(
            action,
            previous_action - ACTION_DELTA,
            previous_action + ACTION_DELTA
        )

        action = np.clip(
            action,
            evaluation_env.action_space.low,
            evaluation_env.action_space.high
        ).astype(np.float32)

        # Execute simulation
        next_state, reward, terminated, truncated, info = (
            evaluation_env.step(action)
        )

        positions = base_env.position.copy()
        velocities = base_env.velocity.copy()

        # Spacing errors
        for i in range(base_env.N):

            preceding_position = (
                base_env.leader_position
                if i == 0
                else positions[i - 1]
            )

            spacing = (
                preceding_position - positions[i] - 4.5
            )

            desired_spacing = (
                5.0 + 1.5 * velocities[i]
            )

            spacing_errors.append(
                spacing - desired_spacing
            )

        # Acceleration and energy proxy
        if previous_velocity is not None:

            acceleration = (
                velocities - previous_velocity
            ) / DT

            acceleration_values.extend(
                acceleration.tolist()
            )

            energy_values.append(
                np.mean(
                    np.abs(acceleration * velocities)
                )
            )

        previous_velocity = velocities.copy()

        leader_history.append(
            base_env.leader_velocity
        )

        follower_history.append(
            velocities.copy()
        )

        total_reward += float(reward)

        previous_action = action.copy()
        state = next_state

        steps += 1

        if steps >= MAX_STEPS:
            break

    # ------------------------------------------------------
    # Calculate disturbance gain
    # ------------------------------------------------------

    leader_history = np.asarray(leader_history)
    follower_history = np.asarray(follower_history)

    leader_rms = np.sqrt(
        np.mean(
            (leader_history - leader_history.mean()) ** 2
        )
    )

    gains = []

    for i in range(base_env.N):

        follower_rms = np.sqrt(
            np.mean(
                (
                    follower_history[:, i]
                    - follower_history[:, i].mean()
                ) ** 2
            )
        )

        gains.append(
            follower_rms / max(leader_rms, 1e-6)
        )

    return {
        "Traffic_Task": task_name,
        "Episode": episode_number,
        "Steps": steps,
        "Total_Reward": total_reward,
        "Spacing_MAE": float(
            np.mean(np.abs(spacing_errors))
        ),
        "Acceleration_Variance": float(
            np.var(acceleration_values)
        ),
        "Energy_Proxy": float(
            np.mean(energy_values)
        ),
        "Disturbance_Gain": float(
            np.max(gains)
        ),
        "Actual_Delay_s": (
            evaluation_env.delay_steps * DT
        )
    }

# ----------------------------------------------------------
# 5. RUN GENERALISATION EXPERIMENT
# ----------------------------------------------------------

original_intention_data = np.asarray(
    base_env.intention_data
).copy()

generalisation_results = []

try:

    for task_index, (task_name, task_data) in enumerate(
        task_distributions.items()
    ):

        print(f"\nEvaluating: {task_name}")

        for episode in range(N_EPISODES):

            result = run_generalisation_episode(
                task_name,
                task_data,
                26000 + task_index * 100 + episode
            )

            generalisation_results.append(result)

            print(
                f"Episode {episode + 1}/{N_EPISODES} | "
                f"Spacing MAE: {result['Spacing_MAE']:.4f} | "
                f"Reward: {result['Total_Reward']:.2f}"
            )

finally:

    # Restore original intention dataset
    base_env.intention_data = (
        original_intention_data.copy()
    )

# ----------------------------------------------------------
# 6. CREATE RESULTS TABLE
# ----------------------------------------------------------

generalisation_df = pd.DataFrame(
    generalisation_results
)

metric_columns = [
    "Spacing_MAE",
    "Acceleration_Variance",
    "Energy_Proxy",
    "Disturbance_Gain",
    "Total_Reward"
]

generalisation_summary = (
    generalisation_df
    .groupby("Traffic_Task")[metric_columns]
    .agg(["mean", "std"])
)

print("\nGENERALISATION RESULTS")
display(generalisation_df.round(5))

print("\nGENERALISATION SUMMARY")
display(generalisation_summary.round(5))

# ----------------------------------------------------------
# 7. PERFORMANCE DEGRADATION
# ----------------------------------------------------------

reference_error = generalisation_df.loc[
    generalisation_df["Traffic_Task"] == "Reference_Mixed",
    "Spacing_MAE"
].mean()

degradation_records = []

for task_name, group in generalisation_df.groupby(
    "Traffic_Task"
):

    mean_error = group["Spacing_MAE"].mean()

    degradation = (
        (mean_error - reference_error)
        / max(reference_error, 1e-8)
    ) * 100

    degradation_records.append({
        "Traffic_Task": task_name,
        "Spacing_MAE": mean_error,
        "Degradation_Percent": degradation
    })

generalisation_degradation = pd.DataFrame(
    degradation_records
)

print("\nGENERALISATION DEGRADATION")
display(generalisation_degradation.round(5))

# ----------------------------------------------------------
# 8. PUBLICATION FIGURES
# ----------------------------------------------------------

fig, axes = plt.subplots(
    2, 2, figsize=(13, 9)
)

plot_metrics = [
    ("Spacing_MAE", "Spacing MAE"),
    ("Acceleration_Variance", "Acceleration Variance"),
    ("Energy_Proxy", "Energy Proxy"),
    ("Disturbance_Gain", "Disturbance Gain")
]

for ax, (metric, title) in zip(
    axes.flat, plot_metrics
):

    grouped = generalisation_df.groupby(
        "Traffic_Task"
    )[metric]

    means = grouped.mean()
    stds = grouped.std().fillna(0)

    ax.bar(
        means.index,
        means.values,
        yerr=stds.values,
        capsize=4
    )

    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle(
    "CI-Meta-RL Generalisation Across HMM Behavioural Distributions"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Generalisation_Analysis.png"
    ),
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Generalisation_Analysis.pdf"
    ),
    bbox_inches="tight"
)

plt.show()
plt.close()

# ----------------------------------------------------------
# 9. SAVE ALL RESULTS
# ----------------------------------------------------------

generalisation_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Generalisation_Episode_Results.csv"
    ),
    index=False
)

generalisation_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Generalisation_Summary.csv"
    )
)

generalisation_degradation.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Generalisation_Degradation.csv"
    ),
    index=False
)

print("\n" + "=" * 65)
print("GENERALISATION EXPERIMENT COMPLETED")
print("=" * 65)

print("Traffic tasks:", len(task_distributions))
print("Episodes per task:", N_EPISODES)
print("Total episodes:", len(generalisation_df))
print("Delay:", TEST_DELAY, "seconds")
print("Results directory:", OUTPUT_DIR)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 93
# ========================================================================

# ==========================================================
# STEP 2M.3: HMM INTENTION RECOGNITION EVALUATION
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from scipy.optimize import linear_sum_assignment

OUTPUT_DIR = "CI_Meta_RL_Intention_Evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("HUMAN-DRIVING INTENTION RECOGNITION EVALUATION")
print("=" * 65)

# ----------------------------------------------------------
# 1. VERIFY REQUIRED COMPONENTS
# ----------------------------------------------------------

required = ["features_df", "hmm_model", "scaler"]

for name in required:
    if name not in globals():
        raise NameError(f"Missing required variable: {name}")

HMM_FEATURES = [
    "velocity_mps",
    "spacing_m",
    "relative_velocity_mps",
    "acceleration_mps2",
    "braking_intensity",
    "acceleration_variation",
    "jerk_magnitude"
]

missing = [
    col for col in HMM_FEATURES
    if col not in features_df.columns
]

if missing:
    raise ValueError(f"Missing HMM features: {missing}")

# ----------------------------------------------------------
# 2. IDENTIFY POSSIBLE INDEPENDENT REFERENCE LABELS
# ----------------------------------------------------------

candidate_labels = [
    "true_intention",
    "intention_label",
    "driving_intention",
    "behaviour_label",
    "behavior_label",
    "driving_style",
    "driver_type",
    "ground_truth",
    "intention_class"
]

available_labels = [
    col for col in candidate_labels
    if col in features_df.columns
]

print("\nAVAILABLE REFERENCE LABEL COLUMNS:")
print(available_labels if available_labels else "None found")

# ----------------------------------------------------------
# 3. PREPARE VALID HMM OBSERVATIONS
# ----------------------------------------------------------

valid_data = (
    features_df[HMM_FEATURES]
    .replace([np.inf, -np.inf], np.nan)
)

valid_mask = valid_data.notna().all(axis=1)

X = valid_data.loc[valid_mask].to_numpy()

X_scaled = scaler.transform(X)

# HMM posterior and predicted states
posterior = hmm_model.predict_proba(X_scaled)

predicted_states = np.argmax(
    posterior, axis=1
)

print("\nHMM OBSERVATION SUMMARY")
print("Valid observations:", len(X))
print("Hidden states:", hmm_model.n_components)

# ----------------------------------------------------------
# 4. STATE DISTRIBUTION
# ----------------------------------------------------------

state_counts = pd.Series(
    predicted_states
).value_counts().sort_index()

state_distribution = pd.DataFrame({
    "HMM_State": [
        f"State {i+1}" for i in state_counts.index
    ],
    "Observation_Count": state_counts.values,
    "Percentage": (
        state_counts.values / len(predicted_states) * 100
    )
})

print("\nHMM STATE DISTRIBUTION")
display(state_distribution.round(3))

# ----------------------------------------------------------
# 5. POSTERIOR CONFIDENCE AND UNCERTAINTY
# ----------------------------------------------------------

posterior_entropy = -np.sum(
    posterior * np.log(posterior + 1e-12),
    axis=1
)

posterior_confidence = np.max(
    posterior, axis=1
)

print("\nHMM INFERENCE QUALITY")
print(
    "Mean posterior confidence:",
    round(float(np.mean(posterior_confidence)), 4)
)

print(
    "Mean posterior entropy:",
    round(float(np.mean(posterior_entropy)), 4)
)

# ----------------------------------------------------------
# 6. CLASSIFICATION METRICS
# ----------------------------------------------------------

if not available_labels:

    print("\n" + "=" * 65)
    print("INDEPENDENT GROUND-TRUTH LABELS NOT AVAILABLE")
    print("=" * 65)

    print(
        "Accuracy, precision, recall and F1-score "
        "cannot be validly calculated."
    )

    print(
        "The HMM state distribution and posterior "
        "uncertainty have been evaluated instead."
    )

    print(
        "\nDo not report the HMM state assignments "
        "as verified aggressive, normal or cautious labels."
    )

    print(
        "\nNext requirement: obtain independently annotated "
        "driving-intention labels or validate a documented "
        "behavioural labelling protocol."
    )

else:

    LABEL_COLUMN = available_labels[0]

    print("\nReference label column:", LABEL_COLUMN)

    # Align labels with valid observations
    y_true_raw = (
        features_df.loc[valid_mask, LABEL_COLUMN]
        .reset_index(drop=True)
    )

    valid_labels = y_true_raw.notna()

    y_true_raw = y_true_raw[valid_labels].astype(str)

    y_pred = predicted_states[valid_labels.to_numpy()]

    # Convert reference labels to integer categories
    label_categories = sorted(y_true_raw.unique())

    if len(label_categories) != 3:
        raise ValueError(
            "Expected exactly three reference categories. "
            f"Found: {label_categories}"
        )

    label_mapping = {
        label: index
        for index, label in enumerate(label_categories)
    }

    y_true = y_true_raw.map(
        label_mapping
    ).to_numpy()

    # ------------------------------------------------------
    # 7. ALIGN HMM STATES USING A CALIBRATION SUBSET
    # ------------------------------------------------------

    rng = np.random.default_rng(42)

    indices = rng.permutation(len(y_true))

    split = int(0.7 * len(indices))

    calibration_idx = indices[:split]
    test_idx = indices[split:]

    calibration_matrix = confusion_matrix(
        y_true[calibration_idx],
        y_pred[calibration_idx],
        labels=[0, 1, 2]
    )

    row_ind, col_ind = linear_sum_assignment(
        -calibration_matrix
    )

    state_to_label = {
        int(col): int(row)
        for row, col in zip(row_ind, col_ind)
    }

    y_pred_aligned = np.array([
        state_to_label.get(int(state), -1)
        for state in y_pred[test_idx]
    ])

    # ------------------------------------------------------
    # 8. TEST-SET METRICS
    # ------------------------------------------------------

    accuracy = accuracy_score(
        y_true[test_idx],
        y_pred_aligned
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true[test_idx],
            y_pred_aligned,
            labels=[0, 1, 2],
            zero_division=0
        )
    )

    metrics_df = pd.DataFrame({
        "Intention": label_categories,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Support": support
    })

    print("\nHELD-OUT TEST PERFORMANCE")
    print("Accuracy:", round(accuracy, 4))
    display(metrics_df.round(4))

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_true[test_idx],
            y_pred_aligned,
            labels=[0, 1, 2],
            target_names=label_categories,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_true[test_idx],
        y_pred_aligned,
        labels=[0, 1, 2]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display_cm = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_categories
    )

    display_cm.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(
        "HMM Driving Intention Recognition"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "HMM_Confusion_Matrix.png"
        ),
        dpi=600,
        bbox_inches="tight"
    )

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "HMM_Confusion_Matrix.pdf"
        ),
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    metrics_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "HMM_Classification_Metrics.csv"
        ),
        index=False
    )

    pd.DataFrame({
        "Reference": y_true[test_idx],
        "Predicted": y_pred_aligned
    }).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "HMM_Test_Predictions.csv"
        ),
        index=False
    )

    print("Classification metrics saved.")

# ----------------------------------------------------------
# 9. SAVE HMM DIAGNOSTICS
# ----------------------------------------------------------

state_distribution.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "HMM_State_Distribution.csv"
    ),
    index=False
)

print("\n" + "=" * 65)
print("HMM EVALUATION COMPLETED")
print("=" * 65)

print("Output directory:", OUTPUT_DIR)


# ========================================================================
# ORIGINAL NOTEBOOK CELL 94
# ========================================================================

# ==========================================================
# STEP 2M.4: CROSS-DATASET COMPATIBILITY AUDIT
# ==========================================================

import numpy as np
import pandas as pd

print("=" * 70)
print("CROSS-DATASET GENERALISATION AUDIT")
print("=" * 70)

# ----------------------------------------------------------
# 1. REQUIRED DATASET INFORMATION
# ----------------------------------------------------------

dataset_names = [
    "highd",
    "ngsim",
    "waymo"
]

# Search common variable names
candidate_names = {
    "highd": [
        "highd_df",
        "highd_data",
        "highD_df",
        "highd_trajectory_df"
    ],
    "ngsim": [
        "trajectory_df",
        "ngsim_df",
        "ngsim_data",
        "ngsim_trajectory_df"
    ],
    "waymo": [
        "waymo_df",
        "waymo_data",
        "waymo_trajectory_df"
    ]
}

# ----------------------------------------------------------
# 2. IDENTIFY AVAILABLE DATASETS
# ----------------------------------------------------------

dataset_inventory = {}
inventory_rows = []

for dataset in dataset_names:

    found_name = None
    found_df = None

    for variable_name in candidate_names[dataset]:

        obj = globals().get(variable_name)

        if isinstance(obj, pd.DataFrame):

            found_name = variable_name
            found_df = obj
            break

    if found_df is not None:

        dataset_inventory[dataset] = found_df

        inventory_rows.append({
            "Dataset": dataset.upper(),
            "Available": "Yes",
            "Variable": found_name,
            "Records": len(found_df),
            "Columns": len(found_df.columns)
        })

    else:

        inventory_rows.append({
            "Dataset": dataset.upper(),
            "Available": "No",
            "Variable": "Not found",
            "Records": 0,
            "Columns": 0
        })

inventory_df = pd.DataFrame(inventory_rows)

print("\nDATASET AVAILABILITY")
display(inventory_df)

# ----------------------------------------------------------
# 3. INSPECT AVAILABLE DATAFRAME SCHEMAS
# ----------------------------------------------------------

for dataset, dataframe in dataset_inventory.items():

    print("\n" + "-" * 65)
    print(dataset.upper(), "DATASET")
    print("-" * 65)

    print("Records:", len(dataframe))
    print("Columns:", list(dataframe.columns))

    print("\nMissing values:")
    print(dataframe.isnull().sum().sum())

# ----------------------------------------------------------
# 4. CHECK COMMON FEATURE AVAILABILITY
# ----------------------------------------------------------

required_features = [
    "velocity_mps",
    "spacing_m",
    "relative_velocity_mps",
    "acceleration_mps2",
    "braking_intensity",
    "acceleration_variation",
    "jerk_magnitude"
]

compatibility_rows = []

for dataset, dataframe in dataset_inventory.items():

    for feature in required_features:

        compatibility_rows.append({
            "Dataset": dataset.upper(),
            "Feature": feature,
            "Available": feature in dataframe.columns
        })

compatibility_df = pd.DataFrame(
    compatibility_rows
)

print("\nFEATURE COMPATIBILITY")
display(compatibility_df)

# ----------------------------------------------------------
# 5. CHECK MISSING DATASETS
# ----------------------------------------------------------

available_datasets = list(dataset_inventory.keys())

missing_datasets = [
    dataset for dataset in dataset_names
    if dataset not in available_datasets
]

print("\n" + "=" * 70)
print("CROSS-DATASET AUDIT SUMMARY")
print("=" * 70)

print("Available datasets:", available_datasets)
print("Missing datasets:", missing_datasets)

if len(available_datasets) == 3:

    print(
        "\nAll three datasets are available."
    )

    print(
        "Proceed to feature harmonisation and "
        "cross-dataset evaluation."
    )

elif len(available_datasets) > 0:

    print(
        "\nSome datasets are available, "
        "but cross-dataset evaluation is incomplete."
    )

else:

    print(
        "\nNo recognised dataset DataFrames were found."
    )

print("\nAUDIT COMPLETED.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 95
# ========================================================================

# ==========================================================
# STEP 2N.1: FINAL MANUSCRIPT CLAIM AUDIT
# ==========================================================

import numpy as np
import pandas as pd
import os

print("=" * 70)
print("CI-META-RL MANUSCRIPT CLAIM VALIDATION")
print("=" * 70)

# ----------------------------------------------------------
# 1. CHECK AVAILABLE EXPERIMENTAL RESULTS
# ----------------------------------------------------------

result_variables = {
    "Final evaluation": "evaluation_df",
    "Baseline comparison": "benchmark_df",
    "Delay robustness": "delay_episode_df",
    "Unseen traffic generalisation": "generalisation_df",
    "Intention classification": "metrics_df",
    "HMM state distribution": "state_distribution"
}

availability = []

for description, variable in result_variables.items():

    available = (
        variable in globals()
        and isinstance(globals()[variable], pd.DataFrame)
    )

    availability.append({
        "Experiment": description,
        "Available": available,
        "Records": (
            len(globals()[variable])
            if available else 0
        )
    })

availability_df = pd.DataFrame(availability)

print("\nEXPERIMENTAL DATA AVAILABILITY")
display(availability_df)

# ----------------------------------------------------------
# 2. VERIFY BASELINE RESULTS
# ----------------------------------------------------------

if "benchmark_df" in globals():

    df = benchmark_df.copy()

    print("\nBASELINE RESULTS")

    if "Controller" in df.columns:
        print("Controllers:", df["Controller"].tolist())

    for column in [
        "Spacing_MAE",
        "Acceleration_Variance",
        "Energy_Proxy",
        "Disturbance_Gain"
    ]:

        if column in df.columns:

            print(
                f"{column}:",
                df[column].to_dict()
            )

# ----------------------------------------------------------
# 3. VERIFY FINAL EVALUATION RESULTS
# ----------------------------------------------------------

if "evaluation_df" in globals():

    df = evaluation_df.copy()

    print("\nFINAL EVALUATION MEANS")

    for column in [
        "Spacing_MAE",
        "Acceleration_Variance",
        "Energy_Proxy",
        "Empirical_Disturbance_Gain"
    ]:

        if column in df.columns:

            print(
                column,
                "=",
                round(float(df[column].mean()), 6)
            )

# ----------------------------------------------------------
# 4. VERIFY COMMUNICATION DELAY RESULTS
# ----------------------------------------------------------

if "delay_episode_df" in globals():

    df = delay_episode_df.copy()

    print("\nCOMMUNICATION DELAY RESULTS")

    if "Actual_Delay_s" in df.columns:

        for delay, group in df.groupby("Actual_Delay_s"):

            print(
                f"Delay {delay:.3f}s | "
                f"Spacing MAE: "
                f"{group['Spacing_MAE'].mean():.5f} | "
                f"Disturbance gain: "
                f"{group['Disturbance_Gain'].mean():.5f}"
            )

# ----------------------------------------------------------
# 5. VERIFY GENERALISATION RESULTS
# ----------------------------------------------------------

if "generalisation_df" in globals():

    df = generalisation_df.copy()

    print("\nGENERALISATION RESULTS")

    if "Traffic_Task" in df.columns:

        for task, group in df.groupby("Traffic_Task"):

            print(
                task,
                "| Mean spacing MAE:",
                round(
                    float(group["Spacing_MAE"].mean()),
                    6
                )
            )

# ----------------------------------------------------------
# 6. VERIFY INTENTION CLASSIFICATION
# ----------------------------------------------------------

if "metrics_df" in globals():

    df = metrics_df.copy()

    print("\nINTENTION CLASSIFICATION RESULTS")

    display(df)

    print(
        "Note: Classification results require "
        "independent reference labels."
    )

# ----------------------------------------------------------
# 7. CHECK DATASET AVAILABILITY
# ----------------------------------------------------------

dataset_variables = {
    "HighD": [
        "highd_df",
        "highd_data",
        "highD_df"
    ],
    "NGSIM": [
        "trajectory_df",
        "ngsim_df",
        "ngsim_data"
    ],
    "Waymo": [
        "waymo_df",
        "waymo_data"
    ]
}

print("\nDATASET AVAILABILITY")

for dataset, names in dataset_variables.items():

    available = [
        name for name in names
        if isinstance(globals().get(name), pd.DataFrame)
    ]

    print(
        dataset,
        ":",
        available if available else "Not confirmed"
    )

# ----------------------------------------------------------
# 8. MANUSCRIPT CLAIM REGISTER
# ----------------------------------------------------------

manuscript_claims = pd.DataFrame([
    ["HighD intention accuracy", 91, "Independent labelled test"],
    ["NGSIM intention accuracy", 87, "Independent labelled test"],
    ["Waymo intention accuracy", 89, "Independent labelled test"],
    ["Spacing error", 0.217, "Final evaluation"],
    ["Acceleration variance", 0.189, "Final evaluation"],
    ["Energy consumption", 1.77, "Physical energy validation"],
    ["String stability index", 0.91, "Formal stability evaluation"],
    ["Unseen traffic degradation (%)", 5.6, "Held-out experiment"],
    ["String stability under delay", 0.94, "Formal delay stability evaluation"]
], columns=[
    "Manuscript Claim",
    "Reported Value",
    "Required Evidence"
])

manuscript_claims["Validation Status"] = (
    "Not yet independently verified"
)

print("\nMANUSCRIPT CLAIM REGISTER")
display(manuscript_claims)

# ----------------------------------------------------------
# 9. SAVE AUDIT REPORT
# ----------------------------------------------------------

output_dir = "CI_Meta_RL_Manuscript_Audit"

os.makedirs(output_dir, exist_ok=True)

availability_df.to_csv(
    os.path.join(output_dir, "Experiment_Availability.csv"),
    index=False
)

manuscript_claims.to_csv(
    os.path.join(output_dir, "Manuscript_Claim_Register.csv"),
    index=False
)

print("\n" + "=" * 70)
print("MANUSCRIPT AUDIT COMPLETED")
print("=" * 70)

print("Audit files saved:", output_dir)
print("No unsupported research claims have been verified.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 96
# ========================================================================

# ==========================================================
# STEP 2O.1: CI-META-RL RESEARCH REPRODUCIBILITY PACKAGE
# ==========================================================

import os
import json
import zipfile
import hashlib
from datetime import datetime
from pathlib import Path

# ----------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------

ROOT = Path("/content")

PACKAGE_DIR = ROOT / "CI_Meta_RL_Research_Package"
PACKAGE_DIR.mkdir(exist_ok=True)

ZIP_PATH = ROOT / "CI_Meta_RL_Complete_Research_Package.zip"

# Directories containing previous experimental outputs
TARGET_DIRS = [
    "CI_Meta_RL_Final_Results",
    "CI_Meta_RL_Delay_Validation",
    "CI_Meta_RL_Generalisation",
    "CI_Meta_RL_Intention_Evaluation",
    "CI_Meta_RL_Manuscript_Audit"
]

# ----------------------------------------------------------
# 2. FILE DISCOVERY
# ----------------------------------------------------------

print("=" * 65)
print("CI-META-RL RESEARCH PACKAGE PREPARATION")
print("=" * 65)

discovered_files = []

for directory in TARGET_DIRS:

    folder = ROOT / directory

    if folder.exists():

        for file in folder.rglob("*"):

            if file.is_file():
                discovered_files.append(file)

        print("AVAILABLE:", directory)

    else:

        print("NOT FOUND:", directory)

# Also collect previously saved root-level experimental CSV files
root_csv_files = [
    ROOT / "CI_Meta_RL_Final_Evaluation.csv",
    ROOT / "CI_Meta_RL_Baseline_Comparison.csv",
    ROOT / "CI_Meta_RL_Baseline_Inventory.csv"
]

for file in root_csv_files:

    if file.exists():
        discovered_files.append(file)

# Remove duplicate paths
discovered_files = list(
    dict.fromkeys(discovered_files)
)

# ----------------------------------------------------------
# 3. CLASSIFY EXPERIMENTAL FILES
# ----------------------------------------------------------

manifest = []

for file in discovered_files:

    relative_path = str(file.relative_to(ROOT))

    extension = file.suffix.lower()

    if extension == ".csv":
        category = "Experimental data"

    elif extension in [".png", ".pdf", ".svg"]:
        category = "Research figures"

    elif extension in [".pt", ".pth", ".pkl", ".joblib"]:
        category = "Model or serialized data"

    elif extension in [".json", ".txt"]:
        category = "Documentation"

    else:
        category = "Other research file"

    digest = hashlib.sha256(
        file.read_bytes()
    ).hexdigest()

    manifest.append({
        "filename": file.name,
        "path": relative_path,
        "category": category,
        "size_bytes": file.stat().st_size,
        "sha256": digest
    })

# ----------------------------------------------------------
# 4. CREATE REPRODUCIBILITY MANIFEST
# ----------------------------------------------------------

report = {
    "project": "Cognitive Intention-Aware Meta-Reinforcement Learning",
    "framework": "CI-Meta-RL",
    "programming_language": "Python",
    "generated": datetime.now().isoformat(),
    "files_discovered": len(manifest),
    "experimental_components": [
        "HMM intention inference",
        "SAC control",
        "MAML meta-learning",
        "Delay-aware control",
        "Baseline comparison",
        "Communication-delay evaluation",
        "Traffic generalisation",
        "Manuscript claim validation"
    ],
    "files": manifest
}

manifest_path = PACKAGE_DIR / "reproducibility_manifest.json"

with open(manifest_path, "w") as f:
    json.dump(report, f, indent=4)

# ----------------------------------------------------------
# 5. CREATE README
# ----------------------------------------------------------

readme = """
CI-META-RL RESEARCH REPRODUCIBILITY PACKAGE
============================================

Research:
Cognitive Intention-Aware Meta-Reinforcement Learning
for Mixed-Vehicle Platooning

Programming language:
Python

Contents:
1. Experimental CSV files
2. Publication figures
3. Baseline comparisons
4. Communication-delay experiments
5. Traffic generalisation experiments
6. HMM intention evaluation
7. Manuscript claim audit
8. Reproducibility manifest

IMPORTANT:
The presence of an output file does not independently
validate its scientific correctness.

Model checkpoints, complete source code, dataset licences,
dependency versions and independent ground-truth labels
must be verified separately before publication.

Only discovered files are included.
Missing files have not been fabricated.
"""

readme_path = PACKAGE_DIR / "README.txt"

readme_path.write_text(readme)

# ----------------------------------------------------------
# 6. CREATE ZIP PACKAGE
# ----------------------------------------------------------

with zipfile.ZipFile(
    ZIP_PATH,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as archive:

    archive.write(
        manifest_path,
        arcname="reproducibility_manifest.json"
    )

    archive.write(
        readme_path,
        arcname="README.txt"
    )

    for file in discovered_files:

        archive.write(
            file,
            arcname=str(file.relative_to(ROOT))
        )

# ----------------------------------------------------------
# 7. FINAL PACKAGE SUMMARY
# ----------------------------------------------------------

print("\n" + "=" * 65)
print("RESEARCH PACKAGE COMPLETED")
print("=" * 65)

print("Files collected:", len(discovered_files))
print("Manifest:", manifest_path)
print("ZIP package:", ZIP_PATH)

print("\nFILE INVENTORY")

for item in manifest:
    print(
        f"{item['category']}: {item['filename']}"
    )

print("\nPackage size (MB):",
      round(ZIP_PATH.stat().st_size / (1024**2), 3))

print("\nSTEP 2O.1 COMPLETED.")


# ========================================================================
# ORIGINAL NOTEBOOK CELL 97
# ========================================================================

# ==========================================================
# STEP 2O.2: FINAL SCIENTIFIC REPRODUCIBILITY AUDIT
# ==========================================================

import os
import sys
import json
import inspect
import hashlib
import importlib.metadata
import numpy as np
import pandas as pd
from pathlib import Path

print("=" * 75)
print("CI-META-RL FINAL SCIENTIFIC REPRODUCIBILITY AUDIT")
print("=" * 75)

audit = {}

# ----------------------------------------------------------
# 1. MODEL AVAILABILITY
# ----------------------------------------------------------

model_names = [
    "sac_agent",
    "delay_sac_agent",
    "ddpg_agent",
    "td3_agent",
    "ppo_agent",
    "drl_cacc_agent"
]

model_results = []

for name in model_names:

    obj = globals().get(name)

    available = obj is not None

    actor_parameters = None
    critic_parameters = None

    if available:

        actor = getattr(obj, "actor", None)

        if actor is not None and hasattr(actor, "parameters"):

            actor_parameters = sum(
                p.numel() for p in actor.parameters()
            )

        critic = getattr(obj, "critic1", None)

        if critic is not None and hasattr(critic, "parameters"):

            critic_parameters = sum(
                p.numel() for p in critic.parameters()
            )

    model_results.append({
        "Model": name,
        "Available": available,
        "Actor_Parameters": actor_parameters,
        "Critic_Parameters": critic_parameters
    })

model_df = pd.DataFrame(model_results)

print("\n1. MODEL AVAILABILITY")
display(model_df)

audit["models"] = model_results

# ----------------------------------------------------------
# 2. HMM REPRODUCIBILITY
# ----------------------------------------------------------

hmm = globals().get("hmm_model")
scaler_obj = globals().get("scaler")

hmm_results = {
    "HMM_available": hmm is not None,
    "Scaler_available": scaler_obj is not None,
    "HMM_type": type(hmm).__name__ if hmm is not None else None,
    "Number_of_states": getattr(hmm, "n_components", None)
}

if hmm is not None:

    hmm_results["Converged"] = getattr(
        hmm, "monitor_", None
    ) is not None and getattr(
        hmm.monitor_, "converged", False
    )

    hmm_results["Training_iterations"] = getattr(
        getattr(hmm, "monitor_", None),
        "iter",
        None
    )

print("\n2. HMM REPRODUCIBILITY")
display(pd.DataFrame([hmm_results]))

audit["hmm"] = hmm_results

# ----------------------------------------------------------
# 3. MAML TRAINING AND ADAPTATION
# ----------------------------------------------------------

maml_variables = [
    "maml_history",
    "meta_history",
    "meta_training_history",
    "task_losses",
    "meta_agent",
    "meta_model",
    "meta_parameters",
    "maml_agent"
]

maml_inventory = []

for name in maml_variables:

    obj = globals().get(name)

    maml_inventory.append({
        "Variable": name,
        "Available": obj is not None,
        "Type": type(obj).__name__ if obj is not None else None,
        "Length": (
            len(obj)
            if obj is not None and hasattr(obj, "__len__")
            else None
        )
    })

print("\n3. MAML TRAINING INVENTORY")
display(pd.DataFrame(maml_inventory))

# Search for explicit adaptation functions
adaptation_names = [
    name for name, obj in globals().items()
    if callable(obj) and any(
        term in name.lower()
        for term in ["adapt", "meta_update", "inner_loop", "maml"]
    )
]

print("Potential adaptation functions:", adaptation_names)

audit["maml"] = {
    "inventory": maml_inventory,
    "adaptation_functions": adaptation_names
}

# ----------------------------------------------------------
# 4. ENVIRONMENT VALIDATION
# ----------------------------------------------------------

environment_names = [
    "env",
    "delay_env"
]

environment_results = []

for name in environment_names:

    environment = globals().get(name)

    if environment is None:

        environment_results.append({
            "Environment": name,
            "Available": False
        })

        continue

    environment_results.append({
        "Environment": name,
        "Available": True,
        "Class": type(environment).__name__,
        "Observation_Shape": str(
            environment.observation_space.shape
        ),
        "Action_Shape": str(
            environment.action_space.shape
        )
    })

print("\n4. ENVIRONMENT VALIDATION")
display(pd.DataFrame(environment_results))

audit["environments"] = environment_results

# ----------------------------------------------------------
# 5. DATASET AVAILABILITY
# ----------------------------------------------------------

dataset_candidates = {
    "HighD": [
        "highd_df", "highd_data",
        "highD_df", "highd_trajectory_df"
    ],
    "NGSIM": [
        "trajectory_df", "ngsim_df",
        "ngsim_data", "ngsim_trajectory_df"
    ],
    "Waymo": [
        "waymo_df", "waymo_data",
        "waymo_trajectory_df"
    ]
}

dataset_results = []

for dataset, candidates in dataset_candidates.items():

    found = []

    for variable in candidates:

        obj = globals().get(variable)

        if isinstance(obj, pd.DataFrame):

            found.append({
                "Variable": variable,
                "Records": len(obj),
                "Columns": len(obj.columns)
            })

    dataset_results.append({
        "Dataset": dataset,
        "Available": len(found) > 0,
        "Details": found
    })

print("\n5. DATASET AVAILABILITY")
display(pd.DataFrame([
    {
        "Dataset": x["Dataset"],
        "Available": x["Available"],
        "Details": str(x["Details"])
    }
    for x in dataset_results
]))

audit["datasets"] = dataset_results

# ----------------------------------------------------------
# 6. EXPERIMENTAL RESULTS
# ----------------------------------------------------------

result_variables = [
    "evaluation_df",
    "benchmark_df",
    "delay_episode_df",
    "generalisation_df",
    "metrics_df",
    "state_distribution"
]

result_inventory = []

for name in result_variables:

    obj = globals().get(name)

    result_inventory.append({
        "Results": name,
        "Available": isinstance(obj, pd.DataFrame),
        "Records": (
            len(obj)
            if isinstance(obj, pd.DataFrame)
            else 0
        )
    })

print("\n6. EXPERIMENTAL RESULTS")
display(pd.DataFrame(result_inventory))

audit["experimental_results"] = result_inventory

# ----------------------------------------------------------
# 7. SAVED MODEL CHECKPOINTS
# ----------------------------------------------------------

checkpoint_extensions = [
    ".pt", ".pth", ".ckpt", ".pkl", ".joblib"
]

checkpoint_files = []

for root in [
    Path("/content"),
    Path(".")
]:

    if root.exists():

        for extension in checkpoint_extensions:

            checkpoint_files.extend(
                root.glob(f"*{extension}")
            )

checkpoint_files = list({
    str(p.resolve()): p
    for p in checkpoint_files
}.values())

checkpoint_results = [
    {
        "File": p.name,
        "Size_MB": round(
            p.stat().st_size / (1024 ** 2), 3
        )
    }
    for p in checkpoint_files
]

print("\n7. MODEL CHECKPOINTS")

if checkpoint_results:
    display(pd.DataFrame(checkpoint_results))
else:
    print("No checkpoint files found in searched root directories.")

audit["checkpoints"] = checkpoint_results

# ----------------------------------------------------------
# 8. SOFTWARE DEPENDENCIES
# ----------------------------------------------------------

packages = [
    "numpy",
    "pandas",
    "matplotlib",
    "torch",
    "scikit-learn",
    "gymnasium",
    "hmmlearn",
    "scipy"
]

dependency_results = []

for package in packages:

    try:
        version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        version = "Not installed"

    dependency_results.append({
        "Package": package,
        "Version": version
    })

print("\n8. PYTHON DEPENDENCIES")
display(pd.DataFrame(dependency_results))

audit["dependencies"] = dependency_results

# ----------------------------------------------------------
# 9. FINAL AUDIT REPORT
# ----------------------------------------------------------

output_dir = Path(
    "/content/CI_Meta_RL_Final_Audit"
)

output_dir.mkdir(exist_ok=True)

report_path = output_dir / "Scientific_Reproducibility_Audit.json"

with open(report_path, "w") as f:
    json.dump(audit, f, indent=4, default=str)

print("\n" + "=" * 75)
print("FINAL REPRODUCIBILITY AUDIT COMPLETED")
print("=" * 75)

print("Python version:", sys.version.split()[0])
print("Audit report:", report_path)

print("\nIMPORTANT:")
print("Availability does not establish scientific validity.")
print("MAML training does not automatically prove adaptation.")
print("Dataset names do not prove cross-dataset evaluation.")
print("Saved model objects do not guarantee reproducible checkpoints.")

print("\nPlease preserve this audit output for the final manuscript review.")
