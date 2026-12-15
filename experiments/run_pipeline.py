"""End-to-end CI-Meta-RL pipeline skeleton.

Requires processed NGSIM data and an installed environment. The script is
provided as a reproducible starting workflow; it does not recreate or certify
the numerical claims in the manuscript.
"""
from pathlib import Path
import pandas as pd

from ci_meta_rl.preprocessing import run_ngsim_pipeline
from ci_meta_rl.intention_inference import DrivingIntentionHMM
from ci_meta_rl.simulation import MixedPlatoonEnv
from ci_meta_rl.meta_rl_controller import (
    SACAgent, ReplayBuffer, DEFAULT_TRAFFIC_TASKS,
    build_meta_dataset, create_meta_optimizer, maml_meta_update,
)
from ci_meta_rl.delay_aware_control import (
    DelayAwarePlatoonEnv, collect_delay_aware_episodes,
)
from ci_meta_rl.experiments import ExperimentConfig

def main():
    cfg = ExperimentConfig()
    cfg.save("configs/default_experiment.json")
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("results/models").mkdir(parents=True, exist_ok=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)

    # Public endpoint sample (default 1,000 rows, as in notebook).
    raw, cleaned, features, hmm_frame = run_ngsim_pipeline(
        limit=1000, save_dir="data/processed"
    )

    hmm = DrivingIntentionHMM()
    hmm_summary = hmm.fit(hmm_frame)
    hmm.save("results/models/hmm_model.joblib")
    posterior = hmm.predict_proba(hmm_frame).astype("float32")

    # The HMM states are anonymous latent states. Do not call them
    # aggressive/normal/cautious without external validation.
    env = MixedPlatoonEnv(posterior)
    agent = SACAgent(
        env.observation_space.shape[0],
        env.action_space.shape[0],
        gamma=cfg.sac_gamma,
        tau=cfg.sac_tau,
        learning_rate=cfg.sac_learning_rate,
        action_low=env.action_space.low,
        action_high=env.action_space.high,
    )
    replay = ReplayBuffer(cfg.replay_capacity, seed=cfg.seed)

    state, _ = env.reset(seed=cfg.seed)
    for step in range(3000):
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        replay.add(state, action, reward, next_state, terminated or truncated)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset(seed=cfg.seed + step + 1)
        if len(replay) >= cfg.sac_batch_size:
            agent.update(replay, cfg.sac_batch_size)

    meta_dataset = build_meta_dataset(
        env, agent, DEFAULT_TRAFFIC_TASKS, episodes=2, seed=1000
    )
    meta_optimizer = create_meta_optimizer(agent, cfg.maml_meta_lr)
    maml_history = []
    for _ in range(cfg.maml_epochs):
        maml_history.append(maml_meta_update(
            agent, meta_dataset, meta_optimizer,
            inner_lr=cfg.maml_inner_lr,
            inner_steps=cfg.maml_inner_steps,
            batch_size=cfg.maml_batch_size,
        ))

    agent.save_checkpoint(
        "results/models/ci_meta_rl_sac_maml.pt",
        extra={"config": cfg.__dict__, "maml_history": maml_history},
    )

    delay_env = DelayAwarePlatoonEnv(env, cfg.max_communication_delay_s)
    delay_results, delay_transitions = collect_delay_aware_episodes(
        delay_env, agent,
        episodes=cfg.delay_control_episodes,
        max_steps=cfg.delay_control_max_steps,
        action_delta=cfg.action_delta,
        seed=cfg.seed + 7000,
    )
    pd.DataFrame(delay_results).to_csv(
        "results/tables/delay_episode_results.csv", index=False
    )
    print("Pipeline execution finished.")
    print("HMM training summary:", hmm_summary)
    print("Review metrics and data provenance before manuscript use.")

if __name__ == "__main__":
    main()
