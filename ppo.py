"""
Proximal Policy Optimization (PPO) - Multi-Actor Implementation
Paper: https://arxiv.org/abs/1707.06347

Features:
  - n_envs parallel environments
  - CSV experiment logging (training metrics + per-step action analysis)
  - Video recording with per-frame policy introspection CSV
"""

import csv
import os
import time
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal
from dataclasses import dataclass
from typing import Optional
import gymnasium as gym
from gymnasium.vector import SyncVectorEnv, AsyncVectorEnv
from gymnasium.wrappers import RecordVideo
import matplotlib

matplotlib.use("Agg")  # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ─────────────────────────────────────────────
#  Hyperparameters
# ─────────────────────────────────────────────

os.environ["MUJOCO_GL"] = "egl"


@dataclass
class PPOConfig:
    # Environment
    env_id: str = "CartPole-v1"
    continuous: bool = False
    run_name: str = ""  # auto-set to env_id + timestamp if empty

    # Rollout
    n_steps: int = 128  # steps per env per update
    n_envs: int = 8  # parallel environments
    async_envs: bool = False

    # Training
    n_epochs: int = 10
    batch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    lr: float = 3e-4
    total_timesteps: int = 500_000

    # Logging & video
    log_dir: str = "runs"  # root folder for all outputs
    video_episodes: int = 3  # how many episodes to record in record_video()
    eval_interval: int = 10000  # evaluate every this many training timesteps
    n_eval_episodes: int = 10  # episodes per evaluation (more = lower variance)
    checkpoint_interval: int = 500000

    @property
    def buffer_size(self) -> int:
        return self.n_steps * self.n_envs

    def resolve_run_name(self):
        if not self.run_name:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_name = f"{self.env_id}__{ts}"


# ─────────────────────────────────────────────
#  Neural Network
# ─────────────────────────────────────────────


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(
        self, obs_dim: int, act_dim: int, continuous: bool = False, hidden: int = 64
    ):
        super().__init__()
        self.continuous = continuous
        self.act_dim = act_dim

        self.trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
        )
        self.critic = layer_init(nn.Linear(hidden, 1), std=1.0)

        if continuous:
            self.actor_mean = layer_init(nn.Linear(hidden, act_dim), std=0.01)
            self.actor_log_std = nn.Parameter(torch.zeros(act_dim))
        else:
            self.actor = layer_init(nn.Linear(hidden, act_dim), std=0.01)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self.trunk(x))

    def get_action_and_value(
        self, x: torch.Tensor, action: Optional[torch.Tensor] = None
    ):
        features = self.trunk(x)
        value = self.critic(features)

        if self.continuous:
            mean = self.actor_mean(features)
            std = self.actor_log_std.exp().expand_as(mean)
            dist = Normal(mean, std)
        else:
            dist = Categorical(logits=self.actor(features))

        if action is None:
            action = dist.sample().squeeze(0)

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        if self.continuous:
            log_prob = log_prob.sum(-1)
            entropy = entropy.sum(-1)

        return action, log_prob, entropy, value

    def get_policy_info(self, x: torch.Tensor):
        """
        Returns a dict with full policy details for a single observation.
        Used during video recording to explain every decision.

        For discrete envs:
          - action_probs   : probability of each action
          - action_taken   : sampled action index
          - chosen_prob    : probability of the chosen action
          - entropy        : policy entropy (higher = more uncertain)
          - value          : critic's estimate of V(s)

        For continuous envs:
          - mean / std     : parameters of the Normal distribution
          - action_taken   : sampled action vector
          - log_prob       : log-probability of the chosen action
          - entropy        : policy entropy
          - value          : critic's estimate of V(s)
        """
        with torch.no_grad():
            features = self.trunk(x)
            value = self.critic(features).item()

            if self.continuous:
                mean = self.actor_mean(features)
                std = self.actor_log_std.exp().expand_as(mean)
                dist = Normal(mean, std)
                action = dist.sample()
                return {
                    "action_taken": action.cpu().numpy().squeeze(0),
                    "mean": mean.cpu().numpy().squeeze(0).tolist(),
                    "std": std.cpu().numpy().squeeze(0).tolist(),
                    "log_prob": dist.log_prob(action).sum().item(),
                    "entropy": dist.entropy().sum().item(),
                    "value": value,
                }
            else:
                logits = self.actor(features)
                probs = torch.softmax(logits, dim=-1).squeeze()
                dist = Categorical(probs=probs)
                action = dist.sample()
                return {
                    "action_taken": action.item(),
                    "action_probs": probs.cpu().numpy().tolist(),
                    "chosen_prob": probs[action].item(),
                    "entropy": dist.entropy().item(),
                    "value": value,
                    # Why this action? because it had the highest probability:
                    "greedy_action": probs.argmax().item(),
                    "was_greedy": (action.item() == probs.argmax().item()),
                }


# ─────────────────────────────────────────────
#  Rollout Buffer
# ─────────────────────────────────────────────


class RolloutBuffer:
    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        obs_dim: int,
        act_dim: int,
        continuous: bool,
        device: torch.device,
    ):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.device = device
        self.continuous = continuous
        act_shape = (act_dim,) if continuous else ()

        self.obs = torch.zeros(n_steps, n_envs, obs_dim).to(device)
        self.actions = torch.zeros(n_steps, n_envs, *act_shape).to(device)
        self.logprobs = torch.zeros(n_steps, n_envs).to(device)
        self.rewards = torch.zeros(n_steps, n_envs).to(device)
        self.dones = torch.zeros(n_steps, n_envs).to(device)
        self.values = torch.zeros(n_steps, n_envs).to(device)
        self.advantages = torch.zeros(n_steps, n_envs).to(device)
        self.ptr = 0

    def store(self, obs, actions, logprobs, rewards, dones, values):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = actions
        self.logprobs[self.ptr] = logprobs
        self.rewards[self.ptr] = rewards
        self.dones[self.ptr] = dones
        self.values[self.ptr] = values
        self.ptr += 1

    def compute_gae(self, last_values, last_dones, gamma, gae_lambda):
        gae = torch.zeros(self.n_envs, device=self.device)
        for t in reversed(range(self.n_steps)):
            nv = last_values if t == self.n_steps - 1 else self.values[t + 1]
            nd = last_dones if t == self.n_steps - 1 else self.dones[t + 1]
            delta = self.rewards[t] + gamma * nv * (1 - nd) - self.values[t]
            gae = delta + gamma * gae_lambda * (1 - nd) * gae
            self.advantages[t] = gae
        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int):
        total = self.n_steps * self.n_envs
        obs = self.obs.reshape(total, -1)
        actions = self.actions.reshape(total, *self.actions.shape[2:])
        logprobs = self.logprobs.reshape(total)
        advs = self.advantages.reshape(total)
        rets = self.returns.reshape(total)
        indices = torch.randperm(total, device=self.device)
        for start in range(0, total, batch_size):
            idx = indices[start : start + batch_size]
            yield obs[idx], actions[idx], logprobs[idx], advs[idx], rets[idx]

    def reset(self):
        self.ptr = 0


# ─────────────────────────────────────────────
#  Experiment Logger
# ─────────────────────────────────────────────


class ExperimentLogger:
    """
    Writes two CSV files per run:

    1. training_log.csv  — one row per PPO update
       columns: timestep, update, episodes, mean_return, min_return, max_return,
                mean_ep_len, pg_loss, vf_loss, entropy, total_loss,
                mean_advantage, std_advantage, mean_value, elapsed_sec

    2. action_log.csv  — one row per TRANSITION in the rollout buffer
       columns: update, env_id, step, action, log_prob, value, advantage, reward
       This lets you replay exactly what the agent did and why in every update.
    """

    TRAIN_FIELDS = [
        "timestep",
        "update",
        "episodes",
        "mean_return",
        "min_return",
        "max_return",
        "mean_ep_len",
        "pg_loss",
        "vf_loss",
        "entropy",
        "total_loss",
        "mean_advantage",
        "std_advantage",
        "mean_value",
        "elapsed_sec",
    ]

    ACTION_FIELDS = [
        "update",
        "env_idx",
        "step",
        "action",
        "log_prob",
        "value",
        "advantage",
        "reward",
    ]

    EVAL_FIELDS = [
        "timestep",
        "elapsed_sec",
        "mean_reward",
        "std_reward",
        "min_reward",
        "max_reward",
        "n_episodes",
        "sum_reward",
    ]

    def __init__(self, run_dir: str):
        os.makedirs(run_dir, exist_ok=True)
        self.run_dir = run_dir
        self._t0 = time.time()

        self._train_f = open(os.path.join(run_dir, "training_log.csv"), "a", newline="")
        self._action_f = open(os.path.join(run_dir, "action_log.csv"), "a", newline="")
        self._eval_f = open(os.path.join(run_dir, "eval_log.csv"), "a", newline="")

        self._train_w = csv.DictWriter(self._train_f, fieldnames=self.TRAIN_FIELDS)
        self._action_w = csv.DictWriter(self._action_f, fieldnames=self.ACTION_FIELDS)
        self._eval_w = csv.DictWriter(self._eval_f, fieldnames=self.EVAL_FIELDS)

        self._train_w.writeheader()
        self._action_w.writeheader()
        self._eval_w.writeheader()

    def log_update(
        self,
        timestep: int,
        update: int,
        ep_returns: list,
        ep_lengths: list,
        metrics: dict,
        buffer: RolloutBuffer,
    ):
        """Called once per PPO update."""

        # ── Training metrics row ──────────────────────────────────
        adv_flat = buffer.advantages.cpu().numpy().reshape(-1)
        val_flat = buffer.values.cpu().numpy().reshape(-1)

        self._train_w.writerow(
            {
                "timestep": timestep,
                "update": update,
                "episodes": len(ep_returns),
                "mean_return": round(float(np.mean(ep_returns)), 4)
                if ep_returns
                else "",
                "min_return": round(float(np.min(ep_returns)), 4) if ep_returns else "",
                "max_return": round(float(np.max(ep_returns)), 4) if ep_returns else "",
                "mean_ep_len": round(float(np.mean(ep_lengths)), 2)
                if ep_lengths
                else "",
                "pg_loss": round(metrics["pg_loss"], 6),
                "vf_loss": round(metrics["vf_loss"], 6),
                "entropy": round(metrics["entropy"], 6),
                "total_loss": round(metrics["loss"], 6),
                "mean_advantage": round(float(adv_flat.mean()), 4),
                "std_advantage": round(float(adv_flat.std()), 4),
                "mean_value": round(float(val_flat.mean()), 4),
                "elapsed_sec": round(time.time() - self._t0, 1),
            }
        )
        self._train_f.flush()

        # ── Per-transition action log ─────────────────────────────
        # Shape: (n_steps, n_envs)
        actions = buffer.actions.cpu().numpy()
        logprobs = buffer.logprobs.cpu().numpy()
        values = buffer.values.cpu().numpy()
        advantages = buffer.advantages.cpu().numpy()
        rewards = buffer.rewards.cpu().numpy()
        n_steps, n_envs = rewards.shape

        rows = []
        for t in range(n_steps):
            for e in range(n_envs):
                act = actions[t, e]
                rows.append(
                    {
                        "update": update,
                        "env_idx": e,
                        "step": t,
                        "action": act.tolist()
                        if hasattr(act, "tolist")
                        else float(act),
                        "log_prob": round(float(logprobs[t, e]), 6),
                        "value": round(float(values[t, e]), 4),
                        "advantage": round(float(advantages[t, e]), 4),
                        "reward": round(float(rewards[t, e]), 4),
                    }
                )
        self._action_w.writerows(rows)
        self._action_f.flush()

    def log_eval(self, timestep: int, rewards: list):
        """
        Called every eval_interval timesteps with the greedy evaluation rewards.
        rewards: list of per-episode total rewards from the evaluation rollout.
        """
        self._eval_w.writerow(
            {
                "timestep": timestep,
                "elapsed_sec": round(time.time() - self._t0, 1),
                "mean_reward": round(float(np.mean(rewards)), 4),
                "sum_reward": round(float(np.sum(rewards)), 4),
                "std_reward": round(float(np.std(rewards)), 4),
                "min_reward": round(float(np.min(rewards)), 4),
                "max_reward": round(float(np.max(rewards)), 4),
                "n_episodes": len(rewards),
            }
        )
        self._eval_f.flush()

    def close(self):
        self._train_f.close()
        self._action_f.close()
        self._eval_f.close()
        print(f"Logs saved to {self.run_dir}/")


# ─────────────────────────────────────────────
#  PPO Agent
# ─────────────────────────────────────────────


def make_env(env_id: str):
    def thunk():
        return gym.make(env_id)

    return thunk


# Keys that define a "same experiment" — logging/video keys excluded
_TRAINING_KEYS = [
    "env_id",
    "continuous",
    "n_steps",
    "n_envs",
    "n_epochs",
    "batch_size",
    "gamma",
    "gae_lambda",
    "clip_eps",
    "vf_coef",
    "ent_coef",
    "max_grad_norm",
    "lr",
    "total_timesteps",
]


def _find_existing_run(config: PPOConfig) -> Optional[str]:
    """
    Scan all subdirectories of config.log_dir for a config.csv whose
    training hyperparameters match the current config exactly.

    Returns the run directory if a matching checkpoint exists, else None.
    Only _TRAINING_KEYS are compared — logging/video settings are ignored
    so you can change eval_interval etc. without triggering a new run.
    """
    runs_root = config.log_dir
    if not os.path.isdir(runs_root):
        return None

    current = {k: str(getattr(config, k)) for k in _TRAINING_KEYS}

    for run_name in sorted(os.listdir(runs_root)):
        run_dir = os.path.join(runs_root, run_name)
        config_csv = os.path.join(run_dir, "config.csv")
        ckpt_path = os.path.join(run_dir, "checkpoint.pt")

        if not os.path.isfile(config_csv):
            continue
        if not os.path.isfile(ckpt_path):
            continue  # no checkpoint to resume from

        with open(config_csv, newline="") as f:
            saved = next(csv.DictReader(f), None)
        if saved is None:
            continue

        if all(saved.get(k) == current[k] for k in _TRAINING_KEYS):
            return run_dir

    return None


class PPO:
    def __init__(self, config: PPOConfig):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── Check for an existing run with the same config ────────
        existing = _find_existing_run(config)
        if existing:
            ckpt = torch.load(
                os.path.join(existing, "checkpoint.pt"), map_location=self.device
            )
            resumed_ts = ckpt["timestep"]
            if resumed_ts >= config.total_timesteps:
                print(f"\n✓ Found completed run at: {existing}")
                print(
                    f"  Trained for {resumed_ts:,} / {config.total_timesteps:,} timesteps."
                )
                print(f"  Nothing to do — loading weights and returning.\n")
                # Still set up the network so the object is usable
                config.resolve_run_name()
                self.run_dir = existing
                self._setup(config, load_ckpt=ckpt)
                return
            else:
                print(f"\n↩  Resuming existing run: {existing}")
                print(
                    f"   Progress: {resumed_ts:,} / {config.total_timesteps:,} timesteps\n"
                )
                config.run_name = os.path.basename(existing)
                self.run_dir = existing
                self._setup(config, load_ckpt=ckpt)
                return

        # ── Fresh run ─────────────────────────────────────────────
        config.resolve_run_name()
        self.run_dir = os.path.join(config.log_dir, config.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        print(f"\n★  Starting new run: {config.run_name}\n")
        self._setup(config, load_ckpt=None)

    def _setup(self, config: PPOConfig, load_ckpt: Optional[dict]):
        """Build network, optimizer, buffer, logger. Optionally load checkpoint."""
        os.makedirs(self.run_dir, exist_ok=True)
        self._save_config()

        env_fns = [make_env(config.env_id) for _ in range(config.n_envs)]
        VecEnvCls = AsyncVectorEnv if config.async_envs else SyncVectorEnv
        self.envs = VecEnvCls(env_fns)

        obs_dim = self.envs.single_observation_space.shape[0]
        act_dim = (
            self.envs.single_action_space.shape[0]
            if config.continuous
            else self.envs.single_action_space.n
        )

        self.net = ActorCritic(obs_dim, act_dim, config.continuous).to(self.device)
        self.optimizer = optim.AdamW(
            self.net.parameters(), lr=config.lr, eps=1e-5, weight_decay=0.0
        )
        self.buffer = RolloutBuffer(
            config.n_steps,
            config.n_envs,
            obs_dim,
            act_dim,
            config.continuous,
            self.device,
        )
        self.logger = ExperimentLogger(self.run_dir)

        # Restore weights + optimizer from checkpoint if resuming
        self._start_timestep = 0
        if load_ckpt is not None:
            self.net.load_state_dict(load_ckpt["model"])
            self.optimizer.load_state_dict(load_ckpt["optimizer"])
            self._start_timestep = load_ckpt["timestep"]
            print(
                f"   Loaded checkpoint — resuming from timestep {self._start_timestep:,}"
            )

        print(
            f"PPO | env={config.env_id} | n_envs={config.n_envs} | "
            f"obs={obs_dim} | act={act_dim} | device={self.device}"
        )
        print(
            f"     buffer_size={config.buffer_size} "
            f"({config.n_steps} steps × {config.n_envs} envs)"
        )
        print(f"     logs → {self.run_dir}/\n")

    def _save_config(self):
        """Save all hyperparameters to config.csv so every run is reproducible."""
        path = os.path.join(self.run_dir, "config.csv")
        cfg = self.cfg
        rows = {
            "env_id": cfg.env_id,
            "continuous": cfg.continuous,
            "n_steps": cfg.n_steps,
            "n_envs": cfg.n_envs,
            "n_epochs": cfg.n_epochs,
            "batch_size": cfg.batch_size,
            "gamma": cfg.gamma,
            "gae_lambda": cfg.gae_lambda,
            "clip_eps": cfg.clip_eps,
            "vf_coef": cfg.vf_coef,
            "ent_coef": cfg.ent_coef,
            "max_grad_norm": cfg.max_grad_norm,
            "lr": cfg.lr,
            "total_timesteps": cfg.total_timesteps,
        }
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows.keys()))
            w.writeheader()
            w.writerow(rows)

    # ── Collect rollout ──────────────────────────────────────────

    def collect_rollout(self):
        obs_np, _ = self.envs.reset()
        obs = torch.tensor(obs_np, dtype=torch.float32, device=self.device)
        dones = torch.zeros(self.cfg.n_envs, device=self.device)

        ep_ret = np.zeros(self.cfg.n_envs)
        ep_len = np.zeros(self.cfg.n_envs, dtype=int)
        ep_returns, ep_lengths = [], []

        self.buffer.reset()
        self.net.eval()

        for _ in range(self.cfg.n_steps):
            with torch.no_grad():
                actions, logprobs, _, values = self.net.get_action_and_value(obs)

            act_np = actions.cpu().numpy()
            if self.cfg.continuous:
                act_np = act_np.reshape(self.envs.action_space.shape)
            next_obs_np, rewards_np, terminated_np, truncated_np, _ = self.envs.step(
                act_np
            )
            done_np = terminated_np | truncated_np

            self.buffer.store(
                obs,
                actions,
                logprobs,
                torch.tensor(rewards_np, dtype=torch.float32, device=self.device),
                dones,
                values.squeeze(-1),
            )

            obs = torch.tensor(next_obs_np, dtype=torch.float32, device=self.device)
            dones = torch.tensor(done_np, dtype=torch.float32, device=self.device)

            ep_ret += rewards_np
            ep_len += 1
            for i, done in enumerate(done_np):
                if done:
                    ep_returns.append(ep_ret[i])
                    ep_lengths.append(ep_len[i])
                    ep_ret[i] = 0.0
                    ep_len[i] = 0

        with torch.no_grad():
            last_values = self.net.get_value(obs).squeeze(-1)
        self.buffer.compute_gae(last_values, dones, self.cfg.gamma, self.cfg.gae_lambda)
        return ep_returns, ep_lengths

    # ── PPO update ───────────────────────────────────────────────

    def update(self):
        self.net.train()
        cfg = self.cfg

        adv = self.buffer.advantages.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        self.buffer.advantages = adv.reshape(cfg.n_steps, cfg.n_envs)

        total_pg = total_vf = total_ent = total_loss = 0.0
        n_batches = 0

        for _ in range(cfg.n_epochs):
            for obs, actions, old_lp, adv_b, ret_b in self.buffer.get_batches(
                cfg.batch_size
            ):
                _, new_lp, entropy, new_values = self.net.get_action_and_value(
                    obs, actions
                )
                new_values = new_values.squeeze()

                ratio = (new_lp - old_lp).exp()
                pg_loss1 = -adv_b * ratio
                pg_loss2 = -adv_b * ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                vf_loss = 0.5 * ((new_values - ret_b) ** 2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                total_pg += pg_loss.item()
                total_vf += vf_loss.item()
                total_ent += ent_loss.item()
                total_loss += loss.item()
                n_batches += 1

        return {
            "pg_loss": total_pg / n_batches,
            "vf_loss": total_vf / n_batches,
            "entropy": total_ent / n_batches,
            "loss": total_loss / n_batches,
        }

    # ── Greedy evaluation ────────────────────────────────────────

    def evaluate(self, n_episodes: int = None) -> list:
        """
        Run the current policy GREEDILY (no sampling, no exploration) for
        n_episodes episodes and return the per-episode total rewards.

        Greedy means:
          - Discrete:   always pick argmax of action probabilities
          - Continuous: always use the mean of the Normal distribution (no noise)

        This gives a clean measure of what the policy has actually learned,
        uncontaminated by exploration noise. It's the standard way to produce
        the "evaluation reward vs training time" curve.

        A separate single environment is created so the training envs are
        not disturbed.
        """
        n_ep = n_episodes or self.cfg.n_eval_episodes
        env = gym.make(self.cfg.env_id)
        self.net.eval()
        rewards = []

        for _ in range(n_ep):
            obs_np, _ = env.reset()
            done = False
            ep_ret = 0.0

            while not done:
                obs_t = torch.tensor(
                    obs_np, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                with torch.no_grad():
                    features = self.net.trunk(obs_t)
                    if self.cfg.continuous:
                        # greedy = mean of Normal, no sampling
                        action = self.net.actor_mean(features).squeeze(0)
                    else:
                        # greedy = argmax of probabilities, no sampling
                        logits = self.net.actor(features).squeeze(0)
                        action = torch.argmax(logits)

                act_np = action.cpu().numpy()
                obs_np, reward, terminated, truncated, _ = env.step(
                    act_np if self.cfg.continuous else act_np.item()
                )
                ep_ret += reward
                done = terminated or truncated

            rewards.append(ep_ret)

        env.close()
        return rewards

    # ── Training loop ────────────────────────────────────────────

    def train(self):
        cfg = self.cfg
        timestep = self._start_timestep  # 0 for fresh runs, >0 when resuming
        update = 0
        next_eval_at = cfg.eval_interval  # first eval at 10k steps
        next_ckpt_at = (
            timestep // cfg.checkpoint_interval + 1
        ) * cfg.checkpoint_interval

        while timestep < cfg.total_timesteps:
            ep_returns, ep_lengths = self.collect_rollout()
            timestep += cfg.n_steps * cfg.n_envs
            update += 1
            metrics = self.update()

            # Log to CSV every update
            self.logger.log_update(
                timestep, update, ep_returns, ep_lengths, metrics, self.buffer
            )

            # ── Periodic checkpoint ───────────────────────────────
            if timestep >= next_ckpt_at:
                self._save_checkpoint(timestep)
                next_ckpt_at += cfg.checkpoint_interval

            # ── Evaluation every eval_interval timesteps ──────────
            if timestep >= next_eval_at:
                eval_rewards = self.evaluate()
                self.logger.log_eval(timestep, eval_rewards)
                print(
                    f"  [EVAL @ {timestep:>8}] "
                    f"mean={np.mean(eval_rewards):>8.2f} ± "
                    f"{np.std(eval_rewards):.2f}  "
                    f"min={np.min(eval_rewards):.1f}  "
                    f"max={np.max(eval_rewards):.1f}"
                )
                next_eval_at += cfg.eval_interval

            if ep_returns:
                print(
                    f"[{timestep:>8}] update={update:>4} | "
                    f"episodes={len(ep_returns):>3} | "
                    f"mean_return={np.mean(ep_returns):>8.2f} | "
                    f"pg={metrics['pg_loss']:>7.4f} | "
                    f"vf={metrics['vf_loss']:>7.4f} | "
                    f"ent={metrics['entropy']:>7.4f}",
                    flush=True,
                )

        # ── End of training ───────────────────────────────────────
        # Final checkpoint marks this run as complete
        self._save_checkpoint(timestep)

        eval_rewards = self.evaluate()
        self.logger.log_eval(timestep, eval_rewards)
        print(
            f"\n  [FINAL EVAL] "
            f"mean={np.mean(eval_rewards):>8.2f} ± {np.std(eval_rewards):.2f}"
        )

        self.envs.close()
        self.logger.close()
        print("Training complete.")

    def _save_checkpoint(self, timestep: int):
        """
        Save model weights + optimizer state + current timestep.
        This is everything needed to resume training exactly where it left off.
        Overwrites the same file each time so only the latest checkpoint is kept.
        """
        path = os.path.join(self.run_dir, "checkpoint.pt")
        torch.save(
            {
                "timestep": timestep,
                "model": self.net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )
        print(f"  [CKPT] Saved checkpoint at timestep {timestep:,} → {path}")

    # ── Video recording + policy introspection ───────────────────

    def record_video(self, n_episodes: int = None, folder: str = None):
        """
        Records n_episodes episodes as .mp4 and writes a companion
        step_analysis.csv explaining every single decision the agent made.

        step_analysis.csv columns:
          episode, step, obs_*, action_taken, [action_probs_* | mean_* std_*],
          chosen_prob (discrete) / log_prob (continuous),
          entropy, value, greedy_action, was_greedy (discrete only),
          reward, cumulative_reward

        Reading this CSV tells you:
          - WHAT the agent did        → action_taken
          - WHY it did it             → action_probs show distribution over all actions
          - HOW CONFIDENT it was      → entropy (low = confident, high = uncertain)
          - HOW VALUABLE the state was→ value
          - WAS IT OPTIMAL (greedy)?  → was_greedy
        """
        n_ep = n_episodes or self.cfg.video_episodes
        out_dir = folder or os.path.join(self.run_dir, "videos")
        os.makedirs(out_dir, exist_ok=True)

        env = RecordVideo(
            gym.make(self.cfg.env_id, render_mode="rgb_array"),
            video_folder=out_dir,
            episode_trigger=lambda e: True,
            name_prefix="ppo",
        )

        # Introspection CSV
        csv_path = os.path.join(out_dir, "step_analysis.csv")

        # Build fieldnames dynamically based on env type
        obs_dim = env.observation_space.shape[0]
        obs_fields = [f"obs_{i}" for i in range(obs_dim)]

        if self.cfg.continuous:
            act_dim = env.action_space.shape[0]
            act_fields = (
                [f"action_taken_{i}" for i in range(act_dim)]
                + [f"mean_{i}" for i in range(act_dim)]
                + [f"std_{i}" for i in range(act_dim)]
                + ["log_prob", "entropy", "value", "reward", "cumulative_reward"]
            )
        else:
            act_dim = env.action_space.n
            act_fields = (
                ["action_taken"]
                + [f"action_prob_{i}" for i in range(act_dim)]
                + [
                    "chosen_prob",
                    "entropy",
                    "value",
                    "greedy_action",
                    "was_greedy",
                    "reward",
                    "cumulative_reward",
                ]
            )

        fieldnames = ["episode", "step"] + obs_fields + act_fields

        self.net.eval()

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for ep in range(n_ep):
                obs_np, _ = env.reset()
                done = False
                step = 0
                cum_rew = 0.0

                while not done:
                    obs_t = torch.tensor(
                        obs_np, dtype=torch.float32, device=self.device
                    ).unsqueeze(0)
                    info = self.net.get_policy_info(obs_t)

                    act_np = np.array(info["action_taken"])
                    next_obs, reward, terminated, truncated, _ = env.step(
                        act_np.item() if not self.cfg.continuous else act_np
                    )
                    done = terminated or truncated
                    cum_rew += reward

                    # Build the CSV row
                    row = {"episode": ep + 1, "step": step}

                    # Observation columns
                    for i, v in enumerate(obs_np):
                        row[f"obs_{i}"] = round(float(v), 5)

                    # Action / policy columns
                    if self.cfg.continuous:
                        for i, v in enumerate(info["action_taken"]):
                            row[f"action_taken_{i}"] = round(float(v), 5)
                        for i, v in enumerate(info["mean"]):
                            row[f"mean_{i}"] = round(float(v), 5)
                        for i, v in enumerate(info["std"]):
                            row[f"std_{i}"] = round(float(v), 5)
                        row["log_prob"] = round(info["log_prob"], 6)
                    else:
                        row["action_taken"] = info["action_taken"]
                        for i, p in enumerate(info["action_probs"]):
                            row[f"action_prob_{i}"] = round(float(p), 5)
                        row["chosen_prob"] = round(info["chosen_prob"], 5)
                        row["greedy_action"] = info["greedy_action"]
                        row["was_greedy"] = info["was_greedy"]

                    row["entropy"] = round(info["entropy"], 5)
                    row["value"] = round(info["value"], 4)
                    row["reward"] = reward
                    row["cumulative_reward"] = round(cum_rew, 3)

                    writer.writerow(row)

                    obs_np = next_obs
                    step += 1

                print(
                    f"  Episode {ep + 1}: {step} steps | total reward = {cum_rew:.1f}",
                    flush=True,
                )

        env.close()
        print(f"\nVideos  → {out_dir}/")
        print(f"Analysis→ {csv_path}")
        print("\nReading step_analysis.csv tells you:")
        print("  action_taken   → what the agent did")
        print("  action_prob_*  → full probability over all actions (discrete)")
        print("  chosen_prob    → how likely was the chosen action")
        print("  entropy        → confidence (low=confident, high=uncertain)")
        print("  value          → how good the agent thought the state was")
        print("  greedy_action  → what the agent WOULD do if fully deterministic")
        print("  was_greedy     → did the agent pick the most likely action?")

    def plot_eval(self, path: str = None):
        """
        Reads eval_log.csv and saves eval_curve.png with two subplots:
          Top:    Mean reward ± std, min/max band, best-mean line
          Bottom: Sum of rewards across all eval episodes per checkpoint
        """
        csv_path = os.path.join(self.run_dir, "eval_log.csv")
        save_path = path or os.path.join(self.run_dir, "eval_curve.png")

        if not os.path.exists(csv_path):
            print("eval_log.csv not found — run train() first.")
            return

        # ── Read CSV ──────────────────────────────────────────────
        timesteps, means, stds, mins, maxs, sums = [], [], [], [], [], []
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                timesteps.append(int(row["timestep"]))
                means.append(float(row["mean_reward"]))
                stds.append(float(row["std_reward"]))
                mins.append(float(row["min_reward"]))
                maxs.append(float(row["max_reward"]))
                sums.append(float(row["sum_reward"]))

        if not timesteps:
            print("eval_log.csv is empty.")
            return

        ts = np.array(timesteps)
        mu = np.array(means)
        sig = np.array(stds)
        lo = np.array(mins)
        hi = np.array(maxs)
        su = np.array(sums)

        best_mean = float(np.max(mu))
        best_ts = ts[np.argmax(mu)]
        best_sum = float(np.max(su))
        best_sum_ts = ts[np.argmax(su)]

        # ── Shared style ──────────────────────────────────────────
        BG = "#0f1117"
        BLUE = "#4f8ef7"
        GOLD = "#f7c948"
        GREEN = "#50e3a4"
        SPINE = "#3a3f50"
        TICK_COL = "#aaaaaa"
        LABEL_COL = "#aaaaaa"
        TITLE_COL = "#ffffff"

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"hspace": 0.12}
        )
        fig.patch.set_facecolor(BG)

        def _style_ax(ax):
            ax.set_facecolor(BG)
            for spine in ax.spines.values():
                spine.set_edgecolor(SPINE)
            ax.tick_params(colors=TICK_COL, labelsize=9)
            ax.grid(True, color=SPINE, linewidth=0.5, linestyle="--", alpha=0.6)
            ax.xaxis.set_major_formatter(
                ticker.FuncFormatter(lambda x, _: f"{int(x):,}")
            )

        # ── Top panel: mean reward ────────────────────────────────
        _style_ax(ax1)

        ax1.fill_between(ts, lo, hi, alpha=0.15, color=BLUE, label="min / max")
        ax1.fill_between(
            ts, mu - sig, mu + sig, alpha=0.35, color=BLUE, label="mean ± std"
        )
        ax1.plot(ts, mu, color=BLUE, linewidth=2.0, label="mean reward")
        ax1.scatter(ts, mu, color="#ffffff", s=18, zorder=5)
        ax1.axhline(
            best_mean,
            color=GOLD,
            linewidth=1.0,
            linestyle="--",
            label=f"best mean: {best_mean:.1f} @ {best_ts:,}",
        )

        ax1.set_ylabel("Greedy episode reward", color=LABEL_COL, fontsize=10)
        ax1.set_title(
            f"Evaluation curve — {self.cfg.env_id}  "
            f"({self.cfg.n_eval_episodes} episodes per point)",
            color=TITLE_COL,
            fontsize=12,
            pad=10,
        )
        ax1.legend(
            fontsize=9,
            framealpha=0.25,
            facecolor="#1e2130",
            edgecolor=SPINE,
            labelcolor="#cccccc",
        )

        # ── Bottom panel: sum of rewards ──────────────────────────
        _style_ax(ax2)

        ax2.fill_between(ts, 0, su, alpha=0.2, color=GREEN)
        ax2.plot(ts, su, color=GREEN, linewidth=2.0, label="sum of rewards")
        ax2.scatter(ts, su, color="#ffffff", s=18, zorder=5)
        ax2.axhline(
            best_sum,
            color=GOLD,
            linewidth=1.0,
            linestyle="--",
            label=f"best sum: {best_sum:.1f} @ {best_sum_ts:,}",
        )

        ax2.set_xlabel("Training timesteps", color=LABEL_COL, fontsize=10)
        ax2.set_ylabel(
            f"Sum of rewards\n({self.cfg.n_eval_episodes} episodes)",
            color=LABEL_COL,
            fontsize=10,
        )
        ax2.legend(
            fontsize=9,
            framealpha=0.25,
            facecolor="#1e2130",
            edgecolor=SPINE,
            labelcolor="#cccccc",
        )

        fig.tight_layout()
        fig.savefig(
            save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
        )
        plt.close(fig)
        print(f"Eval curve saved to {save_path}")

    def save(self, path: str = None):
        path = path or os.path.join(self.run_dir, "model.pt")
        torch.save(self.net.state_dict(), path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        self.net.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Model loaded from {path}")


if __name__ == "__main__":
    # config = PPOConfig(
    #     env_id="HalfCheetah-v5",
    #     continuous=True,
    #     n_steps=2048,
    #     n_envs=1,
    #     n_epochs=10,
    #     batch_size=64,
    #     gamma=0.99,
    #     gae_lambda=0.95,
    #     clip_eps=0.2,
    #     vf_coef=0.5,
    #     ent_coef=0.005,  # small but nonzero entropy bonus
    #     lr=3e-4,
    #     total_timesteps=10_000_000,
    #     eval_interval=10_000,
    #     checkpoint_interval=500_000,
    # )

    # config = PPOConfig(
    #     env_id="HalfCheetah-v5",
    #     continuous=True,
    #     n_steps=2048,
    #     n_envs=1,
    #     n_epochs=10,
    #     batch_size=64,
    #     gamma=0.999,  # much longer horizon
    #     gae_lambda=0.95,
    #     clip_eps=0.2,
    #     vf_coef=0.5,
    #     ent_coef=0.0,
    #     lr=3e-4,
    #     total_timesteps=10_000_000,
    #     eval_interval=10_000,
    #     checkpoint_interval=500_000,
    # )

    config = PPOConfig(
        env_id="HalfCheetah-v5",
        continuous=True,
        n_steps=2048,
        n_envs=1,
        n_epochs=10,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.1,  # tighter clip — more conservative updates
        vf_coef=0.5,
        ent_coef=0.0,
        lr=1e-3,  # higher lr
        total_timesteps=10_000_000,
        eval_interval=10_000,
        checkpoint_interval=500_000,
    )

    agent = PPO(config)
    agent.train()
    agent.save()
    agent.plot_eval()
    agent.record_video()
