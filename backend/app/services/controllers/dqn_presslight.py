"""
SignalX — PressLight / DQN Reinforcement Learning Signal Controller (M4.4 Stretch)
==================================================================================
Implements a PyTorch Deep Q-Network (DQN) traffic signal controller inspired by
PressLight (Wei et al., KDD 2019), integrated with M4 safety constraints and
optional emergency preemption.

MDP Definition
--------------
  State (14-dim float vector, normalized):
    [0..3]   : halted queue counts on NC, SC, EC, WC (divided by 20)
    [4..7]   : total vehicle counts on NC, SC, EC, WC (divided by 25)
    [8..11]  : downstream occupancy on CS, CN, CW, CE (divided by 25)
    [12]     : current phase indicator (0.0 for NS, 1.0 for EW)
    [13]     : normalized elapsed green time (timer / max_green)
  Actions:
    0 -> Target NS_GREEN
    1 -> Target EW_GREEN
  Reward:
    R_t = - (|P_NS| + |P_EW| + 0.1 * mean_waiting_time)
"""

from __future__ import annotations

import logging
import random
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from backend.app.services.controllers.fixed_time import (
    _is_traci_connected,
    decode_16char_state,
)

logger = logging.getLogger(__name__)

TRACI_AVAILABLE = False
try:
    import traci
    TRACI_AVAILABLE = True
except ImportError:
    pass

PHASE_NS_GREEN  = 0
PHASE_NS_YELLOW = 1
PHASE_ALL_RED_1 = 2
PHASE_EW_GREEN  = 3
PHASE_EW_YELLOW = 4
PHASE_ALL_RED_2 = 5

PHASE_NAMES = {
    PHASE_NS_GREEN:  "NS_GREEN",
    PHASE_NS_YELLOW: "NS_YELLOW",
    PHASE_ALL_RED_1: "ALL_RED_NS",
    PHASE_EW_GREEN:  "EW_GREEN",
    PHASE_EW_YELLOW: "EW_YELLOW",
    PHASE_ALL_RED_2: "ALL_RED_EW",
}

STATES = {
    PHASE_NS_GREEN:  "GGGgrrrrGGGgrrrr",
    PHASE_NS_YELLOW: "yyyyrrrryyyyrrrr",
    PHASE_ALL_RED_1: "rrrrrrrrrrrrrrrr",
    PHASE_EW_GREEN:  "rrrrGGGgrrrrGGGg",
    PHASE_EW_YELLOW: "rrrryyyyrrrryyyy",
    PHASE_ALL_RED_2: "rrrrrrrrrrrrrrrr",
}

IN_EDGES = ["NC", "SC", "EC", "WC"]
OUT_EDGES = ["CS", "CN", "CW", "CE"]
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[4] / "models" / "dqn" / "presslight_dqn.pt"


class PressLightQNet(nn.Module):
    """3-layer MLP Q-network mapping 14D intersection state to 2 phase Q-values."""

    def __init__(self, state_dim: int = 14, hidden_dim: int = 64, action_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNPressLightController:
    """
    Safety-gated PyTorch DQN (PressLight-style) signal controller.
    """

    def __init__(
        self,
        tl_id: str = "C",
        min_green: int = 15,
        pedestrian_min_s: int = 15,
        max_green: int = 60,
        yellow_time: int = 3,
        all_red_time: int = 2,
        decision_interval: int = 5,
        priority_enabled: bool = True,
        anti_starvation_s: int = 70,
        model_path: Optional[Path] = None,
        training: bool = False,
        epsilon: float = 0.0,
        gamma: float = 0.95,
        lr: float = 1e-3,
        seed: int = 42,
    ):
        self.tl_id = tl_id
        self.effective_min_green = max(int(min_green), int(pedestrian_min_s))
        self.max_green = int(max_green)
        self.yellow_time = int(yellow_time)
        self.all_red_time = int(all_red_time)
        self.decision_interval = max(1, int(decision_interval))
        self.priority_enabled = bool(priority_enabled)
        self.anti_starvation_s = int(anti_starvation_s)
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.training = training
        self.epsilon = float(epsilon)
        self.gamma = float(gamma)
        self._rng = random.Random(seed)

        torch.manual_seed(seed)
        self.q_net = PressLightQNet()
        self.target_net = PressLightQNet()
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay: Deque[Tuple[np.ndarray, int, float, np.ndarray]] = deque(maxlen=4000)

        self._weights_loaded = False
        if self.model_path.exists():
            try:
                ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
                self.q_net.load_state_dict(ckpt)
                self.target_net.load_state_dict(ckpt)
                self._weights_loaded = True
                logger.info(f"[DQNPressLight] Loaded checkpoint: {self.model_path}")
            except Exception as exc:
                logger.warning(f"[DQNPressLight] Failed to load checkpoint: {exc}")
        else:
            self.target_net.load_state_dict(self.q_net.state_dict())

        self._phase: int = PHASE_NS_GREEN
        self._timer: int = 0
        self._total: int = 0
        self._last_green_duration: int = 0
        self._ns_red_wait: int = 0
        self._ew_red_wait: int = 0
        self._last_state: Optional[np.ndarray] = None
        self._last_action: int = 0
        self._last_reward: float = 0.0
        self._episode_reward: float = 0.0
        self._train_steps: int = 0

    def on_simulation_start(self) -> None:
        self._phase = PHASE_NS_GREEN
        self._timer = 0
        self._total = 0
        self._last_green_duration = 0
        self._ns_red_wait = 0
        self._ew_red_wait = 0
        self._last_state = None
        self._last_action = 0
        self._last_reward = 0.0
        self._episode_reward = 0.0
        if _is_traci_connected():
            self._apply_state()

    def _apply_state(self) -> None:
        try:
            traci.trafficlight.setRedYellowGreenState(self.tl_id, STATES[self._phase])
        except Exception as exc:
            logger.warning(f"[DQNPressLight] TraCI error: {exc}")

    def _observe_state_and_reward(self) -> tuple[np.ndarray, float, Dict[str, bool], float, float]:
        q_in = [0.0] * 4
        c_in = [0.0] * 4
        d_out = [0.0] * 4
        emg = {"NS": False, "EW": False}
        mean_wait = 0.0

        if _is_traci_connected():
            for i, e in enumerate(IN_EDGES):
                try:
                    q_in[i] = float(traci.edge.getLastStepHaltingNumber(e))
                    vehs = traci.edge.getLastStepVehicleIDs(e)
                    c_in[i] = float(len(vehs))
                    if self.priority_enabled:
                        for vid in vehs:
                            if traci.vehicle.getTypeID(vid) == "emergency" or traci.vehicle.getVehicleClass(vid) == "emergency":
                                emg["NS" if i < 2 else "EW"] = True
                except Exception:
                    pass
            for i, e in enumerate(OUT_EDGES):
                try:
                    d_out[i] = float(traci.edge.getLastStepVehicleNumber(e))
                except Exception:
                    pass
            try:
                all_vehs = traci.vehicle.getIDList()
                if all_vehs:
                    mean_wait = sum(traci.vehicle.getAccumulatedWaitingTime(v) for v in all_vehs) / len(all_vehs)
            except Exception:
                pass

        # PressLight pressure & reward
        ns_press = abs((q_in[0] - d_out[0]) + (q_in[1] - d_out[1]))
        ew_press = abs((q_in[2] - d_out[2]) + (q_in[3] - d_out[3]))
        reward = -(ns_press + ew_press + 0.1 * mean_wait)

        phase_is_ew = 1.0 if self._phase in (PHASE_EW_GREEN, PHASE_EW_YELLOW) else 0.0
        elapsed_norm = min(1.0, self._timer / max(1, self.max_green))

        vec = np.array(
            [q / 20.0 for q in q_in]
            + [c / 25.0 for c in c_in]
            + [d / 25.0 for d in d_out]
            + [phase_is_ew, elapsed_norm],
            dtype=np.float32,
        )
        return vec, float(reward), emg, float(q_in[0] + q_in[1]), float(q_in[2] + q_in[3])

    def _select_action(self, state: np.ndarray, ns_q: float, ew_q: float) -> int:
        if self.training and self._rng.random() < self.epsilon:
            return self._rng.randint(0, 1)
        if not self._weights_loaded and not self.training:
            # Deterministic pressure fallback if no trained checkpoint has been saved yet
            return 0 if ns_q >= ew_q else 1
        with torch.no_grad():
            q_vals = self.q_net(torch.from_numpy(state).unsqueeze(0))
            return int(torch.argmax(q_vals, dim=1).item())

    def _train_batch(self, batch_size: int = 32) -> None:
        if len(self.replay) < batch_size:
            return
        batch = self._rng.sample(list(self.replay), batch_size)
        s_b = torch.from_numpy(np.stack([b[0] for b in batch]))
        a_b = torch.tensor([b[1] for b in batch], dtype=torch.long).unsqueeze(1)
        r_b = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        ns_b = torch.from_numpy(np.stack([b[3] for b in batch]))

        q_pred = self.q_net(s_b).gather(1, a_b).squeeze(1)
        with torch.no_grad():
            q_next = self.target_net(ns_b).max(dim=1).values
            q_target = r_b + self.gamma * q_next

        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 5.0)
        self.optimizer.step()

        self._train_steps += 1
        if self._train_steps % 50 == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def save_checkpoint(self, path: Optional[Path] = None) -> Path:
        target = Path(path) if path else self.model_path
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.q_net.state_dict(), target)
        self._weights_loaded = True
        return target

    def step(self, sim_step: int) -> None:
        self._total = sim_step
        self._timer += 1

        if self._phase == PHASE_NS_GREEN:
            self._ew_red_wait += 1
            self._ns_red_wait = 0
        elif self._phase == PHASE_EW_GREEN:
            self._ns_red_wait += 1
            self._ew_red_wait = 0
        else:
            self._ns_red_wait += 1
            self._ew_red_wait += 1

        state, reward, emg, ns_q, ew_q = self._observe_state_and_reward()
        self._last_reward = reward
        self._episode_reward += reward

        if self.training and self._last_state is not None:
            self.replay.append((self._last_state, self._last_action, reward, state))
            if sim_step % self.decision_interval == 0:
                self._train_batch()

        if self._phase in (PHASE_NS_GREEN, PHASE_EW_GREEN):
            is_ns = self._phase == PHASE_NS_GREEN
            next_yellow = PHASE_NS_YELLOW if is_ns else PHASE_EW_YELLOW
            opp_emg = emg["EW"] if is_ns else emg["NS"]
            active_emg = emg["NS"] if is_ns else emg["EW"]
            opp_red_wait = self._ew_red_wait if is_ns else self._ns_red_wait
            opp_q = ew_q if is_ns else ns_q

            if self.priority_enabled and opp_emg and not active_emg and self._timer >= self.effective_min_green:
                self._last_green_duration = self._timer
                self._transition(next_yellow)
                self._last_state = state
                return

            if self.priority_enabled and active_emg and self._timer < self.max_green:
                self._last_state = state
                return

            if self._timer >= self.max_green:
                self._last_green_duration = self._timer
                self._transition(next_yellow)
                self._last_state = state
                return

            if opp_red_wait >= self.anti_starvation_s and opp_q > 0 and self._timer >= self.effective_min_green:
                self._last_green_duration = self._timer
                self._transition(next_yellow)
                self._last_state = state
                return

            if self._timer >= self.effective_min_green and self._timer % self.decision_interval == 0:
                action = self._select_action(state, ns_q, ew_q)
                self._last_action = action
                self._last_state = state
                if (is_ns and action == 1) or ((not is_ns) and action == 0):
                    self._last_green_duration = self._timer
                    self._transition(next_yellow)
                return

        elif self._phase == PHASE_NS_YELLOW and self._timer >= self.yellow_time:
            self._transition(PHASE_ALL_RED_1)
        elif self._phase == PHASE_ALL_RED_1 and self._timer >= self.all_red_time:
            self._transition(PHASE_EW_GREEN)
        elif self._phase == PHASE_EW_YELLOW and self._timer >= self.yellow_time:
            self._transition(PHASE_ALL_RED_2)
        elif self._phase == PHASE_ALL_RED_2 and self._timer >= self.all_red_time:
            self._transition(PHASE_NS_GREEN)

        self._last_state = state

    def _transition(self, new_phase: int) -> None:
        self._phase = new_phase
        self._timer = 0
        if _is_traci_connected():
            self._apply_state()

    def get_current_state(self) -> dict:
        state_str = STATES.get(self._phase, "unknown")
        is_green = self._phase in (PHASE_NS_GREEN, PHASE_EW_GREEN)
        return {
            "controller": "dqn",
            "phase_index": self._phase,
            "phase_name": PHASE_NAMES.get(self._phase, f"PHASE_{self._phase}"),
            "phase_state": state_str,
            "phase_elapsed_s": self._timer,
            "green_duration_s": self._timer if is_green else self._last_green_duration,
            "total_elapsed_s": self._total,
            "weights_loaded": self._weights_loaded,
            "last_reward": round(self._last_reward, 3),
            "episode_reward": round(self._episode_reward, 2),
            "approach_states": decode_16char_state(state_str),
        }

    def advance(self, seconds: int = 1) -> dict:
        for _ in range(seconds):
            self.step(self._total + 1)
        return self.get_current_state()

    def reset(self) -> dict:
        self.on_simulation_start()
        return self.get_current_state()
