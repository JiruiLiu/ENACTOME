"""Deterministic dot trajectories and closed-loop motor rollouts.

Coordinates use ``(y, x)`` order throughout. The model movie contains only the
gray background and white dot. The cursor is controlled from the decoded target position and remains outside
the visual input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


ACTION_NAMES: Tuple[str, ...] = ("noop", "up", "down", "left", "right")
ACTION_DELTAS_YX = np.asarray(
    (
        (0.0, 0.0),
        (-1.0, 0.0),
        (1.0, 0.0),
        (0.0, -1.0),
        (0.0, 1.0),
    ),
    dtype=np.float32,
)


@dataclass(frozen=True)
class TrackingConfig:
    height: int = 120
    width: int = 240
    duration_sec: float = 2.0
    visual_fps: int = 40
    control_fps: int = 20
    dot_radius_px: float = 6.0
    motion_margin_y_px: float = 0.0
    motion_margin_x_px: float = 0.0
    dot_initial_speed_px_s: float = 80.0
    dot_min_speed_px_s: float = 50.0
    dot_max_speed_px_s: float = 100.0
    dot_accel_std_px_s2: float = 38.0
    velocity_retention: float = 0.94
    speed_profile_mode: str = "random_acceleration"
    speed_profile_period_min_sec: float = 2.0
    speed_profile_period_max_sec: float = 3.5
    target_mode: str = "pursuit"
    cursor_step_px: float = 6.0
    expert_deadzone_px: float = 3.0
    # Allen LGN movies are contrast-coded: zero is the neutral gray baseline.
    background_value: float = 0.0
    dot_value: float = 1.0

    def __post_init__(self) -> None:
        if self.height <= 2 or self.width <= 2:
            raise ValueError("height and width must exceed 2 pixels")
        if self.duration_sec <= 0.0:
            raise ValueError("duration_sec must be positive")
        if self.visual_fps <= 0 or self.control_fps <= 0:
            raise ValueError("visual_fps and control_fps must be positive")
        if self.visual_fps < self.control_fps:
            raise ValueError("visual_fps must be at least control_fps")
        if self.visual_fps % self.control_fps != 0:
            raise ValueError("visual_fps must be an integer multiple of control_fps")
        if self.dot_radius_px <= 0.0:
            raise ValueError("dot_radius_px must be positive")
        if 2.0 * self.dot_radius_px >= min(self.height, self.width):
            raise ValueError("dot diameter must fit inside the frame")
        if self.motion_margin_y_px < 0.0 or self.motion_margin_x_px < 0.0:
            raise ValueError("motion margins must be non-negative")
        if 2.0 * (self.dot_radius_px + self.motion_margin_y_px) >= self.height:
            raise ValueError("vertical motion margin leaves no valid dot region")
        if 2.0 * (self.dot_radius_px + self.motion_margin_x_px) >= self.width:
            raise ValueError("horizontal motion margin leaves no valid dot region")
        if not 0.0 <= self.velocity_retention < 1.0:
            raise ValueError("velocity_retention must be in [0, 1)")
        if self.speed_profile_mode not in {"random_acceleration", "sinusoidal"}:
            raise ValueError(
                "speed_profile_mode must be random_acceleration or sinusoidal"
            )
        if (
            self.speed_profile_period_min_sec <= 0.0
            or self.speed_profile_period_max_sec < self.speed_profile_period_min_sec
        ):
            raise ValueError("speed profile periods are invalid")
        if self.target_mode not in {"pursuit", "static-random", "static-center"}:
            raise ValueError(
                "target_mode must be pursuit, static-random, or static-center"
            )
        if not 0.0 <= self.dot_min_speed_px_s <= self.dot_max_speed_px_s:
            raise ValueError("dot speed bounds are invalid")
        if not self.dot_min_speed_px_s <= self.dot_initial_speed_px_s <= self.dot_max_speed_px_s:
            raise ValueError("dot initial speed must be inside the speed bounds")
        if self.cursor_step_px <= 0.0:
            raise ValueError("cursor_step_px must be positive")
        if self.expert_deadzone_px < 0.0:
            raise ValueError("expert_deadzone_px must be non-negative")
        if not 0.0 <= self.background_value <= 1.0:
            raise ValueError("background_value must be in [0, 1]")
        if not 0.0 <= self.dot_value <= 1.0:
            raise ValueError("dot_value must be in [0, 1]")
        if self.dot_value <= self.background_value:
            raise ValueError("dot_value must exceed background_value")

    @property
    def visual_steps(self) -> int:
        return int(round(self.duration_sec * self.visual_fps))

    @property
    def control_steps(self) -> int:
        return int(round(self.duration_sec * self.control_fps))

    @property
    def visual_frames_per_control(self) -> int:
        return self.visual_fps // self.control_fps

    @property
    def control_dt_sec(self) -> float:
        return 1.0 / float(self.control_fps)

    @property
    def center_yx(self) -> np.ndarray:
        return np.asarray(((self.height - 1) / 2.0, (self.width - 1) / 2.0), dtype=np.float32)

    @property
    def diagonal_px(self) -> float:
        return float(np.hypot(self.height - 1, self.width - 1))


@dataclass(frozen=True)
class DotTrajectory:
    seed: int
    positions_yx: np.ndarray
    velocities_yx: np.ndarray


@dataclass(frozen=True)
class TrackingRollout:
    actions: np.ndarray
    cursor_positions_yx: np.ndarray
    target_positions_yx: np.ndarray
    distances_px: np.ndarray
    @property
    def mean_distance_px(self) -> float:
        return float(np.mean(self.distances_px)) if self.distances_px.size else 0.0


def _clip_speed(velocity: np.ndarray, config: TrackingConfig) -> np.ndarray:
    speed = float(np.linalg.norm(velocity))
    if speed > config.dot_max_speed_px_s:
        return velocity * np.float32(config.dot_max_speed_px_s / speed)
    if 0.0 < speed < config.dot_min_speed_px_s:
        return velocity * np.float32(config.dot_min_speed_px_s / speed)
    if speed == 0.0 and config.dot_min_speed_px_s > 0.0:
        return np.asarray((0.0, config.dot_min_speed_px_s), dtype=np.float32)
    return velocity


def _reflect_axis(position: float, velocity: float, lower: float, upper: float) -> Tuple[float, float]:
    while position < lower or position > upper:
        if position < lower:
            position = lower + (lower - position)
            velocity = abs(velocity)
        elif position > upper:
            position = upper - (position - upper)
            velocity = -abs(velocity)
    return position, velocity


def generate_dot_trajectory(config: TrackingConfig, seed: int) -> DotTrajectory:
    """Generate one bounded random-acceleration trajectory.

    The first frame is exactly centered. There is one extra visual frame so
    every simulation interval has both a left and right movie sample.
    """
    rng = np.random.default_rng(int(seed))
    n_frames = config.visual_steps + 1
    positions = np.empty((n_frames, 2), dtype=np.float32)
    velocities = np.empty((n_frames, 2), dtype=np.float32)
    lower = np.asarray(
        (
            config.dot_radius_px + config.motion_margin_y_px,
            config.dot_radius_px + config.motion_margin_x_px,
        ),
        dtype=np.float32,
    )
    upper = np.asarray(
        (
            config.height - 1 - config.dot_radius_px - config.motion_margin_y_px,
            config.width - 1 - config.dot_radius_px - config.motion_margin_x_px,
        ),
        dtype=np.float32,
    )
    if config.target_mode == "static-random":
        position = rng.uniform(lower, upper).astype(np.float32)
        positions[:] = position
        velocities[:] = 0.0
        return DotTrajectory(
            seed=int(seed),
            positions_yx=positions,
            velocities_yx=velocities,
        )
    if config.target_mode == "static-center":
        positions[:] = config.center_yx
        velocities[:] = 0.0
        return DotTrajectory(
            seed=int(seed),
            positions_yx=positions,
            velocities_yx=velocities,
        )

    positions[0] = config.center_yx
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    velocity = np.asarray(
        (np.sin(angle), np.cos(angle)),
        dtype=np.float32,
    ) * np.float32(config.dot_initial_speed_px_s)
    velocity = _clip_speed(velocity, config)
    velocities[0] = velocity
    dt = np.float32(1.0 / config.visual_fps)
    noise_scale = np.float32(config.dot_accel_std_px_s2 * np.sqrt(float(dt)))
    speed_center = 0.5 * (
        float(config.dot_min_speed_px_s) + float(config.dot_max_speed_px_s)
    )
    speed_amplitude = 0.5 * (
        float(config.dot_max_speed_px_s) - float(config.dot_min_speed_px_s)
    )
    speed_period = float(
        rng.uniform(
            float(config.speed_profile_period_min_sec),
            float(config.speed_profile_period_max_sec),
        )
    )
    speed_direction = -1.0 if int(rng.integers(0, 2)) else 1.0
    if speed_amplitude > 0.0:
        initial_phase = float(
            np.arcsin(
                np.clip(
                    (
                        float(config.dot_initial_speed_px_s) - speed_center
                    )
                    / speed_amplitude,
                    -1.0,
                    1.0,
                )
            )
        )
    else:
        initial_phase = 0.0

    for frame_idx in range(1, n_frames):
        acceleration = rng.normal(0.0, 1.0, size=2).astype(np.float32) * noise_scale
        velocity = np.float32(config.velocity_retention) * velocity + acceleration
        if config.speed_profile_mode == "sinusoidal" and speed_amplitude > 0.0:
            time_sec = float(frame_idx) / float(config.visual_fps)
            desired_speed = speed_center + speed_amplitude * np.sin(
                speed_direction * 2.0 * np.pi * time_sec / speed_period
                + initial_phase
            )
            velocity_norm = float(np.linalg.norm(velocity))
            if velocity_norm > 0.0:
                velocity = velocity * np.float32(desired_speed / velocity_norm)
            else:
                velocity = np.asarray((0.0, desired_speed), dtype=np.float32)
        else:
            velocity = _clip_speed(velocity, config)
        position = positions[frame_idx - 1] + velocity * dt
        for axis in range(2):
            position[axis], velocity[axis] = _reflect_axis(
                float(position[axis]),
                float(velocity[axis]),
                float(lower[axis]),
                float(upper[axis]),
            )
        positions[frame_idx] = position
        velocities[frame_idx] = velocity

    return DotTrajectory(
        seed=int(seed),
        positions_yx=positions,
        velocities_yx=velocities,
    )


def control_target_positions(trajectory: DotTrajectory, config: TrackingConfig) -> np.ndarray:
    indices = np.arange(1, config.control_steps + 1, dtype=np.int64)
    indices *= int(config.visual_frames_per_control)
    if indices.size and int(indices[-1]) >= int(trajectory.positions_yx.shape[0]):
        raise ValueError("trajectory is shorter than the configured control horizon")
    return np.asarray(trajectory.positions_yx[indices], dtype=np.float32)


def expert_action(cursor_yx: np.ndarray, target_yx: np.ndarray, config: TrackingConfig) -> int:
    delta = np.asarray(target_yx, dtype=np.float32) - np.asarray(cursor_yx, dtype=np.float32)
    if float(np.linalg.norm(delta)) <= config.expert_deadzone_px:
        return 0
    if abs(float(delta[0])) >= abs(float(delta[1])):
        return 2 if delta[0] > 0.0 else 1
    return 4 if delta[1] > 0.0 else 3








def rollout_actions(
    target_positions_yx: np.ndarray,
    actions: Sequence[int],
    config: TrackingConfig,
) -> TrackingRollout:
    targets = np.asarray(target_positions_yx, dtype=np.float32)
    action_array = np.asarray(actions, dtype=np.int32)
    if targets.shape != (action_array.shape[0], 2):
        raise ValueError("target_positions_yx must have shape (len(actions), 2)")
    if np.any((action_array < 0) | (action_array >= len(ACTION_NAMES))):
        raise ValueError("actions contain an invalid action index")
    cursor_positions = np.empty((len(action_array) + 1, 2), dtype=np.float32)
    cursor_positions[0] = config.center_yx
    distances = np.empty((len(action_array),), dtype=np.float32)
    lower = np.asarray((0.0, 0.0), dtype=np.float32)
    upper = np.asarray((config.height - 1.0, config.width - 1.0), dtype=np.float32)
    for step_idx, action in enumerate(action_array):
        cursor = cursor_positions[step_idx]
        displacement = np.float32(config.cursor_step_px)
        cursor = cursor + ACTION_DELTAS_YX[int(action)] * displacement
        cursor = np.clip(cursor, lower, upper)
        cursor_positions[step_idx + 1] = cursor
        distances[step_idx] = np.linalg.norm(targets[step_idx] - cursor)
    return TrackingRollout(
        actions=action_array,
        cursor_positions_yx=cursor_positions,
        target_positions_yx=targets,
        distances_px=distances,
    )


def rollout_expert(
    target_positions_yx: np.ndarray,
    config: TrackingConfig,
) -> TrackingRollout:
    targets = np.asarray(target_positions_yx, dtype=np.float32)
    actions = np.empty((targets.shape[0],), dtype=np.int32)
    cursor = config.center_yx.copy()
    for step_idx, target in enumerate(targets):
        action = expert_action(cursor, target, config)
        actions[step_idx] = action
        displacement = np.float32(config.cursor_step_px)
        cursor = np.clip(
            cursor + ACTION_DELTAS_YX[action] * displacement,
            np.asarray((0.0, 0.0), dtype=np.float32),
            np.asarray((config.height - 1.0, config.width - 1.0), dtype=np.float32),
        )
    return rollout_actions(targets, actions, config)


def render_model_movie(trajectory: DotTrajectory, config: TrackingConfig) -> np.ndarray:
    """Render the model input as float32 gray frames in the Allen 120x240 grid."""
    positions = np.asarray(trajectory.positions_yx, dtype=np.float32)
    movie = np.full(
        (positions.shape[0], config.height, config.width),
        np.float32(config.background_value),
        dtype=np.float32,
    )
    yy, xx = np.ogrid[: config.height, : config.width]
    radius_sq = float(config.dot_radius_px) ** 2
    for frame_idx, (center_y, center_x) in enumerate(positions):
        mask = (yy - float(center_y)) ** 2 + (xx - float(center_x)) ** 2 <= radius_sq
        movie[frame_idx, mask] = np.float32(config.dot_value)
    return movie


