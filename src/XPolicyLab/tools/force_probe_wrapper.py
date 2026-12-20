"""Read-only Panda OSC probe. No sensor/GT values are added to observations.

The 20 Hz file samples the final 2 ms physics evaluation in each env.step.
An additional 500 Hz file preserves every evaluation, including short contacts.
All kinematics are copied before mj_step, forces/contacts after that SAME step.
No extra forward(), controller.update(), or random-number calls are made.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
import subprocess

import numpy as np


@dataclass(frozen=True)
class ProbeV2Config:
    observer_gain: float = 15.
    e_ref_m: float = .015
    v_ref_mps: float = .05
    finger_gap_margin_m: float = .003
    finger_still_mps: float = .002
    finger_prior_motion_mps: float = .01
    finger_motion_history_s: float = .10
    finger_force_saturation_ratio: float = .90
    arm_residual_threshold_Nm: float = 2.
    stall_threshold: float = .70
    support_force_threshold_N: float = 1.
    arm_debounce_s: float = .010
    placement_liftoff_s: float = .150


class GeneralizedMomentumObserver:
    """Requested first-order recurrence, updated once per *physics* sample.

    p[0] initializes the integral to zero. From sample 1 onwards this is
    r[k] = K * (p[k] - p[0] - integral(u[k] + r[k-1]) dt).
    No turn boundary resets; no acceleration or constraint forces are inputs.
    """
    def __init__(self, dt, gain=15., dimensions=7):
        self.dt = float(dt)
        self.gain = np.broadcast_to(np.asarray(gain, float), (dimensions,)).copy()
        if self.dt <= 0 or not np.all(np.isfinite(self.gain)) or np.any(self.gain <= 0):
            raise ValueError("Positive finite timestep and observer gains are required")
        if np.any(self.gain * self.dt >= 1):
            raise ValueError("Use K*physics_dt < 1 for monotonic discrete observer convergence")
        self.initial_momentum = None
        self.integral = np.zeros(dimensions)
        self.residual = np.zeros(dimensions)
        self.last_time = None
        self.samples = 0

    def update(self, momentum, drive, sim_time):
        p, u = np.asarray(momentum, float), np.asarray(drive, float)
        if p.shape != self.residual.shape or u.shape != p.shape or not np.all(np.isfinite(p)) or not np.all(np.isfinite(u)):
            raise ValueError("Finite momentum and drive vectors with the configured dimensions are required")
        if self.last_time is not None and not np.isclose(sim_time-self.last_time, self.dt, rtol=1e-5, atol=1e-9):
            raise RuntimeError("GMO must receive every physics sample; a 20 Hz or skipped update is invalid")
        if self.initial_momentum is None:
            self.initial_momentum = p.copy()
        else:
            self.integral += (u + self.residual) * self.dt
            self.residual = self.gain * (p - self.initial_momentum - self.integral)
        self.last_time = float(sim_time)
        self.samples += 1
        return self.residual.copy()


@dataclass(frozen=True)
class DualChannelInput:
    """Explicit sensorless allowlist. No GT/constraint/contact data is exposed."""
    e_pos_norm: float
    e_z: float
    v_along: float
    r_gmo_norm: float
    f_ext_gmo_z: float
    finger_gap: float
    finger_qvel: np.ndarray
    finger_actuator_force: np.ndarray
    closing_requested: bool


class DualChannelFeatures:
    def __init__(self, dt, min_gap, force_limits, config=None):
        self.config = config or ProbeV2Config()
        self.dt, self.min_gap = float(dt), float(min_gap)
        self.force_limits = np.asarray(force_limits, float)
        if np.any(~np.isfinite(self.force_limits)) or np.any(self.force_limits <= 0):
            raise ValueError("Finite positive finger actuator force limits are required")
        count = max(1, round(self.config.finger_motion_history_s / self.dt))
        self.speeds = deque(maxlen=count)
        self.previous_gap, self.holding, self.arm_duration = None, False, 0.

    def update(self, x: DualChannelInput):
        c = self.config
        speed = float(np.max(np.abs(x.finger_qvel)))
        saturation = np.abs(x.finger_actuator_force) / self.force_limits
        prior_motion = bool(self.speeds and max(self.speeds) >= c.finger_prior_motion_mps)
        eligible = (x.closing_requested and x.finger_gap > self.min_gap+c.finger_gap_margin_m
                    and speed <= c.finger_still_mps and bool(np.all(saturation >= c.finger_force_saturation_ratio)))
        self.holding = bool(eligible and (prior_motion or self.holding))
        slope = (x.finger_gap-self.previous_gap)/self.dt if self.previous_gap is not None else 0.
        self.previous_gap = x.finger_gap
        self.speeds.append(speed)
        stall = float(np.clip(x.e_pos_norm/c.e_ref_m, 0, 1)
                      * (1-np.clip(x.v_along/c.v_ref_mps, 0, 1)))
        arm_candidate = x.r_gmo_norm >= c.arm_residual_threshold_Nm and stall >= c.stall_threshold
        self.arm_duration = self.arm_duration+self.dt if arm_candidate else 0.
        return {"finger_gap": x.finger_gap, "finger_qvel": np.asarray(x.finger_qvel).copy(),
                "finger_actuator_force": np.asarray(x.finger_actuator_force).copy(),
                "finger_speed": speed, "finger_force_saturation_ratio": saturation,
                "finger_closing_requested": bool(x.closing_requested),
                "gripper_close_slope": float(slope), "gripper_hold_flag": self.holding,
                "stall_index": stall, "arm_contact_candidate": bool(arm_candidate),
                "arm_contact_flag": bool(self.arm_duration+1e-12 >= c.arm_debounce_s),
                "gmo_arm_alarm": bool(x.r_gmo_norm >= c.arm_residual_threshold_Nm)}


class PlacementTruthTracker:
    """GT-only annotation; never passed into either sensorless channel."""
    def __init__(self, dt, minimum_liftoff_s=.15):
        self.minimum_steps = max(1, round(minimum_liftoff_s/dt))
        self.seen_grasp, self.off_steps, self.armed = False, 0, False
        self.previous_surface, self.event = None, None

    def update(self, gripper_contact, surface_contact, sim_time, control_step, physics_step):
        self.seen_grasp |= bool(gripper_contact)
        self.off_steps = self.off_steps+1 if self.seen_grasp and not surface_contact else 0
        if self.off_steps >= self.minimum_steps:
            self.armed = True
        onset = bool(self.armed and self.previous_surface is False and surface_contact and self.event is None)
        self.previous_surface = bool(surface_contact)
        if onset:
            self.event = {"sim_time": float(sim_time), "substep_id": int(control_step),
                          "physics_step_id": int(physics_step), "is_held_at_placement": bool(gripper_contact)}
        return {"gt_placement_event": onset, "is_held_at_placement": bool(onset and gripper_contact)}


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, default=lambda a: a.tolist()) + "\n")
    temp.replace(path)


class ContactTruthReader:
    """Simulator truth, used ONLY by the logger and offline evaluation."""

    def __init__(self, env, target_object, surface_objects=(), surface_geoms=()):
        import mujoco

        self.mujoco, self.sim = mujoco, env.sim
        self.model, self.data = env.sim.model._model, env.sim.data._data
        objects = {**env.env.objects_dict, **env.env.fixtures_dict}
        self.target_names = list(objects[target_object].contact_geoms)
        self.surface_names = list(surface_geoms)
        for name in surface_objects:
            self.surface_names.extend(objects[name].contact_geoms)
        self.gripper_names = list(env.robots[0].gripper.contact_geoms)
        self.arm_names = list(env.robots[0].robot_model.contact_geoms)
        ids = lambda names: {int(self.sim.model.geom_name2id(n)) for n in names}
        self.target = ids(self.target_names)
        self.surface = ids(self.surface_names)
        self.gripper = ids(self.gripper_names)
        self.robot = ids(self.arm_names) | self.gripper
        self.other_scene = set(range(self.sim.model.ngeom)) - self.robot - self.target
        self.last_flags = None
        self.events = []

    @staticmethod
    def _between(a, b, first, second):
        return (a in first and b in second) or (b in first and a in second)

    def read(self, sim_time, control_step, physics_step):
        flags, forces, pairs = [False] * 3, [0.] * 3, [[], [], []]
        groups = [(self.gripper, self.target), (self.target, self.surface),
                  (self.robot, self.other_scene)]
        for i in range(self.sim.data.ncon):
            contact = self.sim.data.contact[i]
            # ncon can include positive-distance margin/speculative pairs.
            if float(contact.dist) > 0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            selected = [self._between(a, b, x, y) for x, y in groups]
            if not any(selected):
                continue
            wrench = np.zeros(6)
            self.mujoco.mj_contactForce(self.model, self.data, i, wrench)
            pair = [self.sim.model.geom_id2name(a), self.sim.model.geom_id2name(b)]
            for k, match in enumerate(selected):
                if match:
                    flags[k] = True
                    forces[k] += abs(float(wrench[0]))
                    pairs[k].append(pair)
        if flags != self.last_flags:
            self.events.append({"sim_time": sim_time, "substep_id": control_step,
                                "physics_step_id": physics_step, "flags": flags,
                                "normal_force_N": forces, "geom_pairs": pairs})
            self.last_flags = flags.copy()
        return dict(zip(("gt_gripper_obj_contact", "gt_obj_surface_contact", "gt_arm_unexpected_contact"), flags)), dict(zip(
            ("gt_gripper_obj_normal_force", "gt_obj_surface_normal_force", "gt_arm_unexpected_normal_force"), forces))

    def metadata(self):
        return {"target_geoms": self.target_names, "surface_geoms": self.surface_names,
                "gripper_geoms": self.gripper_names, "arm_geoms": self.arm_names,
                "contact_definition": "geom pair with contact.dist <= 0; absolute normal components summed",
                "normal_force_api": "mujoco.mj_contactForce(sim.model._model, sim.data._data, contact_id, out6)",
                "unexpected_definition": "robot arm or gripper vs non-robot scene excluding the target object"}


class RGBVideo:
    def __init__(self, path, width, height, fps):
        self.proc = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def write(self, rgb):
        self.proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait(timeout=30):
            raise RuntimeError("ffmpeg failed to write the force-probe video")


class ForceProbeWrapper:
    def __init__(self, env, output, *, target_object, surface_objects=(),
                 surface_geoms=(), metadata=None, save_physics=True):
        self._wrapped_env, self.output = env, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output / "trajectory_log.npz").exists():
            raise FileExistsError(f"Refusing to overwrite {self.output}/trajectory_log.npz")
        self.robot, self.sim = env.robots[0], env.sim
        self.ctrl = self.robot.controller
        for name in ("goal_pos", "ee_pos", "ee_pos_vel", "J_pos"):
            if not hasattr(self.ctrl, name):
                raise TypeError(f"Installed controller lacks {name}; run inspect_force_probe.py")
        if self.ctrl.interpolator_pos is not None:
            raise TypeError("This probe requires non-interpolated goal_pos; it never advances an interpolator")
        if int(self.sim.model.opt.integrator) != 0:
            raise TypeError("Synchronized sampling has been verified for the installed Euler integrator only")
        self.arm_qi = np.asarray(self.robot._ref_joint_pos_indexes, int)
        self.arm_vi = np.asarray(self.robot._ref_joint_vel_indexes, int)
        self.arm_ai = np.asarray(self.robot._ref_joint_actuator_indexes, int)
        self.grip_qi = np.asarray(self.robot._ref_gripper_joint_pos_indexes, int)
        self.grip_vi = np.asarray(self.robot._ref_gripper_joint_vel_indexes, int)
        self.grip_ai = np.asarray(self.robot._ref_joint_gripper_actuator_indexes, int)
        if len(self.arm_qi) != 7 or len(self.grip_qi) != 2:
            raise TypeError("This explicit probe targets the installed seven-joint Panda / two-finger gripper")
        joint_ids = np.asarray(self.robot._ref_joint_indexes)
        gear = np.asarray(self.sim.model.actuator_gear)[self.arm_ai]
        unit_gear = np.zeros_like(gear)
        unit_gear[:, 0] = 1
        if (not np.array_equal(self.sim.model.actuator_trnid[self.arm_ai, 0], joint_ids)
                or not np.all(self.sim.model.actuator_trntype[self.arm_ai] == 0)
                or not np.array_equal(gear, unit_gear)):
            raise TypeError("actuator_force is not unit-gear joint torque; refusing a dimensionally wrong residual")
        self.truth = ContactTruthReader(env, target_object, surface_objects, surface_geoms)
        self.metadata = dict(metadata or {})
        self.metadata.update(
            schema="force-probe/v1", target_object=target_object, surface_objects=list(surface_objects),
            control_hz=float(env.env.control_freq), physics_dt_s=float(self.sim.model.opt.timestep),
            sampling="last physics evaluation per 20 Hz step; full physics evaluations in physics_log.npz",
            time_alignment="kinematics/qpos/qvel copied immediately before mj_step; forces/contact from that evaluation; sim_time is pre-step, integration_end_time is post-step",
            signal_definition="tau_res = raw arm actuator_force - qfrc_bias, seven verified unit-gear hinge actuators; f_ext_est = pinv(J_pos.T) @ tau_res",
            interpretation="Requested f_ext_est is apparent actuation effort, not an identified external force: inertia, posture/nullspace, damping and model errors are not removed. Finger actuators are linear forces in N, not revolute torques.",
            policy_observations_unchanged=True, gt_used_for_detection=False,
            arm_indices={"qpos": self.arm_qi, "qvel_and_bias": self.arm_vi, "actuator_force": self.arm_ai},
            gripper_indices={"qpos": self.grip_qi, "qvel": self.grip_vi, "actuator_force": self.grip_ai},
            ground_truth=self.truth.metadata())
        self.rows, self.physics_rows, self.turns = [], [], []
        self.turn_id, self.turn_substep, self.step_id, self.physics_id = -1, 0, 0, 0
        self.save_physics, self.video, self.saved = save_physics, None, False
        self.last_result = None
        self.end_states, self.native_actions = [], []

    def __getattr__(self, name):
        return getattr(self._wrapped_env, name)

    @staticmethod
    def _rgb(raw):
        # The existing native baseline's camera convention, still RGB.
        return np.concatenate([raw["agentview_image"][::-1, ::-1],
                               raw["robot0_eye_in_hand_image"][::-1, ::-1]], axis=1)

    def begin_turn(self, turn_id, raw, label=None):
        from PIL import Image

        self.turn_id, self.turn_substep = int(turn_id), 0
        filename = f"turn-{turn_id:03d}.png"
        Image.fromarray(self._rgb(raw)).save(self.output / filename)
        self.turns.append({"turn_id": int(turn_id), "substep_id": self.step_id,
                           "sim_time": float(self.sim.data.time), "label": label, "keyframe": filename})

    def _before_physics(self, action, local_physics_step):
        data = self.sim.data
        pos = np.asarray(self.ctrl.ee_pos).copy()
        vel = np.asarray(self.ctrl.ee_pos_vel).copy()
        cmd = np.asarray(self.ctrl.goal_pos).copy()
        error = cmd - pos
        norm = float(np.linalg.norm(error))
        return {"turn_id": self.turn_id, "substep_id": self.step_id,
                "substep_in_turn": self.turn_substep, "physics_step_id": self.physics_id,
                "physics_substep_id": local_physics_step, "sim_time": float(data.time),
                "x_cmd": cmd, "x_obs": pos, "v_obs": vel, "e_pos": error,
                "e_pos_norm": norm, "e_z": float(error[2]),
                "v_along": float(np.dot(vel, error / (norm + 1e-6))),
                "v_obs_norm": float(np.linalg.norm(vel)), "J_pos": np.asarray(self.ctrl.J_pos).copy(),
                "arm_qpos": data.qpos[self.arm_qi].copy(), "arm_qvel": data.qvel[self.arm_vi].copy(),
                "gripper_qpos": data.qpos[self.grip_qi].copy(),
                "gripper_qvel": data.qvel[self.grip_vi].copy(),
                "gripper_gap": float(data.qpos[self.grip_qi[0]] - data.qpos[self.grip_qi[1]]),
                "gripper_command": np.asarray(action[self.ctrl.control_dim:]).copy(),
                "gripper_integrated_command": np.asarray(self.robot.gripper.current_action).copy(),
                "gripper_actuator_ctrl": data.ctrl[self.grip_ai].copy(),
                "native_action": np.asarray(action).copy()}

    def _after_physics(self, row):
        data = self.sim.data
        force = data.actuator_force[self.arm_ai].copy()
        if not np.allclose(force, data.qfrc_actuator[self.arm_vi], atol=1e-10, rtol=1e-10):
            raise RuntimeError("Verified arm actuator/joint torque mapping changed")
        bias = data.qfrc_bias[self.arm_vi].copy()
        residual = force - bias
        f_est = np.linalg.pinv(row["J_pos"].T) @ residual
        row.update(integration_end_time=float(data.time), arm_actuator_force=force,
                   arm_qfrc_bias=bias, tau_res=residual, tau_res_norm=float(np.linalg.norm(residual)),
                   f_ext_est=f_est, f_ext_est_z=float(f_est[2]),
                   gripper_actuator_force=data.actuator_force[self.grip_ai].copy())
        flags, forces = self.truth.read(row["sim_time"], self.step_id, self.physics_id)
        row.update(flags)
        row.update(forces)
        self.physics_id += 1
        return row

    def step(self, action):
        original = self.sim.step
        step_rows = []

        def observed_step(*args, **kwargs):
            row = self._before_physics(action, len(step_rows))
            result = original(*args, **kwargs)  # Original integration, exactly once.
            step_rows.append(self._after_physics(row))
            return result

        # Instance-local, restored even if env.step raises. No source/global hooks.
        had_own_step = "step" in vars(self.sim)
        prior_own_step = vars(self.sim).get("step")
        self.sim.step = observed_step
        try:
            result = self._wrapped_env.step(action)
        finally:
            if had_own_step:
                self.sim.step = prior_own_step
            else:
                del self.sim.step
        if not step_rows:
            raise RuntimeError("No observed MuJoCo integration; environment stepping interface changed")
        self.rows.append(self._aggregate_step(step_rows))
        if self.save_physics:
            self.physics_rows.extend(step_rows)
        self.native_actions.append(np.asarray(action).copy())
        self.end_states.append(np.r_[self.sim.data.qpos.copy(), self.sim.data.qvel.copy(),
                                     self.sim.data.actuator_force.copy()])
        raw = result[0]
        rgb = self._rgb(raw)
        if self.video is None:
            self.video = RGBVideo(self.output / "trajectory.mp4", rgb.shape[1], rgb.shape[0],
                                  self._wrapped_env.env.control_freq)
        self.video.write(rgb)
        self.last_result = result
        self.step_id += 1
        self.turn_substep += 1
        return result  # Identical observations, reward, done and info.

    def _aggregate_step(self, rows):
        return rows[-1]

    @staticmethod
    def _save_rows(path, rows):
        if rows:
            np.savez_compressed(path, **{k: np.asarray([row[k] for row in rows]) for k in rows[0]})

    def save(self, **extra):
        if self.saved:
            return
        if self.video is not None:
            self.video.close()
            self.video = None
        self._save_rows(self.output / "trajectory_log.npz", self.rows)
        if self.save_physics:
            self._save_rows(self.output / "physics_log.npz", self.physics_rows)
        self.metadata.update(extra, control_samples=len(self.rows), physics_samples=self.physics_id,
                             turns=self.turns, gt_contact_transitions=self.truth.events,
                             units={"position": "m", "velocity": "m/s", "arm_torque": "Nm",
                                    "gripper_actuator_force": "N", "estimated_force": "N", "time": "s"})
        write_json(self.output / "trajectory_log.json", self.metadata)
        self.saved = True

    def close(self):
        try:
            self.save()
        finally:
            self._wrapped_env.close()


class ForceProbeV2Wrapper(ForceProbeWrapper):
    """500 Hz momentum observers + independent gripping and arm channels.

    r_gmo implements the user-requested formula exactly. A separate diagnostic
    r_gmo_mdot adds dot(M) qdot to its drive: qfrc_bias is C qdot + g, not the
    momentum-observer beta = g - C.T qdot. Neither is relabelled as calibrated
    force. Both omit passive-model error and arm/finger coupling corrections.
    """
    def __init__(self, *args, config=None, **kwargs):
        super().__init__(*args, **kwargs)
        import mujoco
        self.mujoco = mujoco
        self.v2_config = config or ProbeV2Config()
        dt = float(self.sim.model.opt.timestep)
        self.observer = GeneralizedMomentumObserver(dt, self.v2_config.observer_gain)
        self.mdot_observer = GeneralizedMomentumObserver(dt, self.v2_config.observer_gain)
        self._mass_full = np.empty((self.sim.model.nv, self.sim.model.nv), dtype=np.float64)
        self._previous_mass = None
        grip_joint_ids = [self.sim.model.joint_name2id(n) for n in self.robot.gripper.joints]
        ranges = self.sim.model.jnt_range[grip_joint_ids]
        min_gap = float(ranges[0, 0]-ranges[1, 1])
        limits = np.max(np.abs(self.sim.model.actuator_forcerange[self.grip_ai]), axis=1)
        self.dual = DualChannelFeatures(dt, min_gap, limits, self.v2_config)
        self.placement_truth = PlacementTruthTracker(dt, self.v2_config.placement_liftoff_s)
        self.metadata.update(schema="force-probe/v2", config=asdict(self.v2_config),
            gmo_update_hz=1/dt, finger_min_gap_m=min_gap, finger_force_limits_N=limits,
            gmo_definition="r[k]=K*(p[k]-p[0]-sum_{s=1..k}(tau_act[s]-qfrc_bias[s]+r[s-1])*dt); p=M_arm @ qvel_arm",
            gmo_mdot_diagnostic="separate r_gmo_mdot uses tau_act-qfrc_bias+dot(M_arm)@qvel_arm; finite backward mass difference at physics rate",
            gmo_limitations="Requested formula omits dot(M)qdot; both diagnostics still depend on nominal dynamics, passive forces and omitted finger coupling. Suppression is measured, not assumed.",
            placement_marker="event-only is_held_at_placement; consult gt_placement_event. Initial settling is excluded; require a post-grasp sustained liftoff.",
            aggregation="20 Hz endpoint values plus norm maxima/RMS, stall mean/max, channel-any and placement-event aggregation; physics_log preserves every update")

    def _before_physics(self, action, local_physics_step):
        row = super()._before_physics(action, local_physics_step)
        self.mujoco.mj_fullM(self.sim.model._model, self._mass_full, self.sim.data._data.qM)
        mass = self._mass_full[np.ix_(self.arm_vi, self.arm_vi)].copy()
        row["arm_mass_matrix"] = mass
        row["arm_momentum"] = mass @ row["arm_qvel"]
        return row

    def _after_physics(self, row):
        # Observer and features receive only explicitly selected proprioception.
        tau = self.sim.data.actuator_force[self.arm_ai].copy()
        bias = self.sim.data.qfrc_bias[self.arm_vi].copy()
        dt = self.observer.dt
        mass = row["arm_mass_matrix"]
        mdot_qdot = (np.zeros(7) if self._previous_mass is None else
                     ((mass-self._previous_mass)/dt) @ row["arm_qvel"])
        self._previous_mass = mass.copy()
        r = self.observer.update(row["arm_momentum"], tau-bias, row["sim_time"])
        r_corrected = self.mdot_observer.update(row["arm_momentum"], tau-bias+mdot_qdot, row["sim_time"])
        f = np.linalg.pinv(row["J_pos"].T) @ r
        row.update(r_gmo=r, r_gmo_norm=float(np.linalg.norm(r)), f_ext_gmo=f,
                   f_ext_gmo_z=float(f[2]), gmo_integral=self.observer.integral.copy(),
                   gmo_mdot_qdot=mdot_qdot, r_gmo_mdot=r_corrected,
                   r_gmo_mdot_norm=float(np.linalg.norm(r_corrected)))
        finger_force = self.sim.data.actuator_force[self.grip_ai].copy()
        # The integrated closing command remains active when native action=0.
        target_gap = float(row["gripper_actuator_ctrl"][0]-row["gripper_actuator_ctrl"][1])
        closing = bool(row["gripper_command"][0] > .5 or
                       row["gripper_integrated_command"][0] <= -.75 or
                       target_gap < row["gripper_gap"]-self.v2_config.finger_gap_margin_m)
        features = self.dual.update(DualChannelInput(
            row["e_pos_norm"], row["e_z"], row["v_along"], float(np.linalg.norm(r)), float(f[2]),
            row["gripper_gap"], row["gripper_qvel"], finger_force, closing))
        features["raw_arm_alarm"] = bool(np.linalg.norm(tau-bias) >= self.v2_config.arm_residual_threshold_Nm)
        row.update(features)
        row = super()._after_physics(row)  # Attach independent truth only afterwards.
        row.update(self.placement_truth.update(row["gt_gripper_obj_contact"], row["gt_obj_surface_contact"],
                                              row["sim_time"], row["substep_id"], row["physics_step_id"]))
        return row

    def _aggregate_step(self, rows):
        end = rows[-1].copy()
        norms = np.asarray([r["r_gmo_norm"] for r in rows])
        stalls = np.asarray([r["stall_index"] for r in rows])
        end.update(r_gmo_norm_max=float(np.max(norms)), r_gmo_norm_rms=float(np.sqrt(np.mean(norms**2))),
                   r_gmo_mean=np.mean([r["r_gmo"] for r in rows], axis=0),
                   f_ext_gmo_z_mean=float(np.mean([r["f_ext_gmo_z"] for r in rows])),
                   stall_index_max=float(np.max(stalls)), stall_index_mean=float(np.mean(stalls)),
                   gripper_hold_flag_any=any(r["gripper_hold_flag"] for r in rows),
                   arm_contact_flag_any=any(r["arm_contact_flag"] for r in rows),
                   gt_placement_event=any(r["gt_placement_event"] for r in rows),
                   is_held_at_placement=any(r["is_held_at_placement"] for r in rows))
        return end

    def save(self, **extra):
        self.metadata.update(gmo_updates=self.observer.samples,
                             placement_event=self.placement_truth.event,
                             is_held_at_placement=(self.placement_truth.event["is_held_at_placement"]
                                 if self.placement_truth.event is not None else None))
        super().save(**extra)
