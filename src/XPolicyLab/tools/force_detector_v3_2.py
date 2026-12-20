"""Hardware-independent sensorless detector. NumPy + Python standard library only.

The input boundary contains motor/encoder measurements, commands and robot-model
quantities evaluated from those encoders. It cannot contain simulator contacts.
Joint torques are Nm, finger forces N, lengths m, time s. A current-only gripper
needs an independently calibrated current-to-force conversion, or position mode.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np


class Mode(str, Enum):
    FREE_SPACE = "MODE_FREE_SPACE"
    EXPECTED_CONTACT = "MODE_EXPECTED_CONTACT"
    COMPLIANT_INTERACTION = "MODE_COMPLIANT_INTERACTION"


@dataclass(frozen=True, slots=True)
class ProprioSample:
    time: float
    q: np.ndarray
    qvel: np.ndarray
    motor_torque: np.ndarray
    mass: np.ndarray
    model_bias: np.ndarray
    jacobian: np.ndarray
    ee_position: np.ndarray
    ee_velocity: np.ndarray
    target_position: np.ndarray
    finger_gap: float
    finger_velocity: np.ndarray
    finger_effort: np.ndarray | None
    closing: bool
    joint_target: np.ndarray | None = None
    nominal_passive: np.ndarray | None = None
    ee_quaternion: np.ndarray | None = None  # xyzw, nominal FK from encoders
    ee_angular_velocity: np.ndarray | None = None
    command_quaternion: np.ndarray | None = None
    command_target_position: np.ndarray | None = None
    observation_latency_s: float = 0.  # encoder timestamp -> decision clock


@dataclass(frozen=True, slots=True)
class Expectation:
    mode: Mode = Mode.FREE_SPACE
    force_axis: tuple[float, float, float] = (0., 0., 1.)
    calibrate_free: bool = False
    phase: str = ''
    rotation_dominant: bool = False


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    observer_gain: float = 15.
    limit_margin_rad: float = .05
    limit_full_mask_rad: float = .005
    limit_recovery_s: float = .20
    finger_margin_m: float = .003
    finger_stop_mps: float = .0025
    finger_dwell_s: float = .010
    finger_force_fraction: float = .08
    finger_baseline_fraction_cap: float = .02
    finger_release_dwell_s: float = .05
    noise_std_floor_Nm: float = .15
    damping: float = .01
    collision_high_Nm: float = 6.
    stall_threshold: float = .70
    collision_dwell_s: float = .010
    contact_force_N: float = 2.
    contact_dwell_s: float = .006
    e_ref_m: float = .015
    v_ref_mps: float = .05
    lift_distance_m: float = .015
    tare_window_s: float = .20
    tare_max_ee_speed_mps: float = .025
    tare_max_joint_speed_rps: float = .20
    tare_min_lift_distance_m: float = .050
    gripper_mode: str = "force_platform"
    hold_baseline_stop_mps: float = .0005
    hold_baseline_dwell_s: float = .050
    slip_empty_margin_m: float = .0015
    slip_collapse_m: float = .002
    slip_dwell_s: float = .030
    # Motion-progress scales copied from the preserved native controller:
    # SPAN_RAD, REST_RADPS, PROGRESS_M, STALL_STEP_N / control_hz.
    angular_error_ref_rad: float = .15
    angular_speed_ref_rps: float = .15
    interaction_progress_m: float = .001
    interaction_stall_s: float = .30


@dataclass(slots=True)
class Detection:
    grasp_event: str
    holding: bool
    lifted: bool
    arm_event: str
    mode: str
    profile: str
    finger_speed_decay_mps2: float
    finger_force_platform_N: float | None
    r_gmo: np.ndarray
    r_masked: np.ndarray
    joint_reliability: np.ndarray
    force: np.ndarray
    force_axis_delta_N: float
    stall_index: float
    tare_ready: bool
    tared_payload_kg_est: float
    covariance: np.ndarray
    hold_gap_mm: float | None = None
    hold_force_baseline_N: np.ndarray | None = None
    empty_gap_mm: float | None = None
    hold_baseline_ready: bool = False
    slip_phase: str = ''
    slip_dwell_ms: float = 0.
    contact_force: np.ndarray | None = None


def weighted_damped_force(jacobian, residual, variance, reliability, damping=.01):
    """Noise-weighted DLS. Masked joints have zero precision, not fictitious zero torque."""
    precision = reliability * reliability / variance
    jw = jacobian * precision[None, :]
    gram = jw @ jacobian.T
    gram.flat[::gram.shape[0] + 1] += damping
    rhs = jw @ residual
    if gram.shape == (3,3):
        # Fixed-size SPD Cholesky avoids a general LAPACK dispatch in a 1 kHz
        # loop. This is the same regularized solve, not an approximate inverse.
        a,b,c = gram[0].tolist()
        _,d,e = gram[1].tolist()
        f = float(gram[2,2])
        l0=math.sqrt(a);l10=b/l0;l20=c/l0
        l1=math.sqrt(d-l10*l10);l21=(e-l20*l10)/l1
        l2=math.sqrt(f-l20*l20-l21*l21)
        y0,y1,y2=rhs.tolist()
        y0/=l0;y1=(y1-l10*y0)/l1;y2=(y2-l20*y0-l21*y1)/l2
        x2=y2/l2;x1=(y1-l21*x2)/l1;x0=(y0-l10*x1-l20*x2)/l0
        return np.array([x0,x1,x2])
    return np.linalg.solve(gram, rhs)


class ForceDetectorV3:
    def __init__(self, dt, q_min, q_max, *, min_gap=0., finger_force_limits=(20., 20.), config=None,
                 empty_gap=None):
        self.dt = float(dt)
        self.config = config or DetectorConfig()
        c = self.config
        self.q_min, self.q_max = np.asarray(q_min, float), np.asarray(q_max, float)
        if self.q_min.shape != self.q_max.shape or self.q_min.ndim != 1 or np.any(self.q_max <= self.q_min):
            raise ValueError('Finite, ordered physical joint limits are required')
        if not 0 < self.dt * c.observer_gain < 1:
            raise ValueError('Require 0 < observer_gain * dt < 1')
        if c.gripper_mode not in ('force_platform', 'position_only_fallback'):
            raise ValueError('Unknown gripper mode')
        self.min_gap = float(min_gap)
        # A deployment must supply a measured no-load endpoint. Legacy callers
        # without this calibration retain their original grasp behavior.
        self.empty_gap = None if empty_gap is None else float(empty_gap)
        if self.empty_gap is not None and (not math.isfinite(self.empty_gap) or self.empty_gap < 0):
            raise ValueError('empty_gap must be a measured nonnegative gap in metres')
        self.hold_gap = None
        self.hold_force = None
        self.hold_baseline_steps = self.slip_steps = 0
        self.hold_gap_sum = 0.
        self.hold_force_sum = np.zeros(2)
        self.slip_latched = False
        self.slip_phase = ''
        self.finger_limits = np.asarray(finger_force_limits, float)
        if np.any(self.finger_limits <= 0):
            raise ValueError('Positive calibrated finger force limits required')
        n = len(self.q_min)
        self.p0 = None
        self.integral, self.residual = np.zeros(n), np.zeros(n)
        self.last_time = None
        self.reliability = np.ones(n)
        self.noise_n, self.noise_mean, self.noise_m2 = 0, np.zeros(n), np.zeros(n)
        self.variance = np.full(n, c.noise_std_floor_Nm ** 2)
        self.finger_baseline = np.zeros(len(self.finger_limits))
        self.holding = self.lifted = self.tare_ready = False
        self.grasp_z = 0.
        self.grasp_steps = self.empty_steps = self.loss_steps = 0
        self.previous_speed = self.peak_close_speed = self.max_decay = 0.
        self.decay_slope = 0.
        self.tare_n, self.tare_sum, self.payload_bias = 0, np.zeros(n), np.zeros(n)
        self.payload_kg = 0.
        self.mode = Mode.FREE_SPACE
        self.axis_baseline = 0.
        self.contact_steps = self.collision_steps = 0
        self.contact_latched = self.collision_latched = False
        self.previous_angular_error = None
        self.interaction_best_projection = None
        self.interaction_last_progress_time = None
        self.interaction_off_axis_reference = np.zeros(n)

    @staticmethod
    def rotation_error(target, current):
        """Shortest quaternion error as a world-frame rotation vector (xyzw)."""
        a=np.asarray(target,float);b=np.asarray(current,float)
        av,bv=a[:3],-b[:3]
        vector=a[3]*bv+b[3]*av+np.cross(av,bv)
        scalar=float(a[3]*b[3]-av@bv)
        if scalar<0:vector=-vector;scalar=-scalar
        length=math.sqrt(float(vector@vector))
        return vector*(2.*math.atan2(length,scalar)/length) if length>1e-12 else vector*2.

    def _limit_mask(self, sample):
        c = self.config
        if sample.joint_target is None:
            command = sample.jacobian.T @ (sample.target_position - sample.ee_position)
        else:
            command = sample.joint_target - sample.q
        low_dist, high_dist = sample.q - self.q_min, self.q_max - sample.q
        low_out = (sample.qvel < -.001) | (command < -1e-6)
        high_out = (sample.qvel > .001) | (command > 1e-6)
        # Beyond a hard boundary, reflection velocity must not unmask its reaction torque.
        near = ((low_dist < c.limit_margin_rad) & (low_out | (low_dist <= 0))) | (
            (high_dist < c.limit_margin_rad) & (high_out | (high_dist <= 0)))
        distance = np.minimum(low_dist, high_dist)
        z = np.minimum(np.maximum((distance-c.limit_full_mask_rad) / (c.limit_margin_rad-c.limit_full_mask_rad), 0.), 1.)
        desired = np.where(near, z*z*(3.-2.*z), 1.)
        self.reliability = np.minimum(desired, self.reliability + self.dt/c.limit_recovery_s)

    def _clear_payload(self):
        self.holding = self.lifted = self.tare_ready = False
        self.tare_n = 0
        self.tare_sum.fill(0.)
        self.payload_bias.fill(0.)
        self.payload_kg = 0.

    def _gripper(self, s, expectation):
        c = self.config
        speed = sum(abs(float(v)) for v in s.finger_velocity)/len(s.finger_velocity)
        self.decay_slope = .25*((speed-self.previous_speed)/self.dt) + .75*self.decay_slope
        self.previous_speed = speed
        effort_platform = None
        force = None
        force_ok = True
        if c.gripper_mode == 'force_platform':
            if s.finger_effort is None:
                raise ValueError('Force-feedback mode requires calibrated finger efforts; explicitly select fallback otherwise')
            force = np.abs(s.finger_effort)
            if not s.closing and speed < c.finger_stop_mps:
                # Available no-load zero-speed samples. This is not a moving PD-effort baseline.
                self.finger_baseline += .02*(np.minimum(force, c.finger_baseline_fraction_cap*self.finger_limits)-self.finger_baseline)
            margin = force-self.finger_baseline
            effort_platform = float(margin.min())
            force_ok = bool((margin >= c.finger_force_fraction*self.finger_limits).all())
        event = ''
        if s.closing:
            self.peak_close_speed = max(self.peak_close_speed, speed)
            self.max_decay = min(self.max_decay, self.decay_slope)
            stopped = speed < c.finger_stop_mps
            gap_ok = s.finger_gap > self.min_gap+c.finger_margin_m
            if c.gripper_mode == 'position_only_fallback':
                force_ok = self.peak_close_speed >= .01 and speed < .15*self.peak_close_speed
            eligible = stopped and gap_ok and force_ok
            self.grasp_steps = self.grasp_steps+1 if eligible else 0
            self.empty_steps = self.empty_steps+1 if stopped and not gap_ok else 0
            dwell = max(1, math.ceil(c.finger_dwell_s/self.dt-1e-9))
            if self.grasp_steps >= dwell and not self.holding and not self.slip_latched:
                self.holding = True
                self.grasp_z = float(s.ee_position[2])
                self.hold_gap = self.hold_force = None
                self.hold_baseline_steps = 0
                self.hold_gap_sum = 0.
                self.hold_force_sum.fill(0.)
                event = 'GRASP_CONFIRMED'
            monitored_hold = self.holding and self.empty_gap is not None and self.hold_gap is not None
            if self.empty_steps >= dwell and not monitored_hold and not self.slip_latched:
                if self.holding or self.empty_steps == dwell:
                    event = 'GRASP_EMPTY'
                self._clear_payload()
            self.loss_steps = self.loss_steps+1 if not force_ok else 0
            if self.empty_gap is None and self.holding and self.loss_steps*self.dt >= c.finger_release_dwell_s:
                self._clear_payload()
            if self.holding and self.hold_gap is None:
                # Initial force confirmation can precede compression of a thin
                # rim. Freeze the baseline only after genuinely quiet fingers.
                if speed < c.hold_baseline_stop_mps and force_ok:
                    self.hold_baseline_steps += 1
                    self.hold_gap_sum += s.finger_gap
                    if force is not None:self.hold_force_sum += force
                    if self.hold_baseline_steps*self.dt >= c.hold_baseline_dwell_s-1e-9:
                        self.hold_gap = self.hold_gap_sum/self.hold_baseline_steps
                        self.hold_force = None if force is None else self.hold_force_sum/self.hold_baseline_steps
                else:
                    self.hold_baseline_steps = 0
                    self.hold_gap_sum = 0.
                    self.hold_force_sum.fill(0.)
            if self.holding and self.hold_gap is not None and self.empty_gap is not None:
                empty_endpoint = s.finger_gap <= self.empty_gap+c.slip_empty_margin_m
                collapsed = self.hold_gap-s.finger_gap >= c.slip_collapse_m
                self.slip_steps = self.slip_steps+1 if empty_endpoint and collapsed else 0
                if self.slip_steps*self.dt >= c.slip_dwell_s-1e-9:
                    event = 'SLIP_DROPPED'
                    self.slip_latched = True
                    self.slip_phase = expectation.phase or (
                        'during_lift' if s.target_position[2]-s.ee_position[2] > .005
                        or s.ee_velocity[2] > .005 else 'during_transit')
                    self._clear_payload()
                    self.contact_steps = self.collision_steps = 0
            if self.holding and s.ee_position[2]-self.grasp_z >= c.lift_distance_m:
                self.lifted = True
        else:
            self._clear_payload()
            self.grasp_steps = self.empty_steps = self.loss_steps = 0
            self.peak_close_speed = self.max_decay = 0.
            self.hold_gap = self.hold_force = None
            self.hold_baseline_steps = self.slip_steps = 0
            self.hold_gap_sum = 0.
            self.hold_force_sum.fill(0.)
            self.slip_latched = False
            self.slip_phase = ''
        profile = 'unknown' if self.peak_close_speed < .01 else ('rigid_impulse' if self.max_decay < -1. else 'soft_ramp')
        return event, profile, effort_platform

    def update(self, s: ProprioSample, expectation=Expectation()):
        c = self.config
        if self.last_time is not None and abs(s.time-self.last_time-self.dt) > max(1e-8, self.dt*1e-4):
            raise ValueError('Every physical sample must be provided at the configured rate')
        self.last_time = s.time
        p = s.mass @ s.qvel
        previous_residual=self.residual.copy()
        if self.p0 is None:
            self.p0 = p.copy()
        else:
            drive=s.motor_torque-s.model_bias
            if s.nominal_passive is not None:drive=drive+s.nominal_passive
            self.integral += (drive+self.residual)*self.dt
            self.residual = c.observer_gain*(p-self.p0-self.integral)
        self._limit_mask(s)
        if expectation.calibrate_free and not s.closing and np.all(self.reliability > .99):
            self.noise_n += 1
            delta = self.residual-self.noise_mean
            self.noise_mean += delta/self.noise_n
            self.noise_m2 += delta*(self.residual-self.noise_mean)
            self.variance = np.maximum(self.noise_m2/max(1,self.noise_n-1), c.noise_std_floor_Nm**2)
        grasp_event, profile, platform = self._gripper(s, expectation)
        r = self.residual-self.noise_mean
        if self.lifted and self.holding and not self.tare_ready:
            quiet = (float(s.ee_velocity@s.ee_velocity) < c.tare_max_ee_speed_mps**2 and
                     float(s.qvel@s.qvel) < c.tare_max_joint_speed_rps**2 and
                     s.ee_position[2]-self.grasp_z >= c.tare_min_lift_distance_m and
                     abs(float(s.finger_velocity[0]-s.finger_velocity[-1])) < 2*c.hold_baseline_stop_mps and
                     expectation.mode == Mode.FREE_SPACE and self.reliability.min() > .99)
            if quiet:
                self.tare_sum += r
                self.tare_n += 1
                if self.tare_n*self.dt >= c.tare_window_s-1e-9:
                    self.payload_bias = self.tare_sum/self.tare_n
                    f_bias = weighted_damped_force(s.jacobian, self.payload_bias, self.variance, self.reliability, c.damping)
                    self.payload_kg = max(0., float(-f_bias[2]/9.80665))
                    self.tare_ready = True
            else:
                self.tare_n = 0
                self.tare_sum.fill(0.)
        tared = r-self.payload_bias
        masked = tared*self.reliability
        force = weighted_damped_force(s.jacobian, tared, self.variance, self.reliability, c.damping)
        contact_force=force
        if expectation.mode==Mode.EXPECTED_CONTACT and s.observation_latency_s>0:
            # The simulator adapter samples encoders before integration but
            # decides after it. Align the force estimate to that known clock
            # offset with a first-order state prediction, not a new threshold
            # or an inverse-filter amplification of measurement noise.
            predicted=tared+(self.residual-previous_residual)*(s.observation_latency_s/self.dt)
            contact_force=weighted_damped_force(s.jacobian,predicted,self.variance,self.reliability,c.damping)
        error = s.target_position-s.ee_position
        e_norm = math.sqrt(float(error@error))
        along = float(s.ee_velocity @ error/max(e_norm,1e-12))
        stall = min(e_norm/c.e_ref_m,1.)*(1.-min(max(along,0.)/c.v_ref_mps,1.))
        if expectation.rotation_dominant:
            if s.ee_quaternion is None or s.command_quaternion is None or s.ee_angular_velocity is None:
                raise ValueError('Rotation progress requires encoder FK, angular velocity and commanded orientation')
            rotation_error=self.rotation_error(s.command_quaternion,s.ee_quaternion)
            angle=math.sqrt(float(rotation_error@rotation_error))
            angular_along=float(s.ee_angular_velocity@rotation_error/max(angle,1e-12))
            if self.previous_angular_error is not None:
                angular_along=max(angular_along,(self.previous_angular_error-angle)/self.dt)
            self.previous_angular_error=angle
            stall=min(angle/c.angular_error_ref_rad,1.)*(1.-min(max(angular_along,0.)/c.angular_speed_ref_rps,1.))
        else:self.previous_angular_error=None
        axis = np.asarray(expectation.force_axis)
        axis_force = float(axis @ contact_force[:3])
        if expectation.mode != self.mode:
            self.mode = expectation.mode
            self.axis_baseline = axis_force
            self.contact_steps = self.collision_steps = 0
            self.contact_latched = self.collision_latched = False
            self.interaction_best_projection=float(s.ee_position@(-axis))
            self.interaction_last_progress_time=s.time
            axial=max(float(force@axis),0.)
            self.interaction_off_axis_reference=(tared-s.jacobian.T@(axis*axial))*self.reliability
        delta_force = axis_force-self.axis_baseline
        arm_event = ''
        if expectation.mode == Mode.EXPECTED_CONTACT:
            # The first OSC substep can carry a free-motion inertial transient.
            # Follow only the falling no-contact envelope, never a rising load;
            # no contact label or event time is involved in this causal update.
            if not self.contact_latched and axis_force < self.axis_baseline:
                self.axis_baseline += min(1., self.dt/.02)*(axis_force-self.axis_baseline)
            delta_force = axis_force-self.axis_baseline
            # Expected force is opposite the commanded travel into its supporting surface.
            # OSC compensation subtargets are servo offsets, not the policy's
            # intended travel. At contact they may point away even though the
            # macro still commands motion into the support.
            intent_error=(error if s.command_target_position is None else
                          s.command_target_position-s.ee_position)
            moving_into = float(intent_error @ axis) < -.001 or float(s.ee_velocity @ axis) < -.003
            candidate = moving_into and delta_force >= c.contact_force_N
            self.contact_steps = self.contact_steps+1 if candidate else 0
            if self.contact_steps*self.dt >= c.contact_dwell_s-1e-9 and not self.contact_latched:
                arm_event = 'CONTACT_CONFIRMED'
                self.contact_latched = True
        elif expectation.mode == Mode.COMPLIANT_INTERACTION:
            # A moving handle's smooth axial reaction is intentional. A new
            # lateral load or a genuinely blocked command is still interrupted.
            projection=float(s.ee_position@(-axis))
            if projection-self.interaction_best_projection>=c.interaction_progress_m:
                self.interaction_best_projection=projection
                self.interaction_last_progress_time=s.time
            axial=max(float(force@axis),0.)
            off_axis=(tared-s.jacobian.T@(axis*axial))*self.reliability
            off_change=off_axis-self.interaction_off_axis_reference
            lateral=float(off_change@off_change)>c.collision_high_Nm**2
            blocked=(s.time-self.interaction_last_progress_time>=c.interaction_stall_s
                     and float(masked@masked)>c.collision_high_Nm**2)
            candidate=lateral or blocked
            self.collision_steps=self.collision_steps+1 if candidate else 0
            if self.collision_steps*self.dt>=c.collision_dwell_s-1e-9 and not self.collision_latched:
                arm_event='UNEXPECTED_COLLISION';self.collision_latched=True
            if not candidate:self.collision_latched=False
        else:
            candidate = float(masked@masked) > c.collision_high_Nm**2 and stall > c.stall_threshold
            self.collision_steps = self.collision_steps+1 if candidate else 0
            if self.collision_steps*self.dt >= c.collision_dwell_s-1e-9 and not self.collision_latched:
                arm_event = 'UNEXPECTED_COLLISION'
                self.collision_latched = True
            if not candidate:
                self.collision_latched = False
        return Detection(grasp_event, self.holding, self.lifted, arm_event, expectation.mode.value,
                         profile, self.decay_slope, platform, self.residual.copy(), masked,
                         self.reliability.copy(), force, delta_force, stall,
                         self.tare_ready, self.payload_kg, self.variance.copy(),
                         None if self.hold_gap is None else self.hold_gap*1000.,
                         None if self.hold_force is None else self.hold_force.copy(),
                         None if self.empty_gap is None else self.empty_gap*1000.,
                         self.hold_gap is not None, self.slip_phase, self.slip_steps*self.dt*1000.,contact_force.copy())
