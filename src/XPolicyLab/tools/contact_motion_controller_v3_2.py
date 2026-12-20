"""Contact-only command shaping, ahead of the native OSC compensation.

The free-space controller and the original policy entry remain unchanged.
"""
from __future__ import annotations

import numpy as np


def make_contact_controller(original, adapter):
    class ContactMotionController(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.macro_pos_target=self.pos_target.copy()

        def _phase_goal(self):
            layer=getattr(adapter,'layer',None)
            if layer is None or not layer.active or not layer.staged:return
            desired=self.macro_pos_target.copy()
            if layer.expectation.mode.value=='MODE_FREE_SPACE':
                desired+=np.asarray(layer.planned_expectation.force_axis)*layer.config.terminal_approach_distance_m
            if not np.array_equal(desired,self.pos_target):
                self.pos_target=desired
                self.least_pos_err=self.least_rot_err=float('inf')
                self.stall_step_n=self.slow_stall_step_n=0

        def _step_outcome(self):
            answer=super()._step_outcome()
            layer=getattr(adapter,'layer',None)
            if (layer is not None and layer.active and layer.staged
                    and layer.expectation.mode.value=='MODE_FREE_SPACE' and answer=='reached'):
                # The original PD controller brakes to this intermediate pose.
                # Then continue the SAME policy macro toward its final target.
                layer._enter_contact('terminal_waypoint_reached')
                self._phase_goal()
                return None
            return answer

        def _arm_offsets(self):
            self._phase_goal()
            if adapter.approach_speed is None and not adapter.compliance_active:
                return super()._arm_offsets()
            rotation_error = self._rotation(self.quat_target, self.quat)
            twist = np.concatenate([self.vel, self.ang_vel])
            span = np.array([self.SPAN_M]*3 + [self.SPAN_RAD]*3)
            offsets = np.clip((np.r_[self.pos_target-self.pos, rotation_error]
                               - self.LEAD_S*twist)/span, -1., 1.)
            ctrl = self.scene.robots[0].controller
            scale = np.array([self.POS_DELTA_M]*3 + [self.ROT_DELTA_RAD]*3)
            axis = adapter.approach_axis
            index = int(np.argmax(np.abs(axis)))
            if adapter.approach_speed is not None:
                limit = adapter.approach_speed*ctrl.kd[index]/ctrl.kp[index]/scale[index]
                offsets[:3] += axis*(max(float(offsets[:3]@axis), -limit)
                                      - float(offsets[:3]@axis))
            adapter.prelimited_approach = True
            if (not ctrl.uncoupling or np.linalg.norm(rotation_error) > self.DECOUPLE_ROT_ERR_RAD
                    or self._joint_margin() < self.DECOUPLE_JOINT_MARGIN_RAD):
                return offsets
            from robosuite.utils.control_utils import opspace_matrices
            full, position, orientation, _ = opspace_matrices(
                ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori)
            block = np.zeros((6, 6))
            block[:3, :3], block[3:, 3:] = position, orientation
            coupling = np.linalg.solve(full, block)*(scale[None, :]/scale[:, None])
            inverse = np.linalg.solve(coupling.T@coupling
                + self.DECOUPLE_DAMPING**2*np.eye(6), coupling.T)
            # K(kp*u-kd*v) = kp*desired_offset-kd*v. Using kd[0]/kp[0]
            # here assumes isotropic gains, which contact stiffness violates.
            damping = ctrl.kd*(twist/scale)
            compensated = (inverse@(ctrl.kp*offsets-damping)+damping)/ctrl.kp
            correction = np.clip(compensated-offsets, -self.DECOUPLE_MAX, self.DECOUPLE_MAX)
            return np.clip(offsets+correction, -1., 1.)
    return ContactMotionController
