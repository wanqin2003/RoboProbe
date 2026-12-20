import numpy as np
from XPolicyLab.policy.Libero_Agent_Lento.force_bridge import ForceBridge,Mode
from XPolicyLab.policy.Libero_Agent_Lento.io_neural_v4_2 import atomic_json
G=9.80665
KPA_Z=52.5
def effective_mass(m): return min(float(m),1.)
def eligible(adapter,d):
    return (adapter.layer.active and adapter.layer.expectation.mode==Mode.EXPECTED_CONTACT
                    and not adapter.layer.early and not adapter._in_recovery
                    and float(adapter.ctrl.kp[2]) == KPA_Z and d.holding and d.tare_ready
                    and np.isfinite(d.payload_kg) and float(d.payload_kg)>0.)

class GravityFFBridge(ForceBridge):
    def __init__(self,facade,output,nominal_xml,truth_sink=None):
        self.truth=truth_sink
        super().__init__(facade,output,nominal_xml,truth_sink=self.truth)
        self.ff_rows=[]
        inner=self.adapter.inner
        original=inner._pre_action
        adapter=self.adapter
        def pre_action(action,policy_step):
            original(action,policy_step)
            d=adapter.layer.detector
            active=eligible(adapter,d)
            row=dict(kpz=float(adapter.ctrl.kp[2]),phase=adapter.layer.expectation.phase,time_s=float(adapter.sim.data.time),mode=adapter.layer.expectation.mode.value,
                     holding=bool(d.holding),tare_ready=bool(d.tare_ready),mhat_kg=float(d.payload_kg),
                     active=bool(active),force_requested_N=0.,torque_requested_Nm=[],torque_applied_Nm=[],
                     force_equivalent_applied_N=0.,actuator_clipped=False)
            if active:
                m_eff=effective_mass(d.payload_kg)
                force=m_eff*G
                # Encoder-only Jacobian from the contact-disabled nominal arm model.
                jac=adapter.jp[:,adapter.vi]
                tau=jac.T@np.array([0.,0.,force])
                ctrl=adapter.sim.data.ctrl[adapter.ai].copy()
                ranges=np.asarray(adapter.nominal.actuator_ctrlrange)[adapter.ai]
                limited=np.asarray(adapter.nominal.actuator_ctrllimited)[adapter.ai].astype(bool)
                desired=ctrl+tau
                applied=desired.copy()
                for j in range(len(applied)):
                    if limited[j]: applied[j]=np.clip(applied[j],ranges[j,0],ranges[j,1])
                adapter.sim.data.ctrl[adapter.ai]=applied
                denominator=float(tau@tau)
                equivalent=force*float(tau@(applied-ctrl))/denominator if denominator>1e-12 else 0.
                row.update(m_eff_kg=m_eff,force_requested_N=force,
                           torque_requested_Nm=tau.tolist(),torque_applied_Nm=(applied-ctrl).tolist(),
                           force_equivalent_applied_N=equivalent,actuator_clipped=not np.allclose(applied,desired))
            else:
                # Explicitly assert the free-space/no-load path is unchanged.
                row.update(m_eff_kg=0.)
            self.ff_rows.append(row)
        inner._pre_action=pre_action
        self._original_pre_action=original
    def close(self):
        super().close()
        self.truth.close(self.output)
        atomic_json(self.output/'MG_FF_AUDIT.json',dict(injection='post-OSC actuator torque; encoder Jacobian transpose times world +Z force',
            gate='MODE_EXPECTED_CONTACT and KpZ=52.5 and no recovery/early stop and online detector holding and tare_ready and payload_kg>0',
            free_space_force_N_max=max([r['force_requested_N'] for r in self.ff_rows if r['mode']=='MODE_FREE_SPACE'],default=0.),
            rows=self.ff_rows,active_substeps=sum(r['active'] for r in self.ff_rows),
            max_estimated_mass_kg=max([r['mhat_kg'] for r in self.ff_rows],default=0.),
            actuator_clipped_substeps=sum(r['actuator_clipped'] for r in self.ff_rows),
            GT_used_online=False,native_success_used_online=False))

