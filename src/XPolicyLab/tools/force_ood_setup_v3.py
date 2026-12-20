"""Physical setup utilities, isolated from all online detection/control code."""
import numpy as np


def scale_body_mass(model,body,factor):
    """Refresh derived constants in scratch data; preserve live robot state."""
    import mujoco
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('Mass factor must be positive and finite')
    model.body_mass[body]*=factor
    model.body_inertia[body]*=factor
    if factor != 1.:
        # Stale body_subtreemass corrupts COM and effective gravity: a 5x free
        # body falls at 5g. Scratch data keeps the live q/qvel and solver state.
        mujoco.mj_setConst(model,mujoco.MjData(model))


def set_body_mass(model,body,mass_kg):
    """Set absolute mass and scale inertia, without changing the live state."""
    if not np.isfinite(mass_kg) or mass_kg<=0:
        raise ValueError('Absolute mass must be positive and finite')
    previous=float(model.body_mass[body])
    if previous<=0:raise ValueError('Cannot rescale a massless body')
    factor=float(mass_kg)/previous
    scale_body_mass(model,body,factor)
    return factor
