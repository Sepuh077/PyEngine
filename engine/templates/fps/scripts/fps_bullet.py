"""Visual bullet streak that flies from a weapon barrel to the impact point."""
import numpy as np

from engine.component import Script, Time


class FpsBullet(Script):
    """A bright streak. Hitscan damage is resolved by the weapon itself."""

    def __init__(self):
        super().__init__()
        self.velocity = np.zeros(3, dtype=np.float64)
        self.remaining = 0.0
        self.length = 0.45

    def update(self) -> None:
        go = self.game_object
        if go is None or self.scene is None:
            return
        dt = float(getattr(Time, "delta_time", 0.0) or 0.0) or 1.0 / 60.0
        velocity = np.asarray(self.velocity, dtype=np.float64)
        step = velocity * dt
        step_len = float(np.linalg.norm(step))
        if step_len >= float(self.remaining):
            self.scene.destroy(go)
            return
        scale = go.transform.scale_xyz
        go.transform.scale_xyz = (scale[0], scale[1], max(float(self.length), step_len * 1.2))
        pos = np.asarray(go.transform.position, dtype=np.float64) + step
        go.transform.position = (float(pos[0]), float(pos[1]), float(pos[2]))
        self.remaining = float(self.remaining) - step_len
