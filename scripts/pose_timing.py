"""Time budgets are separate from the pretrained pickup motion's 15s clock."""
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class PoseTiming:
    pickup_s: float=45.
    upright_s: float=60.
    swing_s: float=90.
    hold_s: float=30.
    episode_s: float=240.
    load_settle_s: float=5.
    load_duration_s: float=20.
    contact_grace_s: float=1.
    pickup_motion_s: float=15.
    pickup_settle_s: float=3.
    recovery_settle_s: float=.5
    recovery_enabled: bool=True

    def steps(self,seconds,dt=1/60):return round(seconds/dt)
    def stage_steps(self,dt=1/60):
        return [self.steps(s,dt) for s in (self.pickup_s,self.upright_s,self.swing_s,self.hold_s)]
    def config(self):return asdict(self)

def timing_profile(name='long'):
    if name=='long':return PoseTiming()
    if name=='legacy':
        return PoseTiming(15,12,20,5,60,1,3,.1,15,0,.5,False)
    raise ValueError(f'Unknown timing profile {name}')
