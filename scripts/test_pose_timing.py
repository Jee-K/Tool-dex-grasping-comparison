"""Budget and clock contracts for continuation of the existing pickup policy."""
from pose_timing import timing_profile

def main():
    t=timing_profile('long')
    assert t.stage_steps()==[2700,3600,5400,1800]
    assert t.steps(t.episode_s)==14400
    assert sum(t.stage_steps())<t.steps(t.episode_s)
    assert t.steps(t.pickup_motion_s)==900 # Keep learned trajectory speed.
    assert t.steps(t.contact_grace_s)==60
    assert t.steps(t.load_duration_s)==1200
    assert t.load_settle_s+t.load_duration_s<t.hold_s
    old=timing_profile('legacy')
    assert old.stage_steps()==[900,720,1200,300]
    assert old.steps(old.contact_grace_s)==6
    assert not old.recovery_enabled and t.recovery_enabled
    print('Long/legacy timing and pickup-clock contracts passed')

if __name__=='__main__':main()
