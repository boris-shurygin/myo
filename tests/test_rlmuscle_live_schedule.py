import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rlmuscle_live_schedule import LiveSchedule


class Physics:
    def __init__(self):self.time=0.;self.calls=[]
    def snapshot(self):return dict(time=self.time)
    def advance(self,dt,*,animate):
        self.calls.append((dt,animate));self.time+=dt
        return self.snapshot()


def test_motion_hold_keeps_physical_clock_and_frame_but_advances_tissues():
    p=Physics();s=LiveSchedule()
    first,frame=s.physical_packet(p,.04,{})
    s.tissue_completed({})
    for i in range(1,6):
        command={'motion_paused':True}
        assert s.should_step(command,i)
        held,held_frame=s.physical_packet(p,.04,command)
        state=s.tissue_completed(command)
        assert held==first and held_frame==frame
        assert state['tissue_steps_at_pose']==i+1 and not state['physics_advanced']
    assert len(p.calls)==1


def test_full_pause_blocks_both_modes_after_initial_publication():
    for held in (False,True):
        command={'paused':True,'motion_paused':held}
        assert LiveSchedule.should_step(command,0)
        assert not LiveSchedule.should_step(command,1)
        assert not LiveSchedule.should_step(command,100)


def test_resume_advances_one_physics_interval_without_catching_up_held_steps():
    p=Physics();s=LiveSchedule()
    s.physical_packet(p,.04,{})
    s.tissue_completed({})
    for _ in range(10):
        s.physical_packet(p,.04,{'motion_paused':True})
        s.tissue_completed({'motion_paused':True})
    packet,frame=s.physical_packet(p,.04,{'animate':True})
    state=s.tissue_completed({})
    assert p.calls==[(.04,False),(.04,True)] and packet['time']==.08
    assert frame==3 and state['motion_updates']==2 and state['tissue_steps_at_pose']==1


def test_unchanged_source_frame_keeps_counting_relaxation_steps():
    s=LiveSchedule()
    for _ in range(5):s.source_frame(40,40);s.tissue_completed({})
    assert s.motion_updates==0 and s.tissue_steps_at_pose==5
    s.source_frame(40,41)
    assert s.tissue_completed({})['tissue_steps_at_pose']==1 and s.motion_updates==1
