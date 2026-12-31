"""Independent physical-motion and tissue-relaxation clocks for the live viewer."""
from dataclasses import dataclass


@dataclass
class LiveSchedule:
    motion_updates: int = 0
    tissue_steps_at_pose: int = 0
    physics_advanced: bool = False

    @staticmethod
    def should_step(command, tissue_step):
        # Publish one initial state even when the viewer starts fully paused.
        return not command.get('paused', False) or tissue_step == 0

    def physical_packet(self, physics, duration, command):
        self.physics_advanced = not command.get('motion_paused', False)
        if self.physics_advanced:
            packet = physics.advance(duration, animate=command.get('animate', False))
            self.motion_updates += 1
            self.tissue_steps_at_pose = 0
        else:
            # Freeze actual MuJoCo state/activations; never overwrite q or spoof a.
            packet = physics.snapshot()
        return packet, self.motion_updates + 1

    def source_frame(self, before, after):
        self.physics_advanced = False
        if before != after:
            self.motion_updates += 1
            self.tissue_steps_at_pose = 0

    def tissue_completed(self, command):
        self.tissue_steps_at_pose += 1
        return dict(motion_paused=bool(command.get('motion_paused', False)),
                    physics_advanced=self.physics_advanced,
                    motion_updates=self.motion_updates,
                    tissue_steps_at_pose=self.tissue_steps_at_pose)
