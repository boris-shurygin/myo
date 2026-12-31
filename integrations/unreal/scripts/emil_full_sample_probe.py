"""Finite held-pose ML render check, explicitly separate from MuJoCo dynamics."""

import json
import math
from pathlib import Path
import time
import traceback
import unreal

from emil_full_sample_preview import find_body, BENCH_CLIP, ensure_model
from emil_full_sample_live import elbow_angle


class Probe:
    def __init__(self,output):
        self.output = Path(output)
        self.actor,self.mesh = find_body()
        self.world = self.actor.get_world()
        ensure_model()
        self.model = self.actor.get_components_by_class(unreal.MLDeformerComponent)[0]
        self.mesh.override_animation_data(unreal.load_asset(BENCH_CLIP),False,False,1.5,1.)
        self.instance = self.mesh.get_anim_instance()
        self.instance.set_animation_asset(unreal.load_asset(BENCH_CLIP),False,1.)
        self.camera = unreal.GameplayStatics.get_all_actors_with_tag(self.world,unreal.Name('MyoFullSampleCamera'))[0]
        controller = unreal.GameplayStatics.get_player_controller(self.world,0)
        controller.set_view_target_with_blend(self.camera)
        pawn = controller.get_controlled_pawn()
        if pawn: pawn.set_actor_hidden_in_game(True)
        unreal.SystemLibrary.execute_console_command(self.world,'r.AntiAliasingMethod 0')
        self.plan = [(q,side,weight) for q in (75.,120.,142.4,160.) for side in (-1.,1.) for weight in (1.,0.)]
        self.index = 0
        self.phase = 'set'
        self.report = {'ok':False,'complete':False,'input_kind':'renderer_pose_fixture_no_physics',
            'native_instance':self.model.get_model_instance().get_class().get_name(),'states':[]}
        self.handle = unreal.register_ticker_callback(self.tick,0.)

    def save(self):
        (self.output/'native-pose-probe.json').write_text(json.dumps(self.report,indent=2),encoding='utf-8')

    def tick(self,delta):
        try:
            q,side,weight = self.plan[self.index]
            now = time.monotonic()
            if self.phase=='set':
                self.instance.set_position(q/50.,False)
                self.model.set_weight(weight)
                self.started = now
                self.phase = 'settle'
            elif self.phase=='settle' and now-self.started>=1.:
                actual = elbow_angle(self.mesh)
                if abs(actual-q)>.03: raise RuntimeError(f'Stale pose: {q} requested, {actual} actual')
                shoulder,elbow,hand = [self.mesh.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_WORLD).translation
                    for name in ('humerus_r','ulna_r','hand_r')]
                up=shoulder-elbow;up/=up.length()
                lower=hand-elbow;upper=elbow-shoulder
                front=unreal.Vector(upper.y*lower.z-upper.z*lower.y,upper.z*lower.x-upper.x*lower.z,upper.x*lower.y-upper.y*lower.x)
                front/=front.length()
                center=shoulder-up*30.
                eye=center+front*side*190.+up*12.
                self.camera.set_actor_location(eye,False,True)
                self.camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(center-eye,up),False)
                for index,light in enumerate(unreal.GameplayStatics.get_all_actors_of_class(self.world,unreal.DirectionalLight)):
                    light.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
                    position = eye if index==0 else center-front*side*100.+up*80.
                    light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(position,center),False)
                self.started=now
                self.phase='camera'
            elif self.phase=='camera' and now-self.started>=.3:
                self.path=self.output/f'pose-{q:g}-side{side:g}-ml{weight:g}.png'
                unreal.SystemLibrary.execute_console_command(self.world,'HighResShot 1 filename='+self.path.as_posix())
                self.started=now
                self.phase='capture'
            elif self.phase=='capture':
                if not self.path.exists():
                    if now-self.started>15.: raise TimeoutError(str(self.path))
                    return True
                self.report['states'].append({'requested_deg':q,'actual_deg':elbow_angle(self.mesh),
                    'side':side,'weight':weight,'path':str(self.path)})
                self.save()
                self.index+=1
                if self.index==len(self.plan):
                    self.report.update(ok=True,complete=True)
                    self.save()
                    unreal.SystemLibrary.execute_console_command(self.world,'quit')
                    return False
                self.phase='set'
            return True
        except Exception:
            self.report['error']=traceback.format_exc()
            self.save()
            unreal.log_error(self.report['error'])
            unreal.SystemLibrary.execute_console_command(self.world,'quit')
            return False
