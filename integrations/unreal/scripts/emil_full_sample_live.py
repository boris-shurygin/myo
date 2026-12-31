"""Actual MuJoCo elbow pose driving the original full-sample skin ML model.

The supplied model has no activation-curve inputs. Muscle telemetry is physical,
but no activation-dependent geometry is claimed. No visual feedback to physics.
"""

import json
import math
from pathlib import Path
import time
import traceback
import unreal

from emil_full_sample_preview import find_body, BENCH_CLIP, MODEL
from emil_interactive_bridge import InteractiveBridge
from emil_tutorial_live_controls import Controls
from emil_performance import FrameMeter

ACTIVE = None


def elbow_angle(mesh):
    points = [mesh.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_COMPONENT).translation
              for name in ('humerus_r','ulna_r','hand_r')]
    a,b = points[1]-points[0],points[2]-points[1]
    return math.degrees(math.acos(max(-1.,min(1.,(a.x*b.x+a.y*b.y+a.z*b.z)/(a.length()*b.length())))))


class Stand:
    def __init__(self, output, testing=False):
        self.output = Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        self.actor,self.mesh = find_body()
        self.world = self.actor.get_world()
        self.mesh.override_animation_data(unreal.load_asset(BENCH_CLIP),False,False,1.5,1.)
        self.instance = self.mesh.get_anim_instance()
        self.instance.set_animation_asset(unreal.load_asset(BENCH_CLIP),False,1.)
        self.mesh.call_method('SetUpdateAnimationInEditor',(True,))
        models = self.actor.get_components_by_class(unreal.MLDeformerComponent)
        if not models:
            model = self.actor.call_method('AddComponentByClass',
                (unreal.MLDeformerComponent.static_class(),True,unreal.Transform(),False))
            model.set_deformer_asset(unreal.load_asset(MODEL))
            models = [model]
        if len(models)!=1: raise RuntimeError('Expected exactly one stock body ML component')
        self.model = models[0]
        self.model.activate(False)
        self.model.set_component_tick_enabled(True)
        self.model.set_weight(1.)
        if self.model.get_skeletal_mesh_component()!=self.mesh or self.model.get_model_instance() is None:
            raise RuntimeError('Stock ML model is not bound to its original body mesh')
        self.controller = unreal.GameplayStatics.get_player_controller(self.world,0)
        self.camera = unreal.GameplayStatics.get_all_actors_with_tag(self.world,unreal.Name('MyoFullSampleCamera'))[0]
        if self.controller:
            self.controller.set_view_target_with_blend(self.camera)
            pawn = self.controller.get_controlled_pawn()
            if pawn:
                pawn.set_actor_hidden_in_game(True)
                pawn.set_actor_tick_enabled(False)
        self.camera_up = self.camera.get_actor_up_vector()
        shoulder,elbow = [self.mesh.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_WORLD).translation
                          for name in ('humerus_r','ulna_r')]
        self.target = shoulder+(elbow-shoulder)*(30./(elbow-shoulder).length())
        self.camera_offset = self.camera.get_actor_location()-self.target
        self.camera_offset *= 210./self.camera_offset.length()
        self.camera.set_actor_location(self.target+self.camera_offset,False,True)
        self.camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(-self.camera_offset,self.camera_up),False)
        self.camera_initial = self.camera.get_actor_transform()
        self.lights = unreal.GameplayStatics.get_all_actors_of_class(self.world,unreal.DirectionalLight)
        for light in self.lights: light.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        self.keys = {}
        self.controls = self.state = self.expected = None
        self.bridge = InteractiveBridge(Path(__file__).resolve().parents[3],self.output,record=testing)
        self.meter = FrameMeter(self.output)
        self.report = {'ok':False,'ready':False,'physics_feedback':False,
            'activation_deformation':False,'visual_driver':'MuJoCo angle; stock pose-only NearestNeighborModel',
            'mujoco_pid':self.bridge.process.pid,'angle_min_deg':math.inf,'angle_max_deg':-math.inf,
            'maximum_held_angle_error_deg':0.,'packets':0,
            'native_ml':{'asset':self.model.get_deformer_asset().get_path_name(),
                'bound_to_original_mesh':True,'class':self.model.get_model_instance().get_class().get_name()}}
        self.last_save = 0.
        self.testing = testing
        self.test_started = None
        self.captured = set()
        self.handle = unreal.register_ticker_callback(self.tick,0.)

    def key(self,name):
        if name not in self.keys:
            key = unreal.Key()
            key.set_editor_property('KeyName',name)
            self.keys[name] = key
        return self.keys[name]

    def down(self,name):
        return self.controller is not None and self.controller.is_input_key_down(self.key(name))

    def pressed(self,name):
        return self.controller is not None and self.controller.was_input_key_just_pressed(self.key(name))

    def save(self):
        record = dict(self.report)
        if not math.isfinite(record['angle_min_deg']): record['angle_min_deg'] = None
        if not math.isfinite(record['angle_max_deg']): record['angle_max_deg'] = None
        temporary = self.output/'full-sample-live.tmp'
        temporary.write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
        temporary.replace(self.output/'full-sample-live.json')

    def close(self):
        self.bridge.close()
        if self.handle is not None:
            unreal.unregister_ticker_callback(self.handle)
            self.handle = None
        self.report['closed'] = True
        self.save()

    def tick(self,delta):
        try:
            now = time.perf_counter()
            self.meter.observe(now)
            if self.pressed('Escape'):
                self.close()
                unreal.SystemLibrary.execute_console_command(self.world,'quit')
                return False
            if self.controller:
                if self.pressed('R'):
                    self.camera.set_actor_transform(self.camera_initial,False,True)
                    self.camera_offset = self.camera.get_actor_location()-self.target
                dx,dy = self.controller.get_input_mouse_delta()
                if self.down('RightMouseButton'):
                    self.camera_offset = unreal.MathLibrary.rotate_angle_axis(self.camera_offset,-dx*.3,self.camera_up)
                    right = self.camera.get_actor_right_vector()
                    candidate = unreal.MathLibrary.rotate_angle_axis(self.camera_offset,dy*.3,right)
                    cosine = (candidate.x*self.camera_up.x+candidate.y*self.camera_up.y+candidate.z*self.camera_up.z)/candidate.length()
                    if abs(cosine)<.97: self.camera_offset = candidate
                if self.pressed('MouseScrollUp'): self.camera_offset *= .9
                if self.pressed('MouseScrollDown'): self.camera_offset /= .9
                self.camera_offset *= max(35.,min(500.,self.camera_offset.length()))/self.camera_offset.length()
                eye = self.target+self.camera_offset
                self.camera.set_actor_location(eye,False,True)
                self.camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(self.target-eye,
                    self.camera_up),False)
                for index,light in enumerate(self.lights):
                    position = eye if index==0 else self.target-self.camera_offset*.5+self.camera_up*80.
                    light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(position,self.target),False)
                if self.pressed('M'):
                    models = self.actor.get_components_by_class(unreal.MLDeformerComponent)
                    for model in models: model.set_weight(0. if model.get_weight() else 1.)
            if self.controls:
                self.controls.update(delta,self.down,self.pressed)
                if self.testing:
                    if self.test_started is None: self.test_started = now
                    elapsed = now-self.test_started
                    stage = min(4,int(elapsed/6.))
                    self.controls.target = math.radians((30.,120.,145.,75.,75.)[stage])
                    self.controls.payload_mass_kg = 2. if stage==3 else 0.
                    self.report['test_stage'] = stage
                    if elapsed-stage*6.>=4.5 and stage not in self.captured:
                        path = self.output/f'game-stage-{stage}.png'
                        unreal.SystemLibrary.execute_console_command(self.world,'HighResShot 1 filename='+path.as_posix())
                        self.report.setdefault('captures',[]).append({'stage':stage,'path':str(path),
                            'physical_angle_deg':self.expected,'packet_sequence':self.state['packet']['sequence']})
                        self.captured.add(stage)
                    if elapsed>=30.:
                        self.report['test_complete'] = True
                        self.close()
                        if self.controller: unreal.SystemLibrary.execute_console_command(self.world,'quit')
                        return False
            value = self.bridge.take()
            if value is not None:
                if self.expected is not None:
                    actual = elbow_angle(self.mesh)
                    error = abs(actual-self.expected)
                    self.report['last_pose_readback'] = {'requested_deg':self.expected,'actual_deg':actual,'error_deg':error}
                    self.report['maximum_held_angle_error_deg'] = max(self.report['maximum_held_angle_error_deg'],error)
                self.state = value
                packet = value['packet']
                angle = math.degrees(packet['joints'][0]['angle_rad'])
                if not 0.<=angle<=160.01:
                    raise RuntimeError('Physical angle outside authored clip; no silent visual clamp')
                self.instance.set_position(angle/50.,False)
                self.expected = angle
                if self.controls is None:
                    self.controls = Controls(packet,command_limits_rad=(math.radians(15),math.radians(160)))
                self.report.update(ok=True,ready=True,packet=packet,packets=self.report['packets']+1,
                    angle_min_deg=min(self.report['angle_min_deg'],angle),
                    angle_max_deg=max(self.report['angle_max_deg'],angle))
            if self.controls:
                self.bridge.request(**self.controls.request(),realtime=True)
            if now-self.last_save>1.:
                self.last_save = now
                self.report['performance'] = self.meter.summary()
                self.report['command'] = self.controls.request() if self.controls else None
                if self.controls and self.state:
                    packet = self.state['packet']
                    activations = {row['name']:row['activation'] for row in packet['muscles']}
                    text = (self.meter.text()+f"\nMuJoCo elbow {self.expected:.1f} / target {math.degrees(self.controls.target):.1f} deg"
                        +f" | Load {packet['payload_mass_kg']:.1f} kg | Effort {self.controls.effort:.2f}"
                        +f"\nBIC {activations['BIClong']:.2f}/{activations['BICshort']:.2f} BRA {activations['BRA']:.2f}"
                        +f" TRI {activations['TRIlong']:.2f}/{activations['TRIlat']:.2f}/{activations['TRImed']:.2f}"
                        +f"\nStock skin ML {'ON' if self.model.get_weight() else 'OFF'}: pose only; activations shown as telemetry"
                        +'\nArrows target/effort | +/- load | Z release X full C coactivate'
                        +'\nSpace pause | RMB orbit Wheel zoom R reset | M ML on/off | Esc exit')
                    unreal.SystemLibrary.print_string(self.world,text,True,False,unreal.LinearColor(.8,1.,.9,1.),1.5,
                        unreal.Name('FullSampleStatus'))
                self.save()
            return True
        except Exception:
            self.report.update(ok=False,error=traceback.format_exc())
            unreal.log_error(self.report['error'])
            self.bridge.close()
            self.save()
            return False


def start(output,testing=False):
    global ACTIVE
    if ACTIVE is not None: ACTIVE.close()
    ACTIVE = Stand(output,testing)
    return {'started':True,'output':str(output),'activation_deformation':False}
