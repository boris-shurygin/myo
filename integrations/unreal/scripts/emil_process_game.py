"""Interactive process stand: actual physics, stage-gated layers, keyboard camera."""

import json
import math
import os
from pathlib import Path
import sys
import subprocess
import time
import traceback
import unreal

sys.path.insert(0,str(Path(__file__).resolve().parent))
from emil_interactive_bridge import InteractiveBridge
from emil_tutorial_live_controls import Controls
from emil_process_camera import OrbitCamera
from emil_tutorial_physics import PhysicsOverlay
from emil_full_sample_live import elbow_angle

OUTPUT=Path(os.environ['MYO_RIG_OUTPUT'])
MANIFEST=json.loads(Path(os.environ['MYO_RIG_MANIFEST']).read_text(encoding='utf-8'))
TESTING=os.environ.get('MYO_RIG_TESTING')=='1'
ACTIVE=None
STARTED=time.perf_counter()


class Stand:
    def __init__(self,world):
        self.world=world
        actors=unreal.GameplayStatics.get_all_actors_with_tag(world,unreal.Name('MyoRigArm'))
        if len(actors)!=1:raise RuntimeError('Expected one process arm actor')
        self.actor=actors[0]
        self.mesh=self.actor.get_components_by_class(unreal.SkeletalMeshComponent)[0]
        if os.environ.get('MYO_RIG_SOURCE_BONE_PROBE')=='1':
            self.mesh.set_skeletal_mesh_asset(unreal.load_asset('/Game/Characters/Emil/Models/MusculoSkeletalSystem/skm_emil_skeleton'))
        if self.mesh.get_num_bones()!=len(MANIFEST['reference']):raise RuntimeError('Source reference skeleton changed')
        self.mesh.override_animation_data(unreal.load_asset(MANIFEST['animation']),False,False,1.5,1.)
        self.instance=self.mesh.get_anim_instance()
        self.instance.set_animation_asset(unreal.load_asset(MANIFEST['animation']),False,1.)
        self.instance.set_position(1.5,False)
        self.controller=unreal.GameplayStatics.get_player_controller(world,0)
        camera=unreal.GameplayStatics.get_all_actors_with_tag(world,unreal.Name('MyoRigCamera'))[0]
        self.camera=OrbitCamera(camera,self.controller,MANIFEST['reference'])
        self.materials=[self.mesh.get_material(i) for i in range(self.mesh.get_num_materials())]
        unreal.load_module('ProceduralMeshComponent')
        self.physics=PhysicsOverlay(world,self.actor,MANIFEST,OUTPUT,root=MANIFEST['physics_materials_root'],
            activation_colors=True,show_contacts=False,show_mass_centers=False,render_paths=True,show_payload=False,render_axes=True)
        self.lights=unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DirectionalLight)
        self.keys={}
        self.bridge=InteractiveBridge(Path(__file__).resolve().parents[3],OUTPUT,record=TESTING)
        from emil_performance import FrameMeter
        self.meter=FrameMeter(OUTPUT)
        self.controls=self.state=self.expected=None
        self.mode=1
        self.notice=''
        self.test_started=None
        self.test_phase=-1
        self.captured=set()
        self.last_save=0.
        self.keyboard_check_started=False
        self.report={'ok':False,'ready':False,'stage':MANIFEST['stage'],'layers':MANIFEST['layers'],
            'physics_feedback':False,'testing':TESTING,'captures':[],'packets':0,'max_angle_error_deg':0.,
            'camera_input':'scripted keyboard fixture' if TESTING else 'keyboard and optional mouse'}

    def key(self,name):
        if name not in self.keys:
            key=unreal.Key();key.set_editor_property('KeyName',name);self.keys[name]=key
        return self.keys[name]

    def down(self,name):
        if TESTING and self.test_phase==1 and name in ('A','W','Q'):
            return self.phase_elapsed<(.2 if name=='Q' else .7)
        return self.controller.is_input_key_down(self.key(name))

    def pressed(self,name):return self.controller.was_input_key_just_pressed(self.key(name))

    def mode_select(self,index):
        role={1:'muscles',2:'fat',3:'skin',4:'physics'}[index]
        if index in (2,3) and not MANIFEST['layers'][role]:
            self.notice=role.upper()+' stage is not built yet'
            return
        self.mode=index
        self.physics.set_visible(index==4)
        for i,material in enumerate(self.materials):self.mesh.set_material(i,self.physics.materials['Ghost'] if index==4 else material)

    def save(self):
        temporary=OUTPUT/'process.tmp'
        temporary.write_text(json.dumps(self.report,indent=2,allow_nan=False),encoding='utf-8')
        for attempt in range(6):
            try:
                temporary.replace(OUTPUT/'process-demo.json');return
            except PermissionError:
                if attempt==5:raise
                time.sleep(.02*(attempt+1))

    def close(self):
        self.bridge.close()
        self.physics.close()
        self.report['closed']=True
        self.save()

    def test_update(self,now):
        if self.test_started is None:self.test_started=now
        elapsed=now-self.test_started
        phase=int(elapsed/4.)
        self.phase_elapsed=elapsed-phase*4.
        targets=(75.,75.,120.,145.,145.,30.)
        if phase>=len(targets):
            self.report['test_complete']=True
            self.close()
            unreal.SystemLibrary.execute_console_command(self.world,'quit')
            return False
        if phase!=self.test_phase:
            self.test_phase=phase
            self.mode_select(4 if phase in (1,4) else 1)
            self.notice=''
            if phase==2:
                self.camera.distance,self.camera.yaw,self.camera.pitch=self.camera.reset
            if phase==5:
                self.mode_select(2)
                self.mode_select(3)
        self.controls.target=math.radians(targets[phase])
        self.controls.coactivation=.16 if phase==1 else 0.
        if self.phase_elapsed>2.8 and phase not in self.captured and self.state:
            path=OUTPUT/f'stage1-{phase}-mode{self.mode}.png'
            unreal.SystemLibrary.execute_console_command(self.world,'HighResShot 1 filename='+path.as_posix())
            project=Path(__file__).resolve().parents[3]
            subprocess.Popen([str(project/'.venv/Scripts/python.exe'),str(project/'scripts/capture_emil_process_window.py'),
                '--pid',str(os.getpid()),'--output',str(OUTPUT/f'stage1-{phase}-window.png')],
                creationflags=subprocess.CREATE_NO_WINDOW)
            self.report['captures'].append({'path':str(path),'phase':phase,'mode':self.mode,
                'physical_angle_deg':math.degrees(self.state['packet']['joints'][0]['angle_rad']),
                'sequence':self.state['packet']['sequence'],'camera':self.report.get('camera')})
            self.captured.add(phase)
        return True

    def tick(self,delta):
        now=time.perf_counter()
        self.meter.observe(now)
        if self.pressed('Escape'):
            self.close();unreal.SystemLibrary.execute_console_command(self.world,'quit');return False
        if self.controls:
            self.controls.update(delta,self.down,self.pressed)
            if TESTING and not self.test_update(now):return False
        for key,index in (('One',1),('Two',2),('Three',3),('Four',4)):
            if self.pressed(key):self.mode_select(index)
        self.report['camera']=self.camera.update(delta,self.down,self.pressed)
        eye=self.camera.camera.get_actor_location()
        for index,light in enumerate(self.lights):
            position=eye if index==0 else self.camera.center-(eye-self.camera.center)*.5+self.camera.up*80.
            light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(position,self.camera.center),False)
        value=self.bridge.take()
        if value is not None:
            if self.expected is not None:
                actual=elbow_angle(self.mesh)
                error=abs(actual-self.expected)
                self.report.update(last_pose={'requested_deg':self.expected,'actual_deg':actual,'error_deg':error},
                    max_angle_error_deg=max(self.report['max_angle_error_deg'],error))
            self.state=value
            packet=value['packet']
            q=math.degrees(packet['joints'][0]['angle_rad'])
            if not 0.<=q<=160.01:raise RuntimeError('Physical angle outside source clip; no clamp applied')
            self.instance.set_position(q/50.,False)
            self.expected=q
            if self.controls is None:
                self.controls=Controls(packet,command_limits_rad=(math.radians(15),math.radians(160)))
            self.report.update(ok=True,ready=True,packet=packet,packets=self.report['packets']+1)
        if self.state:
            self.physics.apply(self.state)
            if self.mode==4:
                center=unreal.Vector(*self.physics.report['elbow_position_cm'])
                unreal.SystemLibrary.draw_debug_sphere(self.world,center,.6,12,unreal.LinearColor(1,1,0,1),0.,.5)
            self.report['physics']=self.physics.report
        if self.controls:self.bridge.request(**self.controls.request(),realtime=True)
        if now-self.last_save>1.:
            self.last_save=now
            self.report.update(performance=self.meter.summary(),mode=self.mode,notice=self.notice,
                physical_request=self.controls.request() if self.controls else None)
            if self.state:
                acts=' | '.join(f"{row['name']} {row['activation']:.2f}" for row in self.state['packet']['muscles'])
                status=(self.meter.text()+f"\nRIG PROCESS / SKELETON | mode {self.mode} | elbow {self.expected:.1f} deg"
                    +f" / target {math.degrees(self.controls.target):.1f} | load {self.controls.payload_mass_kg:.1f} kg"
                    +'\n'+acts+'\n1 Bones (muscles pending) | 2 Fat pending | 3 Skin pending | 4 MuJoCo'
                    +'\nWASD orbit | Q/E zoom | R reset | RMB/Wheel optional'
                    +'\nArrows target/effort | +/- load | C coactivate Z release X full | Space pause Esc exit')
                if self.mode==4:
                    status+='\nCyan: MuJoCo | ghost: Emil | axes: cyan/gold | paths: blue relaxed to red active'
                    status+='\nRigid1:1 elbow registration; different anatomical subjects'
                if self.notice:status+='\n'+self.notice
                unreal.SystemLibrary.print_string(self.world,status,True,False,unreal.LinearColor(.8,1,.9,1),1.5,unreal.Name('RigProcessStatus'))
            self.save()
            if self.report['ready'] and os.environ.get('MYO_RIG_KEYBOARD_TEST')=='1' and not self.keyboard_check_started:
                self.keyboard_check_started=True
                project=Path(__file__).resolve().parents[3]
                subprocess.Popen([str(project/'.venv/Scripts/python.exe'),str(project/'scripts/check_emil_process_controls.py'),
                    '--pid',str(os.getpid()),'--directory',str(OUTPUT)],creationflags=subprocess.CREATE_NO_WINDOW)
        return True


def tick(delta):
    global ACTIVE
    try:
        if ACTIVE is None:
            if time.perf_counter()-STARTED<2.:return True
            name=MANIFEST['level'].rsplit('/',1)[1]
            world=unreal.find_object(None,MANIFEST['level']+'.'+name)
            if world is None:
                if time.perf_counter()-STARTED>60:raise RuntimeError('No process game world')
                return True
            ACTIVE=Stand(world)
        return ACTIVE.tick(delta)
    except Exception:
        error=traceback.format_exc()
        (OUTPUT/'process-error.json').write_text(json.dumps({'ok':False,'error':error},indent=2),encoding='utf-8')
        unreal.log_error(error)
        if ACTIVE is not None:
            ACTIVE.bridge.close()
            unreal.SystemLibrary.execute_console_command(ACTIVE.world,'quit')
        else:
            name=MANIFEST['level'].rsplit('/',1)[1]
            context=unreal.find_object(None,MANIFEST['level']+'.'+name)
            if context is not None:unreal.SystemLibrary.execute_console_command(context,'quit')
        return False


HANDLE=unreal.register_ticker_callback(tick,0.)
