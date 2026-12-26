"""Capture real UE frames of held native boundaries without re-solving FEM."""

import json
import os
from pathlib import Path
import sys
import time
import traceback

import unreal

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
sys.path.insert(0,str(REPO/'integrations/unreal/scripts'))
sys.path.insert(0,str(REPO/'.cache/unreal/python311'))
import numpy as np
from emil_process_camera import OrbitCamera

OUTPUT=Path(os.environ['MYO_RIG_OUTPUT'])
SOURCE=Path(os.environ['MYO_RIG_NATIVE_REVIEW'])
MANIFEST=json.loads(Path(os.environ['MYO_RIG_MANIFEST']).read_text(encoding='utf-8'))
NATIVE=json.loads((SOURCE/'native-solve.json').read_text(encoding='utf-8'))
START=time.perf_counter()
ACTIVE=None


class Review:
    def __init__(self,world):
        self.world=world
        self.arm=unreal.GameplayStatics.get_all_actors_with_tag(world,unreal.Name('MyoRigArm'))[0]
        self.bones=self.arm.get_components_by_class(unreal.SkeletalMeshComponent)[0]
        self.clip=unreal.load_asset(MANIFEST['animation'])
        self.bones.override_animation_data(self.clip,False,False,0.,1.)
        self.bones.get_anim_instance().set_animation_asset(self.clip,False,1.)
        camera=unreal.GameplayStatics.get_all_actors_with_tag(world,unreal.Name('MyoRigCamera'))[0]
        self.camera=OrbitCamera(camera,unreal.GameplayStatics.get_player_controller(world,0),MANIFEST['reference'])
        self.whole_center=self.camera.center
        points={r['name']:unreal.Vector(*r['global_position_cm']) for r in MANIFEST['reference']}
        self.elbow_center=points['ulna_r']+self.camera.up*6.
        self.surface=self.arm.call_method('AddComponentByClass',(unreal.ProceduralMeshComponent,False,unreal.Transform(),False))
        self.surface.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        material=unreal.load_asset('/Game/MyoArmRigProcess/Muscles/M_NativeReview')
        if material is None:raise RuntimeError('Prepare the native review material first')
        self.surface.set_material(0,material)
        self.highlight=json.loads(os.environ.get('MYO_RIG_REVIEW_HIGHLIGHT','null'))
        self.isolate=json.loads(os.environ.get('MYO_RIG_REVIEW_ISOLATE','null'))
        self.face_highlight=None
        self.face_isolate=None
        if self.highlight is not None or self.isolate is not None:
            from scripts.analyze_emil_inversions import NativeCollection
            native=NativeCollection(NATIVE['native_source']['path'])
            faces=native.read('Faces','Indices',2,3,'<i4')
            counts=[g['VertexCount'] for g in NATIVE['scene']['active']['native_audit']['geometries']]
            selected=self.highlight if self.highlight is not None else self.isolate
            if not 0<=selected<len(counts):raise RuntimeError('Invalid native review geometry')
            group=np.searchsorted(np.cumsum(counts),faces[:,0],side='right')
            if self.highlight is not None:
                self.face_highlight=group==self.highlight
                self.highlight_parent=unreal.load_asset(MANIFEST['physics_materials_root']+'/M_Activation')
                self.highlight_material=None
            else:self.face_isolate=group==self.isolate
        self.lights=unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DirectionalLight)
        self.rows=list(NATIVE['states'])
        self.boundaries=[SOURCE/f'state-{i:03d}-boundary.npy' for i in range(len(self.rows))]
        # A failed held-pose solve is useful evidence too, clearly distinguished
        # from an accepted equilibrium. Ramps have no exact final held pose.
        failed=NATIVE.get('failed_boundary')
        if failed and (SOURCE/'failed-boundary.npy').exists():
            self.boundaries.append(SOURCE/'failed-boundary.npy')
            self.rows.append({'actual_angle_deg':failed['angle_deg'],
                'actual_curves':failed['actual_curves'],'diagnostic_unconverged':True})
        elif not NATIVE.get('ok') and NATIVE.get('phase')=='solve' and (SOURCE/'native-particles.npz').exists():
            data=np.load(SOURCE/'native-particles.npz')
            raw=data['positions'][-1][data['faces'].ravel()]
            if np.isfinite(raw).all() and abs(raw).max()<1000:
                final=OUTPUT/'unconverged-boundary.npy';np.save(final,raw)
                self.boundaries.append(final)
                progress=NATIVE['progress']
                self.rows.append({'actual_angle_deg':progress['angle_deg'],
                    'actual_curves':progress['actual_curves'],'diagnostic_unconverged':True})
        elif not NATIVE.get('ok') and (SOURCE/'native-final-diagnostic-whole.json').exists():
            final_info=json.loads((SOURCE/'native-final-diagnostic-whole.json').read_text(encoding='utf-8'))
            if (final_info['native_source']!=NATIVE['native_source'] or final_info['snapshot_kind']!='last_raw_held_snapshot' or
                final_info['hard_anchor_error_cm']>.0005 or final_info['sample'] is None):
                raise RuntimeError('Early diagnostic lacks a verified source/pose/sample')
            with np.load(SOURCE/'native-particles.npz') as data:
                raw=data['positions'][final_info['sample']][data['faces'].ravel()]
            final=OUTPUT/'unconverged-boundary.npy';np.save(final,raw)
            self.boundaries.append(final)
            self.rows.append({'actual_angle_deg':final_info['angle_deg'],'actual_curves':final_info['activations'],
                'diagnostic_unconverged':True,'angle_source':final_info['angle_source']})
        if not self.rows:raise RuntimeError('No finite held native boundary to review')
        selected=json.loads(os.environ.get('MYO_RIG_REVIEW_STATES','null'))
        selected=list(range(len(self.rows))) if selected is None else selected
        if not selected or len(set(selected))!=len(selected) or any(not 0<=i<len(self.rows) for i in selected):
            raise RuntimeError('Invalid native review snapshot indices: '+str(selected))
        self.plan=[(i,yaw,view) for i in selected for yaw in (0.,180.) for view in ('whole','elbow')]
        self.phase=-1;self.changed=0.;self.captured=False;self.waiting_path=None
        self.report={'ok':False,'source':str(SOURCE),'native_solve_ok':NATIVE['ok'],'geometry_accepted':False,
            'display':'Exact native solver boundary; no embedding, FEM, interpolation, ML or MuJoCo motion during capture',
            'highlight_geometry':self.highlight,'highlight_means':'Geometry identity only, independent of activation',
            'isolated_geometry':self.isolate,
            'captures':[]}

    def save(self):
        (OUTPUT/'native-review.json').write_text(json.dumps(self.report,indent=2),encoding='utf-8')

    def tick(self,delta):
        now=time.perf_counter()
        if self.waiting_path is not None and not self.waiting_path.exists() and now-self.changed>20.:
            raise RuntimeError('UE did not write the requested real screenshot: '+str(self.waiting_path))
        if self.phase<0 or self.captured and self.waiting_path.exists() and now-self.changed>self.capture_delay+.7:
            self.phase+=1
            if self.phase==len(self.plan):
                self.report.update(ok=True,finished=True);self.save()
                unreal.SystemLibrary.execute_console_command(self.world,'quit');return False
            state,yaw,view=self.plan[self.phase]
            row=self.rows[state]
            raw=np.load(self.boundaries[state])
            # Weld only exact repeated face corners, with no position changes.
            points,inverse=np.unique(raw,axis=0,return_inverse=True)
            vertices=[unreal.Vector(*p) for p in points.tolist()]
            triangles=inverse.tolist()
            if self.face_isolate is not None:triangles=inverse.reshape(-1,3)[self.face_isolate].ravel().tolist()
            normals,tangents=unreal.ProceduralMeshLibrary.calculate_tangents_for_mesh(vertices,triangles,[])
            self.surface.clear_all_mesh_sections()
            if self.face_highlight is None:
                self.surface.create_mesh_section_linear_color(0,vertices,triangles,normals,[],[],[],[],[],tangents,False,False)
            else:
                indices=inverse.reshape(-1,3)
                for section,mask in ((0,~self.face_highlight),(1,self.face_highlight)):
                    self.surface.create_mesh_section_linear_color(section,vertices,indices[mask].ravel().tolist(),normals,[],[],[],[],[],tangents,False,False)
                if self.highlight_material is None:
                    self.highlight_material=self.surface.create_dynamic_material_instance(1,self.highlight_parent)
                    if self.highlight_material is None:raise RuntimeError('Cannot create native geometry highlight material')
                    self.highlight_material.set_vector_parameter_value('ActivationColor',unreal.LinearColor(.05,.65,.85,1.))
                self.surface.set_material(1,self.highlight_material)
            q=row['actual_angle_deg']
            self.bones.get_anim_instance().set_position(q/50.,False)
            self.bones.override_animation_data(self.clip,False,False,q/50.,1.)
            self.camera.yaw=yaw
            self.camera.center=self.whole_center if view=='whole' else self.elbow_center
            self.camera.distance=245. if view=='whole' else 110.
            if self.face_isolate is not None:
                focus=raw.reshape(-1,3,3)[self.face_isolate].reshape(-1,3)
                low,high=focus.min(0),focus.max(0)
                self.camera.center=unreal.Vector(*((low+high)*.5).tolist())
                radius=float(np.linalg.norm(high-low)*.5)
                self.camera.distance=max(45.,5.*radius) if view=='whole' else max(30.,3.8*radius)
            self.camera.update(0.,lambda name:False,lambda name:False)
            eye=self.camera.camera.get_actor_location()
            for index,light in enumerate(self.lights):
                position=eye if index==0 else self.camera.center-(eye-self.camera.center)*.5+self.camera.up*80.
                light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(position,self.camera.center),False)
            status='UNCONVERGED DIAGNOSTIC' if row.get('diagnostic_unconverged') else 'HELD EQUILIBRIUM'
            activation_text='unavailable' if row['actual_curves'] is None else str(row['actual_curves'])
            text=f'NATIVE FLESH / {status} / state {state} | elbow {q:.1f} | activations '+activation_text
            unreal.SystemLibrary.print_string(self.world,text,True,False,unreal.LinearColor(1,1,1,1),2.,unreal.Name('NativeReview'))
            self.changed=now;self.captured=False;self.waiting_path=None
            self.capture_delay=5. if self.phase==0 else 1.3
        if now-self.changed>self.capture_delay and not self.captured:
            state,yaw,view=self.plan[self.phase]
            suffix='' if view=='whole' else '-elbow'
            path=OUTPUT/f'state-{state:03d}-yaw-{int(yaw):03d}{suffix}.png'
            unreal.SystemLibrary.execute_console_command(self.world,'HighResShot 1 filename='+path.as_posix())
            self.report['captures'].append({'path':str(path),'native_state':state,'yaw':yaw,'view':view,
                'diagnostic_unconverged':self.rows[state].get('diagnostic_unconverged',False)})
            self.captured=True;self.waiting_path=path;self.save()
        return True


def tick(delta):
    global ACTIVE
    try:
        if time.perf_counter()-START<2.:return True
        if ACTIVE is None:
            name=MANIFEST['level'].rsplit('/',1)[1]
            world=unreal.find_object(None,MANIFEST['level']+'.'+name)
            if world is None:return True
            ACTIVE=Review(world)
        return ACTIVE.tick(delta)
    except Exception:
        (OUTPUT/'process-error.json').write_text(json.dumps({'error':traceback.format_exc()}),encoding='utf-8')
        if ACTIVE is not None:unreal.SystemLibrary.execute_console_command(ACTIVE.world,'quit')
        return False


HANDLE=unreal.register_ticker_callback(tick,0.)
