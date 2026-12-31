"""Independent procedural-surface viewer for live external Warp particles."""

import array
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import unreal

ROOT = Path(os.environ['MYO_RLM_ROOT'])
OUTPUT = Path(os.environ['MYO_RLM_OUTPUT'])
sys.path.insert(0, str(ROOT / 'scripts'))
from rlmuscle_stream import StateStream, atomic_json, read_json

LEVEL = '/Game/RLMuscle/L_Viewer'


def prepare():
    unreal.load_module('ProceduralMeshComponent')
    for role, rgb in (('Muscle', (.33, .045, .032)), ('Biceps', (.48, .065, .045)), ('Bone', (.7, .65, .5)),
                      ('Ghost',(.35,.25,.22)),('PhysicsBone',(.08,.4,.85))):
        path = '/Game/RLMuscle/M_' + role
        if unreal.load_asset(path):
            continue
        material = unreal.AssetToolsHelpers.get_asset_tools().create_asset('M_'+role,
            '/Game/RLMuscle', unreal.Material, unreal.MaterialFactoryNew())
        material.set_editor_property('two_sided', True)
        if role=='Ghost':material.set_editor_property('blend_mode',unreal.BlendMode.BLEND_TRANSLUCENT)
        edit = unreal.MaterialEditingLibrary
        color = edit.create_material_expression(material, unreal.MaterialExpressionConstant3Vector)
        color.set_editor_property('constant', unreal.LinearColor(*rgb, 1.))
        edit.connect_material_property(color, '', unreal.MaterialProperty.MP_BASE_COLOR)
        if role=='Ghost':
            opacity=edit.create_material_expression(material,unreal.MaterialExpressionConstant)
            opacity.set_editor_property('r',.16)
            edit.connect_material_property(opacity,'',unreal.MaterialProperty.MP_OPACITY)
        rough = edit.create_material_expression(material, unreal.MaterialExpressionConstant)
        rough.set_editor_property('r', .53)
        edit.connect_material_property(rough, '', unreal.MaterialProperty.MP_ROUGHNESS)
        edit.recompile_material(material)
        unreal.EditorAssetLibrary.save_loaded_asset(material, only_if_is_dirty=False)
    if not unreal.load_asset('/Game/RLMuscle/M_BackgroundLight'):
        material=unreal.AssetToolsHelpers.get_asset_tools().create_asset('M_BackgroundLight',
            '/Game/RLMuscle',unreal.Material,unreal.MaterialFactoryNew())
        material.set_editor_property('two_sided',True)
        material.set_editor_property('shading_model',unreal.MaterialShadingModel.MSM_UNLIT)
        color=unreal.MaterialEditingLibrary.create_material_expression(material,unreal.MaterialExpressionConstant3Vector)
        color.set_editor_property('constant',unreal.LinearColor(.68,.72,.77,1.))
        unreal.MaterialEditingLibrary.connect_material_property(color,'',unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        unreal.MaterialEditingLibrary.recompile_material(material)
        unreal.EditorAssetLibrary.save_loaded_asset(material,only_if_is_dirty=False)
    material=unreal.load_asset('/Game/RLMuscle/M_BicepsMask')
    if material is None:
        material=unreal.AssetToolsHelpers.get_asset_tools().create_asset('M_BicepsMask',
            '/Game/RLMuscle',unreal.Material,unreal.MaterialFactoryNew())
        material.set_editor_property('two_sided',True)
        rough=unreal.MaterialEditingLibrary.create_material_expression(material,unreal.MaterialExpressionConstant)
        rough.set_editor_property('r',.53)
        unreal.MaterialEditingLibrary.connect_material_property(rough,'',unreal.MaterialProperty.MP_ROUGHNESS)
    vertex=unreal.MaterialEditingLibrary.get_material_property_input_node(material,unreal.MaterialProperty.MP_BASE_COLOR)
    previous_vertex_color_connected=isinstance(vertex,unreal.MaterialExpressionVertexColor)
    if not previous_vertex_color_connected:
        vertex=unreal.MaterialEditingLibrary.create_material_expression(material,unreal.MaterialExpressionVertexColor)
    if not unreal.MaterialEditingLibrary.connect_material_property(vertex,'',unreal.MaterialProperty.MP_BASE_COLOR):
        raise RuntimeError('Cannot connect biceps vertex colors')
    unreal.MaterialEditingLibrary.recompile_material(material)
    unreal.EditorAssetLibrary.save_loaded_asset(material,only_if_is_dirty=False)
    unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = actors.spawn_actor_from_class(unreal.Actor, unreal.Vector())
    actor.tags = [unreal.Name('RLMuscleSurface')]
    camera = actors.spawn_actor_from_class(unreal.CameraActor, unreal.Vector(150, 0, 0))
    camera.tags = [unreal.Name('RLMuscleCamera')]
    camera.camera_component.set_field_of_view(42.)
    settings = unreal.PostProcessSettings()
    for key, value in dict(override_auto_exposure_method=True, auto_exposure_method=unreal.AutoExposureMethod.AEM_MANUAL,
        override_auto_exposure_apply_physical_camera_exposure=True, auto_exposure_apply_physical_camera_exposure=False,
        override_auto_exposure_bias=True, auto_exposure_bias=0.).items():
        settings.set_editor_property(key, value)
    camera.camera_component.set_editor_property('post_process_settings', settings)
    camera.camera_component.set_editor_property('post_process_blend_weight', 1.)
    for offset, intensity, priority in ((unreal.Vector(150, -100, 120), 7., 1),
                                         (unreal.Vector(-130, 100, 40), 3., 0)):
        light = actors.spawn_actor_from_class(unreal.DirectionalLight, offset)
        light.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        light.light_component.set_intensity(intensity)
        light.light_component.set_forward_shading_priority(priority)
        light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(offset, unreal.Vector()), False)
    background=actors.spawn_actor_from_class(unreal.StaticMeshActor,unreal.Vector())
    background.tags=[unreal.Name('RLMuscleBackground')]
    background.static_mesh_component.set_static_mesh(unreal.load_asset('/Engine/BasicShapes/Sphere.Sphere'))
    background.static_mesh_component.set_material(0,unreal.load_asset('/Game/RLMuscle/M_BackgroundLight'))
    background.static_mesh_component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    background.static_mesh_component.set_editor_property('cast_shadow',False)
    background.set_actor_scale3d(unreal.Vector(200,200,200))
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, LEVEL):
        raise RuntimeError('Cannot save independent viewer level')
    atomic_json(OUTPUT / 'prepared.json', dict(ok=True, level=LEVEL,
        biceps_mask_connected=True,previous_vertex_color_connected=previous_vertex_color_connected))


class Stand:
    def __init__(self, world):
        unreal.load_module('ProceduralMeshComponent')
        self.world = world
        self.scene = json.loads((OUTPUT / 'scene.json').read_text())
        background=unreal.GameplayStatics.get_all_actors_with_tag(world,'RLMuscleBackground')
        light=self.scene.get('solver_options',{}).get('background','dark')=='light'
        if light and not background:raise RuntimeError('Prepare light background level first')
        self.background=background[0] if background else None
        if self.background:self.background.set_actor_hidden_in_game(not light)
        self.physical=bool(self.scene.get('solver_options',{}).get('mujoco'))
        self.physics=None;self.mode=1
        self.material_mode=None
        self.actor = unreal.GameplayStatics.get_all_actors_with_tag(world, 'RLMuscleSurface')[0]
        self.camera = unreal.GameplayStatics.get_all_actors_with_tag(world, 'RLMuscleCamera')[0]
        self.controller = unreal.GameplayStatics.get_player_controller(world, 0)
        self.controller.set_view_target_with_blend(self.camera)
        pawn = unreal.GameplayStatics.get_player_pawn(world, 0)
        if pawn:
            pawn.set_actor_hidden_in_game(True)
            pawn.set_actor_enable_collision(False)
            pawn.set_actor_tick_enabled(False)
        self.keys = {}
        for name in ('A','D','W','S','Q','E','R','Z','X','SpaceBar','Escape','One','Two','Three','Four',
                     'LeftBracket','RightBracket','B','T','I','P','Up','Down','Left','Right','C','Add','Subtract','Equals','Hyphen','H'):
            key = unreal.Key(); key.set_editor_property('KeyName', name); self.keys[name] = key
        self.meshes = []
        self.last = None
        self.sequence = 0
        self.activation = 0.
        self.paused = False
        self.motion_paused = False
        self.schedule = {}
        self.only_biceps = False
        self.command_sequence = 0
        self.bone_frame = 1
        self.animate = False
        self.isometric=False
        config=self.scene.get('physics_model',{})
        self.target_deg=math.degrees(config.get('rest_flexion_rad',0)+.35*config.get('qmax_rad',0))
        self.effort=1.;self.coactivation=0.;self.payload_kg=0.
        self.command()
        self.stream = StateStream(OUTPUT / 'state.bin', self.scene.get('stream_vertices',len(self.scene['vertices'])))
        points = [unreal.Vector(*p) for p in self.scene['vertices']]
        for section in self.scene['sections']:
            p = points[section['offset']:section['offset']+section['count']]
            self.meshes.append(self.mesh(p, section['triangles'],section.get('material_role',
                                         'Biceps' if section['biceps'] else 'Muscle'),section.get('vertex_colors')))
        self.pin_markers=None
        if self.scene.get('pin_markers'):
            markers=self.scene['pin_markers']
            self.pin_markers=self.mesh([unreal.Vector(*p) for p in markers['vertices']],markers['triangles'],'PhysicsBone')
        self.bones = self.mesh([unreal.Vector(*p) for p in self.scene['bones']['vertices']],
                              self.scene['bones']['triangles'], 'Bone')
        self.physical_bone_meshes=[]
        if self.scene.get('physical_bones'):
            for group in self.scene['physical_bones']['groups']:
                mesh=self.mesh([unreal.Vector(*p) for p in group['vertices']],group['triangles'],'PhysicsBone')
                mesh.set_visibility(False);self.physical_bone_meshes.append(mesh)
        self.physical_bone_readback_error_cm=None
        self.material_readback={section['name']:mesh.get_material(0).get_path_name()
            for mesh,section in zip(self.meshes,self.scene['sections'])}
        self.initial_yaw = math.atan2(self.scene['front'][1], self.scene['front'][0])
        self.initial_pitch=self.scene.get('camera_pitch',.06)
        if self.physical:
            axis=list(self.scene['physics_model']['axis'])
            if self.scene.get('camera_prefer_biceps_front') and sum(
                axis[i]*self.scene['front'][j] for j,i in enumerate((0,2,1)))<0:
                axis=[-v for v in axis]
            self.initial_yaw=math.atan2(axis[2],axis[0])
            self.initial_pitch=math.asin(axis[1])
        framing = self.scene['vertices']+self.scene['bones']['vertices']
        extent = max(max(p[i] for p in framing)-min(p[i] for p in framing) for i in range(3))
        self.initial_distance = extent * 2.8
        self.yaw, self.pitch, self.distance = self.initial_yaw, self.initial_pitch, self.initial_distance
        self.start = time.monotonic()
        self.last_save = 0.
        self.average_dt = 1/60
        self.updates = 0
        self.max_deformation_cm = 0.
        self.update_ms = 0.
        self.solver_hz = 0.
        self.update_stages = {}
        self.readback_max_error_cm = None
        self.bone_readback_max_error_cm = None
        self.bone_validated_frames = set()
        self.focus = unreal.Vector()
        self.notice = ''
        self.camera_moves = 0
        atomic_json(OUTPUT / 'viewer-ready.json', dict(ok=True, pid=os.getpid()))

    def mesh(self, points, indices, role,colors=None):
        component = self.actor.call_method('AddComponentByClass',
            (unreal.ProceduralMeshComponent, False, unreal.Transform(), False))
        normals, tangents = unreal.ProceduralMeshLibrary.calculate_tangents_for_mesh(points, indices, [])
        colors=[unreal.LinearColor(*c) for c in colors] if colors else []
        component.create_mesh_section_linear_color(0, points, indices, normals, [], [], [], [], colors, tangents, False, False)
        component.set_material(0, unreal.load_asset('/Game/RLMuscle/M_'+role))
        component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        return component

    def command(self, stop=False):
        self.command_sequence += 1
        atomic_json(OUTPUT / 'command.json', dict(sequence=self.command_sequence, activation=self.activation,
            paused=self.paused, motion_paused=self.motion_paused, stop=stop,bone_frame=self.bone_frame,animate=self.animate,
            target_deg=self.target_deg,effort=self.effort,coactivation=self.coactivation,payload_kg=self.payload_kg,
            isometric=self.isometric))

    def down(self, name):
        return self.controller.is_input_key_down(self.keys[name])

    def pressed(self, name):
        return self.controller.was_input_key_just_pressed(self.keys[name])

    def tick(self, dt):
        if (OUTPUT / 'STOP').exists() or self.pressed('Escape'):
            self.command(True)
            self.stream.close()
            unreal.SystemLibrary.execute_console_command(self.world, 'quit')
            return False
        changed = False
        if self.pressed('Z'):
            self.activation=0.;self.effort=0.;changed=True
        if self.pressed('X'):
            self.activation=1.;self.effort=1.;changed=True
        activation_step=.5 if self.scene.get('replay') else .1
        if self.pressed('LeftBracket'): self.activation = max(0., self.activation-activation_step); changed = True
        if self.pressed('RightBracket'): self.activation = min(1., self.activation+activation_step); changed = True
        if self.pressed('SpaceBar'):
            if self.scene.get('replay'):self.paused=not self.paused
            else:self.motion_paused=not self.motion_paused
            changed=True
        if self.pressed('P'):self.paused=not self.paused;changed=True
        if self.physical:
            if self.pressed('I'):
                self.isometric=not self.isometric;self.animate=False;self.activation=0.;changed=True
            config=self.scene['physics_model']
            lo=math.degrees(config['rest_flexion_rad']+config.get('qmin_rad',0))
            hi=math.degrees(config['rest_flexion_rad']+config['qmax_rad'])
            if self.pressed('Up'):self.target_deg=min(hi,self.target_deg+5);self.animate=False;changed=True
            if self.pressed('Down'):self.target_deg=max(lo,self.target_deg-5);self.animate=False;changed=True
            if self.pressed('Left'):self.effort=max(0,self.effort-.1);changed=True
            if self.pressed('Right'):self.effort=min(1,self.effort+.1);changed=True
            if self.pressed('C'):self.coactivation=0. if self.coactivation else .3;changed=True
            if self.pressed('Add') or self.pressed('Equals'):self.payload_kg=min(5,self.payload_kg+.25);changed=True
            if self.pressed('Subtract') or self.pressed('Hyphen'):self.payload_kg=max(0,self.payload_kg-.25);changed=True
            if self.pressed('T'):self.animate=not self.animate;changed=True
        elif self.scene.get('moving_bones'):
            if self.pressed('T'): self.animate = not self.animate; changed = True
            if self.pressed('Up'): self.bone_frame = min(200,self.bone_frame+10); self.animate=False; changed=True
            if self.pressed('Down'): self.bone_frame = max(1,self.bone_frame-10); self.animate=False; changed=True
        control = OUTPUT / 'test-control.json'
        if control.exists():
            test = json.loads(control.read_text()); control.unlink()
            self.activation = float(test.get('activation', self.activation)); changed = True
            self.bone_frame = int(test.get('bone_frame',self.bone_frame))
            self.animate = test.get('animate',self.animate)
            self.yaw += float(test.get('yaw_delta', 0))
            self.distance*=float(test.get('distance_scale',1))
            self.only_biceps = test.get('only_biceps', self.only_biceps)
            for name in ('target_deg','effort','coactivation','payload_kg','mode','paused','motion_paused','isometric'):
                if name in test:setattr(self,name,test[name])
        if changed: self.command()
        if self.pressed('B'):
            self.only_biceps = not self.only_biceps
        if self.pressed('H') and self.pin_markers:
            self.pin_markers.set_visibility(not self.pin_markers.is_visible())
        for mesh, section in zip(self.meshes, self.scene['sections']):
            mesh.set_visibility(not self.only_biceps or section['biceps'])
        if self.pressed('One'): self.notice = '';self.mode=1
        if self.pressed('Four') and self.physical:self.mode=4;self.notice='MuJoCo physical bones + tendon paths; visual tissue transparent'
        if any(self.pressed(key) for key in ('Two','Three')) or (self.pressed('Four') and not self.physical):
            self.notice = 'Fat / skin / MuJoCo: not connected in this solver experiment'
        if self.physical:
            if self.material_mode!=self.mode:
                ghost=unreal.load_asset('/Game/RLMuscle/M_Ghost') if self.mode==4 else None
                if self.mode==4 and not ghost:raise RuntimeError('Prepare M_Ghost before using physical overlay')
                for mesh,section in zip(self.meshes,self.scene['sections']):
                    role=section.get('material_role','Biceps' if section['biceps'] else 'Muscle')
                    mesh.set_material(0,ghost or unreal.load_asset('/Game/RLMuscle/M_'+role))
                self.material_readback={section['name']:mesh.get_material(0).get_path_name()
                    for mesh,section in zip(self.meshes,self.scene['sections'])}
                if self.physical_bone_meshes:
                    for mesh in self.physical_bone_meshes:mesh.set_visibility(self.mode==4)
                    self.bones.set_material(0,ghost or unreal.load_asset('/Game/RLMuscle/M_Bone'))
                self.material_mode=self.mode
            if self.mode==4 and self.physics:
                center=self.scene['center_m']
                for path in self.physics['paths']:
                    a=path['activation'];color=unreal.LinearColor(a,1-a,.1,1.)
                    p=[unreal.Vector(*[(v[i]-center[j])*100 for j,i in enumerate((0,2,1))]) for v in path['points_m']]
                    for x,y in zip(p,p[1:]):unreal.SystemLibrary.draw_debug_line(self.world,x,y,color,0.,.3)
        elapsed = time.monotonic()-self.start
        self.average_dt += .05*(dt-self.average_dt)
        motion = float(self.down('D'))-float(self.down('A'))
        pitch = float(self.down('W'))-float(self.down('S'))
        zoom = float(self.down('E'))-float(self.down('Q'))
        self.yaw += motion*dt
        self.pitch = max(-1.3, min(1.3, self.pitch+pitch*dt*.8))
        self.distance = max(20., min(500., self.distance*math.exp(zoom*dt)))
        if motion or pitch or zoom: self.camera_moves += 1
        if self.pressed('R'):
            self.yaw, self.pitch, self.distance = self.initial_yaw, self.initial_pitch, self.initial_distance
        eye = self.focus+unreal.Vector(math.cos(self.yaw)*math.cos(self.pitch), math.sin(self.yaw)*math.cos(self.pitch), math.sin(self.pitch))*self.distance
        self.camera.set_actor_location_and_rotation(eye, unreal.MathLibrary.find_look_at_rotation(eye, self.focus), False, False)
        state = self.stream.read(self.sequence)
        physics_packet=None
        if state and self.physical:
            packet_path=OUTPUT/'physics-live.json'
            physics_packet=read_json(packet_path) if packet_path.exists() else None
            if physics_packet is None or physics_packet['tissue_step']!=state['step']:state=None
        if state:
            started = time.perf_counter()
            values = array.array('f'); values.frombytes(state.pop('payload'))
            bone_changed = self.scene.get('moving_bones') and (self.last is None or state['bone_frame']!=self.last['bone_frame'])
            vector_count = len(values) if bone_changed else len(self.scene['vertices'])*3
            positions = [unreal.Vector(*values[i:i+3]) for i in range(0, vector_count, 3)]
            converted = time.perf_counter()
            for mesh, section in zip(self.meshes, self.scene['sections']):
                p = positions[section['offset']:section['offset']+section['count']]
                normals, tangents = unreal.ProceduralMeshLibrary.calculate_tangents_for_mesh(p, section['triangles'], [])
                colors=[unreal.LinearColor(*c) for c in section.get('vertex_colors',[])]
                mesh.update_mesh_section_linear_color(0, p, normals, [], [], [], [], colors, tangents, False)
            if bone_changed:
                bone_start=len(self.scene['vertices']);bone_end=bone_start+len(self.scene['bones']['vertices'])
                bones = positions[bone_start:bone_end]
                normals,tangents=unreal.ProceduralMeshLibrary.calculate_tangents_for_mesh(bones,self.scene['bones']['triangles'],[])
                self.bones.update_mesh_section_linear_color(0,bones,normals,[],[],[],[],[],tangents,False)
                if self.physical_bone_meshes and physics_packet:
                    errors=[]
                    for group_index,(mesh,group) in enumerate(zip(self.physical_bone_meshes,self.scene['physical_bones']['groups'])):
                        if group['moving']:
                            transform=physics_packet['overlay_transform']
                            mesh.set_world_location_and_rotation(unreal.Vector(*transform['position_cm']),
                                unreal.Quat(*transform['quaternion_xyzw']).rotator(),False,False)
                        for k,index in enumerate(group['probe_local_indices']):
                            actual=unreal.MathLibrary.transform_location(mesh.get_world_transform(),unreal.Vector(*group['vertices'][index]))
                            errors.append(actual.distance(unreal.Vector(*physics_packet['physical_probes_cm'][group_index][k])))
                    self.physical_bone_readback_error_cm=max(errors)
                    if self.physical_bone_readback_error_cm>.001:raise RuntimeError('Physical bone rigid transform mismatch')
                axes = [values[bone_start*3+i:bone_end*3:3] for i in range(3)]
                if self.scene.get('solver_options',{}).get('source_motion',True):
                    self.focus = unreal.Vector(*[(min(a)+max(a))/2 for a in axes])
                if state['bone_frame'] in (1,2,11,20,40) and state['bone_frame'] not in self.bone_validated_frames:
                    native,triangles,_,_,_=unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(self.bones,0)
                    if list(triangles)!=self.scene['bones']['triangles']: raise RuntimeError('Bone topology changed')
                    self.bone_readback_max_error_cm=max(p.distance(q) for p,q in zip(native,bones))
                    if self.bone_readback_max_error_cm>.0001: raise RuntimeError('Native bone particles differ from stream')
                    self.bone_validated_frames.add(state['bone_frame'])
            uploaded = time.perf_counter()
            if self.updates == 0:
                errors = []
                for mesh, section in zip(self.meshes, self.scene['sections']):
                    native, triangles, _, _, _ = unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(mesh, 0)
                    expected = positions[section['offset']:section['offset']+section['count']]
                    if len(native) != len(expected) or list(triangles) != section['triangles']:
                        raise RuntimeError('Native procedural mesh topology mismatch')
                    errors.extend(p.distance(q) for p, q in zip(native, expected))
                self.readback_max_error_cm = max(errors)
                if self.readback_max_error_cm > .0001: raise RuntimeError('Native render particles differ from stream')
            self.max_deformation_cm = max(self.max_deformation_cm, math.sqrt(max(
                sum((values[i*3+j]-rest[j])**2 for j in range(3))
                for i, rest in enumerate(self.scene['vertices']))))
            if self.last:
                self.solver_hz = (state['step']-self.last['step'])/max(.0001,state['timestamp']-self.last['timestamp'])
            self.last = state; self.sequence = state['sequence']; self.updates += 1
            if physics_packet is not None:self.physics=physics_packet
            schedule_packet=physics_packet
            if schedule_packet is None and (OUTPUT/'solver-live.json').exists():
                candidate=read_json(OUTPUT/'solver-live.json')
                if candidate.get('step')==state['step']:schedule_packet=candidate
            if schedule_packet is not None:
                self.schedule={key:schedule_packet.get(key) for key in
                    ('motion_paused','physics_advanced','motion_updates','tissue_steps_at_pose')}
            self.update_ms = (time.perf_counter()-started)*1000
            self.update_stages = dict(convert_ms=(converted-started)*1000, mesh_ms=(uploaded-converted)*1000,
                                      audit_ms=(time.perf_counter()-uploaded)*1000)
        status = 'Initializing external CUDA solver...'
        if self.last:
            age = time.time()-self.last['timestamp']
            status = (f"Applied activation {self.last['activation']:.2f} | step {self.last['step']} | age {age:.2f}s\n"
                      f"Solver {self.solver_hz:.1f} states/s | {self.last['solve_ms']:.1f} ms/step | UE upload {self.update_ms:.1f}ms\n"
                      f"Tetrahedra: {self.last['inverted']} inverted | min J {self.last['min_j']:.4f}")
        text = (f"RLMuscle / Warp CUDA -> UE LIVE | UE {1/max(.001,self.average_dt):.1f} FPS\n"
                f"Biceps request {self.activation:.2f} | {'PAUSED' if self.paused else 'RUNNING'}\n"
                +status+"\nA/D orbit | W/S pitch | Q/E zoom | R reset\nZ relax | X full | [ / ] activation | Space hold motion | P pause all\n"
                "B isolate biceps | 1 muscles+bones | Esc exit\n"+self.notice)
        options = self.scene.get('solver_options',{})
        text += ('\nQUASISTATIC / iterative, equilibrium unverified' if options.get('quasistatic') else '\nDYNAMIC')
        text += f" | soft bone links {'on' if options.get('soft_bindings') else 'off'}"
        text += f" | muscle links {'on' if options.get('inter_muscle_links') else 'off'}"
        text += f" | contacts {options.get('contacts','none')} | MG {'HPBD sync' if options.get('multigrid') else 'off'} | experimental"
        if self.scene.get('moving_bones'):
            label='original animation' if options.get('source_motion',True) else 'elbow motion (shoulder/hand fixed)'
            requested_frame='AUTO' if self.animate else str(self.bone_frame)
            applied_frame=self.last.get('bone_frame',1) if self.last else 1
            text += f"\nT {label} | Up/Down select recorded frame"
            text += f"\nAnimation frame (1-200, not degrees): requested {requested_frame} | applied {applied_frame}"
        if self.physical:
            p=self.physics
            text=(f"MuJoCo -> RLMuscle -> UE | {1/max(.001,self.average_dt):.1f} FPS | {self.solver_hz:.1f} states/s\n"
                "A/D orbit | W/S pitch | Q/E zoom | R reset | Space hold motion | P pause all | Esc exit\n"
                "Up/Down angle | Left/Right effort | X full effort | Z release | C coactivate\n"
                "T curl targets | +/- payload | B isolate biceps | 1 muscles | 4 physical overlay\n")
            text+='I hold/release elbow for isometric biceps test | X/Z or [/] excitation\n'
            if p:
                physics_status='PAUSED' if self.paused else ('HELD' if self.motion_paused else 'RUNNING')
                text+=(f"Elbow {p['angle_deg']:.1f} deg | target {p['target_deg']:.1f} | filtered {p['filtered_target_deg']:.1f}\n"
                    f"Effort {p['effort']:.2f} | payload {p['payload_kg']:.2f} kg | physics time {p['time_s']:.2f} s | {physics_status}\n")
                text+=' / '.join(f"{name} a={v:.2f}" for name,v in zip(('BIC','BRA','TRIlong','TRIlat','TRImed'),p['activation_by_group'].values()))
                text+=f"\nPhysics-to-tissue activation error {p['activation_transfer_max_error']:.1e} | bone error {p['bone_collider_max_error_m']*1000:.5f} mm"
                text+=f"\nSolver {self.last['solve_ms']:.1f} ms | inversions {self.last['inverted']} | contacts both | mode {self.mode}"
                text+=f"\nMuJoCo contacts {p.get('contacts',0)} | constraint torque {p.get('contact_torque_nm',0):.2f} Nm | forearm+hand {p['forearm_hand_mass_kg']:.2f} kg"
                if p.get('isometric'):text+=f"\nISOMETRIC FIXTURE | requested biceps excitation {p['requested_biceps_excitation']:.2f}"
                if p.get('tissue_bone_contact'):
                    contact=p['tissue_bone_contact']
                    text+=f"\nFree tissue particles inside bones >0.1mm: {contact['free_inside_01mm']} | max depth {contact['max_free_depth_mm']:.3f} mm"
                if self.scene['physics_model'].get('path_graph_unchanged'):
                    text+='\nOriginal MyoArm routes | mode 4: blue physical bones / transparent RLMuscle anatomy'
            else:text+='Initializing physical arm...'
            text+='\n'+self.notice
        if not self.scene.get('replay'):
            motion='PAUSED' if self.paused else ('HELD (pose + activation)' if self.motion_paused else 'RUNNING')
            text+=f"\nMotion {motion} | tissues {'PAUSED' if self.paused else 'RUNNING'}"
            if options.get('soft_bindings'):
                text+=f" | soft ties K={options.get('soft_bone_stiffness',1e6):g}"
            if self.motion_paused:text+=f" | tissue steps on held input {self.schedule.get('tissue_steps_at_pose',0)}"
            if self.motion_paused and self.physical:
                text+='\nPhysical inputs held; resume Space to apply controls, or use I while running for isometric activation.'
        if self.scene.get('replay'):
            replay=self.scene['replay'];angle=replay['angle']['internal_angle_deg']
            active=self.last['activation'] if self.last else 0.
            text=(f"Biceps + fixed bones / SAVED STATES | UE {1/max(.001,self.average_dt):.1f} FPS\n"
                f"Internal bone angle {angle:.2f} deg | activation {active:.1f}\n"
                f"{replay['steps']} native steps/activation; equilibrium NOT established\n"
                f"{replay['hard_pins']} original hard bindings | soft belly ties {'on' if replay['soft_bindings'] else 'off'}\n"
                "Red belly / dark transition / ivory tendon / blue hard bindings\n"
                "Z passive | X active | [ / ] select saved activation 0 / 0.5 / 1\n"
                "A/D orbit | W/S pitch | Q/E zoom | R reset | H bindings | Esc exit\n"
                "Exact saved particles; no interpolation or tissue solver running")
            if replay.get('kind')=='full_arm_profile':
                text=(f"FULL ARM / SAVED STATES | UE {1/max(.001,self.average_dt):.1f} FPS\n"
                    f"MuJoCo held angle {replay['physical_angle_deg']:.2f} deg | activation {active:.4f}\n"
                    "ARAP + Volume10MPa + anisoARAP | soft K100 | exact saved geometry\n"
                    "Z passive | X active | B isolate biceps | Space pause | Esc exit\n"
                    "A/D orbit | W/S pitch | Q/E zoom | R reset\nNo tissue solver running")
        if options.get('biceps_profile')=='aniso-volume':
            text+='\nBIC: mask80/50+20mm | ARAP + Volume10MPa + anisoARAP | GS / K100'
        color = unreal.LinearColor(1.,.35,.2,1.) if self.last and self.last['inverted'] else unreal.LinearColor(.8,1.,.9,1.)
        if options.get('background')=='light':color=unreal.LinearColor(.055,.085,.12,1.)
        unreal.SystemLibrary.print_string(self.world, text, True, False, color, 0., 'RLMuscleHUD')
        if elapsed-self.last_save > 1:
            self.last_save = elapsed
            atomic_json(OUTPUT / 'viewer-live.json', dict(ok=True, pid=os.getpid(), updates=self.updates,
                fps=1/max(.001,self.average_dt), last_state=self.last, max_deformation_cm=self.max_deformation_cm,
                solver_hz=self.solver_hz,
                mesh_update_ms=self.update_ms, requested_activation=self.activation, camera_moves=self.camera_moves,
                only_biceps=self.only_biceps,paused=self.paused,motion_paused=self.motion_paused,
                schedule=self.schedule,command_sequence=self.command_sequence,live_mujoco=self.physical,physics=self.physics,mode=self.mode,
                replay=bool(self.scene.get('replay')),pin_markers_visible=self.pin_markers.is_visible() if self.pin_markers else False,
                material_readback=getattr(self,'material_readback',{}),
                geometry_accepted=False))
            atomic_json(OUTPUT / 'mesh-readback.json', dict(ok=self.readback_max_error_cm is not None,
                max_error_cm=self.readback_max_error_cm, update_stages=self.update_stages,
                bone_error_cm=self.bone_readback_max_error_cm,bone_frames=sorted(self.bone_validated_frames),
                physical_bone_error_cm=self.physical_bone_readback_error_cm,
                camera=dict(yaw=self.yaw, pitch=self.pitch, distance_cm=self.distance),
                paused=self.paused,motion_paused=self.motion_paused))
        return True


ACTIVE = None
STARTED = time.monotonic()


def tick(dt):
    global ACTIVE
    try:
        if ACTIVE is None:
            if time.monotonic()-STARTED < 2: return True
            world = unreal.find_object(None, LEVEL+'.L_Viewer')
            if world is None:
                if time.monotonic()-STARTED > 60: raise RuntimeError('Game world not found')
                return True
            ACTIVE = Stand(world)
        return ACTIVE.tick(dt)
    except Exception:
        error = traceback.format_exc()
        atomic_json(OUTPUT / 'viewer-error.json', dict(error=error))
        unreal.log_error(error)
        if ACTIVE: unreal.SystemLibrary.execute_console_command(ACTIVE.world, 'quit')
        return False


if os.environ.get('MYO_RLM_PREP') == '1':
    try: prepare()
    except Exception:
        atomic_json(OUTPUT / 'prepare-error.json', dict(error=traceback.format_exc()))
        raise
else:
    HANDLE = unreal.register_ticker_callback(tick, 0.)
