"""Keyboard-first orbit camera shared by the process stands."""

import math
import unreal


def dot(a,b):
    return a.x*b.x+a.y*b.y+a.z*b.z


class OrbitCamera:
    def __init__(self,camera,controller,reference):
        self.camera,self.controller = camera,controller
        points={row['name']:unreal.Vector(*row['global_position_cm']) for row in reference}
        shoulder,elbow,hand=[points[name] for name in ('humerus_r','ulna_r','hand_r')]
        self.up=shoulder-elbow;self.up/=self.up.length()
        self.side=hand-elbow;self.side-=self.up*dot(self.side,self.up);self.side/=self.side.length()
        self.front=unreal.Vector(self.up.y*self.side.z-self.up.z*self.side.y,
            self.up.z*self.side.x-self.up.x*self.side.z,self.up.x*self.side.y-self.up.y*self.side.x)
        self.center=shoulder-self.up*30.
        self.distance,self.yaw,self.pitch=245.,0.,5.
        self.reset=(self.distance,self.yaw,self.pitch)
        controller.set_view_target_with_blend(camera)
        pawn=controller.get_controlled_pawn()
        if pawn:
            pawn.set_actor_hidden_in_game(True)
            pawn.set_actor_tick_enabled(False)

    def update(self,delta,down,pressed):
        delta=min(.1,max(0.,delta))
        if pressed('R'):self.distance,self.yaw,self.pitch=self.reset
        self.yaw+=(int(down('D'))-int(down('A')))*60.*delta
        self.pitch=max(-75.,min(75.,self.pitch+(int(down('W'))-int(down('S')))*45.*delta))
        self.distance*=math.exp((int(down('E'))-int(down('Q')))*delta)
        dx,dy=self.controller.get_input_mouse_delta()
        if down('RightMouseButton'):
            self.yaw-=dx*.25
            self.pitch=max(-75.,min(75.,self.pitch+dy*.25))
        if pressed('MouseScrollUp'):self.distance*=.9
        if pressed('MouseScrollDown'):self.distance/=.9
        self.distance=max(35.,min(500.,self.distance))
        yaw,pitch=math.radians(self.yaw),math.radians(self.pitch)
        direction=(self.front*math.cos(yaw)+self.side*math.sin(yaw))*math.cos(pitch)+self.up*math.sin(pitch)
        eye=self.center+direction*self.distance
        self.camera.set_actor_location(eye,False,True)
        self.camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(self.center-eye,self.up),False)
        return {'distance_cm':self.distance,'yaw_deg':self.yaw,'pitch_deg':self.pitch}
