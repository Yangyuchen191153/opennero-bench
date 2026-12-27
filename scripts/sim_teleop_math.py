"""Simulation-only UMA/NERO kinematics; never opens a hardware transport."""
import math
from pathlib import Path
import numpy as np
import pinocchio as pin
import yaml
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
URDF=ROOT/'assets'/'robot_description'/'urdf'/'nero_description.urdf'
PROFILE=ROOT/'config'/'nero_live.yaml'
MOUNTING={'left':np.array([[0,0,1],[1,0,0],[0,1,0]],dtype=float),'right':np.array([[0,0,1],[-1,0,0],[0,-1,0]],dtype=float)}

def load_handle_config():
 raw=yaml.safe_load(PROFILE.read_text());handle=raw['handle'];offset=raw['robot']['ee_offset']
 return {'horizontal':float(handle.get('horizontal_zoom_factor',handle['zoom_factor'])),
         'vertical':float(handle['zoom_factor']),'joint_speeds':list(map(float,handle['joint_speeds_rad_s'])),
         'gripper_speed':float(handle['gripper_speed_m_s']),'ee_xyz':list(map(float,offset['xyz'])),
         'ee_rpy':list(map(float,offset['rpy']))}

def transform(xyz,rpy):
 t=np.eye(4);t[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix();t[:3,3]=xyz;return t

def imu_rotation(sample):
 q=sample['quaternion_wxyz'];return Rotation.from_quat([q[1],q[2],q[3],q[0]])

class HandleCalibration:
 def __init__(self,initial):
  self.angles=np.asarray(initial['angles'],dtype=float)
  self.imu_to_base=Rotation.from_euler('xyz',[93.,5.,-6.],degrees=True).inv()
  self.base_imu=imu_rotation(initial)*self.imu_to_base

def handle_pose(sample,calibration=None,side='right'):
 if side not in MOUNTING:raise ValueError('invalid side')
 a,b,c=np.asarray(sample['angles'],dtype=float)-(calibration.angles if calibration is not None else 0.)
 reverse=-1 if side=='right' else 1
 t=transform([0,0,.0534],[0,0,-a]) @ transform([0,0,0],[math.pi/2,-reverse*b,math.pi]) @ transform([.220,0,0],[0,0,-reverse*c-math.pi/2]) @ transform([-.04804,-.19115,.05487*reverse],[math.pi/2,0,0])
 imu=imu_rotation(sample)
 if calibration is not None:imu=calibration.base_imu.inv()*(imu*calibration.imu_to_base)
 t[:3,:3]=imu.as_matrix();return t

class Solver:
 def __init__(self,config=None):
  config=config or load_handle_config();self.model=pin.buildModelFromUrdf(str(URDF))
  T=transform(config['ee_xyz'],config['ee_rpy']);jid=self.model.getJointId('joint7')
  self.model.addFrame(pin.Frame('sim_ee',jid,pin.SE3(T[:3,:3],T[:3,3]),pin.FrameType.OP_FRAME))
  self.data=self.model.createData();self.fid=self.model.getFrameId('sim_ee')
 def pose(self,q):
  pin.forwardKinematics(self.model,self.data,np.asarray(q));pin.updateFramePlacements(self.model,self.data);return self.data.oMf[self.fid].homogeneous.copy()
 def step(self,q,target):
  q=np.asarray(q,dtype=float);cur=self.pose(q)
  err=np.concatenate((target[:3,3]-cur[:3,3],pin.log3(target[:3,:3]@cur[:3,:3].T)))
  J=pin.computeFrameJacobian(self.model,self.data,q,self.fid,pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
  dq=J.T @ np.linalg.solve(J@J.T+np.eye(6)*.0025,err)
  trust=np.array([.05,.05,.05,.05,.2,.2,.2]);scale=min(1.,float(np.min(trust/np.maximum(np.abs(dq),1e-12))));return np.clip(q+dq*scale,self.model.lowerPositionLimit,self.model.upperPositionLimit)

def target_pose(robot_start,handle_start,handle_current,side='right',horizontal=1.8,vertical=1.8):
 if side not in MOUNTING:raise ValueError('invalid side')
 delta=np.linalg.inv(handle_start)@handle_current
 out=robot_start@delta
 displacement=(handle_current[:3,3]-handle_start[:3,3])*np.array([horizontal,horizontal,vertical])
 out[:3,3]=robot_start[:3,3]+MOUNTING[side]@displacement
 return out
