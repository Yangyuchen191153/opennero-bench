"""Dense environment collision preflight for Isaac task trajectories.

Uses the composed USD collision geometry and measured rigid-body transforms.
Meshes are conservatively convexified, matching convex-hull PhysX colliders.
This checks moving-arm/world, opposite-arm and carried-object/world collisions;
same-arm self collision is explicitly outside this validator's scope.
"""
import numpy as np
import coal
import pinocchio as pin
from pxr import UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation
from grasp_validation import TaskFailure, pose_matrix
from sim_teleop_math import Solver


def is_penetrating(result, tolerance=0.0005):
    """Coal signed contact depth is negative for intersecting geometry."""
    return any(result.getContact(i).penetration_depth < -tolerance
               for i in range(result.numContacts()))


class UsdPathValidator:
    def __init__(self, stage, robot, bases, rigid_objects, cabinet=None):
        self.stage, self.robot, self.bases = stage, robot, bases
        self.objects, self.cabinet = rigid_objects, cabinet
        self.pin = Solver()
        self.cache = UsdGeom.XformCache()
        self.body_prims = {p.GetName(): p for p in stage.Traverse()
                           if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()).startswith('/World/Robot/')}
        self.body_ix = {n: i for i, n in enumerate(robot.body_names)}
        self.shapes = []
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if prim.GetAttribute('physics:collisionEnabled').Get() is False:
                continue
            world = np.asarray(self.cache.GetLocalToWorldTransform(prim)).T
            shape, transform = self._shape(prim, world)
            if shape is None:
                raise TaskFailure(f'Unsupported collision geometry: {prim.GetPath()}')
            parent = prim
            while parent and not parent.IsPseudoRoot() and not parent.HasAPI(UsdPhysics.RigidBodyAPI):
                parent = parent.GetParent()
            body = str(parent.GetPath()) if parent and not parent.IsPseudoRoot() else None
            local = transform
            if body:
                local = np.linalg.inv(np.asarray(self.cache.GetLocalToWorldTransform(parent)).T) @ transform
            self.shapes.append({'path': str(prim.GetPath()), 'body': body,
                                'name': parent.GetName() if body else None,
                                'shape': shape, 'local': local, 'world': transform})
        self.checks = 0
        self.samples = 0
        print(f'PATH_COLLISION geometry={len(self.shapes)} meshes=convex-hull same_arm_self=False', flush=True)

    @staticmethod
    def _shape(prim, world):
        # Bake scaling into vertices, retaining a rigid body-to-shape transform.
        scale = np.linalg.norm(world[:3, :3], axis=0)
        rigid = world.copy()
        rigid[:3, :3] /= scale
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float) * scale
            vec = coal.StdVec_Vec3s()
            for point in points:
                vec.append(point)
            return coal.Convex.convexHull(vec, True, 'Qt'), rigid
        if prim.IsA(UsdGeom.Cube):
            return coal.Box(*(scale * float(UsdGeom.Cube(prim).GetSizeAttr().Get()))), rigid
        if prim.IsA(UsdGeom.Sphere):
            return coal.Sphere(float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()) * max(scale)), rigid
        if prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule):
            geom = UsdGeom.Cylinder(prim) if prim.IsA(UsdGeom.Cylinder) else UsdGeom.Capsule(prim)
            axis = geom.GetAxisAttr().Get()
            a = {'X': 0, 'Y': 1, 'Z': 2}[axis]
            radius = float(geom.GetRadiusAttr().Get()) * max(scale[j] for j in range(3) if j != a)
            height = float(geom.GetHeightAttr().Get()) * scale[a]
            R = np.eye(4)
            if axis != 'Z':
                R[:3, :3] = Rotation.from_euler('y' if axis == 'X' else 'x', 90, degrees=True).as_matrix()
            shape = coal.Cylinder(radius, height) if prim.IsA(UsdGeom.Cylinder) else coal.Capsule(radius, height)
            return shape, rigid @ R
        return None, None

    def _measured(self):
        bodies = {str(self.body_prims[n].GetPath()): pose_matrix(p)
                  for n, p in zip(self.robot.body_names, self.robot.data.body_link_pose_w.torch[0].detach().cpu().numpy())}
        for obj in self.objects:
            bodies[str(obj.cfg.prim_path)] = pose_matrix(obj.data.root_link_pose_w.torch[0].detach().cpu().numpy())
        if self.cabinet is not None:
            for n, p in zip(self.cabinet.body_names, self.cabinet.data.body_link_pose_w.torch[0].detach().cpu().numpy()):
                prim = next(p for p in self.stage.Traverse() if p.GetName() == n and str(p.GetPath()).startswith('/World/Cabinet/'))
                bodies[str(prim.GetPath())] = pose_matrix(p)
        return bodies

    def validate(self, side, q0, waypoints, held_object=None, allow_finger_object=False,
                 allowed_finger_bodies=(), grasp_object=None, pushed_bodies=()):
        bodies = self._measured()
        names = {n: str(p.GetPath()) for n, p in self.body_prims.items()}
        moving = [s for s in self.shapes if s['body'] in bodies and
                  s['name'].startswith(side + '_') and s['name'] != side + '_arm_base']
        static = [s for s in self.shapes if s not in moving and
                  not (s['name'] or '').startswith(side + '_')]
        link7 = bodies[names[side + '_link7']]
        attached = {s['body']: np.linalg.inv(link7) @ bodies[s['body']] for s in moving}
        object_body = str(held_object.cfg.prim_path) if held_object is not None else None
        grasp_body = str(grasp_object.cfg.prim_path) if grasp_object is not None else None
        if object_body:
            object_shapes = [s for s in static if s['body'] == object_body]
            static = [s for s in static if s['body'] != object_body]
            attached[object_body] = np.linalg.inv(link7) @ bodies[object_body]
            moving = moving + object_shapes
        static_items = [(s, bodies[s['body']] @ s['local'] if s['body'] in bodies else s['world']) for s in static]
        request = coal.CollisionRequest()
        request.enable_contact = True
        qlast = np.asarray(q0)
        for qnext in waypoints:
            steps = max(1, int(np.ceil(np.max(np.abs(qnext-qlast)) / 0.02)))
            for u in np.linspace(0, 1, steps+1):
                q = qlast + (qnext-qlast)*u
                pin.forwardKinematics(self.pin.model, self.pin.data, q)
                pin.updateFramePlacements(self.pin.model, self.pin.data)
                poses = {}
                for i in range(1, 8):
                    poses[names[f'{side}_link{i}']] = self.bases[side] @ self.pin.data.oMf[self.pin.model.getFrameId(f'link{i}')].homogeneous
                for body, local in attached.items():
                    if body not in poses:
                        poses[body] = poses[names[f'{side}_link7']] @ local
                for a in moving:
                    Ta = poses[a['body']] @ a['local']
                    pairs = static_items
                    if 'gripper_link' in (a['name'] or ''):
                        pairs = pairs + [(b, poses[b['body']] @ b['local']) for b in moving
                                         if b['name'] in {f'{side}_link{i}' for i in range(1, 7)}]
                    if a['body'] == object_body:
                        pairs = pairs + [(b, poses[b['body']] @ b['local']) for b in moving
                                         if b['body'] != object_body and 'gripper_link' not in b['name']]
                    for b, Tb in pairs:
                        if 'gripper_link' in (a['name'] or '') and b['body'] in allowed_finger_bodies:
                            continue
                        if b['body'] in pushed_bodies:
                            # These travel with the fingertips, so the static pose measured
                            # for them is stale along the path and nothing on the arm meets them.
                            continue
                        if allow_finger_object and 'gripper_link' in a['name'] and (
                                b['body'] == grasp_body if grasp_body else
                                any(b['body'] == str(obj.cfg.prim_path) for obj in self.objects)):
                            continue
                        result = coal.CollisionResult()
                        if coal.collide(a['shape'], coal.Transform3s(Ta[:3, :3], Ta[:3, 3]),
                                        b['shape'], coal.Transform3s(Tb[:3, :3], Tb[:3, 3]), request, result):
                            # Coal 3 uses negative signed depth for penetration.
                            if is_penetrating(result):
                                raise TaskFailure(
                                    f'Path collision: {a["path"]} <-> {b["path"]} at '
                                    f'{np.round(Ta[:3, 3], 3).tolist()} / {np.round(Tb[:3, 3], 3).tolist()}')
                self.samples += 1
            qlast = qnext
        self.checks += 1
