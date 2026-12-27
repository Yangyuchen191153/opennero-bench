"""cuRobo GPU motion planner for the NERO dual-arm simulation.

Replaces the old scripted Pinocchio DLS IK with cuRobo's batched, multi-seed
GPU IK solver (MPPI particle optimization + L-BFGS gradient refinement).

The cuRobo kinematic model is built from the exact same URDF as the sim, with
an extra fixed ``sim_ee`` link so that cuRobo FK matches the sim's Pinocchio
``sim_ee`` frame (verified: <2e-7 m / <6e-7 rad). Each waypoint is solved by
trying a small set of candidate wrist orientations and keeping the most
accurate, most continuous joint-limit-respecting solution.

This module is simulation-only; it never opens a hardware transport.
"""
from pathlib import Path
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from curobo.util.logger import setup_curobo_logger

setup_curobo_logger("warn")

from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.robot import RobotConfig
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel, CudaRobotModelConfig
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
from curobo.geom.sdf.world import CollisionCheckerType
from curobo.geom.types import WorldConfig

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "curobo"
URDF_SRC = Path(__file__).resolve().parents[1] / "assets" / "robot_description" / "urdf" / "nero_description.urdf"
MESH_ROOT = Path(__file__).resolve().parents[1] / "assets" / "robot_description" / "meshes"


def _build_urdf(ee_xyz, ee_rpy):
    """Copy the sim URDF and append the fixed sim_ee link used by cuRobo FK."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / "nero_curobo.urdf"
    extra = (
        '  <link name="sim_ee"/>\n'
        '  <joint name="sim_ee_joint" type="fixed">\n'
        '    <parent link="link7"/>\n'
        '    <child link="sim_ee"/>\n'
        f'    <origin xyz="{ee_xyz[0]} {ee_xyz[1]} {ee_xyz[2]}" '
        f'rpy="{ee_rpy[0]} {ee_rpy[1]} {ee_rpy[2]}"/>\n'
        "  </joint>\n"
    )
    urdf = URDF_SRC.read_text().replace("package://uma_description/urdf/nero/meshes/", str(MESH_ROOT) + "/")
    path.write_text(urdf.replace("</robot>", extra + "</robot>"))
    return path


class CuroboPlanner:
    """cuRobo IK planner for one kinematic chain shared by both NERO arms.

    Args:
        bases:   {side: 4x4 world transform of the arm base}
        centers: {side: world position of the gripper midpoint at home}
        home:    {side: 7-vector of the home joint configuration (rad)}
        ee_cfg:  dict with 'ee_xyz' / 'ee_rpy' of the sim_ee frame
        obstacles: optional list of cuboids for cuRobo's world model
        num_seeds: number of parallel IK seeds per solve
    """

    def __init__(self, bases, centers, home, ee_cfg, obstacles=None, num_seeds=32):
        self.bases = {s: np.asarray(b, dtype=float) for s, b in bases.items()}
        self.centers = {s: np.asarray(c, dtype=float) for s, c in centers.items()}
        self.home = {s: np.asarray(h, dtype=float) for s, h in home.items()}
        self.num_seeds = int(num_seeds)
        self.urdf = _build_urdf(ee_cfg["ee_xyz"], ee_cfg["ee_rpy"])
        self.tensor_args = TensorDeviceType(device="cuda:0")

        kin_cfg = CudaRobotModelConfig.from_basic_urdf(
            str(self.urdf), "base_link", "sim_ee", self.tensor_args
        )
        self.kin = CudaRobotModel(kin_cfg)
        self.robot_cfg = RobotConfig.from_basic(
            str(self.urdf), "base_link", "sim_ee", self.tensor_args
        )
        self.joint_names = list(self.kin.kinematics_config.joint_names)

        # Fixed reference orientation and gripper-centre offset, both in world frame.
        self.R0 = {}
        self.offsets = {}
        for s in ("left", "right"):
            st = self.kin.get_state(
                torch.as_tensor(self.home[s], dtype=torch.float32, device="cuda:0").unsqueeze(0)
            )
            M = Pose(position=st.ee_position, quaternion=st.ee_quaternion).get_numpy_matrix()
            if M.ndim == 3:
                M = M[0]
            ee = self.bases[s] @ M
            self.R0[s] = ee[:3, :3].copy()
            self.offsets[s] = ee[:3, :3].T @ (self.centers[s] - ee[:3, 3])

        # cuRobo world model (table / holder / pens as cuboids).
        self.world_model = None
        # from_basic_urdf has no collision spheres. Passing a world model does
        # not make endpoint IK or interpolated paths collision checked.
        self.collision_checked = False
        # cuRobo fills the seeds it was not given from a pseudo-random generator whose
        # state advances with every solve, so the solutions a solve returns depend on how
        # many solves ran before it. That makes two flows planning at the same time see
        # different candidates; resetting the generator per solve makes each solve a
        # function of its own inputs only.
        self.deterministic_seeds = False
        if obstacles:
            cub = {}
            for o in obstacles:
                cub[o["name"]] = {"dims": list(o["dims"]), "pose": list(o["pose"])}
            self.world_model = {"cuboid": cub}

        kw = dict(
            world_model=self.world_model,
            tensor_args=self.tensor_args,
            num_seeds=self.num_seeds,
            position_threshold=0.005,
            rotation_threshold=0.05,
            self_collision_check=False,
            self_collision_opt=False,
            use_cuda_graph=False,
            use_particle_opt=True,
            collision_checker_type=CollisionCheckerType.PRIMITIVE,
            regularization=True,
        )
        try:
            ik_cfg = IKSolverConfig.load_from_robot_config(self.robot_cfg, **kw)
        except Exception as exc:  # world obstacles need robot collision spheres on some builds
            print("CUROBO world model unavailable (%s); using obstacle-free IK" % exc, flush=True)
            kw["world_model"] = None
            self.world_model = None
            ik_cfg = IKSolverConfig.load_from_robot_config(self.robot_cfg, **kw)
        self.ik = IKSolver(ik_cfg)
        self.solve_count = 0
        self.fallback_count = 0

    # ------------------------------------------------------------------ FK
    def fk(self, q):
        """sim_ee 4x4 pose in the arm-base frame for a batch of joint configs."""
        st = self.kin.get_state(torch.as_tensor(q, dtype=torch.float32, device="cuda:0"))
        M = Pose(position=st.ee_position, quaternion=st.ee_quaternion).get_numpy_matrix()
        return M if M.ndim == 3 else M[None, ...]

    def true_center(self, side, q):
        """World position of the gripper midpoint for joint config q."""
        M = self.fk(np.asarray(q, dtype=float).reshape(1, 7))[0]
        ee = self.bases[side] @ M
        return ee[:3, 3] + ee[:3, :3] @ self.offsets[side]

    def world_pose(self, side, q):
        """World sim_ee pose; keep this orientation fixed during a carry."""
        return self.bases[side] @ self.fk(np.asarray(q).reshape(1, 7))[0]

    # --------------------------------------------------------------- target
    def _target_matrix(self, side, xyz, rot):
        W = np.eye(4)
        W[:3, :3] = rot
        W[:3, 3] = np.asarray(xyz, dtype=float) - rot @ self.offsets[side]
        return np.linalg.inv(self.bases[side]) @ W

    @staticmethod
    def _rot(axis, deg):
        return Rotation.from_euler(axis, deg, degrees=True).as_matrix()

    def _candidate_rotations(self, side, pitch, yaw):
        """Wrist orientations to try. All keep the gripper centre at `xyz`;
        cuRobo picks whichever is reachable and closest to the current pose."""
        R0 = self.R0[side]
        Rz = self._rot("z", yaw)
        Ry = lambda a: self._rot("y", a)
        Rx = lambda a: self._rot("x", a)
        cands = [
            Rz @ Ry(pitch + 15.0) @ R0,  # fingers level (compensates the 15 deg home up-tilt)
            Rz @ Ry(pitch + 30.0) @ R0,  # fingers angled down ~15 deg
            Rz @ Ry(60.0) @ R0,          # fingers angled down ~45 deg
            Rz @ Ry(90.0) @ R0,          # fingers pointing straight down
            Rz @ Ry(pitch) @ R0,         # legacy tilt about Y
            Rz @ Rx(pitch) @ R0,         # spin about world Z, tilt about X
            Rz @ R0,
            R0,
        ]
        out = []
        for R in cands:
            # Never present an orientation whose tool axis points up at a
            # tabletop object (cannot grasp a pen/holder from below).
            tool_z = float((R @ np.array([1.0, 0.0, 0.0]))[2])
            if tool_z > 0.35:
                continue
            if not any(np.allclose(R, o, atol=1e-6) for o in out):
                out.append(R)
        return out

    # ------------------------------------------------------------------ IK
    def solve(self, side, xyz, pitch_deg, yaw_deg, seed_q, tag="",
              prefer=None, restrict=False, rotation=None, max_jump=None,
              jump_weight=0.002):
        """Return (q, info). Never raises on a marginally unreachable waypoint:
        cuRobo always returns its best joint-limit-respecting solution and the
        caller gets the measured FK residual in `info`.

        `prefer` is an optional list of candidate-orientation indices (into
        _candidate_rotations) to try first, e.g. [2] for a fingers-down wrist
        on a tabletop grasp. `restrict=True` keeps ONLY those orientations,
        which prevents the wrist from flipping to another IK branch between
        the descend and lift phases (that flip dislodges a grasped pen).
        `max_jump` (rad) demotes solutions that leave the seed's IK branch, so
        an interpolated path stays continuous when a continuous solution exists.
        `jump_weight` scales how strongly continuity competes with accuracy
        among the solutions that already pass the tolerance; a large value
        picks the closest solution instead of the marginally more exact one,
        which keeps a path on one branch when its start pose moved a hair.
        """
        seed = np.asarray(seed_q, dtype=float).reshape(7)
        sq = torch.as_tensor(seed, dtype=torch.float32, device="cuda:0")
        cands = ([np.asarray(rotation, dtype=float)] if rotation is not None
                 else self._candidate_rotations(side, pitch_deg, yaw_deg))
        n_pref = 0
        candidate_ids = list(range(len(cands)))
        if prefer and rotation is None:
            preferred_ids = [i for i in prefer if 0 <= i < len(cands)]
            ids = preferred_ids + ([] if restrict else [i for i in candidate_ids if i not in prefer])
            chosen = [cands[i] for i in preferred_ids]
            cands = [cands[i] for i in ids]
            candidate_ids = ids
            n_pref = len(chosen)
        if not cands:
            raise ValueError("No valid IK orientation candidates")
        best = None
        if self.deterministic_seeds:
            self.ik.reset_seed()
        for ci, rot in enumerate(cands):
            M = self._target_matrix(side, xyz, rot)
            goal = Pose.from_matrix(
                torch.as_tensor(M, dtype=torch.float32, device="cuda:0").unsqueeze(0)
            )
            res = self.ik.solve_single(
                goal,
                seed_config=sq.view(1, 1, 7),
                retract_config=sq.view(1, 7),
                return_seeds=8,
            )
            sols = res.solution.reshape(-1, 7).detach().cpu().numpy()
            feasible = res.success.reshape(-1).detach().cpu().numpy()
            Mv = self.fk(sols)
            pos = np.linalg.norm(Mv[:, :3, 3] - M[:3, 3], axis=1)
            ang = np.array(
                [
                    Rotation.from_matrix(Mv[i, :3, :3] @ M[:3, :3].T).magnitude()
                    for i in range(len(sols))
                ]
            )
            jump = np.linalg.norm(sols - seed, axis=1)
            for i in range(len(sols)):
                ok = bool(np.isfinite(sols[i]).all() and feasible[i]
                          and pos[i] < 0.005 and ang[i] < 0.035)
                # Prefer accurate solutions, then ones that stay on the seed's
                # IK branch, then continuous ones. A small bonus makes the
                # requested grasp orientation win among equally exact IK
                # solutions without hard-restricting it.
                branch = 0 if (max_jump is None or jump[i] <= max_jump) else 1
                bonus = 0.02 if ci < n_pref else 0.0
                score = (0 if ok else 1, branch,
                         pos[i] + 0.02 * ang[i] + jump_weight * jump[i] - bonus,
                         jump[i])
                cand = (score, sols[i].copy(), ci, ok, float(pos[i]), float(ang[i]), float(jump[i]))
                if best is None or cand[0] < best[0]:
                    best = cand
            # fast path: first candidate already essentially exact and continuous
            if best[3] and best[4] < 0.004 and best[5] < 0.02 and best[6] < 1.0 \
                    and (max_jump is None or best[6] <= max_jump):
                break
        if not best[3]:
            self.fallback_count += 1
        self.solve_count += 1
        score, q, ci, ok, pos, ang, jump = best
        info = {
            "tag": tag, "side": side, "ok": ok, "orient": candidate_ids[ci],
            "fixed_rotation": rotation is not None,
            "collision_checked": self.collision_checked,
            "pos_err": round(pos, 5), "ang_err": round(ang, 5),
            "jump": round(jump, 4),
        }
        return q, info


    def reachable(self, side, points, pitch_deg, yaw_deg, seed_q, prefer=None, restrict=False,
                  rotation=None):
        """Batched reachability test for many gripper-centre targets at once.

        Returns a bool array that is True where some allowed wrist orientation is
        solved within the same tolerance as `solve` (5 mm / 0.035 rad) and inside
        joint limits. Used for reachability maps and for choosing the working arm.
        """
        if rotation is not None:
            cands = [np.asarray(rotation, dtype=float)]
        else:
            cands = self._candidate_rotations(side, pitch_deg, yaw_deg)
            if prefer:
                pref = [i for i in prefer if 0 <= i < len(cands)]
                ids = pref if restrict else pref + [i for i in range(len(cands)) if i not in pref]
                cands = [cands[i] for i in ids]
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        M = np.stack([self._target_matrix(side, p, rot) for p in pts for rot in cands])
        n, k = M.shape[0], 8
        seed = torch.as_tensor(np.asarray(seed_q, dtype=float).reshape(7), dtype=torch.float32, device="cuda:0")
        res = self.ik.solve_batch(
            Pose.from_matrix(torch.as_tensor(M, dtype=torch.float32, device="cuda:0")),
            retract_config=seed.view(1, 7).expand(n, 7).contiguous(),
            seed_config=seed.view(1, 1, 7).expand(n, 1, 7).contiguous(),
            return_seeds=k)
        sols = res.solution.reshape(n, k, 7).detach().cpu().numpy()
        feasible = np.broadcast_to(res.success.reshape(n, -1).detach().cpu().numpy(), (n, k))
        Mv = self.fk(sols.reshape(-1, 7))
        tgt = np.repeat(M, k, axis=0)
        pos = np.linalg.norm(Mv[:, :3, 3] - tgt[:, :3, 3], axis=1).reshape(n, k)
        ang = np.arccos(np.clip((np.einsum("bij,bij->b", Mv[:, :3, :3], tgt[:, :3, :3]) - 1) / 2, -1, 1)).reshape(n, k)
        ok = feasible & np.isfinite(sols).all(axis=2) & (pos < 0.005) & (ang < 0.035)
        return ok.any(axis=1).reshape(len(pts), len(cands)).any(axis=1)


def default_obstacles(table_top=0.80, holder_xy=(0.36, -0.05), pens=None):
    """cuRobo world obstacles (cuboids). Pose is [x,y,z,qw,qx,qy,qz]."""
    obs = [
        {"name": "table", "dims": [1.6, 1.6, table_top], "pose": [0.3, 0.0, table_top / 2, 1, 0, 0, 0]},
        {"name": "holder", "dims": [0.09, 0.09, 0.12], "pose": [holder_xy[0], holder_xy[1], 0.97, 1, 0, 0, 0]},
    ]
    for i, (x, y) in enumerate(pens or []):
        obs.append({"name": "pen%d" % i, "dims": [0.012, 0.012, 0.02],
                    "pose": [x, y, table_top + 0.01, 1, 0, 0, 0]})
    return obs
