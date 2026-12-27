"""Simulation-independent pose, motion timing and physical grasp checks.

Isaac Lab 3 reports xyzw quaternions. These checks use the actual gripper
body pose, never the commanded pose, and do not attach or teleport objects.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation


class TaskFailure(RuntimeError):
    pass


def pose_matrix(pose_xyzw):
    pose = np.asarray(pose_xyzw, float)
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(pose[3:7]).as_matrix()
    out[:3, 3] = pose[:3]
    return out


def relative_pose(hand_xyzw, object_xyzw):
    return np.linalg.inv(pose_matrix(hand_xyzw)) @ pose_matrix(object_xyzw)


def pose_drift(reference, current):
    dp = float(np.linalg.norm(current[:3, 3] - reference[:3, 3]))
    da = float(Rotation.from_matrix(reference[:3, :3].T @ current[:3, :3]).magnitude())
    return dp, math.degrees(da)


def minimum_duration(delta_q, requested, velocity=0.5, acceleration=1.2):
    """Bounds for a quintic rest-to-rest joint interpolation."""
    dq = float(np.max(np.abs(delta_q)))
    return max(float(requested), 1.875 * dq / velocity,
               math.sqrt(5.774 * dq / acceleration), 1 / 240)


def grasp_window(samples, translation_limit=0.003, rotation_limit_deg=5.0):
    if len(samples) < 10:
        raise TaskFailure("Not enough physical samples to validate grasp")
    reference = samples[0]["relative"]
    drift = [pose_drift(reference, x["relative"]) for x in samples]
    contact_fraction = float(np.mean([min(x["forces"]) > 0.02 for x in samples]))
    result = {"bilateral_contact_fraction": contact_fraction,
              "relative_translation_m": max(x[0] for x in drift),
              "relative_rotation_deg": max(x[1] for x in drift),
              "samples": len(samples)}
    result["passed"] = bool(contact_fraction >= 0.8 and
                            result["relative_translation_m"] <= translation_limit and
                            result["relative_rotation_deg"] <= rotation_limit_deg)
    return result
