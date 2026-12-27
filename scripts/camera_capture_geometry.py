"""Camera framing and a geometric wrist-installation approximation, without I/O."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


def frame_rgb(raw, profile):
    """Match capture_v4l2.c's 1:1 crop followed by optional 180-degree rotation."""
    width, height = profile['raw_size']
    if raw.shape[:2] != (height, width):
        raise ValueError(f'Expected {width}x{height} raw RGB, got {raw.shape}')
    left = profile['crop_left']
    crop_width = profile['output_size'][0]
    result = raw[:, left:left + crop_width]
    if profile['rotation_degrees'] == 180:
        result = result[::-1, ::-1]
    elif profile['rotation_degrees'] != 0:
        raise ValueError('Only the source pipeline rotations 0 and 180 are supported')
    return np.ascontiguousarray(result)


def pixel_transform(profile):
    """Homogeneous raw-pixel -> delivered-pixel transform, including pixel -1."""
    left = profile['crop_left']
    width, height = profile['output_size']
    if profile['rotation_degrees'] == 180:
        return np.array([[-1., 0., width - 1 + left],
                         [0., -1., height - 1], [0., 0., 1.]])
    return np.array([[1., 0., -left], [0., 1., 0.], [0., 0., 1.]])


def delivered_intrinsics(profile):
    """Positive-focal K in the delivered optical frame; R handles the image roll."""
    raw = profile['raw_intrinsics']
    cx, cy = raw['cx'] - profile['crop_left'], raw['cy']
    if profile['rotation_degrees'] == 180:
        cx, cy = profile['output_size'][0] - 1 - cx, profile['output_size'][1] - 1 - cy
    return {'width': profile['output_size'][0], 'height': profile['output_size'][1],
            'fx': raw['fx'], 'fy': raw['fy'], 'cx': cx, 'cy': cy}


def gripper_symmetry_plane(urdf, side):
    """Find the jaw-bisecting plane in gripper-flange coordinates from the URDF."""
    root = ET.parse(urdf).getroot()
    joints = {j.get('name'): j for j in root.findall('joint')}
    def origin(joint):
        node = joint.find('origin')
        return (np.fromstring(node.get('xyz', '0 0 0'), sep=' '),
                Rotation.from_euler('xyz', np.fromstring(node.get('rpy', '0 0 0'), sep=' ')).as_matrix())
    base_t, base_R = origin(joints[f'{side}_gripper_base_joint'])
    finger_t, finger_R = origin(joints[f'{side}_gripper_joint1'])
    other_t, _ = origin(joints[f'{side}_gripper_joint2'])
    axis = np.fromstring(joints[f'{side}_gripper_joint1'].find('axis').get('xyz'), sep=' ')
    normal = base_R @ finger_R @ axis
    normal /= np.linalg.norm(normal)
    center = base_t + base_R @ ((finger_t + other_t) / 2)
    return center, normal


def mirror_optical_pose(pose, center, normal):
    """Mirror optical center/sightline across the jaws' middle plane.

    The image-horizontal reflection keeps the resulting camera frame right handed.
    This is a mounting approximation; it is not a newly measured hand-eye transform.
    """
    normal = np.asarray(normal, float)
    normal /= np.linalg.norm(normal)
    reflect = np.eye(3) - 2 * np.outer(normal, normal)
    result = np.eye(4)
    result[:3, 3] = center + reflect @ (pose[:3, 3] - center)
    result[:3, :3] = reflect @ pose[:3, :3] @ np.diag([-1., 1., 1.])
    return result
