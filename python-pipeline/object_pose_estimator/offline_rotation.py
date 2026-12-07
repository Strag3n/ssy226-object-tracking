"""Camera-frame PCA orientations, using local-to-camera rotation matrices.

PCA describes visible shape, not a calibrated semantic object frame. Axis
signs are aligned over time, but near-symmetric shapes remain ambiguous.
"""
import numpy as np
from .rotation_tracker import RotationTracker
from .constants import (ESTIMATION_RATE_HZ, ROTATION_PROCESS_NOISE_Q,
                        ROTATION_PROCESS_NOISE_W, ROTATION_MEASUREMENT_NOISE,
                        OCCLUSION_R_SCALE, ANGULAR_VELOCITY_ZERO_THRESH)


def rotation_settings():
    return dict(rotation_method='pca_visible_surface', orientation_frame='camera',
                quaternion_order='xyzw', rotation_matrix_convention='local_to_camera_columns',
                rotation_process_noise_q=ROTATION_PROCESS_NOISE_Q,
                rotation_process_noise_w=ROTATION_PROCESS_NOISE_W,
                rotation_measurement_noise=ROTATION_MEASUREMENT_NOISE)


def measure_rotation(xyz, mask):
    if xyz is None or mask is None:
        return None
    if xyz.shape != (*mask.shape, 3):
        raise ValueError('Rotation needs an RGB-aligned organised point cloud')
    points = xyz[mask > 0]
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    if len(points) < 30:
        return None
    _, singular, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    if singular[1] < 1e-8:
        return None
    axes[2] = np.cross(axes[0], axes[1])
    return axes.T.tolist()


def filter_rotation(owner, row):
    tracker = getattr(owner, '_offline_rotation', None)
    if tracker is None or row.get('reset'):
        tracker = RotationTracker(1 / ESTIMATION_RATE_HZ, ROTATION_PROCESS_NOISE_Q,
                                  ROTATION_PROCESS_NOISE_W, ROTATION_MEASUREMENT_NOISE)
        owner._offline_rotation = tracker
    row.update(orientation_xyzw=None, angular_velocity=None, rotation_mode='waiting')
    if row.get('reset'):
        row['rotation_mode'] = 'reset'
        return
    matrix = row.get('rotation_matrix')
    visible = row['state'] in ('TRACKING', 'PARTIALLY_OCCLUDED')
    if tracker.initialized:
        if not visible and np.linalg.norm(tracker.get_angular_velocity()) < ANGULAR_VELOCITY_ZERO_THRESH:
            tracker.zero_angular_velocity()
        predicted = tracker.predict()
        row['rotation_mode'] = 'predict'
    else:
        predicted = None
    if visible and matrix is not None:
        rotation = np.array(matrix, dtype=float)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError('Invalid cached rotation matrix')
        if predicted is None:
            tracker.initialize(rotation)
            row['rotation_mode'] = 'initialize'
        else:
            for axis in range(2):
                if np.dot(rotation[:, axis], predicted[:, axis]) < 0:
                    rotation[:, axis] *= -1
            rotation[:, 2] = np.cross(rotation[:, 0], rotation[:, 1])
            tracker.update(rotation, row['occlusion_ratio'], OCCLUSION_R_SCALE)
            row['rotation_mode'] = 'update'
    if tracker.initialized:
        q = tracker.get_quaternion()
        row['orientation_xyzw'] = q[[1, 2, 3, 0]].tolist()
        row['angular_velocity'] = tracker.get_angular_velocity().tolist()
