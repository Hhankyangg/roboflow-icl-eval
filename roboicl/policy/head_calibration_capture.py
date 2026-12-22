"""Capture the live head camera K/T for the prompt without arm or action audits."""
import numpy as np
from scipy.spatial.transform import Rotation
from .astra_policy import STATE_KEYS, plain


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite camera calibration')
    return result


def camera_arrays(camera):
    k, transform, shape = (array(camera[key]) for key in
        ('intrinsic_matrix', 'camera_to_environment', 'shape'))
    if k.shape != (3, 3) or transform.shape != (4, 4) or shape.shape != (3,):
        raise ValueError('Invalid head camera calibration shape')
    if (min(k[0, 0], k[1, 1]) <= 1 or not np.allclose(k[2], [0, 0, 1], atol=1e-9, rtol=0)
            or k[1, 0] != 0 or min(shape[:2]) <= 0 or shape[2] != 3
            or not np.equal(shape, shape.astype(int)).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            or abs(np.linalg.det(transform[:3, :3]) - 1) > 1e-5):
        raise ValueError('Invalid head camera intrinsics, pose, or image shape')
    return k, transform, shape


def effective_intrinsics(runtime, configured, shape):
    """Use RoboDojo's square-pixel projection for the verified native head stream.

    Preserve the measured principal point and fx. Do not silently substitute
    demonstration values or apply this correction to unknown camera profiles.
    """
    k, cfg = array(runtime), array(configured)
    if (list(shape) != [480, 640, 3] or k.shape != (3, 3) or cfg.shape != (3, 3)
            or not np.allclose(k, [[288.13254, 0, 320], [0, 336.46432, 240], [0, 0, 1]],
                               rtol=0, atol=0.01)):
        raise ValueError("Unverified runtime head camera profile")
    result = k.copy()
    result[1, 1] = k[0, 0]
    if not np.allclose(result, cfg, rtol=0, atol=1e-4):
        raise ValueError("Configured head camera disagrees with runtime projection")
    return result


def capture_head_calibration(env, obs, *, mode='runtime'):
    if env.num_envs != 1:
        raise ValueError('Head calibration requires one live environment')
    camera_manager = env.camera_manager
    camera_id = camera_manager.camera_names[0].index('cam_head')
    camera = camera_manager.cameras[0][camera_id]
    position, quaternion = camera.get_world_pose(camera_axes='usd')
    p, q = array(position), array(quaternion)
    if p.shape != (3,) or q.shape != (4,) or abs(np.linalg.norm(q) - 1) > .001:
        raise ValueError('Invalid head camera world pose')
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    origin = array(env.robot_manager.scene.env_origins[0])
    if origin.shape != (3,):
        raise ValueError('Invalid environment origin')
    transform[:3, 3] = p - origin
    k = array(camera.get_intrinsics_matrix(device='cpu'))
    shape = list(obs['vision']['cam_head']['color'].shape)
    if list(camera.get_resolution()) != [shape[1], shape[0]]:
        raise ValueError('Live RGB resolution differs from head calibration')
    metadata = {'head_intrinsics': mode, 'raw_intrinsic_matrix': k.tolist()}
    if mode == 'robodojo':
        configured = camera_manager.get_camera_intrinsics(camera_id, env_id=0)
        k = effective_intrinsics(k, configured, shape)
    elif mode != 'runtime':
        raise ValueError("Unknown head intrinsics mode")
    head = {'intrinsic_matrix': k.tolist(), 'camera_to_environment': transform.tolist(), 'shape': shape}
    camera_arrays(head)
    state = {key: plain(obs['state'][key]) for key in STATE_KEYS}
    return {**metadata, 'source': 'TEST_RUNTIME', 'head_reference': head,
            'initial_sample': {'step': 0, 'state': state, 'head': head},
            'camera_source': 'Live Camera.get_intrinsics_matrix/get_world_pose(camera_axes=usd); environment origin subtracted'}
