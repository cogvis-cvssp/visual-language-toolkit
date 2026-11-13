"""Optional 3D mesh rendering for MANO hands and FLAME faces.

Requires ``pyrender`` and ``trimesh`` (install via ``pip install visual-language-toolkit[mesh-viz]``).
Falls back to 2D skeleton drawing when these are not available.
"""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

# MANO watertight faces (appended to the standard 1538 faces)
_MANO_WATERTIGHT_FACES = np.array(
    [
        [92, 38, 234],
        [234, 38, 239],
        [38, 122, 239],
        [239, 122, 279],
        [122, 118, 279],
        [279, 118, 215],
        [118, 117, 215],
        [215, 117, 214],
        [117, 119, 214],
        [214, 119, 121],
        [119, 120, 121],
        [121, 120, 78],
        [120, 108, 78],
        [78, 108, 79],
    ]
)


def has_mesh_deps() -> bool:
    """Check whether pyrender and trimesh are importable."""
    try:
        import pyrender  # noqa: F401
        import trimesh  # noqa: F401

        return True
    except ImportError:
        return False


def _create_raymond_lights():
    """Create three-point directional lighting (raymond style)."""
    import pyrender

    thetas = np.pi * np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
    phis = np.pi * np.array([0.0, 2.0 / 3.0, 4.0 / 3.0])
    nodes = []
    for phi, theta in zip(phis, thetas):
        xp = np.sin(theta) * np.cos(phi)
        yp = np.sin(theta) * np.sin(phi)
        zp = np.cos(theta)
        z = np.array([xp, yp, zp])
        z = z / np.linalg.norm(z)
        x = np.array([-z[1], z[0], 0.0])
        if np.linalg.norm(x) == 0:
            x = np.array([1.0, 0.0, 0.0])
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        matrix = np.eye(4)
        matrix[:3, :3] = np.c_[x, y, z]
        nodes.append(
            pyrender.Node(
                light=pyrender.DirectionalLight(color=np.ones(3), intensity=1.0),
                matrix=matrix,
            )
        )
    return nodes


def make_offscreen_renderer(width: int, height: int):
    """Create a reusable pyrender ``OffscreenRenderer``.

    Constructing an ``OffscreenRenderer`` allocates an EGL/OpenGL context, which
    is the dominant per-frame cost when rendering a whole video.  Create one via
    this helper and pass it to the ``render_*`` functions through their
    ``renderer`` argument to reuse the context across every frame, then call
    ``renderer.delete()`` once at the end.

    Args:
        width: Viewport width in pixels (must match the frame width).
        height: Viewport height in pixels (must match the frame height).

    Returns:
        A ``pyrender.OffscreenRenderer`` the caller is responsible for deleting.
    """
    if "PYOPENGL_PLATFORM" not in os.environ:
        os.environ["PYOPENGL_PLATFORM"] = "egl"

    import pyrender

    return pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height, point_size=1.0)


def render_mano_hands(
    frame: np.ndarray,
    vertices_list: list[np.ndarray],
    faces: np.ndarray,
    cam_t_list: list[np.ndarray],
    focal_length: float = 5000.0,
    is_right_list: list[bool] | None = None,
    mesh_color: tuple[float, float, float] = (1.0, 1.0, 0.9),
    renderer=None,
) -> np.ndarray:
    """Render MANO hand meshes onto a video frame.

    Args:
        frame: BGR ``(H, W, 3)`` uint8 frame. Not modified in-place.
        vertices_list: List of ``(778, 3)`` vertex arrays per detection.
        faces: ``(F, 3)`` face array from the MANO model.
        cam_t_list: List of ``(3,)`` camera translation arrays.
        focal_length: Camera focal length in pixels.
        is_right_list: Per-detection right-hand flag. Affects face winding.
        mesh_color: RGB base colour for the mesh (0-1 scale).
        renderer: Optional pre-created ``OffscreenRenderer`` (see
            :func:`make_offscreen_renderer`) to reuse across frames. When
            ``None`` a renderer is created and deleted for this call.

    Returns:
        Composited BGR ``(H, W, 3)`` uint8 frame.
    """
    if "PYOPENGL_PLATFORM" not in os.environ:
        os.environ["PYOPENGL_PLATFORM"] = "egl"

    import pyrender
    import trimesh

    h, w = frame.shape[:2]
    image = frame.astype(np.float32) / 255.0

    # Append watertight faces
    full_faces = np.concatenate([faces, _MANO_WATERTIGHT_FACES], axis=0)
    faces_left = full_faces[:, [0, 2, 1]]

    if is_right_list is None:
        is_right_list = [True] * len(vertices_list)

    own_renderer = renderer is None
    if own_renderer:
        renderer = make_offscreen_renderer(w, h)
    # try/finally guarantees the EGL/OpenGL context is released even if scene
    # construction or render() raises (otherwise GPU contexts leak per frame).
    try:
        scene = pyrender.Scene(bg_color=[0, 0, 0, 0.0], ambient_light=(0.3, 0.3, 0.3))

        for verts, cam_t, is_right in zip(vertices_list, cam_t_list, is_right_list):
            vertex_colors = np.tile(
                np.array([*mesh_color, 1.0], dtype=np.float32), (verts.shape[0], 1)
            )
            f = full_faces if is_right else faces_left
            mesh = trimesh.Trimesh(
                verts.copy() + cam_t.copy(), f.copy(), vertex_colors=vertex_colors
            )
            rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
            mesh.apply_transform(rot)
            scene.add(pyrender.Mesh.from_trimesh(mesh))

        camera_pose = np.eye(4)
        camera = pyrender.IntrinsicsCamera(
            fx=focal_length, fy=focal_length, cx=w / 2.0, cy=h / 2.0, zfar=1e12
        )
        scene.add(camera, pose=camera_pose)

        for node in _create_raymond_lights():
            scene.add_node(node)

        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0
    finally:
        if own_renderer:
            renderer.delete()

    valid_mask = color[:, :, 3:4]
    output = color[:, :, :3] * valid_mask + (1 - valid_mask) * image[:, :, ::-1]
    return (output[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8)


def render_smplx_body(
    frame: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    cam_t: np.ndarray,
    focal_length: float = 5000.0,
    mesh_color: tuple[float, float, float] = (0.7, 0.7, 0.8),
    renderer=None,
) -> np.ndarray:
    """Render an SMPL-X body mesh onto a video frame.

    Args:
        frame: BGR ``(H, W, 3)`` uint8 frame. Not modified in-place.
        vertices: ``(10475, 3)`` vertex array (possibly with masked faces).
        faces: ``(F, 3)`` face array from the SMPL-X model (may be masked).
        cam_t: ``(3,)`` camera translation.
        focal_length: Camera focal length in pixels.
        mesh_color: RGB base colour for the mesh (0-1 scale).
        renderer: Optional pre-created ``OffscreenRenderer`` (see
            :func:`make_offscreen_renderer`) to reuse across frames. When
            ``None`` a renderer is created and deleted for this call.

    Returns:
        Composited BGR ``(H, W, 3)`` uint8 frame.
    """
    if "PYOPENGL_PLATFORM" not in os.environ:
        os.environ["PYOPENGL_PLATFORM"] = "egl"

    import pyrender
    import trimesh

    h, w = frame.shape[:2]
    image = frame.astype(np.float32) / 255.0

    own_renderer = renderer is None
    if own_renderer:
        renderer = make_offscreen_renderer(w, h)
    # try/finally guarantees the EGL/OpenGL context is released even if scene
    # construction or render() raises (otherwise GPU contexts leak per frame).
    try:
        scene = pyrender.Scene(bg_color=[0, 0, 0, 0.0], ambient_light=(0.3, 0.3, 0.3))

        vertex_colors = np.tile(
            np.array([*mesh_color, 1.0], dtype=np.float32), (vertices.shape[0], 1)
        )
        mesh = trimesh.Trimesh(
            vertices.copy() + cam_t.copy(), faces.copy(), vertex_colors=vertex_colors
        )
        rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
        mesh.apply_transform(rot)
        scene.add(pyrender.Mesh.from_trimesh(mesh))

        camera_pose = np.eye(4)
        camera = pyrender.IntrinsicsCamera(
            fx=focal_length, fy=focal_length, cx=w / 2.0, cy=h / 2.0, zfar=1e12
        )
        scene.add(camera, pose=camera_pose)

        for node in _create_raymond_lights():
            scene.add_node(node)

        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0
    finally:
        if own_renderer:
            renderer.delete()

    valid_mask = color[:, :, 3:4]
    output = color[:, :, :3] * valid_mask + (1 - valid_mask) * image[:, :, ::-1]
    return (output[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8)


def render_flame_face(
    frame: np.ndarray,
    vertices_list: list[np.ndarray],
    faces: np.ndarray,
    cam_t_list: list[np.ndarray],
    focal_length: float = 5000.0,
    mesh_color: tuple[float, float, float] = (0.9, 0.8, 0.7),
    renderer=None,
) -> np.ndarray:
    """Render FLAME face meshes onto a video frame.

    Args:
        frame: BGR ``(H, W, 3)`` uint8 frame.
        vertices_list: List of ``(5023, 3)`` vertex arrays per detection.
        faces: ``(F, 3)`` face array from the FLAME model.
        cam_t_list: List of ``(3,)`` camera translation arrays in
            image-natural coords (positive depth, image-y-down).
        focal_length: Camera focal length in pixels.
        mesh_color: RGB base colour for the mesh (0-1 scale).
        renderer: Optional pre-created ``OffscreenRenderer`` (see
            :func:`make_offscreen_renderer`) to reuse across frames. When
            ``None`` a renderer is created and deleted for this call.

    Returns:
        Composited BGR ``(H, W, 3)`` uint8 frame.

    Notes:
        Unlike the MANO/SMPL-X renderers, we do **not** apply a 180° X
        rotation to the (verts + cam_t) bundle. Doing so flips the canonical
        FLAME Y axis (rendering the head upside-down) and places the back of
        the head closer to the camera than the nose (rendering the back of
        the head instead of the face). Instead, we keep canonical FLAME
        oriented as-is (+Y up, +Z forward) and convert the image-space
        camera translation into pyrender's OpenGL frame (+Y up,
        camera at origin looking toward -Z) by negating ``cam_t.y`` and
        ``cam_t.z`` before adding it to the vertices.
    """
    if "PYOPENGL_PLATFORM" not in os.environ:
        os.environ["PYOPENGL_PLATFORM"] = "egl"

    import pyrender
    import trimesh

    h, w = frame.shape[:2]
    image = frame.astype(np.float32) / 255.0

    own_renderer = renderer is None
    if own_renderer:
        renderer = make_offscreen_renderer(w, h)
    # try/finally guarantees the EGL/OpenGL context is released even if scene
    # construction or render() raises (otherwise GPU contexts leak per frame).
    try:
        scene = pyrender.Scene(bg_color=[0, 0, 0, 0.0], ambient_light=(0.3, 0.3, 0.3))

        # Map image-natural cam_t (image-y-down, +Z = depth into scene) into
        # pyrender OpenGL camera space (image-y-up, -Z = into scene). See note
        # in the docstring — this replaces the 180° X-rotation used by the
        # MANO/SMPL-X renderers, which is wrong for FLAME.
        cam_t_flip = np.array([1.0, -1.0, -1.0], dtype=np.float32)

        for verts, cam_t in zip(vertices_list, cam_t_list):
            vertex_colors = np.tile(
                np.array([*mesh_color, 1.0], dtype=np.float32), (verts.shape[0], 1)
            )
            positioned = verts + (cam_t * cam_t_flip)
            mesh = trimesh.Trimesh(positioned, faces.copy(), vertex_colors=vertex_colors)
            scene.add(pyrender.Mesh.from_trimesh(mesh))

        camera_pose = np.eye(4)
        camera = pyrender.IntrinsicsCamera(
            fx=focal_length, fy=focal_length, cx=w / 2.0, cy=h / 2.0, zfar=1e12
        )
        scene.add(camera, pose=camera_pose)

        for node in _create_raymond_lights():
            scene.add_node(node)

        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0
    finally:
        if own_renderer:
            renderer.delete()

    valid_mask = color[:, :, 3:4]
    output = color[:, :, :3] * valid_mask + (1 - valid_mask) * image[:, :, ::-1]
    return (output[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8)
