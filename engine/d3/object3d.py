"Object3D - 3D object that can be loaded, positioned, rotated, and scaled."
import hashlib
import numpy as np
import trimesh
from typing import Tuple, Optional, TYPE_CHECKING

from engine.component import Component
from engine.gameobject import GameObject
from trimesh.visual.texture import TextureVisuals
from engine.types import ColorType
from engine.graphics.material import Material, LitMaterial
from engine.graphics.textures import ModelTexture, build_model_texture, generate_uvs, to_rgba8
from engine.log import log_ignored

if TYPE_CHECKING:
    import moderngl
    from .window import Window3D


_MODEL_SEARCH_ROOTS: list = []


def set_model_search_roots(roots) -> None:
    """Directories searched for relative model paths stored in scene files."""
    _MODEL_SEARCH_ROOTS[:] = [str(r) for r in roots if r]


def _resolve_model_path(filename: str) -> str:
    """Find a model file stored relative to a project or its assets folder."""
    import os
    if not filename or os.path.isabs(filename) or os.path.exists(filename):
        return filename
    candidates = []
    for root in _MODEL_SEARCH_ROOTS:
        candidates.append(os.path.join(root, filename))
    try:
        from engine.resources import Resources
        assets = Resources.get_assets_path()
        candidates.append(os.path.join(str(assets.parent), filename))
        norm = filename.replace("\\", "/")
        if norm.startswith("assets/"):
            candidates.append(os.path.join(str(assets), norm[len("assets/"):]))
        else:
            candidates.append(os.path.join(str(assets), norm))
    except Exception:
        log_ignored("object3d: model search roots")
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return filename


try:
    import importlib.util as _ilu
    _HAS_SCIPY = _ilu.find_spec("scipy") is not None
except (ImportError, ValueError):
    _HAS_SCIPY = False


def _compute_vertex_normals(mesh) -> np.ndarray:
    """Angle-weighted vertex normals in NumPy, matching trimesh without scipy."""
    count = len(mesh.vertices)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    angles = np.asarray(mesh.face_angles, dtype=np.float64)
    ok = (normals * normals).sum(axis=1) > 0.5
    faces, normals, angles = faces[ok], normals[ok], angles[ok]
    idx = faces.ravel()
    w = angles.ravel()
    if not w.all():
        total = np.bincount(idx, weights=w, minlength=count)
        w = np.where(total[idx] > 0.0, w, 1.0)
    weighted = np.repeat(normals, 3, axis=0) * w[:, None]
    out = np.stack([np.bincount(idx, weights=weighted[:, i], minlength=count) for i in range(3)], axis=1)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(length > 1e-13, out / np.maximum(length, 1e-13), 0.0)


def _vertex_normals(mesh):
    """Vertex normals of a mesh. Without scipy, trimesh logs a traceback and falls
    back to a slow loop, so compute and store them here instead."""
    if not _HAS_SCIPY and isinstance(mesh, trimesh.Trimesh) and len(mesh.faces):
        cache = getattr(mesh, "_cache", None)
        cached = cache.cache.get("vertex_normals") if hasattr(cache, "cache") else None
        if cached is None or len(cached) != len(mesh.vertices):
            mesh.vertex_normals = _compute_vertex_normals(mesh)
    return mesh.vertex_normals


def _material_image(material):
    img = getattr(material, "baseColorTexture", None)
    if img is None:
        img = getattr(material, "image", None)
    return img


def _rgba_factor(value) -> np.ndarray:
    c = np.asarray(value, dtype=np.float32).reshape(-1)
    if c.size and c.max() > 1.0:
        c = c / 255.0
    if c.size == 3:
        c = np.append(c, 1.0).astype(np.float32)
    return c[:4] if c.size >= 4 else np.ones(4, dtype=np.float32)


class Object3D(Component):
    # Class-level default so the cache is safe to read on instances built by
    # deserialization paths that bypass __init__.
    _bounds_cache = None

    def __init__(
        self,
        filename: Optional[str] = None,
        color: Optional[ColorType] = None,
        cast_shadows: bool = True,
        receive_shadows: bool = True,
    ):
        super().__init__()
        # ---------------- Geometry ----------------
        self._trimesh: Optional[trimesh.Trimesh] = None

        self._local_min = None
        self._local_max = None
        self._local_radius = None
        # (transform version, local radius, center, radius) — see get_world_bounding_sphere
        self._bounds_cache = None

        # Geometry source tracking (for serialization)
        self._source_type = "none"  # none | file | primitive
        self._source_path: Optional[str] = None
        self._primitive_type: Optional[str] = None
        self._primitive_params: dict = {}

        # Texture support (for GLTF etc)
        self._uses_texture = False
        self._texture_image = None
        self._uv = None

        # ---------------- Misc ----------------
        c = color if color is not None else (1, 1, 1)
        c = np.array(c, dtype=np.float32)
        if c.max() > 1.0:
            c /= 255.0
        if len(c) == 3:
            c = np.append(c, 1.0)
        self._color = c
        self._visible = True
        self.material: Material = LitMaterial(color=c)
        
        # Shadow properties
        self.cast_shadows = cast_shadows
        self.receive_shadows = receive_shadows

        # GPU handles (initialized later)
        self._vbo = None
        self._vao = None
        self._gpu_initialized = False

        # Mesh identity for batching/instancing
        self._mesh_key = None
        self._mesh = None

        if filename:
            self.load(filename)
    def load(self, filename: str):
        # Load with trimesh for full support including colors
        self._load_with_trimesh(_resolve_model_path(filename))
        if getattr(self, "_gl_texture", None) is not None:
            self._gl_texture = None
        self._loaded_uses_texture = bool(self._uses_texture)
        # Post-processing
        self._post_process_geometry(filename)

        # Track geometry source
        self._source_type = "file"
        self._source_path = filename
        self._primitive_type = None
        self._primitive_params = {}

    def _after_deserialize(self) -> None:
        # The saved flag may come from an older loader that enabled texture
        # sampling for opaque textures whose colours are already in the vertices.
        if getattr(self, "_source_type", None) == "file":
            self._uses_texture = bool(getattr(self, "_loaded_uses_texture", self._uses_texture))

    def _post_process_geometry(self, geometry_name: str):
        if self.mesh is not None and len(self.mesh.vertices) > 0:
            self._local_min = self.mesh.vertices.min(axis=0)
            self._local_max = self.mesh.vertices.max(axis=0)
            self._local_radius = np.linalg.norm(self.mesh.vertices, axis=1).max()

            # Ensure normals (trimesh computes lazily on .vertex_normals access)
            _ = _vertex_normals(self.mesh)
            if getattr(self, "_source_type", None) == "primitive" and getattr(self, "_primitive_type", None) == "sphere":
                # Sphere size comes from the transform; only the detail level changes the mesh.
                geometry_name = f"primitive_sphere_{int((self._primitive_params or {}).get('subdivisions', 2))}"
            self._mesh_key = ("geom", geometry_name)
            self._bounds_cache = None
            self._transform_dirty = True
            self._mark_colliders_dirty()

    def _load_with_trimesh(self, filename: str):
        try:
            loaded = trimesh.load(filename)
        except (ValueError, FileNotFoundError) as exc:
            import os
            if not isinstance(filename, (str, os.PathLike)) or os.path.exists(filename):
                raise
            from engine import errors as _err
            places = [os.path.abspath(filename)] + [os.path.join(r, str(filename)) for r in _MODEL_SEARCH_ROOTS]
            try:
                from engine.resources import Resources
                places.append(os.path.join(str(Resources.get_assets_path()), str(filename)))
            except Exception:
                log_ignored("object3d: asset path lookup")
            msg = (f"Model file not found: {filename} ({exc})."
                   + _err.file_hint(filename, places, (".obj", ".glb", ".gltf", ".fbx", ".stl", ".ply", ".dae")))
            if isinstance(exc, FileNotFoundError):
                raise FileNotFoundError(exc.errno or 2, msg, str(filename)) from None
            raise ValueError(msg) from None

        parts = None
        if isinstance(loaded, trimesh.Scene):
            if not _HAS_SCIPY:
                for g in loaded.geometry.values():
                    _vertex_normals(g)
            if len(loaded.geometry) > 1 or len(loaded.graph.nodes_geometry) > 1:
                parts = [g for g in loaded.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
            dumped = loaded.dump(concatenate=True)
            if dumped is None or (hasattr(dumped, "__len__") and len(dumped) == 0):
                geometries = list(loaded.geometry.values())
                if not geometries:
                    raise ValueError(f"No geometry found in {filename}")
                mesh = trimesh.util.concatenate(geometries)
            else:
                mesh = dumped
        else:
            mesh = loaded

        self.mesh = mesh

        self._uses_texture = False
        self._texture_image = None
        self._uv = None

        if not hasattr(mesh, "visual"):
            return

        if parts and len(parts) > 1 and self._load_multipart_texture(mesh, parts):
            return

        visual = mesh.visual

        # Vertex colors path (unified normalize/pad)
        if (
            hasattr(visual, "vertex_colors")
            and visual.vertex_colors is not None
            and len(visual.vertex_colors) == len(mesh.vertices)
        ):
            colors = visual.vertex_colors.astype(np.float32)
            if colors.max() > 1.0:
                colors /= 255.0
            if colors.shape[1] == 3:
                colors = np.pad(colors, ((0, 0), (0, 1)), constant_values=1.0)
            mesh.visual.vertex_colors = colors
            return

        # Textured path - always generate vertex colors from texture as fallback
        if isinstance(visual, TextureVisuals):
            material = visual.material
            uv = visual.uv
            img = _material_image(material)

            if img is not None and uv is not None:
                img_arr = to_rgba8(img)
                is_valid_texture = self._is_valid_texture(img_arr)

                # Baked vertex colors stay on the mesh for CPU-side users and as a fallback.
                self._generate_vertex_colors_from_texture(mesh, img_arr, uv)

                uv = np.asarray(uv, dtype=np.float32)
                if is_valid_texture and len(uv) in (len(mesh.vertices), len(mesh.faces) * 3):
                    tex, tint = self._prepare_model_image(material, img_arr)
                    built = build_model_texture([(tex, uv, np.tile(tint, (len(mesh.vertices), 1)))])
                    self._uses_texture = True
                    self._texture_image = built[0]
                    self._uv = built[1]
                return

        material = getattr(visual, 'material', None)
        if material is not None:
            # Try various material color attributes
            base = getattr(material, 'baseColor', None)
            if base is None:
                base = getattr(material, 'main_color', None)
            if base is None:
                base = getattr(material, 'baseColorFactor', None)
            if base is None:
                base = getattr(material, 'diffuse', [1.0, 1.0, 1.0, 1.0])
                
            base = np.array(base, dtype=np.float32)
            # Normalize if needed (trimesh often uses 0-255 for main_color)
            if base.max() > 1.0:
                base /= 255.0
                
            if len(base) == 3:
                base = np.append(base, 1.0)
            colors = np.full((len(mesh.vertices), 4), base, dtype=np.float32)
            mesh.visual.vertex_colors = colors

    @staticmethod
    def _prepare_model_image(material, img_arr: np.ndarray):
        """Apply the glTF alpha mode. Returns (image, tint)."""
        mode = str(getattr(material, "alphaMode", None) or "OPAQUE").upper()
        img = img_arr.copy()
        if mode == "MASK":
            cutoff = getattr(material, "alphaCutoff", None)
            cutoff = 0.5 if cutoff is None else float(cutoff)
            img[..., 3] = np.where(img[..., 3] >= cutoff * 255.0, 255, 0)
        elif mode != "BLEND":
            img[..., 3] = 255  # glTF ignores texture alpha on opaque materials
        factor = getattr(material, "baseColorFactor", None)
        tint = np.ones(4, dtype=np.float32) if factor is None else _rgba_factor(factor)
        if mode != "BLEND":
            tint = tint.copy()
            tint[3] = 1.0
        return img, tint

    def _load_multipart_texture(self, mesh, parts) -> bool:
        """Give a merged multi-part model one shared texture or atlas."""
        if sum(len(p.vertices) for p in parts) != len(mesh.vertices):
            return False
        entries, baked, any_tex = [], [], False
        cache = {}
        for p in parts:
            n = len(p.vertices)
            visual = p.visual
            material = getattr(visual, "material", None)
            img = _material_image(material) if isinstance(visual, TextureVisuals) else None
            uv = getattr(visual, "uv", None)
            entry = None
            if img is not None and uv is not None and len(uv) == n:
                key = id(material)
                if key not in cache:
                    arr = to_rgba8(img)
                    cache[key] = (arr, self._prepare_model_image(material, arr) if self._is_valid_texture(arr) else None)
                arr, prepared = cache[key]
                uv = np.asarray(uv, dtype=np.float32)
                h, w = arr.shape[:2]
                xs = np.clip(((uv[:, 0] % 1.0) * (w - 1)).astype(int), 0, w - 1)
                ys = np.clip(((1 - uv[:, 1] % 1.0) * (h - 1)).astype(int), 0, h - 1)
                colors = arr[ys, xs].astype(np.float32) / 255.0
                colors[:, 3] = 1.0
                if prepared is not None:
                    entry = (prepared[0], uv, np.tile(prepared[1], (n, 1)))
                    any_tex = True
            elif material is not None:
                base = getattr(material, "main_color", None)
                colors = np.tile(_rgba_factor([1.0, 1.0, 1.0, 1.0] if base is None else base), (n, 1))
            elif getattr(visual, "kind", None) in ("vertex", "face"):
                colors = np.asarray(visual.vertex_colors, dtype=np.float32) / 255.0
            else:
                colors = np.ones((n, 4), dtype=np.float32)
            baked.append(colors)
            entries.append(entry or (None, None, colors))
        if not any_tex:
            return False
        built = build_model_texture(entries)
        if built is None:
            return False
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=np.vstack(baked))
        self._uses_texture = True
        self._texture_image, self._uv = built
        return True

    def _is_valid_texture(self, img_arr: np.ndarray) -> bool:
        """Check if a texture is valid (not a placeholder or empty)."""
        if img_arr is None or img_arr.size == 0:
            return False

        # Check if all pixels are the same (placeholder texture)
        if len(img_arr.shape) >= 3:
            pixels = img_arr.reshape(-1, img_arr.shape[-1])
        else:
            pixels = img_arr.reshape(-1)

        if len(pixels) > 65536:
            # A sample is enough to tell a real image from a flat placeholder.
            pixels = pixels[:: max(1, len(pixels) // 65536)]
        unique_pixels = np.unique(pixels, axis=0)

        # If only 1-2 unique colors and one is transparent, it's likely a placeholder
        if len(unique_pixels) <= 2:
            # Check if any pixel is fully transparent
            if len(unique_pixels.shape) > 1 and unique_pixels.shape[-1] >= 4:
                for pixel in unique_pixels:
                    if pixel[-1] == 0:  # Alpha is 0
                        return False
            # Check if it's a solid color placeholder (very small texture with uniform color)
            if img_arr.shape[0] <= 16 or img_arr.shape[1] <= 16:
                return False

        # Check if the texture is mostly transparent (e.g. broken or empty texture)
        if len(img_arr.shape) >= 3 and img_arr.shape[-1] == 4:
            alpha_channel = img_arr[..., 3]
            # If more than 90% of the texture is fully transparent, consider it invalid
            if (alpha_channel == 0).mean() > 0.9:
                return False

        return True

    def _generate_vertex_colors_from_texture(self, mesh, img_arr: np.ndarray, uv: np.ndarray):
        """Generate vertex colors by sampling the texture at UV coordinates."""
        if img_arr.ndim == 2:
            img_arr = np.stack([img_arr] * 3, axis=2)

        img = img_arr.astype(np.float32) / 255.0
        h, w = img.shape[:2]
        channels = img.shape[2] if img.ndim == 3 else 1

        def _sample_batch(uv_coords: np.ndarray) -> np.ndarray:
            """Vectorised texture lookup for an (N, 2) UV array -> (N, 4) RGBA."""
            us = uv_coords[:, 0] % 1.0
            vs = uv_coords[:, 1] % 1.0
            xs = np.clip((us * (w - 1)).astype(int), 0, w - 1)
            ys = np.clip(((1 - vs) * (h - 1)).astype(int), 0, h - 1)
            sampled = img[ys, xs]  # (N, channels)
            if channels == 3:
                rgba = np.ones((len(sampled), 4), dtype=np.float32)
                rgba[:, :3] = sampled
            else:
                rgba = sampled.copy()
                rgba[:, 3] = 1.0  # force alpha to 1.0
            return rgba

        num_uv = len(uv)
        num_vertices = len(mesh.vertices)
        num_faces = len(mesh.faces)

        if num_uv == num_vertices:
            v_colors = _sample_batch(uv)
        elif num_uv == num_faces * 3:
            face_arr = np.asarray(mesh.faces, dtype=np.intp)  # (F, 3)
            uv_indices = np.arange(num_faces * 3)
            vert_indices = face_arr.ravel()  # (F*3,)
            sampled = _sample_batch(uv[uv_indices])  # (F*3, 4)
            v_colors = np.zeros((num_vertices, 4), dtype=np.float32)
            counts = np.zeros(num_vertices, dtype=np.float32)
            np.add.at(v_colors, vert_indices, sampled)
            np.add.at(counts, vert_indices, 1.0)
            mask = counts > 0
            v_colors[mask] /= counts[mask, np.newaxis]
            v_colors[~mask] = [1, 1, 1, 1]
        else:
            v_colors = np.ones((num_vertices, 4), dtype=np.float32)

        mesh.visual.vertex_colors = v_colors

    # Dirty flag helper (marks transform dirty + colliders for runtime update)
    # =========================================================================
    # Position properties
    # =========================================================================
    def _mark_colliders_dirty(self) -> None:
        """Mark any 3D colliders on this GameObject dirty after geometry changes."""
        go = getattr(self, "game_object", None)
        if go is None:
            return
        from engine.d3.physics.collider import Collider3D
        for col in go.get_components(Collider3D):
            col._mark_bounds_dirty()

    @property
    def mesh(self) -> Optional[trimesh.Trimesh]:
        return getattr(self, "_trimesh", None)

    @mesh.setter
    def mesh(self, value: Optional[trimesh.Trimesh]):
        self._trimesh = value
        if value is not None and hasattr(value, "vertices") and len(value.vertices) > 0:
            self._local_min = value.vertices.min(axis=0)
            self._local_max = value.vertices.max(axis=0)
            self._local_radius = np.linalg.norm(value.vertices, axis=1).max()
        else:
            self._local_min = None
            self._local_max = None
            self._local_radius = None
        self._bounds_cache = None
        self._transform_dirty = True
        self._mark_colliders_dirty()

    @property
    def vertices(self):
        # Delegate to trimesh
        return self.mesh.vertices if self.mesh is not None else None

    @vertices.setter
    def vertices(self, v):
        # Update trimesh mesh
        if self.mesh is None:
            self.mesh = trimesh.Trimesh(vertices=v)
        else:
            self.mesh.vertices = v
        self._local_min = self.mesh.vertices.min(axis=0)
        self._local_max = self.mesh.vertices.max(axis=0)
        self._local_radius = np.linalg.norm(self.mesh.vertices, axis=1).max()
        self._mesh_key = None
        self._bounds_cache = None
        self._transform_dirty = True
        self._mark_colliders_dirty()
    
    # =========================================================================
    # Appearance properties
    # =========================================================================
    
    @property
    def color(self) -> Tuple[float, float, float]:
        """Get color as tuple."""
        return tuple(self.material.color_vec4[:3])
    
    @color.setter
    def color(self, value: ColorType):
        """Set color."""
        self.material.color = value
    
    @property
    def visible(self) -> bool:
        """Is object visible?"""
        return self._visible
    
    @visible.setter
    def visible(self, value: bool):
        """Set visibility."""
        self._visible = value

    def show(self):
        """Make object visible."""
        self._visible = True
    
    def hide(self):
        """Make object invisible."""
        self._visible = False

    # Mesh identity for caching/instancing
    def get_mesh_key(self):
        if self._mesh_key is not None:
            return self._mesh_key

        if self.mesh is None:
            return None

        h = hashlib.blake2b(digest_size=16)
        h.update(self.mesh.vertices.tobytes())
        h.update(self.mesh.faces.tobytes())
        # Everything uploaded to the GPU belongs in the key, or meshes that differ
        # only in colors, UVs or normals would share one vertex buffer.
        visual = getattr(self.mesh, "visual", None)
        kind = getattr(visual, "kind", None)
        h.update(repr((self._source_type == "primitive", kind)).encode())
        if kind in ("vertex", "face"):
            h.update(np.asarray(visual.vertex_colors).tobytes())
        for extra in (getattr(visual, "uv", None), getattr(self, "_uv", None),
                      getattr(getattr(self, "_texture_image", None), "tint", None),
                      _vertex_normals(self.mesh)):
            h.update(b"|")
            if extra is not None:
                h.update(np.asarray(extra).tobytes())
        self._mesh_key = ("geom", h.hexdigest())
        return self._mesh_key
    
    # =========================================================================
    # Model matrix (for rendering; no collider)
    # =========================================================================
    
    def get_model_matrix(self) -> np.ndarray:
        return self.game_object.transform.get_model_matrix()

    def get_world_bounding_sphere(self) -> Tuple[np.ndarray, float]:
        """
        World-space bounding sphere (center, radius) for frustum culling.

        Uses local mesh radius scaled by max axis scale + world position.
        """
        go = self.game_object
        if go is None or go.transform is None:
            return np.zeros(3, dtype=np.float32), 1.0

        # Culling asks every visible object for this every frame, so cache it
        # against the transform's version counter: a static object computes it
        # once, a moving one once per move.
        transform = go.transform
        version = getattr(transform, '_version', None)
        cached = self._bounds_cache
        if (
            cached is not None
            and version is not None
            and cached[0] == version
            and cached[1] is self._local_radius
        ):
            return cached[2], cached[3]

        # Built from plain tuples: np.asarray() on a Vector3 goes through the
        # sequence protocol, and np.max(np.abs(...)) on three numbers costs far
        # more than max()/abs() do.  This runs for every visible object on every
        # frame it moves, so the constant factor matters.
        try:
            px, py, pz = transform.world_position.to_tuple()
            sx, sy, sz = transform.world_scale.to_tuple()
            max_s = max(abs(sx), abs(sy), abs(sz))
            pos = np.array((px, py, pz), dtype=np.float32)
        except AttributeError:
            # Not a Vector3 (plain sequence / ndarray): fall back to numpy.
            pos = np.asarray(transform.world_position, dtype=np.float32).reshape(3)
            scale = np.asarray(transform.world_scale, dtype=np.float32).reshape(3)
            max_s = float(np.max(np.abs(scale))) if scale.size else 1.0

        r = float(self._local_radius) if self._local_radius is not None else 1.0
        radius = r * max_s * 1.05  # small pad for non-uniform scale / rotation
        self._bounds_cache = (version, self._local_radius, pos, radius)
        return pos, radius

    # GPU helper for moderngl rendering
    def _get_flattened_geometry(self):
        if self.mesh is None:
            return None, None, None, None

        # Flatten using trimesh data (ensures correct colors from visual)
        faces = self.mesh.faces
        flat_vertices = self.mesh.vertices[faces.flatten()]
        flat_normals = _vertex_normals(self.mesh)[faces.flatten()]
        
        # Get colors from trimesh visual (fixed extraction + normalize 0-255->0-1)
        visual = self.mesh.visual
        idx = faces.flatten()
        tex = getattr(self, "_texture_image", None)
        tint = tex.tint if isinstance(tex, ModelTexture) and getattr(self, "_uses_texture", False) else None
        if tint is not None and len(tint) == len(self.mesh.vertices):
            # The texture supplies the color; multiplying in the baked copy would darken it.
            flat_colors = tint[idx]
        elif self._source_type == "primitive":
            flat_colors = np.ones((len(flat_vertices), 4), dtype=np.float32)
        elif hasattr(visual, "vertex_colors") and visual.vertex_colors is not None:
            flat_colors = visual.vertex_colors[idx].astype(np.float32)
            if flat_colors.max() > 1.0:
                flat_colors /= 255.0
        else:
            flat_colors = np.ones((len(flat_vertices), 4), dtype=np.float32)

        uv = getattr(visual, "uv", None)
        own_uv = getattr(self, "_uv", None)
        if own_uv is not None and (uv is None or tint is not None):
            uv = own_uv
        if uv is not None and len(uv) == len(self.mesh.vertices):
            flat_uvs = uv[idx]
        elif uv is not None and len(uv) == len(faces) * 3:
            flat_uvs = uv
        elif uv is not None:
            flat_uvs = np.zeros((len(flat_vertices), 2), dtype=np.float32)
        else:
            # Box or sphere mapping, so a material color_map works on any mesh.
            spherical = getattr(self, "_primitive_type", None) == "sphere"
            flat_uvs = generate_uvs(flat_vertices, flat_normals, spherical)

        return flat_vertices, flat_normals, flat_colors, flat_uvs

    # =========================================================================
    # GPU methods (called by renderer)
    # =========================================================================
    
    def _init_gpu(self, ctx: 'moderngl.Context', program: 'moderngl.Program'):
        """Initialize GPU resources. Called by renderer."""
        flat_vertices, flat_normals, flat_colors, flat_uvs = self._get_flattened_geometry()
        
        if flat_vertices is None:
             raise RuntimeError("Object has no geometry loaded")
        
        # Interleave data
        vertex_data = np.hstack([flat_vertices, flat_normals, flat_colors, flat_uvs]).astype(np.float32)
        
        # Create GPU buffers
        self._vbo = ctx.buffer(vertex_data.tobytes())
        self._vao = ctx.vertex_array(
            program,
            [(self._vbo, '3f 3f 4f 2f', 'in_position', 'in_normal', 'in_color', 'in_uv')]
        )
        self._gpu_initialized = True
    
    def _release_gpu(self):
        """Release GPU resources."""
        if self._vao:
            self._vao.release()
            self._vao = None
        if self._vbo:
            self._vbo.release()
            self._vbo = None
        self._gpu_initialized = False

    def _rotation_matrix(self):
        return self.game_object.transform._local_quaternion.to_rotation_matrix()

    def __repr__(self):
        return f"Object3D(mesh={self._mesh_key})"



# =============================================================================
# Primitive factory functions
# =============================================================================

def create_cube(size: float = 1.0, 
                position: Tuple[float, float, float] = (0, 0, 0),
                color: Optional[ColorType] = None) -> GameObject:
    go = GameObject()
    go.transform.position = position
    go.transform.scale = size
    obj = Object3D(color=color)
    go.add_component(obj)
    obj._source_type = "primitive"
    obj._primitive_type = "cube"
    obj._primitive_params = {"size": size}
    
    s = 1.0 / 2 # Size handled by scale
    vertices = np.array([
        [-s, -s,  s], [ s, -s,  s], [ s,  s,  s], [-s,  s,  s],
        [-s, -s, -s], [-s,  s, -s], [ s,  s, -s], [ s, -s, -s],
        [-s,  s, -s], [-s,  s,  s], [ s,  s,  s], [ s,  s, -s],
        [-s, -s, -s], [ s, -s, -s], [ s, -s,  s], [-s, -s,  s],
        [ s, -s, -s], [ s,  s, -s], [ s,  s,  s], [ s, -s,  s],
        [-s, -s, -s], [-s, -s,  s], [-s,  s,  s], [-s,  s, -s],
    ], dtype=np.float32)
    
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [8, 9, 10], [8, 10, 11],
        [12, 13, 14], [12, 14, 15],
        [16, 17, 18], [16, 18, 19],
        [20, 21, 22], [20, 22, 23],
    ], dtype=np.int32)
    
    obj.mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    obj._post_process_geometry(f"primitive_cube_1")
    
    return go

def create_sphere(radius: float = 1.0, 
                  subdivisions: int = 2,
                  position: Tuple[float, float, float] = (0, 0, 0),
                  color: Optional[ColorType] = None) -> GameObject:
    go = GameObject()
    go.transform.position = position
    go.transform.scale = radius
    obj = Object3D(color=color)
    go.add_component(obj)
    obj._source_type = "primitive"
    obj._primitive_type = "sphere"
    obj._primitive_params = {"radius": radius, "subdivisions": subdivisions}
    
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    mesh.vertex_normals = np.asarray(mesh.vertices, dtype=np.float64)  # unit sphere
    obj.mesh = mesh
    obj._post_process_geometry(f"primitive_sphere_{subdivisions}")
    return go

def create_plane(width: float = 10.0, 
                 height: float = 10.0,
                 position: Tuple[float, float, float] = (0, 0, 0),
                 color: Optional[ColorType] = None) -> GameObject:
    go = GameObject()
    go.transform.position = position
    go.transform.scale_xyz = (width, 1.0, height)
    obj = Object3D(color=color)
    go.add_component(obj)
    obj._source_type = "primitive"
    obj._primitive_type = "plane"
    obj._primitive_params = {"width": width, "height": height}
    
    w, h = 1.0 / 2, 1.0 / 2
    vertices = np.array([
        [-w, 0, -h],
        [ w, 0, -h],
        [ w, 0,  h],
        [-w, 0,  h],
    ], dtype=np.float32)
    
    faces = np.array([
        [0, 2, 1],
        [0, 3, 2],
    ], dtype=np.int32)

    obj.mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    obj._post_process_geometry(f"primitive_plane_1_1")

    return go
