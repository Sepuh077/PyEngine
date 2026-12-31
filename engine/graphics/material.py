from typing import Optional, List, Dict, Any, Type
import json
import os
import numpy as np
from engine.types import Color, ColorType

# Material file extension
MATERIAL_FILE_EXT = ".mat3d"


class Material:
    """Base class for all materials."""
    # Base color texture: an image path, PIL image or HxWx3/HxWx4 array. It is
    # multiplied with `color` and replaces a texture loaded with the model.
    color_map = None

    def __init__(self, color: ColorType = Color.WHITE, alpha: float = 1.0, color_map=None):
        self.color = color
        self.alpha = alpha
        if color_map is not None:
            self.color_map = color_map

    # =========================================================================
    # File Save/Load (for .mat3d files)
    # =========================================================================

    def save(self, path: str) -> None:
        """
        Save this material to a .mat3d file.
        
        Args:
            path: File path (will add .mat3d extension if not present)
        """
        if not path.endswith(MATERIAL_FILE_EXT):
            path = path + MATERIAL_FILE_EXT
        
        data = self._to_dict()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "Material":
        """
        Load a material from a .mat3d file.
        
        Args:
            path: File path to .mat3d file
            
        Returns:
            The loaded Material instance
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls._from_dict(data)
    
    def _to_dict(self) -> Dict[str, Any]:
        """Serialize material to dict for saving."""
        # Get all serializable attributes (skip private, GPU resources, etc.)
        skip_keys = {
            "_gl_texture", "_gpu_initialized", "_texture_image",
            "_mesh", "_vao", "_vbo"
        }
        state = {}
        for key, value in self.__dict__.items():
            if key.startswith("_") and key not in ("_skybox",):
                continue
            if key in skip_keys:
                continue
            state[key] = self._serialize_value(value)
        
        return {
            "__class__": self.__class__.__name__,
            "__module__": self.__class__.__module__,
            "state": state,
        }
    
    @staticmethod
    def _serialize_value(value: Any) -> Any:
        if isinstance(value, os.PathLike):
            return os.fspath(value)
        if hasattr(value, "convert") and hasattr(value, "mode"):
            value = np.array(value.convert("RGBA"), dtype=np.uint8)
        """Serialize a value to JSON-compatible form."""
        if isinstance(value, np.ndarray):
            return {"__type__": "ndarray", "value": value.tolist(), "dtype": str(value.dtype)}
        if isinstance(value, (Color, tuple, list)):
            return list(value)
        if isinstance(value, (np.float32, np.float64, np.int32, np.int64)):
            return value.item()
        return value
    
    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "Material":
        """Deserialize material from dict."""
        class_name = data.get("__class__", "LitMaterial")
        state = data.get("state", {})
        
        # Import the correct class
        if class_name == "ShaderMaterial":
            from engine.graphics.shader_material import ShaderMaterial
            return ShaderMaterial._from_material_dict(dict(state))
        elif class_name == "SkyboxMaterial":
            from engine.graphics.material import SkyboxMaterial
            mat = SkyboxMaterial()
        elif class_name == "LitMaterial":
            mat = LitMaterial()
        elif class_name == "PBRMaterial":
            mat = PBRMaterial()
        elif class_name == "UnlitMaterial":
            mat = UnlitMaterial()
        elif class_name == "SpecularMaterial":
            mat = SpecularMaterial()
        elif class_name == "EmissiveMaterial":
            mat = EmissiveMaterial()
        elif class_name == "TransparentMaterial":
            mat = TransparentMaterial()
        else:
            mat = LitMaterial()  # Fallback
        
        # Restore state
        for key, value in state.items():
            setattr(mat, key, cls._deserialize_value(value))
        
        return mat
    
    @staticmethod
    def _deserialize_value(value: Any) -> Any:
        """Deserialize a value from JSON form."""
        if isinstance(value, dict) and value.get("__type__") == "ndarray":
            return np.array(value["value"], dtype=value.get("dtype", None))
        return value

    @property
    def color_vec4(self) -> np.ndarray:
        # The renderer reads this several times per object per frame, and each
        # call otherwise allocates arrays and runs a max() reduction.  Colours
        # are immutable tuples in normal use, so an identity+value check on
        # (color, alpha) is enough to reuse the previous result; assigning a new
        # colour or alpha misses the check and recomputes.
        color = self.color
        cached = self.__dict__.get('_color_vec4_cache')
        if cached is not None and cached[0] is color and cached[1] == self.alpha:
            return cached[2]

        c = np.array(color, dtype=np.float32)
        if c.max() > 1.0:
            c /= 255.0
        if len(c) == 3:
            c = np.append(c, self.alpha)
        # Shared with every later caller, so make accidental in-place edits
        # fail loudly instead of silently poisoning the cache.
        c.flags.writeable = False
        self.__dict__['_color_vec4_cache'] = (color, self.alpha, c, tuple(c))
        return c

    @property
    def color_vec4_tuple(self) -> tuple:
        """``color_vec4`` as a plain tuple, for uniform writes and batch keys.

        Cached alongside the array so the renderer does not rebuild a 4-tuple
        from numpy scalars for every object, every frame.
        """
        cached = self.__dict__.get('_color_vec4_cache')
        if cached is not None and cached[0] is self.color and cached[1] == self.alpha:
            return cached[3]
        value = self.color_vec4  # refreshes the cache
        cached = self.__dict__.get('_color_vec4_cache')
        # A subclass that overrides color_vec4 may not populate the cache.
        return cached[3] if cached is not None else tuple(value)


class UnlitMaterial(Material):
    """Material that ignores lighting and is always visible with its color."""
    def __init__(self, color: ColorType = Color.WHITE, alpha: float = 1.0, color_map=None):
        super().__init__(color, alpha, color_map)


class LitMaterial(Material):
    """
    Physically-inspired lit material (GGX PBR-lite in the default pipeline).

    Optional maps:
      - color_map: path or numpy image for the base color (multiplied with color)
      - normal_map: path or numpy image for tangent-space normals
      - mra_map: packed metallic (R), roughness (G), AO (B)
    """
    def __init__(
        self,
        color: ColorType = Color.WHITE,
        alpha: float = 1.0,
        metallic: float = 0.0,
        roughness: float = 0.5,
        ao: float = 1.0,
        normal_map: Optional[str] = None,
        mra_map: Optional[str] = None,
        normal_scale: float = 1.0,
        color_map=None,
    ):
        super().__init__(color, alpha, color_map)
        self.metallic = float(metallic)
        self.roughness = float(roughness)
        self.ao = float(ao)
        self.normal_map = normal_map
        self.mra_map = mra_map
        self.normal_scale = float(normal_scale)
        # GPU caches (set by renderer)
        self._gl_normal_map = None
        self._gl_mra_map = None


class SpecularMaterial(Material):
    """Blinn-Phong material for metal and plastic (classic specular highlight)."""
    def __init__(self, color: ColorType = Color.WHITE, alpha: float = 1.0, 
                 specular_color: ColorType = Color.WHITE, shininess: float = 32.0,
                 normal_map: Optional[str] = None, normal_scale: float = 1.0,
                 color_map=None):
        super().__init__(color, alpha, color_map)
        self.specular_color = specular_color
        self.shininess = shininess
        self.normal_map = normal_map
        self.normal_scale = float(normal_scale)
        self._gl_normal_map = None

    @property
    def specular_vec3(self) -> np.ndarray:
        c = np.array(self.specular_color, dtype=np.float32)
        if c.max() > 1.0:
            c /= 255.0
        return c[:3]


class PBRMaterial(LitMaterial):
    """
    Explicit PBR material (same shader path as LitMaterial with metallic/roughness).

    Prefer this name when authoring metal/roughness assets.
    """
    def __init__(
        self,
        color: ColorType = Color.WHITE,
        alpha: float = 1.0,
        metallic: float = 0.0,
        roughness: float = 0.5,
        ao: float = 1.0,
        normal_map: Optional[str] = None,
        mra_map: Optional[str] = None,
        normal_scale: float = 1.0,
        color_map=None,
    ):
        super().__init__(
            color=color, alpha=alpha, metallic=metallic, roughness=roughness,
            ao=ao, normal_map=normal_map, mra_map=mra_map, normal_scale=normal_scale,
            color_map=color_map,
        )


class EmissiveMaterial(Material):
    """Material that glows and ignores lights around it."""
    def __init__(self, color: ColorType = Color.WHITE, alpha: float = 1.0, intensity: float = 1.0,
                 color_map=None):
        super().__init__(color, alpha, color_map)
        self.intensity = intensity


class TransparentMaterial(Material):
    """Material with explicit alpha transparency (lit with alpha blend)."""
    def __init__(
        self,
        color: ColorType = Color.WHITE,
        alpha: float = 0.5,
        metallic: float = 0.0,
        roughness: float = 0.5,
        color_map=None,
    ):
        super().__init__(color, alpha, color_map)
        self.metallic = float(metallic)
        self.roughness = float(roughness)
        self.ao = 1.0


class SkyboxMaterial(Material):
    """
    Skybox material for rendering a background environment around the camera.
    
    Can be assigned to Camera3D via the skybox inspector field.
    Supports either:
    - 6 separate cube map face textures
    - A single equirectangular texture (360° image)
    
    Example:
        # Create skybox with equirectangular texture
        skybox = SkyboxMaterial(texture_path="skybox.hdr")
        camera.skybox = skybox
        
        # Or create with 6 cubemap faces
        skybox = SkyboxMaterial(
            front="sky_front.png", back="sky_back.png",
            left="sky_left.png", right="sky_right.png",
            top="sky_top.png", bottom="sky_bottom.png"
        )
    """
    
    def __init__(self,
                 texture_path: Optional[str] = None,
                 front: Optional[str] = None,
                 back: Optional[str] = None,
                 left: Optional[str] = None,
                 right: Optional[str] = None,
                 top: Optional[str] = None,
                 bottom: Optional[str] = None,
                 color: ColorType = Color.WHITE):
        """
        Initialize skybox material.
        
        Args:
            texture_path: Path to equirectangular 360° texture (HDR or regular image)
            front/back/left/right/top/bottom: Paths to individual cubemap face textures
            color: Tint color for the skybox
        """
        super().__init__(color, 1.0)
        self.texture_path = texture_path  # Equirectangular texture
        self.front = front
        self.back = back
        self.left = left
        self.right = right
        self.top = top
        self.bottom = bottom
        
        # GPU resources (initialized on first render)
        self._gl_texture = None
        self._gpu_initialized = False
        
    @property
    def is_cubemap(self) -> bool:
        """Check if this skybox uses 6 cubemap faces."""
        return any([self.front, self.back, self.left, self.right, self.top, self.bottom])
    
    @property
    def has_texture(self) -> bool:
        """Check if this skybox has any texture source."""
        return self.texture_path is not None or self.is_cubemap
    
    def get_texture_paths(self) -> List[Optional[str]]:
        """Get list of texture paths in cubemap order: right, left, top, bottom, front, back."""
        return [self.right, self.left, self.top, self.bottom, self.front, self.back]
    
    # =========================================================================
    # Gradient Support (Unity-like procedural skybox)
    # =========================================================================
    
    @property
    def is_gradient(self) -> bool:
        """Check if this skybox uses a gradient (no textures)."""
        return (not self.has_texture and 
                hasattr(self, '_gradient_colors') and 
                self._gradient_colors is not None)
    
    @classmethod
    def create_gradient(
        cls,
        top_color: ColorType = (0.35, 0.55, 0.95),     # Sky blue
        middle_color: ColorType = (0.85, 0.90, 0.98),  # Soft horizon
        bottom_color: ColorType = (0.45, 0.35, 0.25),  # Ground tint
        alpha: float = 1.0
    ) -> "SkyboxMaterial":
        """
        Create a Unity-like gradient skybox.
        
        Args:
            top_color: Color at the top (sky)
            middle_color: Color at the horizon
            bottom_color: Color at the bottom (ground)
            alpha: Overall alpha
            
        Returns:
            SkyboxMaterial with gradient colors
            
        Example:
            skybox = SkyboxMaterial.create_gradient(
                top_color=(0.4, 0.6, 1.0),      # Sky blue
                middle_color=(1.0, 1.0, 1.0),    # White
                bottom_color=(0.4, 0.25, 0.1)    # Brown
            )
            camera.skybox = skybox
        """
        mat = cls(color=(1.0, 1.0, 1.0))
        # Store gradient colors for rendering
        mat._gradient_colors = {
            'top': top_color,
            'middle': middle_color,
            'bottom': bottom_color
        }
        mat.alpha = alpha
        return mat

    @classmethod
    def create_default(cls) -> "SkyboxMaterial":
        """Default procedural sky used for new 3D cameras (Unity-like gradient).

        Prefer this over a solid clear color so scenes look like an outdoor
        environment out of the box. Replace with a textured skybox or set
        ``camera.skybox = None`` + ``ClearFlags.SOLID_CLEAR`` for solid color.
        """
        return cls.create_gradient()
    
    def get_gradient_colors(self) -> Optional[dict]:
        """Get gradient colors if this is a gradient skybox."""
        return getattr(self, '_gradient_colors', None)
