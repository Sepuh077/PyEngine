"""
PyEngine Build System

This module provides the BuildSystem class for building PyEngine projects
into standalone executables.

Supported backends:
- pyinstaller: Easy, widely supported. We auto-add --collect-all + hidden-imports for Cython.
- nuitka: Generally more reliable with the engine's Cython .pyd modules. Recommended when using acceleration.

Usage:
    from engine.build import BuildSystem
    
    builder = BuildSystem(project_path=".", backend="pyinstaller")
    builder.build(onefile=True, debug=False)
"""
import json
import os
import sys
import subprocess
try:
    import tomllib
except ImportError:  # Python < 3.11
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None
import glob
import shutil
import argparse
from pathlib import Path
from typing import Dict, Any, Optional


class BuildSystem:
    """Build system for PyEngine projects.
    
    This class handles building PyEngine games into standalone executables
    using either PyInstaller or Nuitka as the backend.
    
    Attributes:
        project_path: Path to the project directory
        backend: Build backend to use ("pyinstaller" or "nuitka")
        config: Build configuration loaded from pyproject.toml
    
    Example:
        >>> builder = BuildSystem(Path("."), backend="pyinstaller")
        >>> builder.build(onefile=True, debug=False)
    """
    
    def __init__(self, project_path: Path, backend: str = "pyinstaller"):
        """Initialize the build system.
        
        Args:
            project_path: Path to the project directory
            backend: Build backend to use ("pyinstaller" or "nuitka")
        """
        self.project_path = Path(project_path).resolve()
        self.backend = backend
        self.config = self._load_config()
        # Splash settings forced for this build (see --no-splash / --splash-duration).
        self.splash_overrides: Dict[str, Any] = {}
        self._splash_files = []
    
    def _load_config(self) -> Dict[str, Any]:
        """Load build configuration from pyproject.toml.
        
        Returns:
            Dictionary containing build configuration
        """
        config_file = self.project_path / "pyproject.toml"
        defaults = {
            "entry_point": "main.py",
            "output_name": self.project_path.name,
            "icon": "",
            "include_assets": ["assets/", "scenes/", "scripts/", "settings.py"],
            "exclude_modules": ["pytest", "PySide6"],
        }
        if not config_file.exists():
            return defaults

        if tomllib is None:
            print("Warning: tomllib/tomli not available; using build defaults.")
            return defaults
        with open(config_file, "rb") as f:
            data = tomllib.load(f)

        config = data.get("tool", {}).get("pyengine", {}).get("build", {})
        # Merge with defaults so missing keys fall back gracefully
        for key, value in defaults.items():
            config.setdefault(key, value)

        return config
    
    UI_EXTENSIONS = (".html", ".htm", ".css")
    _UI_SKIP_DIRS = {"venv", "env", ".venv", ".git", "__pycache__", "build", "dist",
                     "node_modules", "htmlcov", "site-packages", ".idea", ".vscode"}

    def ui_assets(self):
        """HTML/CSS UI files in the project that include_assets does not cover."""
        if not self.config.get("include_ui_files", True):
            return []
        covered = []
        for asset in self.config.get("include_assets", []):
            covered.append((self.project_path / asset).resolve())
        found = []
        for folder, dirs, files in os.walk(self.project_path):
            here = Path(folder)
            dirs[:] = sorted(
                d for d in dirs
                if d not in self._UI_SKIP_DIRS and not d.startswith(".")
                and not d.endswith((".egg-info", ".dist", ".build"))
                and not (here / d / "pyvenv.cfg").exists()
                and (here / d).resolve() not in covered
            )
            for name in sorted(files):
                if name.lower().endswith(self.UI_EXTENSIONS):
                    path = (here / name).resolve()
                    if path not in covered:
                        found.append(path.relative_to(self.project_path).as_posix())
        return found

    INPUT_FILES = ("input.json", "input_actions.json", "bindings.json", "input_bindings.json",
                   "controls.json", "keybinds.json")
    INPUT_SUFFIXES = (".input.json", ".bindings.json", "_input.json", "_bindings.json")

    def _is_input_file(self, path) -> bool:
        name = path.name.lower()
        if name in self.INPUT_FILES or name.endswith(self.INPUT_SUFFIXES):
            return True
        try:
            if path.stat().st_size > 1_000_000:
                return False
            with open(path, "rb") as f:
                head = f.read(4096)
            return b'"pyengine_input"' in head
        except OSError:
            return False

    def input_assets(self):
        """Input binding JSON files in the project that include_assets does not cover."""
        if not self.config.get("include_input_files", True):
            return []
        covered = [(self.project_path / a).resolve() for a in self.config.get("include_assets", [])]
        found = []
        for folder, dirs, files in os.walk(self.project_path):
            here = Path(folder)
            dirs[:] = sorted(
                d for d in dirs
                if d not in self._UI_SKIP_DIRS and not d.startswith(".")
                and not d.endswith((".egg-info", ".dist", ".build"))
                and not (here / d / "pyvenv.cfg").exists()
                and (here / d).resolve() not in covered
            )
            for name in sorted(files):
                if name.lower().endswith(".json"):
                    path = (here / name).resolve()
                    if path not in covered and self._is_input_file(path):
                        found.append(path.relative_to(self.project_path).as_posix())
        return found

    def splash_settings(self) -> Dict[str, Any]:
        """Splash settings from [tool.pyengine.splash], validated.

        Raises ValueError for an unknown setting or a bad value.
        """
        from engine import splash
        config_file = self.project_path / "pyproject.toml"
        if tomllib is None or not config_file.exists():
            return {}
        with open(config_file, "rb") as f:
            section = splash._section(tomllib.load(f))
        try:
            return splash._plain(splash._normalize(section, source="[tool.pyengine] splash"))
        except ValueError as exc:
            raise ValueError(f"{config_file} [tool.pyengine.splash]: {exc}") from None

    def _prepare_splash(self) -> bool:
        """Collect the splash logo and settings to ship inside the executable."""
        from engine import splash
        self._splash_files = []
        try:
            settings = self.splash_settings()
            overrides = splash._plain(splash._normalize(self.splash_overrides))
        except ValueError as exc:
            print(f"Error: {exc}")
            return False
        folder = self.project_path / "build" / "pyengine"
        folder.mkdir(parents=True, exist_ok=True)
        baked = folder / splash.BUILT_CONFIG
        baked.write_text(json.dumps({"settings": settings, "overrides": overrides}, indent=2),
                         encoding="utf-8")
        self._splash_files.append((str(baked), splash.BUILT_CONFIG))
        for name in splash.ASSET_FILES:
            path = splash.ASSET_DIR / name
            if path.is_file():
                self._splash_files.append((str(path), f"engine/assets/splash/{name}"))
            else:
                print(f"Warning: splash image {path} is missing; the game will start without it.")
        final = {**splash.DEFAULTS, **settings, **overrides}
        if final["enabled"] and final["duration"] > 0:
            print(f"  Splash screen: {final['duration']:g} s (change it in [tool.pyengine.splash])")
        else:
            print("  Splash screen: off")
        return True

    def build(self, onefile: bool = False, debug: bool = False) -> bool:
        """Build the project executable.
        
        Args:
            onefile: Build as single executable file
            debug: Build debug version with console window
        
        Returns:
            True if build succeeded, False otherwise
        """
        print(f"Building '{self.config.get('output_name', 'game')}' with {self.backend}...")

        # Detect Cython acceleration (affects bundling advice and warnings)
        using_cython = False
        try:
            import engine.cython as cython_pkg
            if getattr(cython_pkg, "CYTHON_ENABLED", False):
                # Quick probe — if this works we have real native modules
                from engine.cython import cy_math  # noqa: F401
                using_cython = True
        except Exception as exc:
            using_cython = False
            try:
                from engine.log import get_logger, log_exception
                log_exception(get_logger("build"), "Cython status probe failed: %s", exc)
            except Exception:
                pass

        if using_cython:
            print("  ✓ Cython-accelerated modules detected (much faster physics/math/loop).")
            if self.backend.lower() == "pyinstaller":
                print("  ℹ PyInstaller support for Cython is improved but not perfect.")
                print("    Strongly consider `--backend nuitka` for Cython-heavy games.")
            else:
                print("  ✓ Nuitka usually bundles Cython extensions more reliably.")
        else:
            print("  (Pure-Python engine — Cython speedups not active in this build)")

        if self.backend in ("pyinstaller", "nuitka") and not self._prepare_splash():
            return False

        if self.backend == "pyinstaller":
            return self._build_pyinstaller(onefile, debug)
        elif self.backend == "nuitka":
            return self._build_nuitka(onefile, debug)
        else:
            print(f"Error: Unknown backend '{self.backend}'")
            return False
    
    def _build_pyinstaller(self, onefile: bool, debug: bool) -> bool:
        """Build using PyInstaller.
        
        Args:
            onefile: Build as single executable file
            debug: Build debug version with console window
        
        Returns:
            True if build succeeded, False otherwise
        """
        try:
            import PyInstaller.__main__
        except ImportError:
            print("PyInstaller not found. Installing...")
            subprocess.run([sys.executable, "-m", "pip", "install", "pyinstaller"], check=True)
            import PyInstaller.__main__
        
        entry_point = self.config.get("entry_point", "main.py")
        output_name = self.config.get("output_name", "game")
        icon = self.config.get("icon", "")
        
        args = [
            entry_point,
            "--name", output_name,
            "--distpath", "dist",
            "--workpath", "build",
            "--specpath", ".",
        ]
        
        if onefile:
            args.append("--onefile")
        else:
            args.append("--onedir")
        
        if not debug:
            args.append("--windowed")
        else:
            args.append("--console")
        
        if icon:
            args.extend(["--icon", icon])
        
        # Add assets (files and directories)
        for asset in self.config.get("include_assets", []):
            asset_path = self.project_path / asset
            if asset_path.is_dir():
                args.extend(["--add-data", f"{asset}{os.pathsep}{asset}"])
            elif asset_path.is_file():
                args.extend(["--add-data", f"{asset}{os.pathsep}."])

        # HTML/CSS UI files kept outside the asset folders
        for rel in self.ui_assets():
            dest = os.path.dirname(rel) or "."
            args.extend(["--add-data", f"{rel}{os.pathsep}{dest}"])
        args.extend(["--hidden-import", "engine.ui.html"])
        # Input binding files
        for rel in self.input_assets():
            dest = os.path.dirname(rel) or "."
            args.extend(["--add-data", f"{rel}{os.pathsep}{dest}"])
        args.extend(["--hidden-import", "engine.input.presets", "--hidden-import", "engine.events"])
        
        # Splash screen settings and logo
        for src, dest in self._splash_files:
            args.extend(["--add-data", f"{src}{os.pathsep}{os.path.dirname(dest) or '.'}"])
        args.extend(["--hidden-import", "engine.splash"])

        # Exclude modules
        for module in self.config.get("exclude_modules", []):
            args.extend(["--exclude-module", module])

        # === Support for Cython-accelerated modules ===
        # The engine loads Cython extensions (cy_*.pyd) via try/except + dynamic imports.
        # PyInstaller's module graph frequently misses them.
        # --collect-all ensures the whole engine package + all its binaries are included.
        args.extend(["--collect-all", "engine"])

        # Explicit hidden imports for all major Cython modules used at runtime.
        for mod in [
            "engine.cython",
            "engine.cython.cy_math",
            "engine.cython.cy_gameloop",
            "engine.cython.cy_vector2",
            "engine.cython.cy_vector3",
            "engine.cython.cy_transform",
            "engine.cython.cy_entities",
            "engine.cython.cy_collision_2d",
            "engine.cython.cy_collision_bool_3d",
            "engine.cython.cy_collision_manifold_3d",
            "engine.cython.cy_raycast_3d",
            "engine.cython.cy_particles",
            "engine.cython.cy_quaternion",
            "engine.cython.cy_response_3d",
        ]:
            args.extend(["--hidden-import", mod])

        # On Windows the .pyd files depend on the MSVC runtime.
        if os.name == "nt":
            print("\n[IMPORTANT for Windows users]")
            print("  Cython modules produce native .pyd files that require the")
            print("  'Microsoft Visual C++ Redistributable' on the target machine.")
            print("  Download: https://aka.ms/vs/17/release/vc_redist.x64.exe")
            print("  Consider shipping the redistributable with your game.\n")

        print(f"Running: pyinstaller {' '.join(args)}")
        
        try:
            PyInstaller.__main__.run(args)
            print(f"\n✓ Build successful!")
            print(f"  Output: {self.project_path / 'dist' / output_name}")
            return True
        except Exception as e:
            print(f"\n✗ Build failed: {e}")
            return False
    
    def _build_nuitka(self, onefile: bool, debug: bool) -> bool:
        """Build using Nuitka.
        
        Args:
            onefile: Build as single executable file
            debug: Build debug version with console window
        
        Returns:
            True if build succeeded, False otherwise
        """
        # Check if nuitka is installed
        try:
            subprocess.run([sys.executable, "-m", "nuitka", "--version"], 
                          capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("Nuitka not found. Installing...")
            subprocess.run([sys.executable, "-m", "pip", "install", "nuitka"], check=True)
        
        entry_point = self.config.get("entry_point", "main.py")
        output_name = self.config.get("output_name", "game")
        
        args = [
            sys.executable, "-m", "nuitka",
            entry_point,
            "--output-dir=dist",
            "--output-filename=" + output_name,
            "--enable-plugin=pygame",
            "--include-package=engine",
            # Strongly recommended when the engine's Cython modules are used.
            # Nuitka generally handles .pyd extensions more reliably than PyInstaller.
            "--include-module=engine.cython",
        ]
        
        if onefile:
            args.append("--onefile")
        else:
            args.append("--standalone")
        
        if not debug:
            if os.name == 'nt':  # Windows
                args.append("--windows-disable-console")
        
        # Add assets (files and directories)
        for asset in self.config.get("include_assets", []):
            asset_path = self.project_path / asset
            if asset_path.is_dir():
                args.extend(["--include-data-dir", f"{asset}={asset}"])
            elif asset_path.is_file():
                args.extend(["--include-data-files", f"{asset}={asset}"])

        # HTML/CSS UI files kept outside the asset folders
        for rel in self.ui_assets() + self.input_assets():
            args.append(f"--include-data-files={rel}={rel}")
        
        for src, dest in self._splash_files:
            args.append(f"--include-data-files={src}={dest}")

        print(f"Running: {' '.join(args)}")
        
        try:
            subprocess.run(args, cwd=self.project_path, check=True)
            print(f"\n✓ Build successful!")
            print(f"  Output: {self.project_path / 'dist' / output_name}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Build failed: {e}")
            return False
    
    @staticmethod
    def clean(project_path: Path) -> None:
        """Clean build files.
        
        Removes build directories and temporary files.
        
        Args:
            project_path: Path to the project directory
        """
        print("Cleaning build files...")
        
        dirs_to_remove = ["build", "dist", "__pycache__"]
        files_to_remove = ["*.spec", "*.pyc", "*.pyo"]
        
        for dir_name in dirs_to_remove:
            path = project_path / dir_name
            if path.exists():
                shutil.rmtree(path)
                print(f"  Removed {dir_name}/")
        
        for pattern in files_to_remove:
            for file in glob.glob(str(project_path / pattern)):
                Path(file).unlink()
                print(f"  Removed {Path(file).name}")
        
        print("✓ Clean complete")


def add_splash_arguments(parser) -> None:
    """Command-line switches that override the splash screen for one build."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-splash", action="store_true",
                       help="Build without the startup splash screen")
    group.add_argument("--splash-duration", type=float, metavar="SECONDS", default=None,
                       help="Length of the startup splash screen in seconds")


def apply_splash_arguments(builder, args) -> None:
    if getattr(args, "no_splash", False):
        builder.splash_overrides = {"enabled": False}
    elif getattr(args, "splash_duration", None) is not None:
        builder.splash_overrides = args.splash_duration


def main():
    """Command-line interface for the build system."""
    parser = argparse.ArgumentParser(
        description="PyEngine Build System"
    )
    parser.add_argument(
        "--backend",
        choices=["pyinstaller", "nuitka"],
        default="pyinstaller",
        help="Build backend to use (default: pyinstaller)"
    )
    parser.add_argument(
        "--onefile",
        action="store_true",
        help="Build as single executable file"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Build debug version with console"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean build files"
    )
    parser.add_argument(
        "--project-path",
        default=".",
        help="Path to project directory (default: current directory)"
    )
    
    add_splash_arguments(parser)

    args = parser.parse_args()
    
    project_path = Path(args.project_path).resolve()
    
    if args.clean:
        BuildSystem.clean(project_path)
        return
    
    if not (project_path / "main.py").exists():
        print(f"Error: No main.py found in {project_path}")
        print("Make sure you're in a valid PyEngine project directory.")
        sys.exit(1)
    
    builder = BuildSystem(project_path, backend=args.backend)
    apply_splash_arguments(builder, args)
    success = builder.build(onefile=args.onefile, debug=args.debug)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()