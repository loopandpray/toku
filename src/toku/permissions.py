"""Path validation and execution permissions."""

from pathlib import Path
from typing import Optional


class PathPermissionError(Exception):
    """Raised when a path is invalid or escapes the project root.

    Deliberately not named PermissionError so it cannot shadow the builtin.
    """
    pass


class PermissionManager:
    """Manages permissions for file operations and command execution."""

    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
        self.approved_commands = set()

    def validate_path(self, path: str | Path) -> Path:
        """Validate that a path is within the project root."""
        try:
            if Path(path).is_absolute():
                resolved = Path(path).resolve()
            else:
                resolved = (self.project_root / path).resolve()
        except Exception:
            raise PathPermissionError(f"Invalid path: {path}")

        # resolve() has already followed symlinks, so this check covers them.
        try:
            resolved.relative_to(self.project_root)
        except ValueError:
            raise PathPermissionError(f"Path '{path}' is outside project root")

        return resolved

    def is_safe_path(self, path: str | Path) -> bool:
        """Check if path is safe without raising exception."""
        try:
            self.validate_path(path)
            return True
        except PathPermissionError:
            return False

    def needs_approval(self, operation: str) -> bool:
        """Determine if an operation needs user approval."""
        # For safety, require approval for most operations
        return True
