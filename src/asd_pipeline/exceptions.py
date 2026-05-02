from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional


class ASDError(Exception):
    """Base error for public active-speaker-detection API failures."""

    def __init__(
        self,
        message: str,
        *,
        backend: str = "lrasd",
        output_dir: Optional[Path] = None,
        command: Optional[Iterable[str]] = None,
        returncode: Optional[int] = None,
        stdout: Optional[str] = None,
        stderr: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.backend = backend
        self.output_dir = output_dir
        self.command = list(command) if command is not None else None
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr

    def to_dict(self) -> Dict[str, Any]:
        return {
            "message": str(self),
            "backend": self.backend,
            "output_dir": str(self.output_dir) if self.output_dir else None,
            "command": list(self.command) if self.command else None,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


class ASDInputError(ASDError):
    """公共 API 输入不合法时抛出。"""


class ASDDependencyError(ASDError):
    """运行依赖缺失或不可用时抛出。"""


class ASDBackendExecutionError(ASDError):
    """第三方 LR-ASD 进程执行失败时抛出。"""


class ASDArtifactParseError(ASDError):
    """LR-ASD 输出工件缺失或损坏时抛出。"""
