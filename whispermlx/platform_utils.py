"""Platform requirements for the PyTorch backend."""

import platform
import sys

MIN_MACOS_MAJOR = 15


def _macos_version() -> str:
    return platform.mac_ver()[0]


def require_supported_platform() -> None:
    """Raise a clear error when the host cannot run the torch MPS backend.

    PyTorch 2.15 requires macOS 15 (Sequoia) or newer for MPS. It can still
    report MPS as available on macOS 14 and then abort on the first matmul, so
    check the OS version directly instead of relying on
    ``torch.backends.mps.is_available()``.
    """
    if sys.platform != "darwin":
        return

    version = _macos_version()
    if not version:
        return

    try:
        major = int(version.split(".", 1)[0])
    except ValueError:
        return

    if major < MIN_MACOS_MAJOR:
        raise RuntimeError(
            f"whispermlx requires macOS {MIN_MACOS_MAJOR} (Sequoia) or newer; "
            f"detected macOS {version}. PyTorch 2.15 requires macOS 15+ for MPS. "
            "Use whispermlx 3.x on older macOS releases."
        )
