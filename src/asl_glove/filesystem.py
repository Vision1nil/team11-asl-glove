"""Small cross-platform atomic filesystem primitives used by runtime stores."""

from __future__ import annotations

import ctypes
import errno
import os
import sys
from pathlib import Path

AT_FDCWD = -100
RENAME_NOREPLACE = 0x1
RENAME_EXCL = 0x4


def atomic_publish_directory(source: Path, destination: Path) -> None:
    """Atomically rename a directory only when the destination does not exist."""
    if sys.platform == "darwin":
        symbol = "renamex_np"
        argument_types = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        arguments: tuple[object, ...] = (
            os.fsencode(source),
            os.fsencode(destination),
            RENAME_EXCL,
        )
    elif sys.platform.startswith("linux"):
        symbol = "renameat2"
        argument_types = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        arguments = (
            AT_FDCWD,
            os.fsencode(source),
            AT_FDCWD,
            os.fsencode(destination),
            RENAME_NOREPLACE,
        )
    else:
        raise OSError(
            errno.ENOSYS,
            "Atomic no-clobber directory publication is unsupported on this platform",
            destination,
        )

    libc = ctypes.CDLL(None, use_errno=True)
    try:
        native_rename = getattr(libc, symbol)
    except AttributeError as exc:
        raise OSError(
            errno.ENOSYS,
            f"Atomic no-clobber directory publication requires libc {symbol}",
            destination,
        ) from exc

    native_rename.argtypes = argument_types
    native_rename.restype = ctypes.c_int
    ctypes.set_errno(0)
    if native_rename(*arguments) != 0:
        error_number = ctypes.get_errno() or errno.EIO
        raise OSError(error_number, os.strerror(error_number), destination)
