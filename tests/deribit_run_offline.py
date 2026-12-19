"""Run Deribit simulation verification in a clean environment with IP sockets denied.

Linux with libseccomp.so.2 is required. An unsupported host fails closed. Use the
checkout's *virtual-environment Python* to run this file. No installation, live
trading, exchange credentials or connection is required by the launcher.

  .venv/bin/python tests/deribit_run_offline.py -- -m pytest -q tests/exchange/test_deribit.py
  .venv/bin/python tests/deribit_run_offline.py --evidence-dir /abs/evidence -- -m pytest ...
"""

import argparse
import ctypes
import errno
import os
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


class _Comparison(ctypes.Structure):
    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_int),
        ("datum_a", ctypes.c_uint64),
        ("datum_b", ctypes.c_uint64),
    ]


def _install_guard():
    if sys.platform != "linux":
        raise SystemExit("Offline transport guard requires Linux and libseccomp; nothing was run.")
    try:
        lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    except OSError as exc:
        raise SystemExit("Missing libseccomp.so.2; refusing to run unguarded.") from exc
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(_Comparison),
    ]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise SystemExit("Cannot initialise seccomp.")
    try:
        for syscall in (b"socket", b"socketpair"):
            nr = lib.seccomp_syscall_resolve_name(syscall)
            # Reject ALL domains except AF_UNIX (asyncio and local process IPC).
            compare = _Comparison(0, 1, socket.AF_UNIX, 0)  # SCMP_CMP_NE
            if (
                nr < 0
                or lib.seccomp_rule_add_array(
                    ctx, 0x00050000 | errno.EPERM, nr, 1, ctypes.byref(compare)
                )
                != 0
            ):
                raise SystemExit("Cannot prepare offline transport rules.")
        if lib.seccomp_load(ctx) != 0:
            raise SystemExit("Cannot enable seccomp; refusing to execute tests.")
    finally:
        lib.seccomp_release(ctx)
    # Verify the actual kernel boundary before starting any client or importing pytest.
    for domain in (socket.AF_INET, socket.AF_INET6):
        for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
            try:
                with socket.socket(domain, kind):
                    raise SystemExit("Transport sentinel did not block sockets; tests not started.")
            except PermissionError as exc:
                if exc.errno != errno.EPERM:
                    raise
    os.environ["DERIBIT_OFFLINE_GUARD"] = "1"


def main(args):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, help="absolute output folder outside checkout")
    opts, sep, program = args, "", []
    if "--" in args:
        idx = args.index("--")
        opts, sep, program = args[:idx], "--", args[idx + 1 :]
    options = parser.parse_args(opts)
    if (
        not sep
        or len(program) < 2
        or program[0] != "-m"
        or program[1]
        not in {
            "pytest",
            "tests.deribit_replay",
            "config_examples.deribit.replay_public_sample",
            "config_examples.deribit.replay_observed_grid",
            "ruff",
        }
    ):
        parser.error(
            "expected -- -m followed by pytest, tests.deribit_replay, ruff or "
            "an approved observed-data replay module"
        )
    repo = Path(__file__).resolve().parents[1]
    env = {
        "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.defpath)),
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join((str(repo / "ft_client"), str(repo))),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    if options.evidence_dir:
        out = options.evidence_dir.resolve()
        if not options.evidence_dir.is_absolute() or out.is_relative_to(repo):
            parser.error("--evidence-dir must be absolute and outside the repository")
        env["DERIBIT_EVIDENCE_DIR"] = str(out)
    with TemporaryDirectory(prefix="deribit-offline-") as scratch:
        tmp = Path(scratch)
        (tmp / "home").mkdir()
        (tmp / "tmp").mkdir()
        env.update(HOME=str(tmp / "home"), TMPDIR=str(tmp / "tmp"))
        _install_guard()
        env["DERIBIT_OFFLINE_GUARD"] = "1"
        result = subprocess.run(
            [sys.executable, "-B", *program],
            stdin=subprocess.DEVNULL,
            env=env,
            cwd=repo,
            check=False,
            close_fds=True,
        )
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
