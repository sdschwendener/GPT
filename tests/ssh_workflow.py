"""Optional Linux qualification using loopback OpenSSH and disposable test keys."""
import argparse
import getpass
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import tempfile
import time


def verify(binary):
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("host", "user"):
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", work/name], check=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        (work/"sshd.conf").write_text(
            f"ListenAddress 127.0.0.1\nPort {port}\nHostKey {work}/host\nPidFile {work}/pid\n"
            f"AuthorizedKeysFile {work}/user.pub\nPasswordAuthentication no\nKbdInteractiveAuthentication no\n"
            f"UsePAM no\nAllowUsers {getpass.getuser()}\nStrictModes no\nAllowTcpForwarding no\n"
        )
        (work/"known").write_text(f"[127.0.0.1]:{port} " + (work/"host.pub").read_text())
        client = work/"client.conf"
        client.write_text(f"Host hearth-test\n HostName 127.0.0.1\n Port {port}\n User {getpass.getuser()}\n"
                          f" IdentityFile {work}/user\n IdentitiesOnly yes\n UserKnownHostsFile {work}/known\n"
                          " StrictHostKeyChecking yes\n")
        ssh = shutil.which("ssh")
        if not ssh:
            raise RuntimeError("OpenSSH client required")
        (work/"ssh").write_text(f'#!/bin/sh\nexec {shlex.quote(ssh)} -F {shlex.quote(str(client))} "$@"\n')
        (work/"ssh").chmod(0o700)
        daemon = subprocess.Popen([shutil.which("sshd") or "/usr/sbin/sshd", "-D", "-e", "-f", work/"sshd.conf"])
        try:
            for _ in range(100):
                if daemon.poll() is not None:
                    raise RuntimeError("test sshd exited before accepting connections")
                try:
                    with socket.create_connection(("127.0.0.1", port), .1):
                        break
                except OSError:
                    time.sleep(.03)
            cfg = dict(model=str(root/"tests/fixtures/qwen35.json"), dataset=str(root/"examples/examples.jsonl"),
                       target_domain="instruction", steps=2, eval_every=2, lr=.003, accumulation=2, rank=2, max_tokens=2)
            spec = work/"run.json"
            workers = [dict(host="hearth-test", binary=str(binary), run=str(spec), timeout_seconds=30)]
            env = os.environ | {"PATH":str(work)+os.pathsep+os.environ["PATH"],"RAYON_NUM_THREADS":"2"}
            hashes = []
            for name, peers in [("distributed", workers), ("serial", [])]:
                run = work/name
                spec.write_text(json.dumps(cfg | dict(output=str(run), workers=peers)))
                subprocess.run([binary,"train",spec], check=True, env=env, stdout=subprocess.DEVNULL)
                hashes.append(json.loads((run/"step-2/meta.json").read_text())["files"])
            if hashes[0] != hashes[1]:
                raise AssertionError("SSH result differs from the serial checkpoint")
            print("Two-rank SSH update matched serial weights and optimizer state.")
        finally:
            daemon.terminate()
            daemon.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    verify(parser.parse_args().binary.resolve())
