"""Un contenedor desechable para las sesiones de terminal (imagen: sandbox/Containerfile).

Vive mientras dura la sesión, sin red y sin ninguna carpeta del host; al salir se borra. Cada comando
corre en un bash nuevo desde /root: el cd y las variables no pasan de un comando al otro, los archivos
y los procesos en segundo plano sí.
"""

import subprocess
import uuid

from verificar import IMAGE

LIMIT = 4000  # caracteres de cada salida
LIFETIME = 1800  # segundos: si el proceso de afuera muere, el contenedor no queda para siempre
RUN = ["podman", "run", "-d", "--rm", "--init", "--network", "none", "--memory", "512m", "--pids-limit", "256",
       "--hostname", "sandbox", "--timeout", str(LIFETIME), "-e", "LANG=C.UTF-8",
       "-e", "GIT_AUTHOR_NAME=alumno", "-e", "GIT_AUTHOR_EMAIL=alumno@sandbox",
       "-e", "GIT_COMMITTER_NAME=alumno", "-e", "GIT_COMMITTER_EMAIL=alumno@sandbox"]
# El comando entra por stdin a un archivo: así su texto no aparece en la lista de procesos (un pgrep -f o
# pkill -f se encontraría a sí mismo). La salida va a archivos para no esperar a los procesos de fondo.
WRAP = ('mkdir -p /run/.sb && d=$(mktemp -d -p /run/.sb) && cat > "$d/c" || exit 125; ulimit -f 20000; '
        'timeout -k 1 "$1" bash "$d/c" > "$d/o" 2> "$d/e" < /dev/null; code=$?; '
        'head -c "$2" "$d/o"; head -c "$2" "$d/e" >&2; rm -rf "$d"; exit $code')


def _text(data):
    return (data or b"").decode("utf-8", errors="replace")[:LIMIT]


class Sandbox:
    """with Sandbox() as box: box.run("ls"); box.check("test -f x")."""

    def __init__(self, image=IMAGE):
        self.image = image
        self.name = "alphard-sesion-" + uuid.uuid4().hex[:12]

    def __enter__(self):
        try:
            subprocess.run(RUN + ["--name", self.name, self.image, "tail", "-f", "/dev/null"],
                           capture_output=True, timeout=60, check=True)
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        subprocess.run(["podman", "rm", "-f", "-i", "-t", "0", self.name], capture_output=True, timeout=60)

    def run(self, cmd: str, timeout_s=10) -> dict:
        """dict(stdout, stderr, code). Al pasar timeout_s muere el comando (código 124), no el contenedor."""
        argv = ["podman", "exec", "-i", "-w", "/root", self.name, "bash", "-c", WRAP, "sb",
                str(timeout_s), str(4 * LIMIT)]  # bytes de sobra: se recorta por caracteres
        try:
            r = subprocess.run(argv, input=cmd.encode() + b"\n", capture_output=True, timeout=timeout_s + 20)
        except subprocess.TimeoutExpired:
            return dict(stdout="", stderr="tiempo agotado", code=124)
        return dict(stdout=_text(r.stdout), stderr=_text(r.stderr), code=r.returncode)

    def check(self, script: str) -> bool:
        return self.run(script, timeout_s=30)["code"] == 0
