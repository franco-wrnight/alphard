#!/usr/bin/env bash
# Descarga la Wikipedia en español. Se ejecuta EN EL SERVIDOR, no en el PC.
# Si se corta, volver a ejecutarlo continúa desde donde quedó.
set -euo pipefail

PC_ID="91f6c007d1252a6a"   # huella del PC de escritorio: aquí no se descarga
FILE="eswiki-20261201-pages-articles-multistream.xml.bz2"
URL="${URL:-https://dumps.wikimedia.org/eswiki/20261201/$FILE}"
SHA1="${SHA1:-0511f13c9c98d51b71d06a456c159753daff0a9e}"
SIZE="${SIZE:-5461440147}"
DEST="${1:-$HOME/src/wikipedia}"

if [[ "$(sha256sum < /etc/machine-id | cut -c1-16)" == "$PC_ID" && -z "${TESTING:-}" ]]; then
    echo "Este es el PC de escritorio: la descarga va en el servidor." >&2
    exit 1
fi

mkdir -p "$DEST"
cd "$DEST"
exec 9> .lock
flock -n 9 || { echo "Ya hay una descarga en curso." >&2; exit 1; }

if [[ -f "$FILE" ]]; then
    echo "Ya está descargado y verificado: $DEST/$FILE"
    exit 0
fi

have=$(stat -c %s "$FILE.part" 2>/dev/null || echo 0)
free=$(df --output=avail -B1 . | tail -1)
if (( free < SIZE - have + 2000000000 )); then
    echo "Espacio insuficiente: quedan $((free / 1000000000)) GB libres." >&2
    exit 1
fi

if (( have < SIZE )); then
    curl -fL --retry 10 --retry-delay 15 -C - -o "$FILE.part" "$URL"
fi
echo "$SHA1  $FILE.part" | sha1sum -c -
mv "$FILE.part" "$FILE"
echo "Listo: $DEST/$FILE"
