#!/usr/bin/env bash
# En el servidor: espera la descarga verificada, limpia todo y arma el vocabulario.
set -euo pipefail
cd "$(dirname "$0")"
FILE="eswiki-20261201-pages-articles-multistream.xml.bz2"
until [[ -f "$FILE" ]]; do
    tmux has-session -t wikipedia 2>/dev/null || { sleep 2; [[ -f "$FILE" ]] && break; echo "La descarga terminó sin archivo verificado: ver download.log"; exit 1; }
    sleep 5
done
nice python3 clean_wikipedia.py "$FILE" clean --jobs 3
nice python3 build_vocab.py clean/counts.tsv lemmas/lemmatization-es.txt palabras_es.txt connectors.txt clean --min-count 20
echo "TERMINADO"
