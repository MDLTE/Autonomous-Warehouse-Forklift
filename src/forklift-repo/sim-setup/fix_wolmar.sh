#!/usr/bin/env bash
# fix_wolmar.sh — agrega 'Wolmar' al mapeo empresa->puerta en nav_node_pb.py
# (el codigo tenia 'Walmar', pero el QR/modelo dicen 'Wolmar'). door_align cae
# bien por default, asi que solo nav necesita el arreglo.
# Corre desde la raiz del workspace:  bash fix_wolmar.sh

set -e
NAV="src/nav_pkg/nav_pkg/nav_node_pb.py"
[ -f "$NAV" ] || { echo "No encuentro $NAV"; exit 1; }

python3 - "$NAV" <<'PY'
import sys, re
p = sys.argv[1]
s = open(p).read()
if 'Wolmar' in s:
    print('Ya tiene Wolmar, nada que hacer.'); sys.exit(0)
# inserta las variantes Wolmar->D3 junto a las de Walmar
needle = "'Walmar': 'D3', 'walmar': 'D3', 'WALMAR': 'D3',"
add    = needle + "\n            'Wolmar': 'D3', 'wolmar': 'D3', 'WOLMAR': 'D3',"
if needle in s:
    s = s.replace(needle, add)
    open(p,'w').write(s)
    print("OK: agregado Wolmar->D3 en nav_node_pb.py")
else:
    print("AVISO: no encontre la linea exacta de Walmar; revisa _empresa_to_dropoff manualmente.")
PY
