#!/usr/bin/env bash
# cleanup_maps.sh — borra los mapas duplicados/basura de slam_pkg/maps.
# El codigo solo usa: map.{pgm,yaml}, corridors.{pgm,yaml}, search_waypoints.json
# Corre desde la raiz del workspace:  bash cleanup_maps.sh

set -e
MAPS="src/slam_pkg/maps"

if [ ! -d "$MAPS" ]; then
  echo "No encuentro $MAPS — corre esto desde la raiz del workspace."
  exit 1
fi

echo "Limpiando $MAPS ..."

# carpeta de copias
rm -rf "$MAPS/Good ones"

# archivos no usados por el codigo
for f in \
  "map (copy)" "map_processed (copy)" \
  "map_standard" "map_clean" "map_new"; do
  rm -f "$MAPS/$f.pgm" "$MAPS/$f.yaml"
done

echo ""
echo "Quedaron:"
ls -1 "$MAPS"
echo ""
echo "Listo. (git rm los que ya estaban trackeados: git add -A)"
