#!/usr/bin/env bash
# patch_camera.sh — sube la resolucion de la camara del sim a 1280x720
# (a 320x240 los QR y logos son ilegibles). Los detectores _sim leen
# /camera/camera_info, asi que se ajustan solos a la nueva resolucion.
# Corre desde la raiz del workspace:  bash patch_camera.sh

set -e
SDF="src/slam_pkg/models/puzzlebot_cam/model.sdf"

if [ ! -f "$SDF" ]; then
  echo "No encuentro $SDF — corre esto desde la raiz del workspace."
  exit 1
fi

cp "$SDF" "$SDF.bak"
sed -i 's#<width>320</width>#<width>1280</width>#'  "$SDF"
sed -i 's#<height>240</height>#<height>720</height>#' "$SDF"

echo "Camara -> 1280x720 (backup en $SDF.bak)"
grep -nE "<width>|<height>" "$SDF"
