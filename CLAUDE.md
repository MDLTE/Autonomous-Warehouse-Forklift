# CLAUDE.md

Contexto del proyecto para Claude Code. Se carga solo al abrir una sesión en
este repo. Mantenlo corto y al día: si algo cambia, actualízalo aquí.

## El proyecto

Montacargas autónomo (PuzzleBot diferencial con horquillas) hecho como proyecto
final de Ingeniería en Robótica en el Tec de Monterrey. ROS 2 Humble, Python 3.10,
Ubuntu 22.04, Gazebo Classic 11. Autor: Marcelo De La Torre.

El robot recoge un pallet, lee su QR para saber la empresa destino, navega a la
puerta correcta y lo deja. Ya funcionó en el robot físico.

**Objetivo actual:** dejar el repo presentable como **portafolio** para buscar
trabajo: simulación que corra limpia, README con videos/GIFs y código ordenado.

Trabaja en español, en tono de colegas.

## Estructura

```
src/
  slam_pkg/        Simulación Gazebo (gemelo digital), mapas, mapeo (MCL, log-odds)
  nav_pkg/         A* + DWA. nav_node_sim = sim, nav_node_pb = robot real
  puzzlebot_ros/   EKF, detectores ArUco/QR, alineación, mission_manager
  botoni_main/     FSM de la misión completa (robot real)
  botoni_ui/       Dashboard web (rosbridge)
  logo_detection/  YOLOv8 de logos de puertas (bestLogos3.pt)
  voice_commands/  Comandos de voz HMM/MFCC
tools/headless_sim/  Pruebas de los nodos sin ROS ni Gazebo
docs/media/          Imágenes del README
GUIA_SIMULACION.md   Guía para el usuario (qué sirve, cómo correr, problemas)
```

### Qué es de la simulación y qué del robot real

| | Nodos |
|---|---|
| **Sim (nivel 1)** | `aruco_detector_sim`, `poseKalmanSim`, `nav_node_sim`, `mission_manager` + `slam_pkg/launch/sim_nav.launch.py` |
| **Sim nivel 2 (experimental, nunca probado)** | `warehouse_demo.launch.py` + `qr_detector_sim`, `fork_sim`, `enc_from_odom_sim` |
| **Solo robot real** | `poseKalman`, `aruco_detector`, `qr_detector`, `qr_alignment_node`, `door_align`, `nav_node_pb`, `logo_detection`, `botoni_*`, `voice_commands` |
| **Viejos, sin uso** | `nav_node`, `nav_node_simple`, `nav_node_bug2`, `goto_point`, `kalman`, `vel_test`, `lidar_visualize`, `robot_viz`, `dwa_debug` |

No cambies nodos del robot real sin decirlo: ya funcionaron en hardware.
`nav_pkg/dwa.py` y `astar.py` los usan tanto la sim como el robot real.

## Compilar y correr

```bash
colcon build --symlink-install && source install/setup.bash
ros2 launch slam_pkg sim_nav.launch.py            # misión "tour"
#   route:=docks  loop:=true  obstacles:=true  mission:=false (clic en el mapa)
#   use_ekf:=false  odom_noise:=false  gui:=false  views:=false  top_view:=false
```

Pruebas rápidas sin ROS (correr después de tocar nav, EKF o mission_manager):

```bash
python3 tools/headless_sim/run_sim.py                 # debe dar 5/5 metas, 0 choques
python3 tools/headless_sim/run_sim.py --obstacles
python3 tools/headless_sim/test_aruco_detector.py     # error de distancia <= 2 %
```

## Flujo de datos de la sim

```
Gazebo (plugin diff_drive, LiDAR, cámara 1280x720)
  /odom (mundo) ─────────────┬──────────────> poseKalmanSim (EKF) ──> /odom_ekf
  /camera/image_raw ─> aruco_detector_sim ──> /aruco/detections ─┘        │
  /scan ─────────────────────────────────────> nav_node_sim <─────────────┘
mission_manager ──/nav_goal_pose──> nav_node_sim ──/cmd_vel──> Gazebo
nav_node_sim ──/nav_status (AREA_REACHED | NO_PATH)──> mission_manager
```

## Convenciones que NO hay que romper

- **Un solo marco de coordenadas** para mapa, mundo de Gazebo y EKF. El
  `maps/map.pgm` (1 cm/px) se indexa con `col = x/0.01 + 21`, `fila = y/0.01 + 83`
  (origen `(21, 83)`, igual en `nav_node_pb` y `nav_node_sim`). La fila 0 es la `y`
  más chica, así que el PGM se ve "de cabeza".
- **Las paredes de Gazebo y los ArUco se generan**, no se editan a mano:
  `python3 src/slam_pkg/tools/generate_arena.py --preview` regenera
  `models/e80_walls/`, `maps/arena.pgm`, `config/aruco_map.yaml` y `worlds/e80.world`.
  El EKF lee el yaml. Las medidas son las del CAD, en rectángulos (`arena_boxes`).
- `maps/map.pgm` (SLAM) es solo del robot real; `nav_node_sim` usa `maps/arena.pgm`.
  `corridors.pgm` (A*) lo comparten los dos.
- Las bandas miden 0.12 m de alto: no tapan el ArUco 1 y pasan el plano del LiDAR (0.11).
  Para mover un ArUco cambia `ARUCO_REAL` en ese script.
- Gazebo busca primero en `~/.gazebo/models`: un modelo con el mismo nombre ahí tapa
  al del repo. Por eso las paredes se llaman `e80_walls` (no `maps`).
- `/odom` de Gazebo ya viene en **coordenadas del mundo** (no empieza en 0).
- `aruco_detector_sim` publica `yaw_deg` positivo = marcador a la derecha; el EKF
  usa `bearing = -yaw` (convención ROS, izquierda positiva).
- El marcador ArUco negro mide 0.1125 m (la cara de 0.15 m trae zona blanca).
- `dwa.py`: `predict_trajectory(..., v, w, predict_time)` lleva 8 argumentos.
- Nodos de la sim usan `use_sim_time`; para `dt` usa los stamps de los mensajes.

## Estado y pendientes

- [x] Sim nivel 1 arreglada y validada **sin ROS** (headless): 5/5 metas, 0 choques,
      EKF ~1.4 cm de error promedio.
- [x] Corrida en Gazebo (`tour`, con y sin obstáculos): 5/5 metas, EKF ~2.6 cm promedio
      y 7.7 cm máx. en el tour, los 11 ArUco se detectan. Falta `docks` en Gazebo.
- [x] Media en el README. Robot real: `hero.gif` (lleva un pallet), `pallet_dropoff.gif`,
      `perception_yolo.gif`. Sim: `sim_tour.gif`, `sim_obstacles.gif` y las vistas
      cenitales `sim_tour_nav.gif` / `sim_obstacles_nav.gif`. Videos originales fuera del repo.
- [x] Captura `docs/media/dashboard.png` del dashboard web (en reposo, sin robot) en la galería.
- [ ] Sim nivel 2 (misión completa con pallets y puertas): reacomodar pallets y
      puertas, que hoy chocan con la geometría del mapa real.

## Seguridad (el repo es PÚBLICO)

- Nunca escribas en el código ni en commits: contraseñas, tokens (GitHub, ngrok,
  APIs), la contraseña del hotspot del robot, correos o teléfonos personales.
  Van en variables de entorno o en archivos fuera del repo (`~/.config/...`, `.env`
  ignorado por git).
- `ngrok` toma su token de su propia config (`ngrok config add-authtoken`), no
  del repo. Mantenlo así.
- Antes de cada commit revisa `git diff --staged` buscando secretos o datos
  personales. Si algo se subió por error, avisa: hay que rotar la credencial,
  borrarla del archivo no basta (queda en el historial).
- No agregues datos de otras personas (fotos, grabaciones, nombres) sin que lo
  confirme Marcelo.

## Reglas de trabajo

- Commits chicos, mensaje en español que diga qué y por qué.
- Claude se menciona una sola vez, discreto, en la sección de autor del README. No
  agregar más menciones en README, docs ni código.
- Commits y PRs **sin** trailer `Co-Authored-By`, sin "Generated with Claude Code" ni
  enlaces de sesión. El autor es siempre Marcelo. `.claude/settings.json` ya lo desactiva.
- Rama por tarea y PR a `main`.
- Nunca subir `build/`, `install/`, `log/` ni `__pycache__`.
- Si cambias nav, EKF o mission_manager, corre `tools/headless_sim` antes de decir
  que funciona, y aclara que la prueba en Gazebo sigue pendiente si no se hizo.
