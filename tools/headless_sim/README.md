# Pruebas sin ROS ni Gazebo

Corren el codigo **real** de los nodos (`nav_node_sim`, `poseKalmanSim`,
`mission_manager`, `aruco_detector_sim`) sustituyendo ROS por dobles minimos
(`fake_ros.py`) y Gazebo por un mundo 2D hecho con las **mismas** paredes
(`slam_pkg/models/e80_walls`) y los **mismos** ArUco (`slam_pkg/config/aruco_map.yaml`).

Sirven para revisar cambios en segundos antes de abrir Gazebo.

```bash
pip install numpy opencv-contrib-python matplotlib pyyaml pillow

# lazo cerrado: robot diferencial + LiDAR (raycast) + detecciones ArUco + EKF + A*/DWA
python3 tools/headless_sim/run_sim.py                      # ruta "tour"
python3 tools/headless_sim/run_sim.py --route docks
python3 tools/headless_sim/run_sim.py --obstacles          # fuerza la evasion con DWA
python3 tools/headless_sim/run_sim.py --no-ekf --no-noise  # nav con la odometria perfecta

# detector: renderiza la textura real de los ArUco y mide distancia/bearing
python3 tools/headless_sim/test_aruco_detector.py
```

`run_sim.py` imprime metas alcanzadas, choques, error del EKF y de la odometria
sola, y guarda la figura de trayectorias en `out/`.

Lo que NO cubre: render de la camara en Gazebo, fisica de contacto y tiempos
reales de ROS. La prueba final sigue siendo `ros2 launch slam_pkg sim_nav.launch.py`.
