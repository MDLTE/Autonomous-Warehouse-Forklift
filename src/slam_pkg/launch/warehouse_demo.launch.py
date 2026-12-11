#!/usr/bin/env python3
"""
warehouse_demo.launch.py
========================
Demo COMPLETA del montacargas en simulacion, manejable desde la interfaz web.

ESTADO: EXPERIMENTAL (nivel 2). Nunca se probo de punta a punta. La
simulacion que si se valido es sim_nav.launch.py (navegacion + EKF + ArUco).
Pallets y puertas estan en posiciones aproximadas: revisalos en Gazebo.

Reusa el pipeline real (FSM + UI + nav + qr_alignment + door_align + mux de
/cmd_vel) y le pone sensores de simulacion:
  - Gazebo + e80_warehouse.world (estantes, pallets con QR, puertas con QR a la izq)
  - PuzzleBot (sube la camara a 1280x720 con patch_camera.sh antes de correr)
  - aruco_detector_sim + qr_detector_sim      (percepcion; QR -> /qr/detections + /logo_detections)
  - poseKalmanSim (EKF)  ->  /odom_ekf
  - enc_from_odom_sim + fork_sim              (adaptadores: encoders y horquilla falsos)
  - nav (nav_node_puzzlebot), qr_alignment, door_align   (tal cual el real)
  - botoni_ui (dashboard web) + botoni_fsm    (manejo desde la UI)

  ros2 launch slam_pkg warehouse_demo.launch.py
  -> abre el dashboard en la URL que imprime botoni_ui.

NOTA: los remaps de /odom (EKF) pueden necesitar un ajuste fino la primera vez
segun los frames de tu poseKalmanSim. Si la nav no arranca, prueba quitar el
remap de /odom (usar la odometria directa de Gazebo) para aislar el problema.
"""

import os
from launch import LaunchDescription
from launch.actions import (IncludeLaunchDescription, TimerAction, ExecuteProcess,
                            DeclareLaunchArgument, SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource, AnyLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory

SIM_TIME = {'use_sim_time': True}


def generate_launch_description():
    pkg_slam   = get_package_share_directory('slam_pkg')
    pkg_gz_ros = get_package_share_directory('gazebo_ros')
    world_path    = os.path.join(pkg_slam, 'worlds', 'e80_warehouse.world')
    puzzlebot_sdf = os.path.join(pkg_slam, 'models', 'puzzlebot_cam', 'model.sdf')
    model_path = ':'.join(filter(None, [
        os.path.join(pkg_slam, 'models'),
        os.path.join(pkg_slam, 'aruco_models'),
        os.environ.get('GAZEBO_MODEL_PATH', '')]))

    # nav, qr_alignment y door_align consumen la pose del EKF como /odom
    odom_remap = [('/odom', '/odom_ekf')]

    return LaunchDescription([
        DeclareLaunchArgument('ui', default_value='true'),
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', model_path),

        # ── Gazebo + robot ───────────────────────────────────────
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pkg_gz_ros, 'launch', 'gzserver.launch.py')),
            launch_arguments={'world': world_path}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pkg_gz_ros, 'launch', 'gzclient.launch.py'))),
        Node(package='gazebo_ros', executable='spawn_entity.py',
             arguments=['-entity', 'puzzlebot', '-file', puzzlebot_sdf,
                        '-x', '0.35', '-y', '0.35', '-z', '0.02', '-Y', '0.0'],
             output='screen'),

        # ── Adaptadores de sim ───────────────────────────────────
        Node(package='puzzlebot_ros', executable='enc_from_odom_sim',
             name='enc_from_odom_sim', output='screen', parameters=[SIM_TIME]),
        Node(package='puzzlebot_ros', executable='fork_sim',
             name='fork_sim', output='screen', parameters=[SIM_TIME]),

        # ── Percepcion ───────────────────────────────────────────
        Node(package='puzzlebot_ros', executable='aruco_detector_sim',
             name='aruco_detector', output='screen', parameters=[SIM_TIME]),
        Node(package='puzzlebot_ros', executable='qr_detector_sim',
             name='qr_detector', output='screen',
             parameters=[{**SIM_TIME, 'publish_logo': True, 'show_view': False}]),

        # ── Localizacion (EKF) -> /odom_ekf ──────────────────────
        Node(package='puzzlebot_ros', executable='poseKalmanSim',
             name='poseKalman', output='screen', parameters=[SIM_TIME]),

        # ── Nav + alineaciones (pipeline real, /odom <- EKF) ─────
        Node(package='nav_pkg', executable='nav_node_puzzlebot',
             name='nav_node', output='screen',
             parameters=[SIM_TIME], remappings=odom_remap),
        Node(package='puzzlebot_ros', executable='qr_alignment_node',
             name='qr_alignment_node', output='screen', parameters=[SIM_TIME]),
        Node(package='puzzlebot_ros', executable='door_align',
             name='door_align', output='screen',
             parameters=[SIM_TIME], remappings=odom_remap),

        # ── UI web + FSM (manejo desde el dashboard) ─────────────
        TimerAction(period=4.0, actions=[
            IncludeLaunchDescription(AnyLaunchDescriptionSource([
                PathJoinSubstitution([FindPackageShare('botoni_ui'),
                                      'launch', 'botoni_ui.launch.py'])]))]),
        TimerAction(period=6.0, actions=[
            Node(package='botoni_main', executable='botoni_fsm',
                 name='botoni_master', output='screen', emulate_tty=True,
                 parameters=[SIM_TIME])]),
    ])
