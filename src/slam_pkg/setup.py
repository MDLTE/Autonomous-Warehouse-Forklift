import os
from glob import glob
from setuptools import setup

package_name = 'slam_pkg'


def tree(folder):
    """Instala una carpeta completa respetando subcarpetas (modelos de Gazebo)."""
    return [
        (os.path.join('share', package_name, os.path.dirname(f)), [f])
        for f in glob(f'{folder}/**', recursive=True)
        if os.path.isfile(f)
    ]


setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/worlds', glob('worlds/*.world')),
        ('share/' + package_name + '/maps', glob('maps/*')),
        ('share/' + package_name + '/config', glob('config/*')),
        *tree('models'),          # robot, paredes (model://e80_walls), obstaculos
        *tree('aruco_models'),    # ArUco 0-10, QR, pallets, puertas
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Marcelo De La Torre',
    maintainer_email='marcelo.dlte@gmail.com',
    description='Simulacion en Gazebo de la arena E80, mapeo y utilidades de mapas',
    license='MIT',
    entry_points={
        'console_scripts': [
            'mapping_node = slam_pkg.mapping_node:main',
            'slam_node = slam_pkg.slam_node:main',
        ],
    },
)
