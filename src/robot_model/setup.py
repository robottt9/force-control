from setuptools import find_packages, setup
import os

package_name = 'robot_model'


def collect_data_files(directory):
    """Install every non-cache file under a package data directory."""
    entries = []
    if not os.path.isdir(directory):
        return entries
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        paths = [
            os.path.join(root, f)
            for f in files
            if not f.endswith(('.pyc', '.pyo'))
        ]
        if paths:
            entries.append((os.path.join('share', package_name, root), paths))
    return entries


data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
]
for data_dir in ['launch', 'rviz', 'urdf', 'config', 'meshes']:
    data_files.extend(collect_data_files(data_dir))

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='standard',
    maintainer_email='standard@todo.todo',
    description='Rebot arm thesis simulation package',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'arm_control_test = robot_model.circle:main',
            'merge_rebot_logs = robot_model.rebot_log_tools:main_merge',
            'summarize_rebot_logs = robot_model.rebot_log_tools:main_summary',
        ],
    },
)
