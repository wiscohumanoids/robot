from setuptools import setup

package_name = 'wisco_mujoco'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='richard',
    description='MuJoCo sim of arm01 and Quest teleop scaffold',
    license='TODO',
    entry_points={
        'console_scripts': [
            'mj = wisco_mujoco.cli:main',
        ],
    },
)
