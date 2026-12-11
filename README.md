# Quadrupedal Acrobatics

Quadrupedal Acrobatics is a [LocoLab](https://github.com/syw-robotics/LocoLab) external project, built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [Z-RL](https://github.com/syw-robotics/z_rl). It provides two-legged walking tasks for quadruped robots, with solid training and sim-to-real performance.

## Supported Tasks

| Robot | Handstand walking on the front legs | Footstand walking on the rear legs |
| --- | --- | --- |
| Unitree Go2 | `HandStand-Go2` | `FootStand-Go2` |
| Unitree Go2W (wheeled quadruped) | `HandStand-Go2W` | `FootStand-Go2W` |


## Installation

With Isaac Lab, LocoLab, and Z-RL installed, activate that Python environment and run this from the repository root.

```bash
python -m pip install --no-build-isolation --no-deps -e source/quad_acrobat
```

## Train and Play

Use the same task ID and physics backend for training and playback.

```bash
python scripts/z_rl/train.py --task HandStand-Go2 --physics newton_steel --num_envs 4096 --max_iterations 1000   # steel simulate cylinder collision faster for wheeled legged robot like go2w

python scripts/z_rl/play.py --task HandStand-Go2 --physics newton_steel --viser --num_envs 16
```

## TODO

- [ ] Add support for Unitree AS2.
- [ ] Add backflips, front flips, and side flips.
