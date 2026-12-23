# Quadrupedal Acrobatics

Quadrupedal Acrobatics is a [LocoLab](https://github.com/syw-robotics/LocoLab) external project, built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [Z-RL](https://github.com/syw-robotics/z_rl). It provides two-legged walking tasks for quadruped robots, with solid training and sim-to-real performance.

## Supported Tasks

| Robot | Handstand walking on the front legs | Footstand walking on the rear legs | Whole-body flip tracking |
| --- | --- | --- | --- |
| Unitree Go2 | `HandStand-Go2` | `FootStand-Go2` | `FlipTracking-Go2` |
| Unitree Go2W (wheeled quadruped) | `HandStand-Go2W` | `FootStand-Go2W` | `FlipTracking-Go2W` |
| Unitree AS2 | `HandStand-AS2` | `FootStand-AS2` | `FlipTracking-AS2` |
| Unitree G1 (29-DOF humanoid) | — | — | `FlipTracking-G1` |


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

### Whole-body flip tracking

Go2, Go2W, AS2 and G1 train on four 50 Hz flips (front, back, left and right) in `motions/flip/<robot>/policy_50hz_fix_stand/`. Each clip holds its starting and landing poses for two seconds each. Use `motions/flip/<robot>/policy_50hz/` for deployment without the holds.

#### Train a policy

From the repository root, run the command for your robot.

```bash
python scripts/z_rl/train.py --task FlipTracking-Go2 --physics newton_steel --num_envs 4096
python scripts/z_rl/train.py --task FlipTracking-Go2W --physics newton_steel --num_envs 4096
python scripts/z_rl/train.py --task FlipTracking-AS2 --physics newton_steel --num_envs 4096
python scripts/z_rl/train.py --task FlipTracking-G1 --physics newton_steel --num_envs 4096
```

Go2, Go2W and AS2 train for 2,000 iterations on `flat_rough` terrain by default. G1 trains for 3,000 iterations on a plane. Use `--max_iterations` to change the run length. Checkpoints are saved every 500 iterations under `logs/z_rl/<robot>_flip_tracking/<run>/`.

Training starts each episode from an adaptively sampled reference frame. The actor uses a single frame and predicts residuals around the reference joint positions. On Go2W it also observes wheel speeds and predicts residuals around the four reference wheel velocities. The critic also sees the reference relative to the tracking anchor and the poses of the tracked bodies. Tracking rewards cover anchor pose, relative body poses and world-frame body velocities. Excessive anchor height or orientation errors end an episode. The quadrupeds also terminate on excessive foot height errors.

G1 tracks 14 bodies using the torso as the anchor and the ankles and wrists as end effectors. The `self_collisions` penalty counts physics substeps with robot self-contact above 1 N and has a weight of -1.0. Ground contacts are excluded.

#### Play a checkpoint

Playback cycles through the clips from their first frames and shows the reference robot. Use the same task ID and physics backend as in training.

```bash
python scripts/z_rl/play.py --task FlipTracking-Go2 --physics newton_steel --viser --num_envs 8
python scripts/z_rl/play.py --task FlipTracking-G1 --physics newton_steel --viser --num_envs 8
```

If the motion directory has moved since training, pass its new path to `play.py` with `--motion_file`, for example `--motion_file motions/flip/as2/policy_50hz_fix_stand` for AS2. Use the same clips that the checkpoint was trained on.

## TODO

- [x] Add support for Unitree AS2.
- [x] Add front flips and side flips for Go2.
