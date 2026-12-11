"""Report per-joint actuator torque during playback."""

import math


def add_joint_torque_argument(parser):
    parser.add_argument(
        "--inspect_joint_torque", type=float, nargs="?", const=25.0, default=0.0, metavar="NM",
        help="Print applied joint-torque statistics (default threshold: 25 N·m).",
    )


def wrap_joint_torque_env(args, env):
    threshold = args.inspect_joint_torque
    if threshold <= 0.0:
        return env
    try:
        robot = env.unwrapped.scene["robot"]
    except KeyError:
        print("[WARN] Joint torque inspection skipped: scene has no 'robot' articulation.")
        return env
    return InspectedEnv(env, robot, threshold)


class TorqueStats:
    def __init__(self, per_joint):
        self.count = 0
        self.total = per_joint.new_zeros(per_joint.shape)
        self.peak = per_joint.new_zeros(per_joint.shape)
        self.exceed = per_joint.new_zeros(per_joint.shape)

    def add(self, count, total, peak, exceed):
        self.count += count
        self.total += total
        self.peak = self.peak.maximum(peak)
        self.exceed += exceed


class InspectedEnv:
    def __init__(self, env, robot, threshold):
        self._env = env
        self._effort = robot.actuators.applied_effort
        self._names = robot.joint_names
        self._threshold = threshold
        self._step_dt = env.unwrapped.step_dt
        self._report_steps = math.ceil(5.0 / self._step_dt)
        self._steps_in_window = 0
        self._window = TorqueStats(self._effort.torch[0])
        self._session = TorqueStats(self._effort.torch[0])
        print(f"[INFO] Joint torque inspection enabled: |τ| threshold={threshold:.1f} N·m, report every 5s.")

    def __getattr__(self, name):
        return getattr(self._env, name)

    def step(self, actions):
        result = self._env.step(actions)
        # Sample the actuator telemetry after the environment step.
        torque = self._effort.torch.abs()
        total = torque.sum(dim=0)
        peak = torque.amax(dim=0)
        exceed = (torque >= self._threshold).sum(dim=0)
        for stats in (self._window, self._session):
            stats.add(torque.shape[0], total, peak, exceed)
        self._steps_in_window += 1
        if self._steps_in_window == self._report_steps:
            self._report(self._window, f"last {self._steps_in_window * self._step_dt:.0f}s")
            self._window = TorqueStats(torque[0])
            self._steps_in_window = 0
        return result

    def close(self):
        try:
            self._report(self._session, "session")
        finally:
            self._env.close()

    def _report(self, stats, label):
        if stats.count == 0:
            print("[joint torque] no applied-torque samples were recorded.")
            return
        mean = (stats.total / stats.count).tolist()
        peak = stats.peak.tolist()
        exceed = (1000.0 * stats.exceed / stats.count).tolist()
        print(f"[joint torque] {label} | |τ| >= {self._threshold:.1f} N·m", flush=True)
        for name, avg, maximum, per_mille in zip(self._names, mean, peak, exceed):
            mark = "*" if per_mille > 0 else " "
            print(f"  {mark} {name}: mean {avg:.1f}  max {maximum:.1f}  >= {per_mille:.0f}‰", flush=True)
