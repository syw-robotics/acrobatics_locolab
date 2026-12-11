"""Play Go2 acrobatics tasks with the LocoLab Z-RL entry point."""

import locolab.tasks  # noqa: F401
from locolab.entrypoints.z_rl.play import main

from quad_acrobat.utils.joint_torque_inspector import add_joint_torque_argument, wrap_joint_torque_env
from quad_acrobat.utils.onnx_export import export_onnx


if __name__ == "__main__":
    main(add_arguments=add_joint_torque_argument, wrap_env=wrap_joint_torque_env, export_onnx=export_onnx)
