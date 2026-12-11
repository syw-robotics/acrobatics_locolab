"""Train HandStand-Go2 with the LocoLab Z-RL entry point."""


import locolab.tasks  # noqa: F401
from locolab.entrypoints.z_rl.train import main

if __name__ == "__main__":
    main()
