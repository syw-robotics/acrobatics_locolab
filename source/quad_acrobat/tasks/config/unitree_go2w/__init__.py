from locolab.utils.gym_registration import register_manager_based_rl_env

register_manager_based_rl_env(
    task_id="HandStand-Go2W",
    env_cfg_module=f"{__name__}.stand_env_cfg",
    env_cfg_name="Go2WHandStandEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{__name__}.agents.z_rl_ppo_cfg:Go2WHandStandPPORunnerCfg",
    },
)

register_manager_based_rl_env(
    task_id="FootStand-Go2W",
    env_cfg_module=f"{__name__}.stand_env_cfg",
    env_cfg_name="Go2WFootStandEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{__name__}.agents.z_rl_ppo_cfg:Go2WFootStandPPORunnerCfg",
    },
)

register_manager_based_rl_env(
    task_id="FlipTracking-Go2W",
    env_cfg_module=f"{__name__}.flip_env_cfg",
    env_cfg_name="Go2WFlipTrackingEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{__name__}.agents.z_rl_ppo_cfg:Go2WFlipTrackingPPORunnerCfg",
    },
)
