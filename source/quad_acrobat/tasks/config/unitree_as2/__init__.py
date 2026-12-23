from locolab.utils.gym_registration import register_manager_based_rl_env

register_manager_based_rl_env(
    task_id="HandStand-AS2",
    env_cfg_module=f"{__name__}.stand_env_cfg",
    env_cfg_name="AS2HandStandEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{__name__}.agents.z_rl_ppo_cfg:AS2HandStandPPORunnerCfg",
    },
)

register_manager_based_rl_env(
    task_id="FootStand-AS2",
    env_cfg_module=f"{__name__}.stand_env_cfg",
    env_cfg_name="AS2FootStandEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{__name__}.agents.z_rl_ppo_cfg:AS2FootStandPPORunnerCfg",
    },
)

register_manager_based_rl_env(
    task_id="FlipTracking-AS2",
    env_cfg_module=f"{__name__}.flip_env_cfg",
    env_cfg_name="AS2FlipTrackingEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{__name__}.agents.z_rl_ppo_cfg:AS2FlipTrackingPPORunnerCfg",
    },
)
