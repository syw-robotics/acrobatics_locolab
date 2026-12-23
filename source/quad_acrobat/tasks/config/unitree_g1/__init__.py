from locolab.utils.gym_registration import register_manager_based_rl_env

register_manager_based_rl_env(
    task_id="FlipTracking-G1",
    env_cfg_module=f"{__name__}.flip_env_cfg",
    env_cfg_name="G1FlipTrackingEnvCfg",
    agent_cfg_entry_points={
        "z_rl_cfg_entry_point": f"{__name__}.agents.z_rl_ppo_cfg:G1FlipTrackingPPORunnerCfg",
    },
)
