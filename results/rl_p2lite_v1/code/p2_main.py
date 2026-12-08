"""P2-lite entry point: verl 0.10 main_ppo with a TaskRunner that installs the advantage hook (p2_hook.patch) in its
own process before the trainer is built. Everything else is verl's main_ppo unchanged.
python -m p2_main <hydra overrides>  (PYTHONPATH must contain this folder; config = verl's ppo_trainer)"""
import os
import hydra
import ray
import verl.trainer.main_ppo as M
from verl.utils.config import validate_config
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.device import auto_set_device

_Base = M.TaskRunnerV1.__ray_metadata__.modified_class


class P2TaskRunner(_Base):
    def run(self, config):
        import p2_hook
        p2_hook.patch()
        return super().run(config)


P2TaskRunnerRemote = ray.remote(P2TaskRunner)
CONFIG_DIR = os.path.join(os.path.dirname(M.__file__), 'config')


@hydra.main(config_path=CONFIG_DIR, config_name='ppo_trainer', version_base=None)
def main(config):
    # verl's file logger opens VERL_FILE_LOGGER_PATH with 'wb': a requeued (preempted) job would erase the metrics of
    # every step before its restart. Keep the previous file under a new name instead (found 2026-12-07 after the first
    # preemption had already erased steps 1-20; their p2 per-step records under steps/ survived).
    import time
    fp = os.environ.get('VERL_FILE_LOGGER_PATH')
    if fp and os.path.exists(fp) and os.path.getsize(fp) > 0:
        os.rename(fp, f"{fp}.before_restart_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    # Operational overrides that a requeued job picks up at its next (re)start; currently only the checkpoint interval
    # (20 -> 10 on 2026-12-07 after frequent spot preemptions). Never a method or optimisation setting.
    ov = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'RUNTIME_OVERRIDES.json')
    if os.path.exists(ov):
        import json
        from omegaconf import OmegaConf
        allowed = {'trainer.save_freq', 'trainer.total_training_steps'}   # stop point: Omri 2026-12-07 23:03 UTC, 80
        for k, v in json.load(open(ov)).items():
            assert k in allowed, k
            if int(OmegaConf.select(config, 'trainer.save_freq')) > 0:   # only runs that save checkpoints at all
                print(f'[p2] runtime override {k}: {OmegaConf.select(config, k)} -> {v}', flush=True)
                OmegaConf.update(config, k, v)
    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    M.run_ppo(config, task_runner_class=P2TaskRunnerRemote)


if __name__ == '__main__':
    main()
