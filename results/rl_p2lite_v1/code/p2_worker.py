"""P2-lite actor worker: verl's ActorRolloutRefWorker unchanged, plus one checkpoint-manager rule used by the
current-policy scorer (Omri 2026-12-06 23:06 UTC: scorer = the current policy).

A save_checkpoint call whose target folder name starts with 'p2_scorer_' writes ONLY the HF weights (bf16, the forward
dtype) and leaves the manager's bookkeeping (saved-path list, last step) exactly as it was, so the regular training
checkpoints and their rotation are unaffected. Every other save is verl's original code path.
The patch runs at import, i.e. inside each Ray worker process that unpickles this class."""
import os

from verl.utils.checkpoint import fsdp_checkpoint_manager as _FCM
from verl.workers.engine_workers import ActorRolloutRefWorker

_orig_save = _FCM.FSDPCheckpointManager.save_checkpoint


def _p2_save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
    if local_path is None or not os.path.basename(os.path.normpath(local_path)).startswith('p2_scorer_'):
        return _orig_save(self, local_path, hdfs_path, global_step, max_ckpt_to_keep)
    saved = (self.checkpoint_save_contents, list(self.previous_saved_paths), self.previous_global_step)
    self.checkpoint_save_contents = ['hf_model']
    try:
        return _orig_save(self, local_path, hdfs_path, global_step, None)
    finally:
        self.checkpoint_save_contents, self.previous_saved_paths, self.previous_global_step = saved


if not getattr(_FCM.FSDPCheckpointManager, '_p2_patched', False):
    _FCM.FSDPCheckpointManager.save_checkpoint = _p2_save_checkpoint
    _FCM.FSDPCheckpointManager._p2_patched = True


class P2ActorRolloutRefWorker(ActorRolloutRefWorker):
    pass
