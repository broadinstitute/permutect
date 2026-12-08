import os
import tempfile

import torch
import torch.distributed as dist


def run_in_process_group(world_size: int, fn, *args) -> list:
    """
    Run fn(*args) in world_size new processes that form a gloo process group, as under torchrun, and return their
    results in order of rank.  fn, args and the results must be picklable, so fn must be defined at the top level of a
    module.
    """
    with tempfile.TemporaryDirectory() as results_dir:
        torch.multiprocessing.spawn(run_rank, args=(world_size, results_dir, fn, args), nprocs=world_size)
        return [torch.load(os.path.join(results_dir, f"{rank}.pt"), weights_only=False) for rank in range(world_size)]


def run_rank(rank: int, world_size: int, results_dir: str, fn, args):
    # the environment variables that torchrun sets
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world_size))
    # the processes meet through a file, not a TCP port, which another process could take between our finding it free
    # and binding it (EADDRINUSE)
    store_file = os.path.join(results_dir, "process_group_store")
    dist.init_process_group("gloo", init_method=f"file://{store_file}", rank=rank, world_size=world_size)
    try:
        result = fn(*args)
    finally:
        dist.destroy_process_group()
    torch.save(result, os.path.join(results_dir, f"{rank}.pt"))
