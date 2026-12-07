import importlib

import torch

# Megatron's async save takes FileSystemWriterAsync from its own module up to ae76c60e6 and from
# nvidia_resiliency_ext from then on.
FILESYSTEM_ASYNC_MODULES = (
    "megatron.core.dist_checkpointing.strategies.filesystem_async",
    "nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async",
)


def _import_filesystem_async():
    """Return the first module of FILESYSTEM_ASYNC_MODULES that exists, or None when none does.

    A module that exists but misses one of its own dependencies still raises.
    """
    for name in FILESYSTEM_ASYNC_MODULES:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as e:
            if not (e.name and (name == e.name or name.startswith(e.name + "."))):
                raise
    return None


filesystem_async = _import_filesystem_async()

if filesystem_async is not None:
    FileSystemWriterAsync = filesystem_async.FileSystemWriterAsync

    class ROCmFileSystemWriterAsync(FileSystemWriterAsync):
        """
        FileSystemWriterAsync wrapper for ROCm compatibility.

        On ROCm/HIP, using non_blocking=True causes tensors to be stored in pinned memory,
        which triggers segmentation faults when forking subprocesses afterward.
        """

        @staticmethod
        def preload_tensors(*args, **kwargs):
            # Change argument non_blocking to False on HIP platform
            # The tensors will be stored in pinned memory if non_blocking=True
            # Currently on the ROCm platform, forking a subprocess afterward
            # with pinned_memory=True will trigger segmentation fault
            if torch.version.hip:
                print("HIP/ROCm detected: setting non_blocking=False in preload_tensors")
                if "non_blocking" in kwargs:
                    kwargs["non_blocking"] = False
                elif len(args) > 1 and isinstance(args[-1], bool):
                    # non_blocking is typically the last argument
                    args = args[:-1] + (False,)

            return FileSystemWriterAsync.preload_tensors(*args, **kwargs)


def install_rocm_filesystem_writer():
    """Make Megatron's async save use ROCmFileSystemWriterAsync and report where it was installed."""
    if filesystem_async is None:
        print(
            "[ROCm] Neither Megatron nor nvidia_resiliency_ext provides filesystem_async; "
            "FileSystemWriterAsync patch skipped"
        )
        return
    filesystem_async.FileSystemWriterAsync = ROCmFileSystemWriterAsync
    print(f"[ROCm] Applied FileSystemWriterAsync patch for HIP compatibility in {filesystem_async.__name__}")
