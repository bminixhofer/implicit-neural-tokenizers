from __future__ import annotations

import os
import re
import socket
import sys
import urllib.request
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torchax
from jax.experimental import multihost_utils
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

# On a TPU pod there is one process per host; meshes and arrays are global and
# only local shards are addressable. Batches are REPLICATED across processes
# (every process must feed `to_global` identical data; `batch_fingerprint`
# checks this).


def tpu_slice_host_count() -> int:
    """Hosts in this TPU slice per the GCE metadata server (1 off TPU VMs).

    Decides whether to call `jax.distributed.initialize()`, which must happen
    before the backend exists and breaks on some single-host slices.
    """
    req = urllib.request.Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/attributes"
        "/worker-network-endpoints",
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            endpoints = resp.read().decode().strip()
    except OSError:
        return 1
    return len(endpoints.split(",")) if endpoints else 1


def slurm_task_count() -> int:
    """Tasks in this srun step (1 when not under srun); the GPU counterpart of
    `tpu_slice_host_count`. Reads exactly the variables jax's SlurmCluster
    auto-detection keys off."""
    keys = ("SLURM_JOB_ID", "SLURM_STEP_NODELIST", "SLURM_NTASKS",
            "SLURM_PROCID", "SLURM_LOCALID")
    if not all(k in os.environ for k in keys):
        return 1
    return int(os.environ["SLURM_NTASKS"])


_HOSTNAME_WIDTH = 256


def all_processes_on_one_host() -> bool:
    """True when every process runs on the same host (compares hostnames).
    A collective: every process must call it."""
    if jax.process_count() == 1:
        return True
    name = socket.gethostname().encode()[:_HOSTNAME_WIDTH]
    mine = np.frombuffer(name.ljust(_HOSTNAME_WIDTH, b"\0"), dtype=np.uint8)
    seen = multihost_utils.process_allgather(mine.reshape(1, -1), tiled=True)
    return bool(np.all(seen == mine))


def is_main_process() -> bool:
    """True on exactly one process — the one that logs, prints and writes."""
    return jax.process_index() == 0


def to_global(array: np.ndarray, sharding: NamedSharding) -> jax.Array:
    """Global ``jax.Array`` from host data identical on every process.

    Multi-process uses ``make_array_from_callback``: ``device_put`` would run an
    equality collective per array.
    """
    if jax.process_count() == 1:
        return jax.device_put(array, sharding)
    return jax.make_array_from_callback(array.shape, sharding, lambda idx: array[idx])


def to_host(tree):
    """Device -> numpy, gathering arrays sharded across processes (a collective).
    ``tiled=True`` reassembles the global shape."""
    def get(x):
        if isinstance(x, jax.Array) and not x.is_fully_addressable:
            return multihost_utils.process_allgather(x, tiled=True)
        return jax.device_get(x)

    return jax.tree.map(get, tree)


def sync(name: str) -> None:
    """Barrier across processes (no-op single-process)."""
    if jax.process_count() > 1:
        multihost_utils.sync_global_devices(name)


def hard_exit(code: int = 0) -> None:
    """os._exit (skipping atexit/thread joins, which can hang) after flushing
    stdio and removing libtpu's lockfile, which would lock other users out."""
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.unlink("/tmp/libtpu_lockfile")
    except OSError:
        pass
    os._exit(code)


# Fields that determine the rest of a tokfun batch (edges are rebuilt from them).
_FINGERPRINT_FIELDS = (
    "pool_bytes", "pool_segment_ids", "pool_position_ids", "pool_tokenizer_ids",
    "gold_slot", "gold_valid", "text_len",
)


def batch_fingerprint(batch: dict) -> np.uint32:
    """crc32 over a host batch's identity fields (all fields if absent), for
    cross-process equality checks."""
    keys = [k for k in _FINGERPRINT_FIELDS if k in batch] or sorted(batch)
    crc = 0
    for key in keys:
        arr = np.ascontiguousarray(batch[key])
        crc = zlib.crc32(key.encode(), crc)
        crc = zlib.crc32(str((arr.shape, arr.dtype.str)).encode(), crc)
        crc = zlib.crc32(arr.reshape(-1).view(np.uint8), crc)
    return np.uint32(crc)


def assert_same_across_processes(value, what: str) -> None:
    """Fail if `value` differs between processes (nothing else checks that
    replicated host data agrees)."""
    if jax.process_count() == 1:
        return
    try:
        multihost_utils.assert_equal(value, fail_message=f"{what} differs across processes")
    except AssertionError as exc:
        raise AssertionError(
            f"{what} is not identical on every process. The batch is replicated "
            "across hosts, so every loader must emit the same example in the "
            "same order (see tokfun_worker_fn's determinism contract)."
        ) from exc


def make_mesh(tp_size: int, data_size: int = 1) -> Mesh:
    """3-D ``(data, fsdp, tp)`` mesh over all (global) devices: ``data`` shards
    the batch only, ``fsdp`` the batch and one weight axis, ``tp`` a weight axis."""
    num_devices = jax.device_count()
    if num_devices % (tp_size * data_size) != 0:
        raise ValueError(
            f"tp_size={tp_size} * data_size={data_size} must evenly divide "
            f"device count {num_devices}"
        )
    fsdp_size = num_devices // (tp_size * data_size)
    mesh = jax.make_mesh(
        (data_size, fsdp_size, tp_size),
        ("data", "fsdp", "tp"),
        axis_types=(AxisType.Auto, AxisType.Auto, AxisType.Auto),
    )
    if jax.process_count() > 1 and is_main_process():
        grid = np.vectorize(lambda d: d.process_index)(np.asarray(mesh.devices))
        print(f"Mesh {num_devices} devices over {jax.process_count()} processes "
              f"(data={data_size}, fsdp={fsdp_size}, tp={tp_size}); "
              f"process_index grid:\n{grid}")
    return mesh


# Partition rules for the INT's parameters (torch layout [out, in]).
_SHARDING_MAP: list[tuple[str, tuple]] = [
    (r".*position_embedding\.weight", ("fsdp", "tp")),
    (r".*embedding\.weight", ()),
    (r".*\.mixer\.i_proj\.weight", ("tp", "fsdp")),
    (r".*\.mixer\.h_proj\.weight", ("tp", "fsdp")),
    (r".*\.mixer\.o_proj\.weight", ("fsdp", "tp")),
    (r".*\.mlp\.w_gate\.weight", ("tp", "fsdp")),
    (r".*\.mlp\.w_up\.weight", ("tp", "fsdp")),
    (r".*\.mlp\.w_down\.weight", ("fsdp", "tp")),
    (r".*tokenizer_in_proj\.weight", ("tp", "fsdp")),
    (r".*\.mlp\.ple_emb_proj\.weight", ("tp", "fsdp")),
    (r".*\.mlp\.ple_gate_proj\.weight", ("tp", "fsdp")),
    (r".*\.mlp\.ple_proj\.weight", ("fsdp", "tp")),
    (r".*\.mlp\.ple_in_norm\.weight", ("fsdp",)),
    (r".*\.mlp\.ple_emb_norm\.weight", ("fsdp",)),
    (r".*\.linear_y\.weight", ("tp", "fsdp")),
    (r".*\.linear_out\.weight", ("fsdp", "tp")),
    (r".*\.mixer_norm\.weight", ("fsdp",)),
    (r".*\.mlp_norm\.weight", ("fsdp",)),
    (r".*final_norm\.weight", ("fsdp",)),
    (r".*head\.weight", ()),
]


def get_partition_spec(name: str) -> P:
    """``PartitionSpec`` of a named INT parameter."""
    for pattern, axes in _SHARDING_MAP:
        if re.fullmatch(pattern, name):
            return P(*axes)
    raise ValueError(f"No sharding rule found for parameter {name!r}.")


_TORCH_TO_JAX_DTYPE = {
    torch.float32: jnp.float32,
    torch.float16: jnp.float16,
    torch.bfloat16: jnp.bfloat16,
    torch.int32: jnp.int32,
    torch.int64: jnp.int64,
}


def make_sharded_weights(model: torch.nn.Module, mesh: Mesh) -> dict[str, torch.Tensor]:
    """The CPU-initialised model's ``state_dict`` as sharded JAX-backed tensors
    (for ``torch.func.functional_call``). Every pod process must initialise the
    same weights."""
    env = torchax.default_env()
    result: dict[str, torch.Tensor] = {}

    for name, param in model.state_dict().items():
        pspec = get_partition_spec(name)
        sharding = NamedSharding(mesh, pspec)
        jax_dtype = _TORCH_TO_JAX_DTYPE.get(param.dtype, jnp.float32)
        host = np.asarray(param.detach().cpu().numpy(),
                          dtype=jnp.dtype(jax_dtype))
        result[name] = env.j2t_iso(to_global(host, sharding))

    return result


def _to_device_batch(batch: dict, mesh: Mesh, spec: P) -> dict[str, torch.Tensor]:
    env = torchax.default_env()
    sharding = NamedSharding(mesh, spec)
    for key in list(batch.keys()):
        arr = np.asarray(batch[key])
        batch[key] = env.j2t_iso(to_global(arr, sharding))
    return batch


def shard_batch(batch: dict, mesh: Mesh) -> dict[str, torch.Tensor]:
    """Shard a (process-identical) batch dict over (data, fsdp) on dim 0."""
    return _to_device_batch(batch, mesh, P(("data", "fsdp")))


def replicate_batch(batch: dict, mesh: Mesh) -> dict[str, torch.Tensor]:
    """Replicate a batch dict onto every device."""
    return _to_device_batch(batch, mesh, P())
