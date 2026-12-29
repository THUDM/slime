import dataclasses
import ipaddress
import logging
import multiprocessing
import os
import sys
import time

import requests
from sglang.srt.server_args import ServerArgs
from urllib3.exceptions import NewConnectionError

from slime.backends.sglang_utils.external import get_server_info
from slime.backends.sglang_utils.runtime import (
    launch_server_subprocess,
    prepare_server_environment,
    terminate_server_process,
)
from slime.backends.sglang_utils.server_control import register_worker, unregister_worker
from slime.ray.ray_actor import RayActor
from slime.utils import accelerator
from slime.utils.http_utils import get_host_info
from slime.utils.model_config import sglang_model_config_overrides

logger = logging.getLogger(__name__)


def get_base_gpu_id(args, rank):
    num_gpus = min(args.num_gpus_per_node, args.rollout_num_gpus_per_engine)
    if args.colocate:
        start_index = (rank * num_gpus) % args.num_gpus_per_node
    else:
        num_actor_gpus = 0 if args.debug_rollout_only else args.actor_num_gpus_per_node * args.actor_num_nodes
        start_index = (num_actor_gpus + rank * num_gpus) % args.num_gpus_per_node
    return start_index


def launch_server_process(server_args: ServerArgs) -> multiprocessing.Process:
    # Expandable segments help the colocated training actor tolerate repeated
    # cache releases, but SGLang's allocator/sleep path does not support them.
    # The rollout Ray actor inherits the job environment, so remove the option
    # before spawning every SGLang server and its children. Preserve pinned-host
    # allocation settings and the existing Mooncake port-range defaults.
    prepare_server_environment(os.environ)

    if getattr(server_args, "encoder_only", False):
        try:
            from sglang.srt.disaggregation.encode_server import launch_server_process as sglang_launch_server_process
        except ModuleNotFoundError as exc:
            if exc.name != "sglang.srt.disaggregation.encode_server":
                raise
        else:
            return sglang_launch_server_process(
                server_args,
                start_method="spawn",
                wait_for_server=True,
            )

    multiprocessing.set_start_method("spawn", force=True)
    server_args.host = server_args.host.strip("[]")
    p = multiprocessing.Process(target=_launch_server, args=(server_args, os.getpid()))
    p.start()

    if getattr(server_args, "node_rank", 0) != 0:
        return p

    _wait_server_healthy(
        base_url=server_args.url(),
        api_key=server_args.api_key,
        is_process_alive=lambda: p.is_alive(),
    )

    return p


def _launch_server(server_args, parent_pid):
    _prepare_server_stdin()
    if getattr(server_args, "encoder_only", False):
        from sglang.srt.disaggregation.encoder.http_server import launch_server
    else:
        from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.utils import kill_itself_when_parent_died

    # A wedged actor cannot run shutdown(). Its server must still release GPUs
    # when the owner kills that actor before creating a replacement engine.
    kill_itself_when_parent_died()
    if os.getppid() == parent_pid:
        launch_server(server_args)


def _prepare_server_stdin():
    # Uvicorn passes stdin's fd to spawn workers. Ray's nested spawn can leave
    # sys.stdin on a nonstandard fd that is absent in those workers.
    try:
        if sys.stdin.fileno() == 0:
            os.fstat(0)
            return
    except (AttributeError, OSError, ValueError):
        pass
    try:
        sys.stdin.close()
    except (AttributeError, OSError):
        pass
    descriptor = os.open(os.devnull, os.O_RDONLY)
    if descriptor != 0:
        os.dup2(descriptor, 0)
        os.close(descriptor)
    sys.stdin = os.fdopen(0, "r", closefd=False)


def _wait_server_healthy(base_url, api_key, is_process_alive):
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Authorization": f"Bearer {api_key}",
    }

    with requests.Session() as session:
        while True:
            try:
                response = session.get(f"{base_url}/health_generate", headers=headers, timeout=5)
                if response.status_code == 200:
                    break
            except requests.RequestException:
                pass

            if not is_process_alive():
                raise Exception("Server process terminated unexpectedly.")

            time.sleep(2)


class SGLangEngine(RayActor):
    def __init__(
        self,
        args,
        rank: int,
        worker_type: str = "regular",
        base_gpu_id: int | None = None,
        sglang_overrides: dict | None = None,
        num_gpus_per_engine: int | None = None,
    ):
        self.args = args
        self.rank = rank
        self.worker_type = worker_type
        self.base_gpu_id = base_gpu_id
        self.sglang_overrides = sglang_overrides or {}
        self.num_gpus_per_engine = num_gpus_per_engine
        self._weight_update_groups = set()

    def init(
        self,
        dist_init_addr,
        port,
        nccl_port,
        host=None,
        disaggregation_bootstrap_port=None,
        router_ip=None,
        router_port=None,
    ):
        self.router_ip = router_ip if router_ip is not None else self.args.sglang_router_ip
        self.router_port = router_port if router_port is not None else self.args.sglang_router_port

        host = host or get_host_info()[1]

        def _format_v6_uri(addr):
            if not addr or addr.startswith("["):
                return addr
            try:
                if ipaddress.ip_address(addr).version == 6:
                    return f"[{addr}]"
            except ValueError:
                pass
            return addr

        host = _format_v6_uri(host)
        ip_part, port_part = dist_init_addr.rsplit(":", 1)
        dist_init_addr = f"{_format_v6_uri(ip_part)}:{port_part}"

        server_args_dict, external_engine_need_check_fields = _compute_server_args(
            self.args,
            self.rank,
            dist_init_addr,
            nccl_port,
            host,
            port,
            self.worker_type,
            disaggregation_bootstrap_port,
            base_gpu_id=self.base_gpu_id,
            sglang_overrides=self.sglang_overrides,
            num_gpus_per_engine=self.num_gpus_per_engine,
        )

        self.node_rank = server_args_dict["node_rank"]
        self.server_host = server_args_dict["host"]  # with [] if ipv6
        self.server_port = server_args_dict["port"]

        if self.args.rollout_external:
            self._init_external(server_args_dict, external_engine_need_check_fields=external_engine_need_check_fields)
        else:
            self._init_normal(server_args_dict)

    def _init_external(self, expect_server_args, external_engine_need_check_fields):
        logger.info(f"Use external SGLang engine (rank={self.rank}, expect_server_args={expect_server_args})")

        def _sanity_check_server_args(actual_server_args, expect_server_args):
            for name in external_engine_need_check_fields:
                expect_value = expect_server_args.get(name)
                actual_value = actual_server_args.get(name)
                assert (
                    actual_value == expect_value
                ), f"{name=} {expect_value=} {actual_value=} {expect_server_args=} {actual_server_args=}"

        actual_server_args = get_server_info(f"http://{self.server_host}:{self.server_port}")
        _sanity_check_server_args(actual_server_args, expect_server_args)
        self._register_to_router(expect_server_args)

    def _init_normal(self, server_args_dict):
        server_args_dict["json_model_override_args"] = sglang_model_config_overrides(
            server_args_dict["model_path"], server_args_dict.get("json_model_override_args", "{}")
        )
        logger.info(f"Launch HttpServerEngineAdapter at: {self.server_host}:{self.server_port}")
        executable = getattr(self.args, "sglang_python_executable", None)
        if executable:
            self.process = launch_server_subprocess(executable, server_args_dict)
            if self.node_rank == 0:
                _wait_server_healthy(
                    base_url=f"http://{self.server_host}:{self.server_port}",
                    api_key=server_args_dict.get("api_key"),
                    is_process_alive=lambda: self.process.poll() is None,
                )
        else:
            self.process = launch_server_process(ServerArgs(**server_args_dict))
        self._register_to_router(server_args_dict)
        self._warn_overridden_server_args(server_args_dict)

    def _explicit_server_args_fields(self):
        """ServerArgs fields the user set explicitly, via CLI or YAML overrides."""
        explicit_fields = set()
        for dest in getattr(self.args, "sglang_explicit_cli_args", ()) or ():
            if dest.startswith("sglang_") and len(dest) > len("sglang_"):
                explicit_fields.add(dest[len("sglang_") :])
        for key in self.sglang_overrides or {}:
            explicit_fields.add(key.replace("-", "_"))
        return explicit_fields

    def _warn_overridden_server_args(self, server_args_dict):
        """Best-effort check that the engine kept the explicitly passed sglang args.

        External launches assert on these mismatches (see _sanity_check_server_args);
        normal launches previously applied whatever the engine reported without a
        trace. Typical case: memory-related options such as --sglang-max-total-tokens
        are recomputed by SGLang from free memory, silently overriding the CLI value.
        """
        explicit_fields = self._explicit_server_args_fields()
        if self.node_rank != 0 or not explicit_fields:
            return
        try:
            actual_server_args = get_server_info(f"http://{self.server_host}:{self.server_port}")
        except Exception as exc:
            logger.debug(
                "Skipping server-args consistency check (server info unavailable from %s:%s): %s",
                self.server_host,
                self.server_port,
                exc,
            )
            return
        mismatches = []
        for name in sorted(explicit_fields):
            if name in _EXTERNAL_ENGINE_SKIP_CHECK_FIELDS:
                continue
            expected = server_args_dict.get(name)
            actual_value = actual_server_args.get(name)
            if expected is None or actual_value is None or expected == actual_value:
                continue
            mismatches.append(f"--sglang-{name.replace('_', '-')}: passed {expected!r}, engine reports {actual_value!r}")
        if mismatches:
            logger.warning(
                "The SGLang engine did not keep the explicitly passed arguments: %s. "
                "SGLang may recompute some values (e.g. memory-related caps) from its own "
                "configuration; verify them if your run depends on these settings.",
                "; ".join(mismatches),
            )

    def _register_to_router(self, server_args_dict):
        if self.worker_type == "encoder":
            return

        if self.node_rank == 0 and self.router_ip and self.router_port:
            worker_url = f"http://{self.server_host}:{self.server_port}"
            payload = {
                "url": worker_url,
                "worker_type": self.worker_type,
            }
            if self.worker_type == "prefill":
                bootstrap_port = server_args_dict.get("disaggregation_bootstrap_port")
                if bootstrap_port is None:
                    raise RuntimeError(
                        f"Prefill worker {worker_url} does not have disaggregation_bootstrap_port; "
                        "cannot register it to the PD router."
                    )
                payload["bootstrap_port"] = bootstrap_port
            register_worker(f"http://{self.router_ip}:{self.router_port}", payload)

    def _make_request(self, endpoint: str, payload: dict | None = None, *, timeout=None):
        """Make a POST request to the specified endpoint with the given payload.

        Args:
            endpoint: The API endpoint to call
            payload: The JSON payload to send (default: empty dict)

        Returns:
            The JSON response from the server
        """
        if self.node_rank != 0:
            return

        url = f"http://{self.server_host}:{self.server_port}/{endpoint}"
        response = requests.post(url, json=payload or {}, timeout=timeout)
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            e.add_note(f"{response.text=}")
            raise
        return response.json()

    def health_generate(self, timeout: float = 5.0) -> bool:
        """Run /health_generate on the underlying SGLang HTTP server.

        Args:
            timeout: Timeout for the health request in seconds.

        Returns:
            True if the server responds with HTTP 200.

        Raises:
            requests.RequestException: If the request fails for any reason, including timeout.
        """
        if self.node_rank != 0:
            return True

        response = requests.get(
            f"http://{self.server_host}:{self.server_port}/health_generate",
            timeout=timeout,
        )
        response.raise_for_status()
        return True

    def update_weights_from_tensor(
        self,
        serialized_named_tensors: list[str],
        load_format: str | None = None,
        flush_cache: bool = False,
        weight_version: str | None = None,
    ):
        """
        Update model weights from tensor data. The HTTP server will only post meta data, and the real weights will be copied directly from GPUs.

        Note: The model should be on GPUs rather than CPU for this functionality to work properly.
        If you encounter issues, ensure your model is loaded on GPU devices rather than CPU.
        """
        payload = {
            "serialized_named_tensors": serialized_named_tensors,
            "load_format": load_format,
            "flush_cache": flush_cache,
        }
        if weight_version is not None:
            payload["weight_version"] = weight_version
        return self._make_request(
            "update_weights_from_tensor",
            payload,
        )

    def flush_cache(self):
        """Flush the cache of the server."""
        if self.node_rank != 0:
            return
        # flush cache will not return status_code 200 when there are pending requests
        for _ in range(60):
            try:
                response = requests.get(f"http://{self.server_host}:{self.server_port}/flush_cache")
                if response.status_code == 200:
                    break
                logger.info(f"Error flushing cache: HTTP {response.status_code} {response.text!r}")
                time.sleep(1)
            except NewConnectionError as e:
                raise e
            except Exception as e:
                logger.info(f"Error flushing cache: {e}")
                time.sleep(1)
                continue
        else:
            raise TimeoutError("Timeout while flushing cache.")

    def get_url(self):
        if self.node_rank != 0:
            return None
        return f"http://{self.server_host}:{self.server_port}"

    def shutdown(self):
        if self.args.rollout_external:
            # The external cluster owns its processes; slime must not kill them.
            return

        logger.info(f"Shutdown engine {self.server_host}:{self.server_port}...")
        if self.worker_type != "encoder" and self.node_rank == 0:
            worker_url = f"http://{self.server_host}:{self.server_port}"
            try:
                unregister_worker(
                    f"http://{self.router_ip}:{self.router_port}",
                    worker_url,
                    timeout=self.args.rollout_health_check_timeout,
                )
            except Exception as e:
                # Even if router cleanup fails, terminate the local process.
                # Owner-side cleanup keeps the URL outside this actor for retry.
                logger.warning(f"Failed to fetch workers list or remove worker: {e}")
        terminate_server_process(self.process)

    def get_weight_version(self):
        if self.node_rank != 0:
            return
        url = f"http://{self.server_host}:{self.server_port}/get_weight_version"
        response = requests.get(url, timeout=self.args.rollout_health_check_timeout)
        response.raise_for_status()
        return response.json()["weight_version"]

    def release_memory_occupation(self):
        self.flush_cache()
        return self._make_request("release_memory_occupation")

    def resume_memory_occupation(self, tags: list[str] = None):
        """
        Available tags for multi-stage resume: weights, kv_cache
        """
        return self._make_request(
            "resume_memory_occupation",
            {"tags": tags},
        )

    def check_weights(self, action: str):
        return self._make_request("weights_checker", {"action": action})

    def pull_weights(self, target_version: int):
        """Have the engine sync every host it spans to target_version: each host pulls the
        published weights (a full checkpoint copied as-is, or deltas verified per-tensor and
        applied onto the local checkpoint) into its local checkpoint dir. The engine reloads
        it afterwards via update_weights_from_disk."""
        return self._make_request(
            "pull_weights",
            {
                "local_checkpoint_dir": self.args.update_weight_local_checkpoint_dir,
                "source_dir": self.args.update_weight_disk_dir,
                "target_version": target_version,
            },
        )

    def update_weights_from_disk(
        self,
        model_path: str,
        load_format: str | None = None,
        weight_version: str | None = None,
        flush_cache: bool = True,
    ):
        """Reload weights from the checkpoint at *model_path* without restarting the engine."""
        payload: dict = {"model_path": model_path, "flush_cache": flush_cache}
        if load_format is not None:
            payload["load_format"] = load_format
        if weight_version is not None:
            payload["weight_version"] = weight_version
        return self._make_request("update_weights_from_disk", payload)

    def init_weights_update_group(self, master_address, master_port, rank_offset, world_size, group_name, backend):
        # A lost reply can leave a live NCCL group behind. Reset every attempted
        # group on reattachment, including those whose creation never replied.
        self._weight_update_groups.add(group_name)
        result = self._make_request(
            "init_weights_update_group",
            {
                "master_address": master_address,
                "master_port": master_port,
                "rank_offset": rank_offset,
                "world_size": world_size,
                "group_name": group_name,
                "backend": backend,
            },
        )
        return result

    def reset_weights_update_groups(self):
        """Remove dead trainer peers while retaining the serving process."""
        # Old NCCL groups refer to the previous trainer's ranks and cannot be
        # reused, even when the new trainer has the same parallel layout.
        # Process-group shutdown can synchronize peers. A set's iteration order
        # differs across workers, so every engine must destroy groups in the
        # same order or wait forever for a peer destroying another group.
        for group_name in sorted(self._weight_update_groups):
            self._make_request(
                "destroy_weights_update_group",
                {"group_name": group_name},
                timeout=self.args.rollout_health_check_timeout,
            )
            self._weight_update_groups.remove(group_name)

    def destroy_weights_update_group(self, group_name):
        try:
            result = self._make_request(
                "destroy_weights_update_group",
                {
                    "group_name": group_name,
                },
            )
            self._weight_update_groups.discard(group_name)
            return result
        except requests.exceptions.RequestException:
            # catch the case there the engine is just created and does not have the group.
            pass

    def update_weights_from_distributed(
        self,
        names,
        dtypes,
        shapes,
        group_name,
        flush_cache=False,
        weight_version: str | None = None,
        load_format: str | None = None,
    ):
        payload = {
            "names": names,
            "dtypes": [str(dtype).replace("torch.", "") for dtype in dtypes],
            "shapes": shapes,
            "group_name": group_name,
            "flush_cache": flush_cache,
        }
        if weight_version is not None:
            payload["weight_version"] = weight_version
        if load_format is not None:
            payload["load_format"] = load_format
        return self._make_request(
            "update_weights_from_distributed",
            payload,
        )

    def pause_generation(self, mode: str = "abort"):
        if self.node_rank != 0:
            return
        response = requests.post(f"http://{self.server_host}:{self.server_port}/pause_generation", json={"mode": mode})
        response.raise_for_status()
        return response

    def continue_generation(self):
        if self.node_rank != 0:
            return
        response = requests.post(f"http://{self.server_host}:{self.server_port}/continue_generation", json={})
        response.raise_for_status()
        return response

    def post_process_weights(
        self,
        restore_weights_before_load: bool = False,
        post_process_quantization: bool = False,
    ):
        """
        Run post-load weight processing on the SGLang server.

        This is used for restore-before-load and post-load quantization hooks.
        """

        return self._make_request(
            "post_process_weights",
            {
                "restore_weights_before_load": restore_weights_before_load,
                "post_process_quantization": post_process_quantization,
            },
        )

    def start_profile(
        self,
        # The output directory
        output_dir: str | None = None,
        # If set, it profile as many as this number of steps.
        # If it is set, profiling is automatically stopped after this step, and
        # the caller doesn't need to run stop_profile.
        start_step: int | None = None,
        num_steps: int | None = None,
        activities: list[str] | None = None,
        profile_by_stage: bool = False,
        with_stack: bool | None = None,
        record_shapes: bool | None = None,
    ):
        if self.node_rank != 0:
            return
        response = requests.post(
            f"http://{self.server_host}:{self.server_port}/start_profile",
            json={
                "output_dir": output_dir,
                "start_step": start_step,
                "num_steps": num_steps,
                "activities": activities,
                "profile_by_stage": profile_by_stage,
                "with_stack": with_stack,
                "record_shapes": record_shapes,
            },
        )
        response.raise_for_status()
        return response

    def stop_profile(self):
        if self.node_rank != 0:
            return
        response = requests.post(f"http://{self.server_host}:{self.server_port}/stop_profile", json={})
        response.raise_for_status()
        return response

    def simulate_crash(self):
        if self.args.rollout_external or not getattr(self, "process", None):
            logger.info(
                "simulate_crash called but no local engine process exists (rollout_external=%s); skip kill",
                self.args.rollout_external,
            )
            return

        logger.info(f"Simulating crash on engine {self.server_host}:{self.server_port}...")
        self.shutdown()


def _compute_server_args(
    args,
    rank,
    dist_init_addr,
    nccl_port,
    host,
    port,
    worker_type: str = "regular",
    disaggregation_bootstrap_port: int | None = None,
    base_gpu_id: int | None = None,
    sglang_overrides: dict | None = None,
    num_gpus_per_engine: int | None = None,
):
    _gpus_per_engine = num_gpus_per_engine or args.rollout_num_gpus_per_engine
    normalized_overrides = {key.replace("-", "_"): value for key, value in (sglang_overrides or {}).items()}
    pp_size = int(normalized_overrides.get("pp_size", args.sglang_pp_size))
    tp_size = int(normalized_overrides.get("tp_size", _gpus_per_engine // pp_size))
    nnodes = max(1, _gpus_per_engine // args.num_gpus_per_node)
    node_rank = rank % nnodes
    base = base_gpu_id if base_gpu_id is not None else get_base_gpu_id(args, rank)
    base = accelerator.resolve_visible_device_id(base)
    kwargs = {
        "model_path": args.hf_checkpoint,
        "trust_remote_code": True,
        "random_seed": args.seed + rank * args.num_gpus_per_node,
        # memory
        "enable_memory_saver": args.offload_rollout,
        # distributed
        "host": host,
        "port": port,
        "nccl_port": nccl_port,
        "nnodes": nnodes,
        "node_rank": node_rank,
        "dist_init_addr": dist_init_addr,
        "gpu_id_step": 1,
        "base_gpu_id": base,
        # parallel
        "tp_size": tp_size,
        "dp_size": args.sglang_dp_size,
        "pp_size": pp_size,
        "ep_size": args.sglang_ep_size,
        # always skip warmup to prevent warmup timeout.
        "skip_server_warmup": True,
        # always enable draft weights cpu backup so that we run training without mtp weights.
        "enable_draft_weights_cpu_backup": True,
        # Always enable Prometheus metrics so the router /engine_metrics endpoint
        # is available for external scraping.
        "enable_metrics": True,
    }

    if worker_type == "prefill":
        kwargs["disaggregation_mode"] = "prefill"
        kwargs["load_balance_method"] = "follow_bootstrap_room"
        assert (
            disaggregation_bootstrap_port is not None
        ), "disaggregation_bootstrap_port must be set for prefill worker"
        kwargs["disaggregation_bootstrap_port"] = disaggregation_bootstrap_port
    elif worker_type == "decode":
        kwargs["disaggregation_mode"] = "decode"
        kwargs["prefill_round_robin_balance"] = True
    elif worker_type == "encoder":
        kwargs["encoder_only"] = True

    if args.use_rollout_routing_replay:
        kwargs["enable_return_routed_experts"] = True
    if args.fp16:
        kwargs["dtype"] = "float16"
    external_engine_need_check_fields = [k for k in kwargs.keys() if k not in _EXTERNAL_ENGINE_SKIP_CHECK_FIELDS]

    if dataclasses.is_dataclass(ServerArgs):
        server_arg_field_names = {field.name for field in dataclasses.fields(ServerArgs)}
    else:
        # SGLang 0.5.21 represents ServerArgs as a msgspec Struct.
        server_arg_field_names = set(ServerArgs.__struct_fields__)
    unused_keys = set(kwargs.keys())
    for name in server_arg_field_names:
        if worker_type == "decode" and name == "enable_hierarchical_cache":
            continue
        if hasattr(args, f"sglang_{name}") and name not in kwargs:
            kwargs[name] = getattr(args, f"sglang_{name}")
        unused_keys.discard(name)

    # Per-server-group overrides from --sglang-config YAML.
    # Applied after base args so they take highest priority.
    if sglang_overrides:
        renamed_fields = {
            "cuda_graph_max_bs": "cuda_graph_max_bs_decode",
            "cuda_graph_bs": "cuda_graph_bs_decode",
            "piecewise_cuda_graph_tokens": "cuda_graph_bs_prefill",
            "piecewise_cuda_graph_max_tokens": "cuda_graph_max_bs_prefill",
            "piecewise_cuda_graph_compiler": "cuda_graph_tc_compiler",
            "nsa_prefill_backend": "dsa_prefill_backend",
            "nsa_decode_backend": "dsa_decode_backend",
            "mamba_scheduler_strategy": "mamba_radix_cache_strategy",
        }
        prefill_backend_flags = {
            "enable_breakable_cuda_graph": "breakable",
            "disable_piecewise_cuda_graph": "disabled",
            "enforce_piecewise_cuda_graph": "tc_piecewise",
        }
        for key, value in sglang_overrides.items():
            normalized_key = key.replace("-", "_")
            if normalized_key != key:
                logger.warning(
                    f"sglang_overrides key '{key}' normalized to '{normalized_key}' (rank={rank}). "
                    "Please use underscore style in YAML overrides."
                )
            if normalized_key not in server_arg_field_names:
                renamed_key = renamed_fields.get(normalized_key)
                if renamed_key in server_arg_field_names:
                    normalized_key = renamed_key
                elif (
                    normalized_key in prefill_backend_flags and "cuda_graph_backend_prefill" in server_arg_field_names
                ):
                    if not value:
                        continue
                    value = prefill_backend_flags[normalized_key]
                    normalized_key = "cuda_graph_backend_prefill"
            if normalized_key in kwargs:
                logger.info(
                    f"sglang_overrides: overriding {normalized_key}={kwargs[normalized_key]} -> {value} (rank={rank})"
                )
            kwargs[normalized_key] = value
            if normalized_key in server_arg_field_names:
                unused_keys.discard(normalized_key)
            else:
                unused_keys.add(normalized_key)

    if (
        "cuda_graph_backend_prefill" in server_arg_field_names
        and kwargs.get("enable_memory_saver")
        and kwargs.get("cuda_graph_backend_prefill") is None
    ):
        # Breakable is SGLang's default prefill backend on CUDA, but it is incompatible with memory saver mode.
        kwargs["cuda_graph_backend_prefill"] = "disabled"

    # for compatibility with old args
    if len(unused_keys) > 0:
        logger.info(f"Warning: The following arguments is not supported in the current sglang: {unused_keys}.")
        for key in unused_keys:
            kwargs.pop(key)

    return kwargs, external_engine_need_check_fields


_EXTERNAL_ENGINE_SKIP_CHECK_FIELDS = [
    "model_path",
    "trust_remote_code",
    "random_seed",
    "host",
    "port",
    "nccl_port",
    "nnodes",
    "node_rank",
    "dist_init_addr",
    "gpu_id_step",
    "base_gpu_id",
    "tp_size",
    "dp_size",
    "pp_size",
    "ep_size",
    "skip_server_warmup",
    "enable_draft_weights_cpu_backup",
    "enable_metrics",
    "mem_fraction_static",
]
