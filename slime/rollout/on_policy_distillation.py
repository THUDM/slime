import aiohttp
import torch

from slime.utils.processing_utils import encode_image_for_rollout_engine
from slime.utils.types import Sample


async def reward_func(args, sample, **kwargs):
    payload = {
        # "text": sample.prompt + sample.response,
        "input_ids": sample.tokens,
        "sampling_params": {
            "temperature": args.rollout_temperature,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "logprob_start_len": 0,
    }

    if sample.multimodal_inputs and sample.multimodal_inputs.get("images"):
        image_data = sample.multimodal_inputs["images"]
        payload["image_data"] = [encode_image_for_rollout_engine(image) for image in image_data]

    session_kwargs = {}
    async with aiohttp.ClientSession(**session_kwargs) as session:
        async with session.post(args.rm_url, json=payload) as resp:
            resp.raise_for_status()
            return await resp.json()


def post_process_rewards(args, samples: list[Sample], **kwargs):
    """Process rewards from teacher model and extract teacher log probabilities.

    This function:
    1. Extracts teacher log-probs from the reward response (which contains sglang's logprob output)
    2. Trims them to match the response length
    3. Stores them in sample.teacher_log_probs for OPD KL penalty computation
    4. Returns scalar rewards (0.0 for pure distillation) compatible with GRPO/PPO

    Note: The reward_func calls the teacher server which returns token-level log-probs.
    For pure on-policy distillation without task rewards, we return 0.0 for each sample.
    The actual learning signal comes from the OPD KL penalty applied in compute_advantages_and_returns.
    """
    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    response_lengths = [sample.response_length for sample in samples]

    # The same-vocabulary teacher is queried with sample.tokens. Check that
    # its scored response suffix actually corresponds to those tokens.
    for index, (sample, reward) in enumerate(zip(samples, raw_rewards, strict=True)):
        response_length = sample.response_length
        if response_length == 0:
            continue
        if not 0 < response_length < len(sample.tokens):
            raise ValueError(f"Invalid response length for OPD sample {index}.")
        entries = reward["meta_info"]["input_token_logprobs"][1:]
        if len(entries) < response_length:
            raise ValueError(f"Teacher response is too short for OPD sample {index}.")
        if any(
            not isinstance(entry, (list, tuple)) or len(entry) < 2 or entry[1] != token
            for entry, token in zip(entries[-response_length:], sample.tokens[-response_length:], strict=True)
        ):
            raise ValueError(f"Teacher response tokens do not match OPD sample {index}.")

    # Extract teacher log-probs from the sglang response
    teacher_log_probs = [
        torch.tensor([item[0] for item in reward["meta_info"]["input_token_logprobs"][1:]], dtype=torch.float32)
        for reward in raw_rewards
    ]
    teacher_log_probs = [
        t_log_prob[-response_length:]
        for t_log_prob, response_length in zip(teacher_log_probs, response_lengths, strict=False)
    ]

    # Validate every nonempty response before mutating any sample.
    for index, (response_length, log_probs) in enumerate(zip(response_lengths, teacher_log_probs, strict=True)):
        if response_length and (log_probs.ndim != 1 or not torch.isfinite(log_probs).all()):
            raise ValueError(f"Non-finite or malformed teacher log-probabilities for OPD sample {index}.")

    for sample, t_log_probs in zip(samples, teacher_log_probs, strict=False):
        sample.teacher_log_probs = t_log_probs

    # Return scalar rewards for GRPO/PPO advantage estimator
    # For pure on-policy distillation, we use 0.0 as the task reward.
    # The learning signal comes entirely from the OPD KL penalty.
    # If you have task rewards, you can add them here.
    scalar_rewards = [0.0] * len(samples)

    return scalar_rewards, scalar_rewards
