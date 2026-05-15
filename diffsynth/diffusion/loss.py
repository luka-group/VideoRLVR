from .base_pipeline import BasePipeline
import os
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
import random


def _per_task_reward_metrics(rewards_grouped, task_type):
    """Break down reward stats by task_type for multitask diagnostics.

    Args:
        rewards_grouped: (B, G) tensor of rewards.
        task_type: list of length B with the task label for each prompt, or None.

    Returns dict with keys ``reward_mean/<task>``, ``reward_std/<task>``,
    ``reward_std_within_group_mean/<task>``, ``reward_count/<task>``.
    """
    if task_type is None:
        return {}
    # task_type may arrive as a single string for B=1 batches; normalize to list.
    if isinstance(task_type, str):
        task_list = [task_type]
    else:
        task_list = list(task_type)
    batch_size = rewards_grouped.shape[0]
    if len(task_list) != batch_size:
        return {}
    unique_tasks = sorted(set(task_list))
    out = {}
    for task in unique_tasks:
        mask = torch.tensor(
            [t == task for t in task_list],
            device=rewards_grouped.device,
        )
        sub = rewards_grouped[mask]  # (Nb, G)
        if sub.numel() == 0:
            continue
        out[f"reward_mean/{task}"] = sub.mean().item()
        out[f"reward_std/{task}"] = sub.flatten().std().item() if sub.numel() > 1 else 0.0
        if sub.shape[1] > 1:
            out[f"reward_std_within_group_mean/{task}"] = sub.std(dim=1).mean().item()
        out[f"reward_count/{task}"] = int(sub.shape[0])
    return out


def FlowMatchRolloutDiagnosticLoss(pipe: BasePipeline, reward_fn, group_size=8,
                                    num_inference_steps=50, sde_a=0.0,
                                    sde_cutoff_ratio=1.0, **inputs):
    """
    Rollout-only diagnostic: generate G samples per prompt, score them, log stats.
    Returns a zero loss so training loop runs but no parameters move.

    sde_a=0.0 (default) uses the deterministic Euler step (ODE), matching DPO's
    rollout code path. sde_a>0 uses the SDE step with that noise scale.

    Purpose: verify whether SDE injection is homogenizing rollouts in SDE-GRPO.
    Compare reward_std at sde_a=0 (ODE) vs sde_a=0.3/0.7 (SDE) from the same
    base checkpoint.
    """
    input_latents = inputs["input_latents"]
    batch_size = input_latents.shape[0]
    total_samples = group_size * batch_size
    cutoff_steps = int(num_inference_steps * sde_cutoff_ratio)

    with torch.no_grad():
        pipe.scheduler.set_timesteps(num_inference_steps)

        latents = torch.randn(
            total_samples, *input_latents.shape[1:],
            device=input_latents.device, dtype=input_latents.dtype,
        )
        if "first_frame_latents" in inputs:
            first_frame = inputs["first_frame_latents"].repeat(group_size, 1, 1, 1, 1)
            latents[:, :, 0:1] = first_frame
        else:
            first_frame = None

        gen_inputs = dict(inputs)
        for key in gen_inputs:
            v = gen_inputs[key]
            if isinstance(v, torch.Tensor) and v.shape[0] == batch_size:
                gen_inputs[key] = v.repeat(group_size, *([1] * (v.dim() - 1)))
        gen_inputs["latents"] = latents

        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep_t = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.model_fn(**models, **gen_inputs, timestep=timestep_t)
            if sde_a > 0 and progress_id < cutoff_steps:
                new_latents, _ = pipe.scheduler.sde_step(
                    noise_pred, timestep, gen_inputs["latents"], sde_a=sde_a
                )
            else:
                new_latents = pipe.step(
                    pipe.scheduler, progress_id=progress_id,
                    noise_pred=noise_pred, **gen_inputs
                )
            gen_inputs["latents"] = new_latents
            if first_frame is not None:
                gen_inputs["latents"][:, :, 0:1] = first_frame

        generated_latents = gen_inputs["latents"]

    # Optional: dump decoded rollout videos for offline inspection.
    # Enable by setting env var ROLLOUT_DIAG_DUMP_DIR=/path/to/dir.
    # Writes up to ROLLOUT_DIAG_DUMP_N mp4s (default 4) per forward call,
    # then asserts so we don't flood disk over many steps.
    dump_dir = os.environ.get("ROLLOUT_DIAG_DUMP_DIR")
    if dump_dir:
        import imageio
        from pathlib import Path as _P
        rank = int(os.environ.get("RANK", "0"))
        dump_n = int(os.environ.get("ROLLOUT_DIAG_DUMP_N", "4"))
        out_root = _P(dump_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            n = min(dump_n, generated_latents.shape[0])
            for j in range(n):
                lat = generated_latents[j:j+1]  # (1, C, T, H, W)
                decoded = pipe.vae.decode([lat[0]], pipe.device)  # (1, C, T, H, W) in [-1,1]
                vid = ((decoded[0] + 1.0) / 2.0).clamp(0, 1) * 255.0
                vid = vid.byte().permute(1, 2, 3, 0).cpu().numpy()  # (T, H, W, C) RGB
                task = inputs.get("task_type", ["task"] * batch_size)
                t_name = task[j % batch_size] if isinstance(task, list) else str(task)
                out_path = out_root / f"rank{rank}_sample{j:02d}_{t_name}.mp4"
                w = imageio.get_writer(str(out_path), fps=16, quality=5)
                for t in range(vid.shape[0]):
                    w.append_data(vid[t])
                w.close()
        raise RuntimeError(f"[ROLLOUT_DIAG_DUMP] wrote {n} videos to {out_root} on rank {rank}; unset ROLLOUT_DIAG_DUMP_DIR to continue training.")

    reward_output = reward_fn(
        generated_latents, gt_videos=input_latents, vae=pipe.vae, device=pipe.device,
        first_frame_latents=inputs.get("first_frame_latents"),
        task_type=inputs.get("task_type"),
        sokoban_metadata=inputs.get("sokoban_metadata"),
    )
    rewards = reward_output.rewards  # (B*G,)
    rewards_grouped = rewards.view(group_size, batch_size).T  # (B, G)

    # Attach dummy zero loss that touches ALL trainable params so DDP is satisfied.
    zero_loss = sum(p.sum() * 0.0 for p in pipe.dit.parameters() if p.requires_grad)

    metrics = {
        "loss": zero_loss,
        "reward_mean": rewards.mean().item(),
        "reward_min": rewards.min().item(),
        "reward_max": rewards.max().item(),
        "reward_std": rewards.std().item(),
        "reward_std_within_group_mean": rewards_grouped.std(dim=1).mean().item(),
        "reward_range_within_group_mean": (rewards_grouped.max(dim=1).values - rewards_grouped.min(dim=1).values).mean().item(),
        "sde_a_used": sde_a,
        "sde_cutoff_ratio": sde_cutoff_ratio,
        "sde_cutoff_steps": cutoff_steps,
    }
    metrics.update(_per_task_reward_metrics(rewards_grouped, inputs.get("task_type")))
    return metrics


def FlowMatchGRPOLoss(pipe: BasePipeline, reward_fn, group_size=4, kl_coef=0.1,
                       num_inference_steps=20, ref_pipe=None, advantage_clip=2.0,
                       max_timestep_ratio=1.0, **inputs):
    """
    GRPO loss for flow matching diffusion models.

    Steps:
    1. Generate G complete videos per prompt (no grad) via full denoising
    2. Compute outcome rewards using reward_fn
    3. Compute group-relative advantages
    4. Sample a random timestep, compute advantage-weighted flow matching loss
    5. Add KL penalty against reference model

    Args:
        pipe: The training pipeline (current policy)
        reward_fn: Callable(generated_videos, **kwargs) -> RewardOutput with .rewards (B*G,)
        group_size: Number of samples per prompt (G)
        kl_coef: KL divergence penalty coefficient
        num_inference_steps: Denoising steps for generation
        ref_pipe: Frozen reference pipeline for KL penalty (optional)
        **inputs: Standard pipeline inputs (input_latents, prompt, etc.)
    """
    input_latents = inputs["input_latents"]  # (B, C, T, H, W)
    batch_size = input_latents.shape[0]

    # --- Step 1: Generate G videos per prompt (no grad, batched) ---
    with torch.no_grad():
        pipe.scheduler.set_timesteps(num_inference_steps)

        # Batch all G samples together: (B*G, C, T, H, W)
        latents = torch.randn(
            group_size * batch_size, *input_latents.shape[1:],
            device=input_latents.device, dtype=input_latents.dtype,
        )
        if "first_frame_latents" in inputs:
            first_frame = inputs["first_frame_latents"].repeat(group_size, 1, 1, 1, 1)
            latents[:, :, 0:1] = first_frame

        # Expand all tensor inputs from (B,...) to (B*G,...)
        gen_inputs = dict(inputs)
        for key in gen_inputs:
            v = gen_inputs[key]
            if isinstance(v, torch.Tensor) and v.shape[0] == batch_size:
                gen_inputs[key] = v.repeat(group_size, *([1] * (v.dim() - 1)))
        gen_inputs["latents"] = latents

        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep_t = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.model_fn(**models, **gen_inputs, timestep=timestep_t)
            gen_inputs["latents"] = pipe.step(
                pipe.scheduler, progress_id=progress_id,
                noise_pred=noise_pred, **gen_inputs
            )
        generated_latents = gen_inputs["latents"]  # (B*G, C, T, H, W)

    # --- Step 2: Compute rewards ---
    reward_output = reward_fn(
        generated_latents, gt_videos=input_latents, vae=pipe.vae, device=pipe.device,
        first_frame_latents=inputs.get("first_frame_latents"),
        task_type=inputs.get("task_type"),
        sokoban_metadata=inputs.get("sokoban_metadata"),
    )
    rewards = reward_output.rewards  # (B*G,)

    # --- Step 3: Group-relative advantages ---
    rewards_grouped = rewards.view(group_size, batch_size).T  # (B, G)
    mean_r = rewards_grouped.mean(dim=1, keepdim=True)
    std_r = rewards_grouped.std(dim=1, keepdim=True) + 1e-8
    advantages = ((rewards_grouped - mean_r) / std_r).T.reshape(-1)  # (B*G,)
    if advantage_clip is not None:
        advantages = advantages.clamp(0, advantage_clip)  # positive-only (REINFORCE leave-one-out)

    # --- Step 4: Advantage-weighted flow matching loss ---
    # Per-sample timestep sampling, biased toward early (structural) timesteps
    num_samples = batch_size * group_size
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
    # Cap to early timesteps where structural decisions happen
    grpo_max = int(max_timestep_ratio * len(pipe.scheduler.timesteps))
    max_timestep_boundary = min(max_timestep_boundary, max(grpo_max, min_timestep_boundary + 1))
    # Per-sample timesteps: each sample gets its own random timestep
    timestep_ids = torch.randint(min_timestep_boundary, max_timestep_boundary, (num_samples,))
    timesteps = pipe.scheduler.timesteps[timestep_ids].to(dtype=pipe.torch_dtype, device=pipe.device)  # (B*G,)

    # Per-sample sigmas for noise mixing
    sigmas = pipe.scheduler.sigmas[timestep_ids].to(dtype=pipe.torch_dtype, device=pipe.device)  # (B*G,)
    sigmas_bcast = sigmas.view(num_samples, *([1] * (generated_latents.dim() - 1)))  # (B*G, 1, 1, 1, 1)

    # Use generated latents as the "clean" signal for flow matching
    noise = torch.randn_like(generated_latents)
    noisy_latents = (1 - sigmas_bcast) * generated_latents + sigmas_bcast * noise
    training_target = noise - generated_latents  # flow matching target (timestep-independent)

    if "first_frame_latents" in inputs:
        first_frame = inputs["first_frame_latents"].repeat(group_size, 1, 1, 1, 1)
        noisy_latents[:, :, 0:1] = first_frame

    # Expand prompt embeddings for group
    grpo_inputs = dict(inputs)
    for key in grpo_inputs:
        v = grpo_inputs[key]
        if isinstance(v, torch.Tensor) and v.shape[0] == batch_size and batch_size < noisy_latents.shape[0]:
            grpo_inputs[key] = v.repeat(group_size, *([1] * (v.dim() - 1)))
    grpo_inputs["latents"] = noisy_latents

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **grpo_inputs, timestep=timesteps)

    if "first_frame_latents" in inputs:
        noise_pred = noise_pred[:, :, 1:]
        training_target = training_target[:, :, 1:]

    # Per-sample MSE loss weighted by advantage
    per_sample_loss = ((noise_pred.float() - training_target.float()) ** 2).mean(dim=list(range(1, noise_pred.dim())))
    # Per-sample training weights
    training_weights = pipe.scheduler.linear_timesteps_weights[timestep_ids].to(device=pipe.device)  # (B*G,)
    flow_loss = (advantages.detach() * per_sample_loss * training_weights.detach()).mean()

    # --- Step 5: KL penalty against reference model ---
    kl_loss = torch.tensor(0.0, device=pipe.device)
    if ref_pipe is not None and kl_coef > 0:
        with torch.no_grad():
            ref_models = {name: getattr(ref_pipe, name) for name in ref_pipe.in_iteration_models}
            ref_noise_pred = ref_pipe.model_fn(**ref_models, **grpo_inputs, timestep=timesteps)
            if "first_frame_latents" in inputs:
                ref_noise_pred = ref_noise_pred[:, :, 1:]
        kl_loss = kl_coef * F.mse_loss(noise_pred.float(), ref_noise_pred.float())

    total_loss = flow_loss + kl_loss

    # Build metrics dict for logging
    metrics = {
        "loss": total_loss,
        "flow_loss": flow_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "reward_mean": rewards.mean().detach(),
        "reward_min": rewards.min().detach(),
        "reward_max": rewards.max().detach(),
        "reward_std": rewards.std().detach(),
        "advantage_std": advantages.std().detach(),
    }
    metrics.update(_per_task_reward_metrics(rewards_grouped, inputs.get("task_type")))
    # Include per-component metrics from reward_output if available
    if hasattr(reward_output, "metrics") and reward_output.metrics:
        for k, v in reward_output.metrics.items():
            if isinstance(v, torch.Tensor):
                metrics[k] = v.detach().mean() if v.numel() > 1 else v.detach()
            elif isinstance(v, (int, float)):
                metrics[k] = v

    return metrics


def FlowMatchSDEGRPOLoss(pipe: BasePipeline, reward_fn, group_size=8, kl_coef=0.004,
                          num_inference_steps=10, ref_pipe=None,
                          sde_a=0.7, sde_cutoff_ratio=1.0, ppo_clip_eps=0.001,
                          num_loss_steps=None, micro_batch_size=4,
                          diverse_cfg=False, cfg_range=(0.6, 1.4), **inputs):
    """
    SDE-GRPO loss for flow matching diffusion models.

    Converts the deterministic ODE to an equivalent SDE, giving each denoising
    step a Gaussian policy with tractable log-probs. This enables proper
    PPO-style importance ratios instead of the broken advantage × MSE approach.

    Based on Flow-GRPO (arxiv 2505.05470) and VGGRPO (arxiv 2603.26599).

    Loss = (1/G)Σ_k (1/T)Σ_t [min(ρ_t·A^k, clip(ρ_t)·A^k)] + β·D_KL

    Steps:
    1. Generate G videos via SDE denoising, storing full trajectory
    2. Compute rewards and group-relative advantages
    3. For each denoising step, compute importance ratio and PPO-clipped loss
    4. Add closed-form KL penalty against reference model
    """
    input_latents = inputs["input_latents"]  # (B, C, T, H, W)
    batch_size = input_latents.shape[0]

    # === Phase A: SDE Generation (no grad) — micro-batched ===
    total_samples = group_size * batch_size
    with torch.no_grad():
        pipe.scheduler.set_timesteps(num_inference_steps)

        # Initialize full latents (B*G, C, T, H, W)
        latents = torch.randn(
            total_samples, *input_latents.shape[1:],
            device=input_latents.device, dtype=input_latents.dtype,
        )
        first_frame = None
        if "first_frame_latents" in inputs:
            first_frame = inputs["first_frame_latents"].repeat(group_size, 1, 1, 1, 1)
            latents[:, :, 0:1] = first_frame

        # Expand all tensor inputs from (B,...) to (B*G,...)
        gen_inputs_full = dict(inputs)
        for key in gen_inputs_full:
            v = gen_inputs_full[key]
            if isinstance(v, torch.Tensor) and v.shape[0] == batch_size:
                gen_inputs_full[key] = v.repeat(group_size, *([1] * (v.dim() - 1)))

        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}

        trajectory = [latents.cpu()]  # x_T, offload to CPU
        old_v_preds = []

        # SDE noise only over the first `sde_cutoff_steps` denoising steps;
        # remaining steps fall back to the deterministic Euler ODE step. This
        # matches the early-step focus motivation: stochastic exploration in
        # the high-noise regime, deterministic refinement in low-noise tail.
        sde_cutoff_steps = max(1, int(sde_cutoff_ratio * len(pipe.scheduler.timesteps)))

        # Per-sample velocity scaling for diversity (similar effect to varying CFG)
        if diverse_cfg:
            cfg_low, cfg_high = cfg_range
            cfg_scales = torch.linspace(cfg_low, cfg_high, total_samples,
                                        device=input_latents.device, dtype=input_latents.dtype)
            # Reshape for broadcasting: (B*G, 1, 1, 1, 1)
            cfg_scales = cfg_scales.view(-1, 1, 1, 1, 1)
        else:
            cfg_scales = None

        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep_t = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)

            # Micro-batch the forward pass
            v_pred_chunks = []
            for mb_start in range(0, total_samples, micro_batch_size):
                mb_end = min(mb_start + micro_batch_size, total_samples)
                mb_inputs = {k: v[mb_start:mb_end] if isinstance(v, torch.Tensor) and v.shape[0] == total_samples else v
                             for k, v in gen_inputs_full.items()}
                mb_inputs["latents"] = latents[mb_start:mb_end]
                v_pred_chunk = pipe.model_fn(**models, **mb_inputs, timestep=timestep_t)
                v_pred_chunks.append(v_pred_chunk)
            v_pred = torch.cat(v_pred_chunks, dim=0)

            # Scale velocity per sample for behavioral diversity
            if cfg_scales is not None:
                v_pred = v_pred * cfg_scales

            if progress_id < sde_cutoff_steps:
                latents, noise_used = pipe.scheduler.sde_step(
                    v_pred, timestep, latents, sde_a=sde_a
                )
            else:
                # Deterministic Euler step — no policy stochasticity here, so
                # these steps cannot contribute to the per-step gradient loss
                # (their log-ratio is undefined). num_loss_steps must therefore
                # stay <= sde_cutoff_steps; train.py enforces this.
                latents = pipe.scheduler.step(v_pred, timestep, latents)

            # Re-inject first frame (deterministic, not part of policy)
            if first_frame is not None:
                latents[:, :, 0:1] = first_frame

            trajectory.append(latents.cpu())  # offload to CPU
            old_v_preds.append(v_pred.cpu())  # offload to CPU

        generated_latents = trajectory[-1].to(pipe.device)  # (B*G, C, T, H, W)

    # === Phase B: Compute rewards and advantages ===
    reward_output = reward_fn(
        generated_latents, gt_videos=input_latents, vae=pipe.vae, device=pipe.device,
        first_frame_latents=inputs.get("first_frame_latents"),
        task_type=inputs.get("task_type"),
        sokoban_metadata=inputs.get("sokoban_metadata"),
    )
    rewards = reward_output.rewards  # (B*G,)
    del generated_latents  # free GPU memory

    # Group-relative advantages (z-score normalized)
    rewards_grouped = rewards.view(group_size, batch_size).T  # (B, G)
    mean_r = rewards_grouped.mean(dim=1, keepdim=True)
    std_r = rewards_grouped.std(dim=1, keepdim=True) + 1e-8
    advantages = ((rewards_grouped - mean_r) / std_r).T.reshape(-1)  # (B*G,)

    # Free generation-phase GPU memory before gradient computation
    del latents, gen_inputs_full
    torch.cuda.empty_cache()

    # === Phase C: Per-step policy gradient loss (WITH grad, micro-batched) ===
    # Expand prompt inputs for B*G batch
    loss_inputs_full = dict(inputs)
    for key in loss_inputs_full:
        v = loss_inputs_full[key]
        if isinstance(v, torch.Tensor) and v.shape[0] == batch_size:
            loss_inputs_full[key] = v.repeat(group_size, *([1] * (v.dim() - 1)))

    ref_models = None
    if ref_pipe is not None:
        ref_models = {name: getattr(ref_pipe, name) for name in ref_pipe.in_iteration_models}

    # Multi-step gradient with activation checkpointing: each step's model
    # forward pass is wrapped in torch.utils.checkpoint so activations are
    # recomputed during backward instead of stored. This keeps peak memory
    # constant (~same as L=1) regardless of num_loss_steps, at the cost of
    # 2x forward compute. Compatible with DDP (single backward call).
    # Restrict gradient steps to the SDE-noisy window — deterministic steps
    # have zero transition variance and produce undefined log-ratios.
    all_steps = list(range(sde_cutoff_steps))
    if num_loss_steps is not None and num_loss_steps < len(all_steps):
        candidate_steps = all_steps[:num_loss_steps]
    else:
        candidate_steps = all_steps

    num_steps = len(candidate_steps)
    total_policy_loss = torch.tensor(0.0, device=pipe.device)
    total_kl_loss = torch.tensor(0.0, device=pipe.device)
    total_log_ratio = 0.0
    total_clip_count = 0
    total_count = 0

    # Adaptive: use activation checkpointing only when L > 2 (L <= 2 fits in memory)
    use_checkpoint = num_steps > 2

    # Helper for checkpointed model forward (only tensor args are tracked by checkpoint)
    def _checkpointed_model_fn(x_t_input, timestep_input):
        loss_inputs_full["latents"] = x_t_input
        return pipe.model_fn(**models, **loss_inputs_full, timestep=timestep_input)

    for step_idx in candidate_steps:
        timestep = pipe.scheduler.timesteps[step_idx]
        timestep_t = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)

        x_t = trajectory[step_idx].to(pipe.device).detach()
        x_next = trajectory[step_idx + 1].to(pipe.device).detach()
        old_v = old_v_preds[step_idx].to(pipe.device)

        # Current model prediction (WITH grad)
        if use_checkpoint:
            v_theta = torch_checkpoint(
                _checkpointed_model_fn, x_t, timestep_t, use_reentrant=False
            )
        else:
            loss_inputs_full["latents"] = x_t
            v_theta = pipe.model_fn(**models, **loss_inputs_full, timestep=timestep_t)

        # SDE transition mean and variance
        mu_theta, var_t = pipe.scheduler.sde_mean_and_variance(v_theta, timestep, x_t, sde_a)

        with torch.no_grad():
            mu_old, _ = pipe.scheduler.sde_mean_and_variance(old_v, timestep, x_t, sde_a)

        # Exclude first frame (deterministic, not part of policy)
        if first_frame is not None:
            mu_theta_policy = mu_theta[:, :, 1:]
            mu_old_policy = mu_old[:, :, 1:]
            x_next_policy = x_next[:, :, 1:]
        else:
            mu_theta_policy = mu_theta
            mu_old_policy = mu_old
            x_next_policy = x_next

        # Log importance ratio: log(π_θ / π_old)
        dims = list(range(1, x_next_policy.dim()))
        diff_theta = ((x_next_policy - mu_theta_policy) ** 2).mean(dim=dims)
        diff_old = ((x_next_policy - mu_old_policy) ** 2).mean(dim=dims)
        log_ratio = -0.5 / var_t * (diff_theta - diff_old)
        log_ratio = log_ratio.clamp(-10, 10)

        # PPO clipped objective
        ratio = torch.exp(log_ratio)
        surr1 = ratio * advantages.detach()
        surr2 = ratio.clamp(1 - ppo_clip_eps, 1 + ppo_clip_eps) * advantages.detach()
        step_policy_loss = -torch.min(surr1, surr2).mean()

        # Track clipping statistics (no grad)
        with torch.no_grad():
            clipped = (ratio < 1 - ppo_clip_eps) | (ratio > 1 + ppo_clip_eps)
            total_clip_count += clipped.sum().item()
            total_count += clipped.numel()
            total_log_ratio += log_ratio.mean().item()

        # Closed-form KL against reference model
        step_kl_loss = torch.tensor(0.0, device=pipe.device)
        if ref_pipe is not None and kl_coef > 0:
            with torch.no_grad():
                loss_inputs_full["latents"] = x_t
                v_ref = ref_pipe.model_fn(**ref_models, **loss_inputs_full, timestep=timestep_t)
                mu_ref, _ = pipe.scheduler.sde_mean_and_variance(v_ref, timestep, x_t, sde_a)

            if first_frame is not None:
                mu_ref_policy = mu_ref[:, :, 1:]
            else:
                mu_ref_policy = mu_ref

            step_kl_loss = ((mu_theta_policy - mu_ref_policy.detach()) ** 2).mean(dim=dims) / (2 * var_t)
            step_kl_loss = step_kl_loss.mean()

        # Accumulate (averaged over steps to preserve loss scale)
        total_policy_loss = total_policy_loss + step_policy_loss / num_steps
        total_kl_loss = total_kl_loss + step_kl_loss / num_steps

        # Free non-graph tensors for this step
        del x_t, x_next, old_v, mu_old

    final_loss = total_policy_loss + kl_coef * total_kl_loss

    # Build metrics dict
    metrics = {
        "loss": final_loss,
        "policy_loss": total_policy_loss.detach().item(),
        "kl_loss": (kl_coef * total_kl_loss).detach().item(),
        "num_loss_steps_used": num_steps,
        "sde_cutoff_steps": sde_cutoff_steps,
        "log_ratio_mean": total_log_ratio / num_steps,
        "clip_fraction": total_clip_count / max(total_count, 1),
        "reward_mean": rewards.mean().item(),
        "reward_min": rewards.min().item(),
        "reward_max": rewards.max().item(),
        "reward_std": rewards.std().item(),
        "advantage_std": advantages.std().item(),
    }
    metrics.update(_per_task_reward_metrics(rewards_grouped, inputs.get("task_type")))
    if hasattr(reward_output, "metrics") and reward_output.metrics:
        for k, v in reward_output.metrics.items():
            if isinstance(v, torch.Tensor):
                metrics[k] = v.detach().mean().item() if v.numel() > 1 else v.item()
            elif isinstance(v, (int, float)):
                metrics[k] = v

    return metrics


def FlowMatchDPOLoss(pipe: BasePipeline, reward_fn, ref_pipe, group_size=4, beta=1.0,
                     num_inference_steps=20, max_timestep_ratio=1.0, kl_coef=0.0, **inputs):
    """
    DPO loss for flow matching diffusion models.

    Unlike GRPO (advantage × MSE), DPO uses a well-defined binary cross-entropy
    on preferences: L = -log σ(β × (margin_w - margin_l)) where
    margin = loss_ref - loss_θ ≈ log(π_θ/π_ref).

    Steps:
    1. Generate G complete videos per prompt (no grad)
    2. Compute rewards, select winner (best) and loser (worst) per prompt
    3. Add SAME noise at SAME timestep to winner and loser (fair comparison)
    4. Forward pass current + reference model on winner/loser pair
    5. Compute DPO loss from per-sample flow matching loss differences
    """
    assert ref_pipe is not None, "DPO requires a reference pipeline"
    input_latents = inputs["input_latents"]  # (B, C, T, H, W)
    batch_size = input_latents.shape[0]

    # --- Step 1: Generate G videos per prompt (no grad, batched) ---
    with torch.no_grad():
        pipe.scheduler.set_timesteps(num_inference_steps)

        latents = torch.randn(
            group_size * batch_size, *input_latents.shape[1:],
            device=input_latents.device, dtype=input_latents.dtype,
        )
        if "first_frame_latents" in inputs:
            first_frame = inputs["first_frame_latents"].repeat(group_size, 1, 1, 1, 1)
            latents[:, :, 0:1] = first_frame

        gen_inputs = dict(inputs)
        for key in gen_inputs:
            v = gen_inputs[key]
            if isinstance(v, torch.Tensor) and v.shape[0] == batch_size:
                gen_inputs[key] = v.repeat(group_size, *([1] * (v.dim() - 1)))
        gen_inputs["latents"] = latents

        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep_t = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.model_fn(**models, **gen_inputs, timestep=timestep_t)
            gen_inputs["latents"] = pipe.step(
                pipe.scheduler, progress_id=progress_id,
                noise_pred=noise_pred, **gen_inputs
            )
        generated_latents = gen_inputs["latents"]  # (B*G, C, T, H, W)

    # --- Step 2: Compute rewards and select winner/loser ---
    reward_output = reward_fn(
        generated_latents, gt_videos=input_latents, vae=pipe.vae, device=pipe.device,
        first_frame_latents=inputs.get("first_frame_latents"),
        task_type=inputs.get("task_type"),
        sokoban_metadata=inputs.get("sokoban_metadata"),
    )
    rewards = reward_output.rewards  # (B*G,)

    rewards_grouped = rewards.view(group_size, batch_size).T  # (B, G)
    winner_idx = rewards_grouped.argmax(dim=1)  # (B,)
    loser_idx = rewards_grouped.argmin(dim=1)   # (B,)
    valid_mask = (winner_idx != loser_idx).float().to(device=pipe.device)  # (B,)

    # Gather winner/loser latents
    all_gen = generated_latents.view(group_size, batch_size, *generated_latents.shape[1:])  # (G, B, C, T, H, W)
    all_gen = all_gen.permute(1, 0, 2, 3, 4, 5)  # (B, G, C, T, H, W)
    b_idx = torch.arange(batch_size, device=pipe.device)
    winner_latents = all_gen[b_idx, winner_idx].detach()  # (B, C, T, H, W)
    loser_latents = all_gen[b_idx, loser_idx].detach()    # (B, C, T, H, W)

    # --- Step 3: Shared noise + shared timestep per prompt ---
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
    dpo_max = int(max_timestep_ratio * len(pipe.scheduler.timesteps))
    max_timestep_boundary = min(max_timestep_boundary, max(dpo_max, min_timestep_boundary + 1))

    timestep_ids = torch.randint(min_timestep_boundary, max_timestep_boundary, (batch_size,))
    timesteps = pipe.scheduler.timesteps[timestep_ids].to(dtype=pipe.torch_dtype, device=pipe.device)  # (B,)
    sigmas = pipe.scheduler.sigmas[timestep_ids].to(dtype=pipe.torch_dtype, device=pipe.device)  # (B,)
    sigmas_bcast = sigmas.view(batch_size, *([1] * (winner_latents.dim() - 1)))  # (B, 1, 1, 1, 1)

    # Same noise for winner and loser — ensures fair comparison
    noise = torch.randn_like(winner_latents)  # (B, C, T, H, W)
    noisy_winner = (1 - sigmas_bcast) * winner_latents + sigmas_bcast * noise
    noisy_loser = (1 - sigmas_bcast) * loser_latents + sigmas_bcast * noise
    target_winner = noise - winner_latents
    target_loser = noise - loser_latents

    if "first_frame_latents" in inputs:
        first_frame = inputs["first_frame_latents"]  # (B, C, 1, H, W)
        noisy_winner[:, :, 0:1] = first_frame
        noisy_loser[:, :, 0:1] = first_frame

    # --- Step 4: Batched forward pass — current model (with grad) ---
    noisy_pair = torch.cat([noisy_winner, noisy_loser], dim=0)  # (2B, C, T, H, W)
    timesteps_pair = torch.cat([timesteps, timesteps], dim=0)   # (2B,)

    pair_inputs = dict(inputs)
    for key in pair_inputs:
        v = pair_inputs[key]
        if isinstance(v, torch.Tensor) and v.shape[0] == batch_size:
            pair_inputs[key] = v.repeat(2, *([1] * (v.dim() - 1)))
    pair_inputs["latents"] = noisy_pair

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred_pair = pipe.model_fn(**models, **pair_inputs, timestep=timesteps_pair)

    if "first_frame_latents" in inputs:
        noise_pred_pair = noise_pred_pair[:, :, 1:]
        target_winner = target_winner[:, :, 1:]
        target_loser = target_loser[:, :, 1:]

    pred_w = noise_pred_pair[:batch_size]
    pred_l = noise_pred_pair[batch_size:]
    loss_dims = list(range(1, pred_w.dim()))
    loss_theta_w = ((pred_w.float() - target_winner.float()) ** 2).mean(dim=loss_dims)  # (B,)
    loss_theta_l = ((pred_l.float() - target_loser.float()) ** 2).mean(dim=loss_dims)   # (B,)

    # --- Step 5: Reference model forward (no grad) ---
    with torch.no_grad():
        ref_models = {name: getattr(ref_pipe, name) for name in ref_pipe.in_iteration_models}
        ref_pred_pair = ref_pipe.model_fn(**ref_models, **pair_inputs, timestep=timesteps_pair)
        if "first_frame_latents" in inputs:
            ref_pred_pair = ref_pred_pair[:, :, 1:]
        ref_pred_w = ref_pred_pair[:batch_size]
        ref_pred_l = ref_pred_pair[batch_size:]
        loss_ref_w = ((ref_pred_w.float() - target_winner.float()) ** 2).mean(dim=loss_dims)  # (B,)
        loss_ref_l = ((ref_pred_l.float() - target_loser.float()) ** 2).mean(dim=loss_dims)   # (B,)

    # --- Step 6: DPO loss ---
    # margin ≈ log(π_θ/π_ref): positive means θ improved over ref
    margin_w = loss_ref_w - loss_theta_w  # (B,)
    margin_l = loss_ref_l - loss_theta_l  # (B,)
    logits = beta * (margin_w - margin_l)  # (B,)

    training_weights = pipe.scheduler.linear_timesteps_weights[timestep_ids].to(device=pipe.device)  # (B,)
    per_sample_dpo = -F.logsigmoid(logits)  # (B,)
    dpo_loss = (per_sample_dpo * valid_mask * training_weights.detach()).sum() / valid_mask.sum().clamp(min=1)

    # --- Step 6b: Explicit KL regularization (optional) ---
    # MSE between current and reference predictions, averaged over winner+loser
    if kl_coef > 0:
        kl_w = ((pred_w.float() - ref_pred_w.float()) ** 2).mean(dim=loss_dims)  # (B,)
        kl_l = ((pred_l.float() - ref_pred_l.float()) ** 2).mean(dim=loss_dims)  # (B,)
        kl_loss = kl_coef * ((kl_w + kl_l) / 2).mean()
        total_loss = dpo_loss + kl_loss
    else:
        kl_loss = torch.tensor(0.0, device=pipe.device)
        total_loss = dpo_loss

    # --- Step 7: Metrics ---
    winner_rewards = rewards_grouped[b_idx, winner_idx]
    loser_rewards = rewards_grouped[b_idx, loser_idx]

    metrics = {
        "loss": total_loss,
        "dpo_loss": dpo_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "dpo_logits_mean": logits.detach().mean(),
        "dpo_margin_w": margin_w.detach().mean(),
        "dpo_margin_l": margin_l.detach().mean(),
        "dpo_accuracy": (logits.detach() > 0).float().mean(),
        "reward_mean": rewards.mean().detach(),
        "reward_std": rewards.std().detach(),
        "reward_winner_mean": winner_rewards.mean().detach(),
        "reward_loser_mean": loser_rewards.mean().detach(),
        "reward_gap": (winner_rewards - loser_rewards).mean().detach(),
        "valid_pairs": valid_mask.sum().detach(),
    }
    metrics.update(_per_task_reward_metrics(rewards_grouped, inputs.get("task_type")))
    if hasattr(reward_output, "metrics") and reward_output.metrics:
        for k, v in reward_output.metrics.items():
            if isinstance(v, torch.Tensor):
                metrics[k] = v.detach().mean() if v.numel() > 1 else v.detach()
            elif isinstance(v, (int, float)):
                metrics[k] = v

    return metrics


def FlowMatchSFTLoss(pipe: BasePipeline, **inputs):
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    
    noise = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    
    if "first_frame_latents" in inputs:
        inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]
    
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
    
    if "first_frame_latents" in inputs:
        noise_pred = noise_pred[:, :, 1:]
        training_target = training_target[:, :, 1:]
    
    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss


def DirectDistillLoss(pipe: BasePipeline, **inputs):
    pipe.scheduler.set_timesteps(inputs["num_inference_steps"])
    pipe.scheduler.training = True
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
        timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep, progress_id=progress_id)
        inputs["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred, **inputs)
    loss = torch.nn.functional.mse_loss(inputs["latents"].float(), inputs["input_latents"].float())
    return loss


class TrajectoryImitationLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.initialized = False
    
    def initialize(self, device):
        import lpips # TODO: remove it
        self.loss_fn = lpips.LPIPS(net='alex').to(device)
        self.initialized = True

    def fetch_trajectory(self, pipe: BasePipeline, timesteps_student, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        trajectory = [inputs_shared["latents"].clone()]

        pipe.scheduler.set_timesteps(num_inference_steps, target_timesteps=timesteps_student)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

            trajectory.append(inputs_shared["latents"].clone())
        return pipe.scheduler.timesteps, trajectory
    
    def align_trajectory(self, pipe: BasePipeline, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        loss = 0
        pipe.scheduler.set_timesteps(num_inference_steps, training=True)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)

            progress_id_teacher = torch.argmin((timesteps_teacher - timestep).abs())
            inputs_shared["latents"] = trajectory_teacher[progress_id_teacher]

            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )

            sigma = pipe.scheduler.sigmas[progress_id]
            sigma_ = 0 if progress_id + 1 >= len(pipe.scheduler.timesteps) else pipe.scheduler.sigmas[progress_id + 1]
            if progress_id + 1 >= len(pipe.scheduler.timesteps):
                latents_ = trajectory_teacher[-1]
            else:
                progress_id_teacher = torch.argmin((timesteps_teacher - pipe.scheduler.timesteps[progress_id + 1]).abs())
                latents_ = trajectory_teacher[progress_id_teacher]
            
            target = (latents_ - inputs_shared["latents"]) / (sigma_ - sigma)
            loss = loss + torch.nn.functional.mse_loss(noise_pred.float(), target.float()) * pipe.scheduler.training_weight(timestep)
        return loss
    
    def compute_regularization(self, pipe: BasePipeline, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        inputs_shared["latents"] = trajectory_teacher[0]
        pipe.scheduler.set_timesteps(num_inference_steps)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

        image_pred = pipe.vae_decoder(inputs_shared["latents"])
        image_real = pipe.vae_decoder(trajectory_teacher[-1])
        loss = self.loss_fn(image_pred.float(), image_real.float())
        return loss

    def forward(self, pipe: BasePipeline, inputs_shared, inputs_posi, inputs_nega):
        if not self.initialized:
            self.initialize(pipe.device)
        with torch.no_grad():
            pipe.scheduler.set_timesteps(8)
            timesteps_teacher, trajectory_teacher = self.fetch_trajectory(inputs_shared["teacher"], pipe.scheduler.timesteps, inputs_shared, inputs_posi, inputs_nega, 50, 2)
            timesteps_teacher = timesteps_teacher.to(dtype=pipe.torch_dtype, device=pipe.device)
        loss_1 = self.align_trajectory(pipe, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss_2 = self.compute_regularization(pipe, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss = loss_1 + loss_2
        return loss
