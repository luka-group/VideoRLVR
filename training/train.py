import torch, os, json, argparse, accelerate, warnings, copy
from diffsynth.core import UnifiedDataset
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.diffusion import *
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None, audio_processor_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        reward_fn=None,
        grpo_group_size=4,
        grpo_kl_coef=0.1,
        grpo_num_inference_steps=20,
        grpo_advantage_clip=2.0,
        grpo_max_timestep_ratio=1.0,
        dpo_beta=1.0,
        dpo_group_size=4,
        dpo_num_inference_steps=20,
        dpo_max_timestep_ratio=1.0,
        dpo_kl_coef=0.0,
        sde_grpo_group_size=8,
        sde_grpo_kl_coef=0.004,
        sde_grpo_num_inference_steps=10,
        sde_grpo_sde_a=0.7,
        sde_grpo_sde_cutoff_ratio=1.0,
        sde_grpo_ppo_clip_eps=0.001,
        sde_grpo_num_loss_steps=0,
        sde_grpo_micro_batch_size=4,
        sde_grpo_diverse_cfg=False,
        sde_grpo_cfg_range=(0.6, 1.4),
        dataset_base_path=None,
    ):
        super().__init__()
        # Warning
        if not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
            use_gradient_checkpointing = True
        
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/") if tokenizer_path is None else ModelConfig(tokenizer_path)
        audio_processor_config = self.parse_path_or_model_id(audio_processor_path)
        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config, audio_processor_config=audio_processor_config)
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)
        
        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )
        
        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.dataset_base_path = dataset_base_path or ""
        # Store GRPO config
        self.reward_fn = reward_fn
        self.grpo_group_size = grpo_group_size
        self.grpo_kl_coef = grpo_kl_coef
        self.grpo_num_inference_steps = grpo_num_inference_steps
        self.grpo_advantage_clip = grpo_advantage_clip
        self.grpo_max_timestep_ratio = grpo_max_timestep_ratio
        # Store DPO config
        self.dpo_beta = dpo_beta
        self.dpo_group_size = dpo_group_size
        self.dpo_num_inference_steps = dpo_num_inference_steps
        self.dpo_max_timestep_ratio = dpo_max_timestep_ratio
        self.dpo_kl_coef = dpo_kl_coef
        # Store SDE-GRPO config
        self.sde_grpo_group_size = sde_grpo_group_size
        self.sde_grpo_kl_coef = sde_grpo_kl_coef
        self.sde_grpo_num_inference_steps = sde_grpo_num_inference_steps
        self.sde_grpo_sde_a = sde_grpo_sde_a
        self.sde_grpo_sde_cutoff_ratio = sde_grpo_sde_cutoff_ratio
        self.sde_grpo_ppo_clip_eps = sde_grpo_ppo_clip_eps
        self.sde_grpo_num_loss_steps = sde_grpo_num_loss_steps
        self.sde_grpo_micro_batch_size = sde_grpo_micro_batch_size
        self.sde_grpo_diverse_cfg = sde_grpo_diverse_cfg
        self.sde_grpo_cfg_range = sde_grpo_cfg_range
        self.ref_pipe = None  # Set externally for KL/DPO reference

        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "grpo": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchGRPOLoss(
                pipe, reward_fn=self.reward_fn, group_size=self.grpo_group_size,
                kl_coef=self.grpo_kl_coef, num_inference_steps=self.grpo_num_inference_steps,
                ref_pipe=self.ref_pipe, advantage_clip=self.grpo_advantage_clip,
                max_timestep_ratio=self.grpo_max_timestep_ratio,
                **inputs_shared, **inputs_posi,
            ),
            "grpo:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchGRPOLoss(
                pipe, reward_fn=self.reward_fn, group_size=self.grpo_group_size,
                kl_coef=self.grpo_kl_coef, num_inference_steps=self.grpo_num_inference_steps,
                ref_pipe=self.ref_pipe, advantage_clip=self.grpo_advantage_clip,
                max_timestep_ratio=self.grpo_max_timestep_ratio,
                **inputs_shared, **inputs_posi,
            ),
            "dpo": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchDPOLoss(
                pipe, reward_fn=self.reward_fn, ref_pipe=self.ref_pipe,
                group_size=self.dpo_group_size, beta=self.dpo_beta,
                num_inference_steps=self.dpo_num_inference_steps,
                max_timestep_ratio=self.dpo_max_timestep_ratio,
                kl_coef=self.dpo_kl_coef,
                **inputs_shared, **inputs_posi,
            ),
            "dpo:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchDPOLoss(
                pipe, reward_fn=self.reward_fn, ref_pipe=self.ref_pipe,
                group_size=self.dpo_group_size, beta=self.dpo_beta,
                num_inference_steps=self.dpo_num_inference_steps,
                max_timestep_ratio=self.dpo_max_timestep_ratio,
                kl_coef=self.dpo_kl_coef,
                **inputs_shared, **inputs_posi,
            ),
            "sde_grpo": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSDEGRPOLoss(
                pipe, reward_fn=self.reward_fn, group_size=self.sde_grpo_group_size,
                kl_coef=self.sde_grpo_kl_coef, num_inference_steps=self.sde_grpo_num_inference_steps,
                ref_pipe=self.ref_pipe, sde_a=self.sde_grpo_sde_a,
                sde_cutoff_ratio=self.sde_grpo_sde_cutoff_ratio,
                ppo_clip_eps=self.sde_grpo_ppo_clip_eps,
                num_loss_steps=self.sde_grpo_num_loss_steps if self.sde_grpo_num_loss_steps > 0 else None,
                micro_batch_size=self.sde_grpo_micro_batch_size,
                diverse_cfg=self.sde_grpo_diverse_cfg, cfg_range=self.sde_grpo_cfg_range,
                **inputs_shared, **inputs_posi,
            ),
            "sde_grpo:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSDEGRPOLoss(
                pipe, reward_fn=self.reward_fn, group_size=self.sde_grpo_group_size,
                kl_coef=self.sde_grpo_kl_coef, num_inference_steps=self.sde_grpo_num_inference_steps,
                ref_pipe=self.ref_pipe, sde_a=self.sde_grpo_sde_a,
                sde_cutoff_ratio=self.sde_grpo_sde_cutoff_ratio,
                ppo_clip_eps=self.sde_grpo_ppo_clip_eps,
                num_loss_steps=self.sde_grpo_num_loss_steps if self.sde_grpo_num_loss_steps > 0 else None,
                micro_batch_size=self.sde_grpo_micro_batch_size,
                diverse_cfg=self.sde_grpo_diverse_cfg, cfg_range=self.sde_grpo_cfg_range,
                **inputs_shared, **inputs_posi,
            ),
            "rollout_diag": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchRolloutDiagnosticLoss(
                pipe, reward_fn=self.reward_fn,
                group_size=self.sde_grpo_group_size,
                num_inference_steps=self.sde_grpo_num_inference_steps,
                sde_a=self.sde_grpo_sde_a,
                sde_cutoff_ratio=self.sde_grpo_sde_cutoff_ratio,
                **inputs_shared, **inputs_posi,
            ),
            "rollout_diag:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchRolloutDiagnosticLoss(
                pipe, reward_fn=self.reward_fn,
                group_size=self.sde_grpo_group_size,
                num_inference_steps=self.sde_grpo_num_inference_steps,
                sde_a=self.sde_grpo_sde_a,
                sde_cutoff_ratio=self.sde_grpo_sde_cutoff_ratio,
                **inputs_shared, **inputs_posi,
            ),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        
    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        return inputs_shared
    
    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {}
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        if "task_type" in data:
            inputs_shared["task_type"] = data["task_type"]
        if "sokoban_metadata" in data and isinstance(data["sokoban_metadata"], str) and data["sokoban_metadata"]:
            meta_path = os.path.join(self.dataset_base_path, data["sokoban_metadata"])
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    inputs_shared["sokoban_metadata"] = json.load(f)
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega
    
    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        if self.task.startswith("grpo") or self.task.startswith("dpo") or self.task.startswith("sde_grpo") or self.task.startswith("rollout_diag"):
            if self.task.startswith("dpo"):
                steps = self.dpo_num_inference_steps
            elif self.task.startswith("sde_grpo") or self.task.startswith("rollout_diag"):
                steps = self.sde_grpo_num_inference_steps
            else:
                steps = self.grpo_num_inference_steps
            self.pipe.scheduler.set_timesteps(steps, training=True)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def wan_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--audio_processor_path", type=str, default=None, help="Path to the audio processor. If provided, the processor will be used for Wan2.2-S2V model.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    # GRPO arguments
    parser.add_argument("--grpo_group_size", type=int, default=4, help="Number of samples per prompt for GRPO.")
    parser.add_argument("--grpo_kl_coef", type=float, default=0.1, help="KL penalty coefficient for GRPO.")
    parser.add_argument("--grpo_num_inference_steps", type=int, default=20, help="Denoising steps for GRPO generation.")
    parser.add_argument("--grpo_advantage_clip", type=float, default=2.0, help="Clip advantages to [-clip, clip]. Set to 0 to disable.")
    parser.add_argument("--grpo_max_timestep_ratio", type=float, default=0.5, help="Cap GRPO loss timestep sampling to top fraction (e.g., 0.5 = early 50%% only).")
    parser.add_argument("--reward_type", type=str, default="pixel_similarity", help="Reward function type (pixel_similarity, math, maze, sudoku).")
    parser.add_argument("--reward_threshold", type=float, default=0.85, help="SSIM threshold for binary reward.")
    # DPO arguments
    parser.add_argument("--dpo_beta", type=float, default=1.0, help="DPO temperature parameter beta.")
    parser.add_argument("--dpo_group_size", type=int, default=4, help="Number of samples per prompt for DPO.")
    parser.add_argument("--dpo_num_inference_steps", type=int, default=20, help="Denoising steps for DPO generation.")
    parser.add_argument("--dpo_max_timestep_ratio", type=float, default=0.5, help="Cap DPO loss timestep sampling to early fraction.")
    parser.add_argument("--dpo_kl_coef", type=float, default=0.0, help="Explicit KL regularization coefficient for DPO (0 = disabled).")
    # SDE-GRPO arguments
    parser.add_argument("--sde_grpo_group_size", type=int, default=8, help="Number of samples per prompt for SDE-GRPO.")
    parser.add_argument("--sde_grpo_kl_coef", type=float, default=0.004, help="KL penalty coefficient for SDE-GRPO.")
    parser.add_argument("--sde_grpo_num_inference_steps", type=int, default=10, help="Denoising steps for SDE-GRPO generation.")
    parser.add_argument("--sde_grpo_sde_a", type=float, default=0.7, help="SDE noise scale parameter a.")
    parser.add_argument("--sde_grpo_sde_cutoff_ratio", type=float, default=1.0, help="Fraction of denoising steps (from high-noise end) that use SDE; rest use ODE.")
    parser.add_argument("--sde_grpo_ppo_clip_eps", type=float, default=0.001, help="PPO clipping epsilon for SDE-GRPO.")
    parser.add_argument("--sde_grpo_num_loss_steps", type=int, default=0, help="Number of steps to sample for loss (0 = all).")
    parser.add_argument("--sde_grpo_micro_batch_size", type=int, default=4, help="Micro-batch size for SDE-GRPO forward passes.")
    parser.add_argument("--sde_grpo_diverse_cfg", action="store_true", help="Enable per-sample velocity scaling for diversity.")
    parser.add_argument("--sde_grpo_cfg_range", type=float, nargs=2, default=[0.6, 1.4], help="Range of velocity scaling factors (low high).")
    return parser


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
            num_frames=args.num_frames,
            time_division_factor=4,
            time_division_remainder=1,
        ),
        special_operator_map={
            "animate_face_video": ToAbsolutePath(args.dataset_base_path) >> LoadVideo(args.num_frames, 4, 1, frame_processor=ImageCropAndResize(512, 512, None, 16, 16)),
            "input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudio(sr=16000),
        }
    )
    # Create reward function for GRPO tasks
    reward_fn = None
    if args.task.startswith("grpo") or args.task.startswith("dpo") or args.task.startswith("sde_grpo") or args.task.startswith("rollout_diag"):
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from src.rewards.reasoning_reward import create_reward
        reward_fn = create_reward(
            args.reward_type,
            device=str(accelerator.device),
            threshold=args.reward_threshold,
        )

    model = WanTrainingModule(
        dataset_base_path=args.dataset_base_path,
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        reward_fn=reward_fn,
        grpo_group_size=args.grpo_group_size,
        grpo_kl_coef=args.grpo_kl_coef,
        grpo_num_inference_steps=args.grpo_num_inference_steps,
        grpo_advantage_clip=args.grpo_advantage_clip if args.grpo_advantage_clip > 0 else None,
        grpo_max_timestep_ratio=args.grpo_max_timestep_ratio,
        dpo_beta=args.dpo_beta,
        dpo_group_size=args.dpo_group_size,
        dpo_num_inference_steps=args.dpo_num_inference_steps,
        dpo_max_timestep_ratio=args.dpo_max_timestep_ratio,
        dpo_kl_coef=args.dpo_kl_coef,
        sde_grpo_group_size=args.sde_grpo_group_size,
        sde_grpo_kl_coef=args.sde_grpo_kl_coef,
        sde_grpo_num_inference_steps=args.sde_grpo_num_inference_steps,
        sde_grpo_sde_a=args.sde_grpo_sde_a,
        sde_grpo_sde_cutoff_ratio=args.sde_grpo_sde_cutoff_ratio,
        sde_grpo_ppo_clip_eps=args.sde_grpo_ppo_clip_eps,
        sde_grpo_num_loss_steps=args.sde_grpo_num_loss_steps,
        sde_grpo_micro_batch_size=args.sde_grpo_micro_batch_size,
        sde_grpo_diverse_cfg=args.sde_grpo_diverse_cfg,
        sde_grpo_cfg_range=tuple(args.sde_grpo_cfg_range),
    )
    # Initialize frozen reference pipeline for GRPO KL penalty.
    # Use a plain wrapper (not nn.Module) to avoid registering frozen params
    # as children of model, which would break trainable_modules().
    if args.task.startswith("grpo") or args.task.startswith("dpo") or args.task.startswith("sde_grpo") or args.task.startswith("rollout_diag"):
        class _RefPipe:
            pass
        ref_pipe = _RefPipe()
        ref_pipe.in_iteration_models = model.pipe.in_iteration_models
        ref_pipe.model_fn = model.pipe.model_fn
        # Share non-trainable models, deep-copy and freeze only the DIT
        for name in model.pipe.in_iteration_models:
            m = getattr(model.pipe, name, None)
            if name == "dit" and m is not None:
                m = copy.deepcopy(m)
                for p in m.parameters():
                    p.requires_grad = False
            setattr(ref_pipe, name, m)
        model.ref_pipe = ref_pipe

    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        wandb_project=getattr(args, "wandb_project", None),
        wandb_run_name=getattr(args, "wandb_run_name", None),
        wandb_config=vars(args),
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
        "grpo": launch_training_task,
        "grpo:train": launch_training_task,
        "dpo": launch_training_task,
        "dpo:train": launch_training_task,
        "sde_grpo": launch_training_task,
        "sde_grpo:train": launch_training_task,
        "rollout_diag": launch_training_task,
        "rollout_diag:train": launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
