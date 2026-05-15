import os, torch
import wandb
from accelerate import Accelerator


class ModelLogger:
    def __init__(self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x:x,
                 wandb_project=None, wandb_run_name=None, wandb_config=None):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.num_steps = 0
        self.epoch_id = 0

        # wandb init (main process only, deferred to first log call)
        self.wandb_project = wandb_project
        self.wandb_run_name = wandb_run_name
        self.wandb_config = wandb_config
        self._wandb_run = None
        self._wandb_inited = False

    def _init_wandb(self, accelerator: Accelerator):
        if self._wandb_inited or self.wandb_project is None:
            return
        self._wandb_inited = True
        if accelerator.is_main_process:
            self._wandb_run = wandb.init(
                project=self.wandb_project,
                name=self.wandb_run_name,
                config=self.wandb_config or {},
                reinit=True,
            )

    def on_step_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None, **kwargs):
        self.num_steps += 1
        self._init_wandb(accelerator)

        # Log to wandb
        if self._wandb_run is not None:
            log_dict = {"step": self.num_steps, "epoch": self.epoch_id}
            if "loss" in kwargs:
                loss = kwargs["loss"]
                log_dict["train/loss"] = loss.item() if torch.is_tensor(loss) else loss
            # Log GRPO reward metrics if available
            if "metrics" in kwargs and kwargs["metrics"] is not None:
                for k, v in kwargs["metrics"].items():
                    if k == "loss":
                        continue  # already logged above
                    val = v.item() if torch.is_tensor(v) else v
                    log_dict[f"train/{k}"] = val
            self._wandb_run.log(log_dict, step=self.num_steps)

        if save_steps is not None and self.num_steps % save_steps == 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")


    def on_epoch_end(self, accelerator: Accelerator, model: torch.nn.Module, epoch_id):
        self.epoch_id = epoch_id + 1
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, f"epoch-{epoch_id}.safetensors")
            accelerator.save(state_dict, path, safe_serialization=True)


    def on_training_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
        if self._wandb_run is not None:
            self._wandb_run.finish()


    def save_model(self, accelerator: Accelerator, model: torch.nn.Module, file_name):
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)
