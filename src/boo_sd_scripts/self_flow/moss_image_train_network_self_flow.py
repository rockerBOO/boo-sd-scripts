# Self-Flow (arXiv:2603.06507) training for MOSS-Image: dual-timestep scheduling plus a representation loss against an EMA
# teacher. Run it like moss_image_train_network.py, with `--network_module boo_sd_scripts.self_flow.self_flow_network`.
# See docs/self-flow.md.

import argparse
import dataclasses

import torch

import boo_sd_scripts._sd_scripts  # noqa: F401  (must come before the sd-scripts imports)
import library.args as args_util
from boo_sd_scripts.moss_image.train_network import BooMossImageNetworkTrainer
from boo_sd_scripts.moss_image.train_network import setup_parser as boo_moss_setup_parser
from boo_sd_scripts.self_flow.core import SelfFlowStep, add_self_flow_arguments, config_from_args, validate_config
from boo_sd_scripts.self_flow.moss_image_adapter import MossImageAdapter, install_per_token_blocks
from boo_sd_scripts.self_flow.self_flow_network import SelfFlowNetwork
from library import flux_train_utils, moss_image_train_utils

SELF_FLOW_NETWORK_MODULE = "boo_sd_scripts.self_flow.self_flow_network"


def validate_self_flow_args(args) -> None:
    assert args.network_module == SELF_FLOW_NETWORK_MODULE, (
        f"--network_module must be {SELF_FLOW_NETWORK_MODULE} for Self-Flow training"
    )
    assert not getattr(args, "dim_from_weights", False), (
        "--dim_from_weights is not supported by Self-Flow training: it would build a plain LoRA network without the projection head"
    )
    assert not getattr(args, "ip_noise_gamma", None), (
        "--ip_noise_gamma is not supported by Self-Flow training (the mixed-noise input is built without it)"
    )
    assert not (args.self_flow_second_timestep_gap is not None and args.weighting_scheme == "sigma_sqrt"), (
        "--self_flow_second_timestep_gap is not supported with --weighting_scheme sigma_sqrt: the gap arm can put tokens at"
        " sigma 0, where the sigma**-2 weight is infinite"
    )
    validate_config(config_from_args(args))


def is_sampling_step(args, epoch, steps) -> bool:
    """Mirror of the early exits of moss_image_train_utils.sample_images: will it actually generate images?"""
    if steps == 0:
        return bool(args.sample_at_first)
    if args.sample_every_n_steps is None and args.sample_every_n_epochs is None:
        return False
    if args.sample_every_n_epochs is not None:
        return epoch is not None and epoch % args.sample_every_n_epochs == 0
    return steps % args.sample_every_n_steps == 0 and epoch is None


class MossImageSelfFlowTrainer(BooMossImageNetworkTrainer):
    def __init__(self):
        super().__init__()
        self._sf_args = None
        self._sf_step: SelfFlowStep | None = None
        self._sf_network: SelfFlowNetwork | None = None
        self._rep_loss: torch.Tensor | None = None
        self._gamma: float = 0.0
        self._sf_logs: dict = {}

    def train(self, args):
        self._sf_args = args
        super().train(args)

    def assert_extra_args(self, args, train_dataset_group, val_dataset_group):
        super().assert_extra_args(args, train_dataset_group, val_dataset_group)
        validate_self_flow_args(args)

    def post_process_network(self, args, accelerator, network, text_encoders, unet):
        super().post_process_network(args, accelerator, network, text_encoders, unet)
        net: SelfFlowNetwork = accelerator.unwrap_model(network)
        self._sf_network = net  # sample_images() does not receive the network
        net.ema_decay = args.self_flow_ema_decay
        if args.self_flow_weights_proj is not None:
            net.load_projection_head(args.self_flow_weights_proj)
            accelerator_print = getattr(accelerator, "print", print)
            accelerator_print(f"loaded Self-Flow projection head from {args.self_flow_weights_proj}")

    def prepare_unet_with_accelerator(self, args, accelerator, unet):
        # Before super(): upstream compiles the blocks there (--compile), and the compiled graph must hold the patch.
        install_per_token_blocks(unet)
        prepared = super().prepare_unet_with_accelerator(args, accelerator, unet)
        if getattr(args, "fused_kernels", False):
            # super() installed the plain fused forward, which only takes one modulation per sample
            from boo_sd_scripts.self_flow import moss_image_fused

            moss_image_fused.install_fused_per_token_blocks(unet)
        return prepared

    def _ready_network(self, accelerator, network) -> SelfFlowNetwork:
        """The unwrapped network with its EMA started (after --network_weights were loaded) and up to date."""
        net: SelfFlowNetwork = accelerator.unwrap_model(network)
        if net.ema is None:
            net.init_ema(self._sf_args.self_flow_weights_ema)
        net.flush_ema()
        return net

    def _get_step(self, args, dit) -> SelfFlowStep:
        if self._sf_step is None:
            self._sf_step = SelfFlowStep(config_from_args(args).resolve_layers(dit.num_layers))
        return self._sf_step

    def on_step_start(self, args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train: bool = True):
        super().on_step_start(args, accelerator, network, text_encoders, unet, batch, weight_dtype, is_train=is_train)
        if is_train:
            self._ready_network(accelerator, network)  # applies the EMA update of the previous optimizer step

    def get_noise_pred_and_target(
        self,
        args,
        accelerator,
        noise_scheduler,
        latents,
        batch,
        text_encoder_conds,
        unet,
        network,
        weight_dtype,
        train_unet,
        is_train=True,
    ):
        if not is_train:
            # Validation is plain flow matching, so its loss is comparable with a plain LoRA run.
            return super().get_noise_pred_and_target(
                args,
                accelerator,
                noise_scheduler,
                latents,
                batch,
                text_encoder_conds,
                unet,
                network,
                weight_dtype,
                train_unet,
                is_train=False,
            )

        device = accelerator.device
        net = self._ready_network(accelerator, network)
        dit = accelerator.unwrap_model(unet)
        step = self._get_step(args, dit)

        noise = torch.randn_like(latents)

        # Per-sample timestep sampling offset (same as the base trainer); applied to both draws.
        tso = None
        if "custom_attributes" in batch:
            offsets = [ca.get("timestep_sampling", {}).get("offset", 0.0) for ca in batch["custom_attributes"]]
            t = torch.tensor(offsets, dtype=torch.float32)
            if t.abs().sum() > 0:
                tso = t

        def draw_sigma():
            _, _, sigmas = flux_train_utils.get_noisy_model_input_and_timesteps(
                args, noise_scheduler, latents, noise, device, torch.float32, timestep_sampling_offset=tso
            )
            return sigmas.flatten().float()

        sigma_a, sigma_b = draw_sigma(), draw_sigma()

        prompt_embeds, attn_mask = text_encoder_conds[:2]
        prompt_embeds = prompt_embeds.to(device, dtype=weight_dtype)
        attn_mask = attn_mask.to(device)
        if args.gradient_checkpointing:
            prompt_embeds.requires_grad_(True)  # non-reentrant checkpointing needs an input that requires grad

        adapter = MossImageAdapter(dit, accelerator.autocast)
        out = step.run(
            adapter,
            net.teacher_weights,
            net.rep_proj,
            latents,
            noise,
            sigma_a,
            sigma_b,
            (prompt_embeds, attn_mask),
            net.optimizer_steps,
        )

        self._rep_loss, self._gamma = out.rep_loss, out.gamma
        self._sf_logs = dict(out.metrics)
        self._sf_logs["self_flow/ema_weight_drift"] = net.ema.drift(net.lora_named_parameters())

        target = noise - latents  # rectified flow: v = noise - x0
        # Tokens sit at different noise levels (masked ones at the cleaner level), so weight the loss per token: [B, 1, H, W]
        # broadcasts against the elementwise loss [B, C, H, W] in process_batch.
        # sigma_tokens is the level each token was conditioned on: under timestep mismatch, mismatched tokens carry the told
        # (wrong) level, so their weight and the logged timestep follow it rather than their true noise level.
        sigma_tokens = out.sigma_tokens.float()
        sigmas = sigma_tokens.view(latents.shape[0], 1, *latents.shape[2:])
        weighting = flux_train_utils.compute_loss_weighting_for_sd3(args.weighting_scheme, sigmas)
        # Per-sample timesteps for logging and post_process_loss: the mean noise level the student saw.
        timesteps = sigma_tokens.mean(1) * moss_image_train_utils.NUM_TRAIN_TIMESTEPS
        return out.pred, target, timesteps, weighting

    def post_process_loss(self, loss, args, timesteps, noise_scheduler):
        loss = super().post_process_loss(loss, args, timesteps, noise_scheduler)
        if self._rep_loss is not None:
            self._sf_logs["loss/gen"] = loss.detach().mean().item()
            self._sf_logs["loss/rep"] = self._rep_loss.detach().item()
            loss = loss + self._gamma * self._rep_loss.to(loss.dtype)
            self._rep_loss = None
        return loss

    def all_reduce_network(self, accelerator, network):
        # Called only on real optimizer steps (upstream calls it under `accelerator.sync_gradients`), right before upstream's
        # gradient clipping and optimizer.step(); the EMA update is applied afterwards.
        super().all_reduce_network(accelerator, network)
        net: SelfFlowNetwork = accelerator.unwrap_model(network)
        if self._sf_args.max_grad_norm != 0.0:
            # Upstream clips get_trainable_params(), which is the LoRA only: clip the projection head on its own.
            accelerator.clip_grad_norm_(net.rep_proj.parameters(), self._sf_args.max_grad_norm)
        net.mark_optimizer_step()

    def sample_images(self, accelerator, args, epoch, global_step, device, vae, tokenizer, text_encoder, unet):
        net = self._sf_network
        if net is None or not is_sampling_step(args, epoch, global_step):
            return super().sample_images(accelerator, args, epoch, global_step, device, vae, tokenizer, text_encoder, unet)
        net = self._ready_network(accelerator, net)
        with net.teacher_weights():  # previews show the EMA (teacher) weights
            return super().sample_images(accelerator, args, epoch, global_step, device, vae, tokenizer, text_encoder, unet)

    def generate_step_logs(self, *args, **kwargs):
        logs = super().generate_step_logs(*args, **kwargs)
        logs.update(self._sf_logs)
        return logs

    def update_metadata(self, metadata, args):
        super().update_metadata(metadata, args)
        metadata["ss_self_flow"] = "True"
        for key, value in dataclasses.asdict(config_from_args(args)).items():
            metadata[f"ss_self_flow_{key}"] = str(value)


def setup_parser() -> argparse.ArgumentParser:
    parser = boo_moss_setup_parser()
    add_self_flow_arguments(parser)
    return parser


if __name__ == "__main__":
    parser = setup_parser()

    args = parser.parse_args()
    args_util.verify_command_line_training_args(args)
    args = args_util.read_config_from_file(args, parser)

    if args.attn_mode == "sdpa":
        args.attn_mode = "torch"  # backward compatibility

    trainer = MossImageSelfFlowTrainer()
    trainer.train(args)
