# Plain MOSS-Image LoRA training through boo-sd-scripts. Same CLI as sd-scripts' moss_image_train_network.py, plus the
# --log_grad_metrics* options. This is the seam where extensions get added, and it is used to test the whole pipeline.

import logging

import boo_sd_scripts._sd_scripts  # noqa: F401  (must come before the sd-scripts imports)
import library.args as args_util
from boo_sd_scripts.moss_image import grad_metrics
from library import moss_image_train_utils
from moss_image_train_network import MossImageNetworkTrainer
from moss_image_train_network import setup_parser as moss_setup_parser

logger = logging.getLogger(__name__)


def add_fused_arguments(parser) -> None:
    parser.add_argument(
        "--fused_kernels",
        action="store_true",
        help="Run the elementwise chains of the 42 main DiT blocks (norm + modulation, q/k norm + RoPE, SiTU-GLU) as"
        " fused Triton kernels. CUDA and triton required. Not compatible with --compile.",
    )
    parser.add_argument(
        "--compile_inner_forward",
        action="store_true",
        help="With --compile: also compile each DiT block's _forward, the function that gradient checkpointing calls.",
    )
    parser.add_argument(
        "--convrot_bucket_autotune",
        action="store_true",
        help="ConvRot INT8 model: autotune the int8 GEMM once per power-of-two range of rows instead of once per exact"
        " row count (which changes with bucket and text length, so it is otherwise re-tuned on most steps).",
    )
    parser.add_argument(
        "--fused_lora",
        action="store_true",
        help="Accumulate the LoRA update into the original Linear output with one addmm (DiT LoRA modules without dropout).",
    )


class BooMossImageNetworkTrainer(MossImageNetworkTrainer):
    def train(self, args):
        grad_metrics.validate_grad_metrics_args(args)
        self._grad_args = args
        self._grad_logs: dict = {}
        self._fused_network = None
        if args.fused_kernels:
            assert not args.compile, "--fused_kernels cannot be used with --compile (custom autograd functions do not compile)"
        super().train(args)

    def post_process_network(self, args, accelerator, network, text_encoders, unet):
        super().post_process_network(args, accelerator, network, text_encoders, unet)
        self._fused_network = network  # the LoRA modules are applied after this hook; fused in prepare_unet_with_accelerator

    def prepare_unet_with_accelerator(self, args, accelerator, unet):
        # Called after network.apply_to() and unet.requires_grad_(False): the LoRA forwards are in place and the norm
        # weights are frozen, which is what the fused paths need.
        if args.convrot_bucket_autotune:
            from boo_sd_scripts.moss_image import int8_autotune

            logger.info(f"int8 GEMM autotune bucketed by rows on {int8_autotune.bucket_autotune()} kernels")
        if args.fused_kernels:
            from boo_sd_scripts.moss_image import fused_kernels

            for block in unet.layers:
                block._forward = fused_kernels.fuse_block(block)._forward
            logger.info(f"fused kernels enabled on {len(unet.layers)} DiT blocks")
        if args.fused_lora and self._fused_network is not None:
            from boo_sd_scripts.moss_image import fused_lora

            loras = [lora for lora in getattr(self._fused_network, "unet_loras", []) if hasattr(lora, "org_forward")]
            fused = sum(fused_lora.fuse_lora_module(lora) for lora in loras)
            logger.info(f"fused LoRA forward enabled on {fused} of {len(loras)} DiT LoRA modules")
        model = super().prepare_unet_with_accelerator(args, accelerator, unet)
        if args.compile and args.compile_inner_forward:
            from boo_sd_scripts.moss_image.compile_inner import compile_inner_forward

            dynamic = {None: None, "true": True, "false": False, "auto": None}[args.compile_dynamic]
            count = compile_inner_forward(accelerator.unwrap_model(model).layers, args.compile_backend, args.compile_mode, dynamic)
            logger.info(f"compiled _forward of {count} DiT blocks (the function gradient checkpointing calls)")
        return model

    def all_reduce_network(self, accelerator, network):
        # Called right after backward and before clipping, so the norms are pre-clip.
        super().all_reduce_network(accelerator, network)
        args = self._grad_args
        if not args.log_grad_metrics or len(accelerator.trackers) == 0:
            return
        self._grad_logs = grad_metrics.collect_grad_metrics(network.parameters())
        if args.log_grad_metrics_per_module or args.log_grad_metrics_block_regex is not None:
            self._grad_logs.update(
                grad_metrics.collect_grad_metrics_by_module(
                    accelerator.unwrap_model(network).named_parameters(),
                    args.log_grad_metrics_block_regex,
                    per_module=args.log_grad_metrics_per_module,
                )
            )

    def generate_step_logs(self, *args, **kwargs):
        logs = super().generate_step_logs(*args, **kwargs)
        logs.update(self._grad_logs)
        self._grad_logs = {}
        return logs


def setup_parser():
    parser = moss_setup_parser()
    grad_metrics.add_grad_metrics_arguments(parser)
    add_fused_arguments(parser)
    return parser


if __name__ == "__main__":
    parser = setup_parser()

    args = parser.parse_args()
    args_util.verify_command_line_training_args(args)
    args = args_util.read_config_from_file(args, parser)

    if args.attn_mode == "sdpa":
        args.attn_mode = "torch"  # backward compatibility

    if args.show_timesteps:
        moss_image_train_utils.show_timesteps(args)
    else:
        trainer = BooMossImageNetworkTrainer()
        trainer.train(args)
