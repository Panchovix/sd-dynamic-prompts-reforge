from __future__ import annotations

import logging
import math
from functools import lru_cache
from string import Template

import dynamicprompts
import gradio as gr
import modules.scripts as scripts
import torch
from dynamicprompts.generators.promptgenerator import GeneratorException
from dynamicprompts.parser.parse import ParserConfig
from dynamicprompts.wildcards import WildcardManager
from modules.processing import fix_seed
from modules.shared import opts

from sd_dynamic_prompts import __version__, callbacks
from sd_dynamic_prompts.element_ids import make_element_id
from sd_dynamic_prompts.generator_builder import GeneratorBuilder
from sd_dynamic_prompts.helpers import (
    get_seeds,
    load_magicprompt_models,
    should_freeze_prompt,
)
from sd_dynamic_prompts.paths import (
    get_extension_base_path,
    get_magicprompt_models_txt_path,
    get_wildcard_dir,
)
from sd_dynamic_prompts.prompt_sync import (
    ChoiceMap,
    expand_secondary_prompt,
    generate_combinatorial_batches_with_choices,
    generate_prompts_with_choices,
    merge_choice_maps,
)
from sd_dynamic_prompts.prompt_writer import PromptWriter

VERSION = __version__

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

is_debug = getattr(opts, "is_debug", False)

if is_debug:
    logger.setLevel(logging.DEBUG)


def _get_effective_prompt(prompts: list[str] | None, prompt: str) -> str:
    if prompts:
        return prompts[0]
    if isinstance(prompt, list):
        return prompt[0] if prompt else ""
    return prompt


loaded_count = 0


@lru_cache(maxsize=1)
def _get_install_error_message() -> str | None:
    try:
        from sd_dynamic_prompts.version_tools import get_dynamicprompts_install_result

        get_dynamicprompts_install_result().raise_if_incorrect()
    except RuntimeError as rte:
        return str(rte)
    except Exception:
        logger.exception("Failed to get dynamicprompts install result")
    return None


def _seed_for_index(p, idx: int, fallback_seed: int | None) -> int | None:
    seeds = getattr(p, "all_seeds", None)
    if seeds and idx < len(seeds):
        return int(seeds[idx])
    if fallback_seed is None:
        return None
    return int(fallback_seed) + idx


def _build_jinja_context(
    p,
    original_prompt: str,
    original_negative_prompt: str,
) -> dict:
    sd_model = getattr(p, "sd_model", None)
    checkpoint_info = getattr(sd_model, "sd_checkpoint_info", None)
    return {
        "model": {
            "filename": getattr(checkpoint_info, "filename", ""),
            "title": getattr(checkpoint_info, "title", ""),
            "hash": getattr(checkpoint_info, "hash", ""),
            "model_name": getattr(checkpoint_info, "model_name", ""),
        },
        "image": {
            "width": getattr(p, "width", 512),
            "height": getattr(p, "height", 512),
        },
        "parameters": {
            "steps": getattr(p, "steps", 20),
            "batch_size": getattr(p, "batch_size", 1),
            "num_batches": getattr(p, "n_iter", 1),
            "width": getattr(p, "width", 512),
            "height": getattr(p, "height", 512),
            "cfg_scale": getattr(p, "cfg_scale", 7),
            "sampler_name": getattr(p, "sampler_name", ""),
            "seed": getattr(p, "seed", -1),
        },
        "prompt": {
            "prompt": original_prompt,
            "negative_prompt": original_negative_prompt,
        },
    }


def _has_dp_syntax(
    prompt: str,
    parser_config: ParserConfig,
    is_jinja: bool,
) -> bool:
    if not prompt:
        return False
    tokens = [
        parser_config.variant_start,
        parser_config.wildcard_wrap,
        "${",
    ]
    if is_jinja:
        tokens.append("{")
    return any(tok and tok in prompt for tok in tokens)


def _expand_hr_prompts(
    *,
    p,
    base_prompts: list[str],
    base_choices: list[ChoiceMap],
    original_hr_prompt: str,
    hr_was_empty: bool,
    wildcard_manager: WildcardManager,
    parser_config: ParserConfig,
    fallback_seed: int | None,
    salt: str,
    sync: bool,
    freeze: bool,
    unlink_seed: bool,
    ignore_whitespace: bool,
    is_jinja: bool,
    jinja_context: dict | None,
) -> tuple[list[str], list[ChoiceMap]]:
    if hr_was_empty:
        return list(base_prompts), [
            {k: list(v) for k, v in choices.items()} for choices in base_choices
        ]

    count = len(base_prompts)
    if count == 0:
        return [], []

    if not _has_dp_syntax(original_hr_prompt, parser_config, is_jinja):
        return [original_hr_prompt] * count, [{} for _ in range(count)]

    try:
        if freeze:
            seed0 = _seed_for_index(p, 0, fallback_seed)
            choices0 = base_choices[0] if base_choices else None
            text0, hr_choices0 = expand_secondary_prompt(
                original_hr_prompt,
                wildcard_manager=wildcard_manager,
                parser_config=parser_config,
                seed=seed0,
                salt=salt,
                recorded_choices=choices0,
                sync=sync,
                unlink_seed=unlink_seed,
                ignore_whitespace=ignore_whitespace,
                is_jinja=is_jinja,
                jinja_context=jinja_context,
            )
            return (
                [text0] * count,
                [{k: list(v) for k, v in hr_choices0.items()} for _ in range(count)],
            )

        expanded_prompts: list[str] = []
        recorded_hr: list[ChoiceMap] = []
        for i in range(count):
            hr_seed = _seed_for_index(p, i, fallback_seed)
            recorded_i = base_choices[i] if i < len(base_choices) else None
            text, hr_choices = expand_secondary_prompt(
                original_hr_prompt,
                wildcard_manager=wildcard_manager,
                parser_config=parser_config,
                seed=hr_seed,
                salt=salt,
                recorded_choices=recorded_i,
                sync=sync,
                unlink_seed=unlink_seed,
                ignore_whitespace=ignore_whitespace,
                is_jinja=is_jinja,
                jinja_context=jinja_context,
            )
            expanded_prompts.append(text)
            recorded_hr.append(hr_choices)

        return expanded_prompts, recorded_hr
    except Exception as e:
        logger.warning("Dynamic Prompts: failed to expand Hires prompt (%s); keeping literal prompt", e)
        return [original_hr_prompt] * count, [{} for _ in range(count)]


def get_magic_prompt_device() -> torch.device:
    from modules import devices

    device = devices.device
    # There might be a bug in auto1111 where the correct device is not inferred in some scenarios
    if device.type == "cuda" and not device.index:
        device = torch.device("cuda:0")
    return device


class Script(scripts.Script):
    def __init__(self):
        global loaded_count

        loaded_count += 1

        # This is a hack to make sure that the script is only loaded once
        # Auto1111 calls the script twice, once for the txt2img and once for img2img
        # These callbacks should only be registered once.

        # When the Reload UI button in the settings tab is pressed, the script is loaded twice again
        # Therefore we only register callbacks every second time the script is loaded
        self._prompt_writer = PromptWriter()
        self._wildcard_manager = WildcardManager(get_wildcard_dir())

        if loaded_count % 2 == 0:
            return

        callbacks.register_prompt_writer(self._prompt_writer)
        callbacks.register_on_infotext_pasted()
        callbacks.register_wildcards_tab(self._wildcard_manager)

    def title(self):
        return f"Dynamic Prompts v{VERSION}"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        base_dir = get_extension_base_path()
        install_message = _get_install_error_message()
        correct_lib_version = bool(not install_message)

        html_path = base_dir / "helptext.html"
        html = Template(html_path.read_text("utf-8")).substitute(
            WILDCARD_DIR=self._wildcard_manager.path,
            VERSION=VERSION,
            LIB_VERSION=dynamicprompts.__version__,
        )

        jinja_html_path = base_dir / "jinja_help.html"
        jinja_help = jinja_html_path.read_text("utf-8")

        with gr.Group(elem_id=make_element_id("dynamic-prompting")):
            title = "Dynamic Prompts"
            if not correct_lib_version:
                title += " [incorrect installation]"
            with gr.Accordion(title, open=False):
                is_enabled = gr.Checkbox(
                    label="Dynamic Prompts enabled",
                    value=correct_lib_version,
                    interactive=correct_lib_version,
                    elem_id=make_element_id("dynamic-prompts-enabled"),
                )

                if not correct_lib_version:
                    gr.HTML(
                        f"""<span class="warning sddp-warning">Dynamic Prompts is not installed correctly</span>.
                        {install_message}""",
                    )

                with gr.Group(visible=correct_lib_version):
                    sync_secondary_prompts = gr.Checkbox(
                        label="Sync wildcards/choices with Hires fix & ADetailer",
                        value=True,
                        info=(
                            "When enabled, wildcards and {a|b} choices shared between the base prompt "
                            "and Hires fix / ADetailer resolve 1:1. Uncheck to roll independent random "
                            "choices in Hires fix and ADetailer."
                        ),
                        elem_id=make_element_id("sync-secondary-prompts"),
                    )

                    is_combinatorial = gr.Checkbox(
                        label="Combinatorial generation",
                        value=False,
                        elem_id=make_element_id("is-combinatorial"),
                    )

                    max_generations = gr.Slider(
                        label="Max generations (0 = all combinations - the batch count value is ignored)",
                        minimum=0,
                        maximum=1000,
                        step=1,
                        value=0,
                        elem_id=make_element_id("max-generations"),
                    )

                    combinatorial_batches = gr.Slider(
                        label="Combinatorial batches",
                        minimum=1,
                        maximum=10,
                        step=1,
                        value=1,
                        elem_id=make_element_id("combinatorial-times"),
                    )

                with gr.Accordion("Prompt Magic", open=False):
                    with gr.Group():
                        try:
                            magicprompt_models = load_magicprompt_models()
                            default_magicprompt_model = (
                                opts.dp_magicprompt_default_model
                                if hasattr(opts, "dp_magicprompt_default_model")
                                else magicprompt_models[0]
                            )
                            is_magic_model_available = True
                        except IndexError:
                            logger.warning(
                                f"The magic prompts config file {get_magicprompt_models_txt_path()} "
                                f"does not contain any models.",
                            )

                            magicprompt_models = []
                            default_magicprompt_model = ""
                            is_magic_model_available = False

                        is_magic_prompt = gr.Checkbox(
                            label="Magic prompt",
                            value=False,
                            elem_id=make_element_id("is-magicprompt"),
                            interactive=is_magic_model_available,
                        )

                        magic_prompt_length = gr.Slider(
                            label="Max magic prompt length",
                            value=100,
                            minimum=30,
                            maximum=300,
                            step=10,
                            interactive=is_magic_model_available,
                        )

                        magic_temp_value = gr.Slider(
                            label="Magic prompt creativity",
                            value=0.7,
                            minimum=0.1,
                            maximum=3.0,
                            step=0.10,
                            interactive=is_magic_model_available,
                        )

                        magic_model = gr.Dropdown(
                            magicprompt_models,
                            value=default_magicprompt_model,
                            multiselect=False,
                            label="Magic prompt model",
                            elem_id=make_element_id("magic-prompt-model"),
                            interactive=is_magic_model_available,
                        )

                        magic_blocklist_regex = gr.Textbox(
                            label="Magic prompt blocklist regex",
                            value="",
                            elem_id=make_element_id("magic-prompt-blocklist-regex"),
                            placeholder=(
                                "Regular expression pattern for blocking terms out of the generated prompt. Applied case-insensitively. "
                                'For instance, to block both "purple" and "interdimensional", you could use the pattern "purple|interdimensional".'
                            ),
                            interactive=is_magic_model_available,
                        )

                    is_feeling_lucky = gr.Checkbox(
                        label="I'm feeling lucky",
                        value=False,
                        elem_id=make_element_id("is-feelinglucky"),
                    )

                    with gr.Group():
                        is_attention_grabber = gr.Checkbox(
                            label="Attention grabber",
                            value=False,
                            elem_id=make_element_id("is-attention-grabber"),
                        )

                        min_attention = gr.Slider(
                            label="Minimum attention",
                            value=1.1,
                            minimum=-1,
                            maximum=2,
                            step=0.1,
                        )

                        max_attention = gr.Slider(
                            label="Maximum attention",
                            value=1.5,
                            minimum=-1,
                            maximum=2,
                            step=0.1,
                        )

                    disable_negative_prompt = gr.Checkbox(
                        label="Don't apply to negative prompts",
                        value=True,
                        elem_id=make_element_id("disable-negative-prompt"),
                    )

                with gr.Accordion("Need help?", open=False):
                    gr.HTML(html)

                with gr.Group():
                    with gr.Accordion("Jinja2 templates", open=False):
                        enable_jinja_templates = gr.Checkbox(
                            label="Enable Jinja2 templates",
                            value=False,
                            elem_id=make_element_id("enable-jinja-templates"),
                        )

                        with gr.Accordion("Help for Jinja2 templates", open=False):
                            gr.HTML(jinja_help)

                with gr.Group():
                    with gr.Accordion("Advanced options", open=False):
                        gr.HTML(
                            "Some settings have been moved to the settings tab. Find them in the Dynamic Prompts section.",
                        )

                        unlink_seed_from_prompt = gr.Checkbox(
                            label="Unlink seed from prompt",
                            value=False,
                            elem_id=make_element_id("unlink-seed-from-prompt"),
                        )

                        use_fixed_seed = gr.Checkbox(
                            label="Fixed seed",
                            value=False,
                            elem_id=make_element_id("is-fixed-seed"),
                        )

                        gr.Checkbox(
                            label="Write raw prompt to image",
                            value=False,
                            visible=False,  # For some reason, removing this line causes Auto1111 to hang
                            elem_id=make_element_id("write-raw-template"),
                        )

                        no_image_generation = gr.Checkbox(
                            label="Don't generate images",
                            value=False,
                            elem_id=make_element_id("no-image-generation"),
                        )

                gr.Checkbox(
                    label="Write prompts to file",
                    value=False,
                    elem_id=make_element_id("write-prompts"),
                    visible=False,  # For some reason, removing this line causes Auto1111 to hang
                )

        return [
            is_enabled,
            is_combinatorial,
            combinatorial_batches,
            is_magic_prompt,
            is_feeling_lucky,
            is_attention_grabber,
            min_attention,
            max_attention,
            magic_prompt_length,
            magic_temp_value,
            use_fixed_seed,
            unlink_seed_from_prompt,
            disable_negative_prompt,
            enable_jinja_templates,
            no_image_generation,
            max_generations,
            magic_model,
            magic_blocklist_regex,
            sync_secondary_prompts,
        ]

    def _process_secondary_pass(
        self,
        p,
        *,
        sync_secondary_prompts: bool,
        unlink_seed_from_prompt: bool,
        enable_jinja_templates: bool,
        ignore_whitespace: bool,
        parser_config: ParserConfig,
    ):
        fix_seed(p)

        if self._auto_purge_cache:
            self._wildcard_manager.clear_cache()

        parent_sync = getattr(p, "_dp_parent_sync", None)
        sync = (
            bool(sync_secondary_prompts)
            if parent_sync is None
            else bool(parent_sync)
        )

        parent_pos = merge_choice_maps(
            getattr(p, "_dp_parent_pos_choices", None),
            getattr(p, "_dp_parent_hr_pos_choices", None),
        )
        parent_neg = merge_choice_maps(
            getattr(p, "_dp_parent_neg_choices", None),
            getattr(p, "_dp_parent_hr_neg_choices", None),
        )

        salt = str(getattr(p, "_dp_secondary_salt", "ad"))

        pos_template = _get_effective_prompt(
            getattr(p, "all_prompts", None),
            getattr(p, "prompt", ""),
        )
        neg_template = _get_effective_prompt(
            getattr(p, "all_negative_prompts", None),
            getattr(p, "negative_prompt", ""),
        )

        sec_seed = getattr(p, "seed", None)
        if sec_seed is None:
            all_seeds = getattr(p, "all_seeds", None)
            if all_seeds:
                sec_seed = all_seeds[0]

        jinja_context = (
            _build_jinja_context(p, pos_template, neg_template)
            if enable_jinja_templates
            else None
        )

        try:
            if pos_template:
                pos_out, _ = expand_secondary_prompt(
                    pos_template,
                    wildcard_manager=self._wildcard_manager,
                    parser_config=parser_config,
                    seed=sec_seed,
                    salt=salt,
                    recorded_choices=parent_pos,
                    sync=sync,
                    unlink_seed=unlink_seed_from_prompt,
                    ignore_whitespace=ignore_whitespace,
                    is_jinja=enable_jinja_templates,
                    jinja_context=jinja_context,
                )
            else:
                pos_out = ""
        except Exception as e:
            logger.warning("Dynamic Prompts: failed to expand secondary positive prompt (%s); keeping literal prompt", e)
            pos_out = pos_template

        try:
            if neg_template:
                neg_out, _ = expand_secondary_prompt(
                    neg_template,
                    wildcard_manager=self._wildcard_manager,
                    parser_config=parser_config,
                    seed=sec_seed,
                    salt=f"{salt}:neg",
                    recorded_choices=parent_neg,
                    sync=sync,
                    unlink_seed=unlink_seed_from_prompt,
                    ignore_whitespace=ignore_whitespace,
                    is_jinja=enable_jinja_templates,
                    jinja_context=jinja_context,
                )
            else:
                neg_out = ""
        except Exception as e:
            logger.warning("Dynamic Prompts: failed to expand secondary negative prompt (%s); keeping literal prompt", e)
            neg_out = neg_template

        p.all_prompts = [pos_out]
        p.all_negative_prompts = [neg_out]
        p.prompt = pos_out
        p.negative_prompt = neg_out
        if hasattr(p, "main_prompt"):
            p.main_prompt = pos_out
        if hasattr(p, "main_negative_prompt"):
            p.main_negative_prompt = neg_out
        return p

    def process(
        self,
        p,
        is_enabled: bool,
        is_combinatorial: bool,
        combinatorial_batches: int,
        is_magic_prompt: bool,
        is_feeling_lucky: bool,
        is_attention_grabber: bool,
        min_attention: float,
        max_attention: float,
        magic_prompt_length: int,
        magic_temp_value: float,
        use_fixed_seed: bool,
        unlink_seed_from_prompt: bool,
        disable_negative_prompt: bool,
        enable_jinja_templates: bool,
        no_image_generation: bool,
        max_generations: int,
        magic_model: str | None,
        magic_blocklist_regex: str | None,
        sync_secondary_prompts: bool = True,
    ):
        if getattr(p, "_ad_restore_call", False):
            logger.debug("Skipping Dynamic Prompts on ADetailer restore call")
            return p

        if not is_enabled:
            logger.debug("Dynamic prompts disabled - exiting")
            return p

        ignore_whitespace = opts.dp_ignore_whitespace

        self._limit_jinja_prompts = opts.dp_limit_jinja_prompts
        self._auto_purge_cache = opts.dp_auto_purge_cache
        self._wildcard_manager.dedup_wildcards = not opts.dp_wildcard_manager_no_dedupe
        self._wildcard_manager.sort_wildcards = not opts.dp_wildcard_manager_no_sort
        self._wildcard_manager.shuffle_wildcards = opts.dp_wildcard_manager_shuffle

        parser_config = ParserConfig(
            variant_start=opts.dp_parser_variant_start,
            variant_end=opts.dp_parser_variant_end,
            wildcard_wrap=opts.dp_parser_wildcard_wrap,
        )

        if getattr(p, "_dp_secondary_pass", False):
            return self._process_secondary_pass(
                p,
                sync_secondary_prompts=sync_secondary_prompts,
                unlink_seed_from_prompt=unlink_seed_from_prompt,
                enable_jinja_templates=enable_jinja_templates,
                ignore_whitespace=ignore_whitespace,
                parser_config=parser_config,
            )

        self._prompt_writer.enabled = opts.dp_write_prompts_to_file
        magicprompt_batch_size = opts.dp_magicprompt_batch_size

        fix_seed(p)

        # Save original prompts before we touch `p.prompt`/`p.hr_prompt` etc.
        original_prompt = _get_effective_prompt(p.all_prompts, p.prompt)
        original_negative_prompt = _get_effective_prompt(
            p.all_negative_prompts,
            p.negative_prompt,
        )
        hr_fix_enabled = getattr(p, "enable_hr", False)

        # all_hr_prompts (and the other hr prompt related stuff)
        # is only available in AUTOMATIC1111 1.3.0+, but might not be in forks.
        # Assume that if all_hr_prompts is available, the other hr prompt related stuff is too.
        if hr_fix_enabled and hasattr(p, "all_hr_prompts"):
            original_hr_prompt = _get_effective_prompt(p.all_hr_prompts, p.hr_prompt)
            original_negative_hr_prompt = _get_effective_prompt(
                p.all_hr_negative_prompts,
                p.hr_negative_prompt,
            )
        else:
            # If hr fix is not enabled, the HR prompts are effectively the same as the normal prompts
            original_hr_prompt = original_prompt
            original_negative_hr_prompt = original_negative_prompt

        original_seed = p.seed
        num_images = p.n_iter * p.batch_size

        # Jinja generates one render per WebUI image and takes precedence in the builder.
        is_combinatorial = is_combinatorial and not enable_jinja_templates
        if is_combinatorial:
            if max_generations == 0:
                num_images = None
            else:
                num_images = max_generations

        combinatorial_batches = max(1, int(combinatorial_batches))
        use_matrix = is_combinatorial and not is_feeling_lucky
        freeze = should_freeze_prompt(p)
        if use_matrix and freeze:
            # Draw each template once, then produce variations of that same pair.
            num_images = num_images or combinatorial_batches
        batch_sizes = None
        if self._auto_purge_cache:
            self._wildcard_manager.clear_cache()

        try:
            logger.debug("Creating generator")

            generator_builder = (
                GeneratorBuilder(
                    self._wildcard_manager,
                    ignore_whitespace=ignore_whitespace,
                    parser_config=parser_config,
                )
                .set_is_feeling_lucky(is_feeling_lucky)
                .set_is_attention_grabber(
                    is_attention_grabber,
                    min_attention,
                    max_attention,
                )
                .set_is_jinja_template(
                    enable_jinja_templates,
                    limit_prompts=self._limit_jinja_prompts,
                )
                .set_is_combinatorial(
                    is_combinatorial,
                    1 if use_matrix else combinatorial_batches,
                )
                .set_is_magic_prompt(
                    is_magic_prompt=is_magic_prompt,
                    magic_model=magic_model,
                    magic_prompt_length=magic_prompt_length,
                    magic_temp_value=magic_temp_value,
                    magic_blocklist_regex=magic_blocklist_regex,
                    batch_size=magicprompt_batch_size,
                    device=get_magic_prompt_device(),
                )
                .set_is_dummy(False)
                .set_unlink_seed_from_prompt(unlink_seed_from_prompt)
                .set_seed(original_seed)
                .set_context(p)
                .set_freeze_prompt(freeze)
            )

            generator = generator_builder.create_generator()

            if disable_negative_prompt:
                generator_builder.disable_prompt_magic()
                negative_generator = generator_builder.create_generator()
            else:
                negative_generator = generator

            if use_matrix and not freeze:
                (
                    all_prompts,
                    all_negative_prompts,
                    recorded_pos,
                    recorded_neg,
                    batch_sizes,
                ) = generate_combinatorial_batches_with_choices(
                    generator,
                    negative_generator,
                    original_prompt,
                    original_negative_prompt,
                    combinatorial_batches,
                    num_images,
                )
            else:
                all_seeds = None
                if num_images and not unlink_seed_from_prompt:
                    p.all_seeds, p.all_subseeds = get_seeds(
                        p,
                        num_images,
                        use_fixed_seed,
                        is_combinatorial,
                        combinatorial_batches,
                    )
                    all_seeds = p.all_seeds

                (
                    all_prompts,
                    all_negative_prompts,
                    recorded_pos,
                    recorded_neg,
                ) = generate_prompts_with_choices(
                    prompt_generator=generator,
                    negative_prompt_generator=negative_generator,
                    prompt=original_prompt,
                    negative_prompt=original_negative_prompt,
                    num_prompts=num_images,
                    seeds=all_seeds,
                )

        except GeneratorException as e:
            logger.exception(e)
            all_prompts = [str(e)]
            all_negative_prompts = [str(e)]
            recorded_pos = [{}]
            recorded_neg = [{}]

        updated_count = len(all_prompts)
        p.n_iter = math.ceil(updated_count / p.batch_size)

        if use_matrix or num_images != updated_count:
            p.all_seeds, p.all_subseeds = get_seeds(
                p,
                updated_count,
                use_fixed_seed,
                is_combinatorial,
                combinatorial_batches,
                batch_sizes=batch_sizes,
            )

        if updated_count > 1:
            logger.info(
                f"Prompt matrix will create {updated_count} images in a total of {p.n_iter} batches.",
            )

        self._prompt_writer.set_data(
            positive_template=original_prompt,
            negative_template=original_negative_prompt,
            positive_prompts=all_prompts,
            negative_prompts=all_negative_prompts,
        )

        if opts.dp_write_raw_template:
            params = p.extra_generation_params
            if original_prompt:
                params["Template"] = original_prompt
            if original_negative_prompt:
                params["Negative Template"] = original_negative_prompt

        p.all_prompts = all_prompts
        p.all_negative_prompts = all_negative_prompts

        if no_image_generation:
            logger.debug("No image generation requested - exiting")
            # Need a minimum of batch size images to avoid errors
            p.batch_size = 1
            p.all_prompts = all_prompts[0:1]

        p.prompt_for_display = original_prompt
        p.prompt = original_prompt

        recorded_hr_pos: list[ChoiceMap] = []
        recorded_hr_neg: list[ChoiceMap] = []

        if hr_fix_enabled:
            hr_pos_attr = getattr(p, "_hr_prompt_was_empty", None)
            hr_pos_was_empty = (
                bool(hr_pos_attr)
                if hr_pos_attr is not None
                else (not original_hr_prompt or original_hr_prompt == original_prompt)
            )
            hr_neg_attr = getattr(p, "_hr_negative_prompt_was_empty", None)
            hr_neg_was_empty = (
                bool(hr_neg_attr)
                if hr_neg_attr is not None
                else (
                    not original_negative_hr_prompt
                    or original_negative_hr_prompt == original_negative_prompt
                )
            )
            if original_hr_prompt == original_prompt and not _has_dp_syntax(
                original_hr_prompt, parser_config, enable_jinja_templates
            ):
                hr_pos_was_empty = True
            if (
                original_negative_hr_prompt == original_negative_prompt
                and not _has_dp_syntax(
                    original_negative_hr_prompt, parser_config, enable_jinja_templates
                )
            ):
                hr_neg_was_empty = True
            jinja_context = (
                _build_jinja_context(p, original_prompt, original_negative_prompt)
                if enable_jinja_templates
                else None
            )
            p.all_hr_prompts, recorded_hr_pos = _expand_hr_prompts(
                p=p,
                base_prompts=all_prompts,
                base_choices=recorded_pos,
                original_hr_prompt=original_hr_prompt,
                hr_was_empty=hr_pos_was_empty,
                wildcard_manager=self._wildcard_manager,
                parser_config=parser_config,
                fallback_seed=original_seed,
                salt="hr",
                sync=bool(sync_secondary_prompts),
                freeze=freeze,
                unlink_seed=unlink_seed_from_prompt,
                ignore_whitespace=ignore_whitespace,
                is_jinja=enable_jinja_templates,
                jinja_context=jinja_context,
            )
            p.all_hr_negative_prompts, recorded_hr_neg = _expand_hr_prompts(
                p=p,
                base_prompts=all_negative_prompts,
                base_choices=recorded_neg,
                original_hr_prompt=original_negative_hr_prompt,
                hr_was_empty=hr_neg_was_empty,
                wildcard_manager=self._wildcard_manager,
                parser_config=parser_config,
                fallback_seed=original_seed,
                salt="hr_neg",
                sync=bool(sync_secondary_prompts),
                freeze=freeze,
                unlink_seed=unlink_seed_from_prompt,
                ignore_whitespace=ignore_whitespace,
                is_jinja=enable_jinja_templates,
                jinja_context=jinja_context,
            )

        p._dp_sync_prompts = bool(sync_secondary_prompts)
        p._dp_pos_choices = recorded_pos
        p._dp_neg_choices = recorded_neg
        p._dp_hr_pos_choices = recorded_hr_pos
        p._dp_hr_neg_choices = recorded_hr_neg

        # Forge/reForge stores `main_prompt` before extensions run and uses it for
        # the batch-grid infotext (`infotexts[0]`). Resolve it when generating a
        # single image, and preserve the raw wildcard template when generating
        # multiple images so the grid retains the template.
        if len(all_prompts) == 1:
            if hasattr(p, "main_prompt") and all_prompts:
                p.main_prompt = all_prompts[0]
            if hasattr(p, "main_negative_prompt") and all_negative_prompts:
                p.main_negative_prompt = all_negative_prompts[0]
            if hr_fix_enabled:
                if hasattr(p, "hr_main_prompt") and p.all_hr_prompts:
                    p.hr_main_prompt = p.all_hr_prompts[0]
                if hasattr(p, "hr_main_negative_prompt") and p.all_hr_negative_prompts:
                    p.hr_main_negative_prompt = p.all_hr_negative_prompts[0]
        else:
            if hasattr(p, "main_prompt"):
                p.main_prompt = original_prompt
            if hasattr(p, "main_negative_prompt"):
                p.main_negative_prompt = original_negative_prompt
            if hr_fix_enabled:
                if hasattr(p, "hr_main_prompt"):
                    p.hr_main_prompt = original_hr_prompt
                if hasattr(p, "hr_main_negative_prompt"):
                    p.hr_main_negative_prompt = original_negative_hr_prompt


callbacks.register_settings()  # Settings need to be registered early, see #754.
