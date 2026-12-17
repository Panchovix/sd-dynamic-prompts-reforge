from __future__ import annotations

import dataclasses
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock

from dynamicprompts.enums import SamplingMethod
from dynamicprompts.parser.parse import default_parser_config, parse
from dynamicprompts.sampling_context import SamplingContext
from dynamicprompts.wildcards import WildcardManager


@dataclasses.dataclass
class _MockProcessing:
    seed: int = 1000
    subseed: int = 2000
    all_seeds: list[int] = dataclasses.field(default_factory=lambda: list(range(1000, 1010)))
    all_subseeds: list[int] = dataclasses.field(default_factory=lambda: list(range(2000, 2010)))
    subseed_strength: float = 0.0
    prompt: str = ""
    negative_prompt: str = ""
    hr_prompt: str = ""
    hr_negative_prompt: str = ""
    n_iter: int = 1
    batch_size: int = 1
    enable_hr: bool = False
    all_prompts: list[str] = dataclasses.field(default_factory=list)
    all_hr_prompts: list[str] = dataclasses.field(default_factory=list)
    all_negative_prompts: list[str] = dataclasses.field(default_factory=list)
    all_hr_negative_prompts: list[str] = dataclasses.field(default_factory=list)
    main_prompt: str = ""
    main_negative_prompt: str = ""
    hr_main_prompt: str = ""
    hr_main_negative_prompt: str = ""
    extra_generation_params: dict = dataclasses.field(default_factory=dict)

    def set_prompts(
        self,
        prompt: str,
        *,
        negative_prompt: str = "ugly",
        hr_prompt: str | None = None,
        hr_negative_prompt: str | None = None,
        hr_prompt_was_empty: bool | None = None,
        hr_negative_prompt_was_empty: bool | None = None,
    ) -> None:
        count = self.n_iter * self.batch_size
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.all_prompts = [prompt] * count
        self.all_negative_prompts = [negative_prompt] * count
        self.main_prompt = prompt
        self.main_negative_prompt = negative_prompt

        if hr_prompt is None:
            self.hr_prompt = prompt
            if hr_prompt_was_empty is None:
                hr_prompt_was_empty = True
        else:
            self.hr_prompt = hr_prompt
            if hr_prompt_was_empty is None:
                hr_prompt_was_empty = hr_prompt == ""
            if self.hr_prompt == "":
                self.hr_prompt = prompt

        if hr_negative_prompt is None:
            self.hr_negative_prompt = negative_prompt
            if hr_negative_prompt_was_empty is None:
                hr_negative_prompt_was_empty = True
        else:
            self.hr_negative_prompt = hr_negative_prompt
            if hr_negative_prompt_was_empty is None:
                hr_negative_prompt_was_empty = hr_negative_prompt == ""
            if self.hr_negative_prompt == "":
                self.hr_negative_prompt = negative_prompt

        self.all_hr_prompts = [self.hr_prompt] * count
        self.all_hr_negative_prompts = [self.hr_negative_prompt] * count
        self.hr_main_prompt = self.hr_prompt
        self.hr_main_negative_prompt = self.hr_negative_prompt
        self._hr_prompt_was_empty = hr_prompt_was_empty
        self._hr_negative_prompt_was_empty = hr_negative_prompt_was_empty


def _ensure_webui_stubs(wildcard_dir: Path) -> tuple[dict[str, types.ModuleType | None], list[str]]:
    """
    Install lightweight WebUI module stubs when running outside a full reForge process.
    Returns (saved_modules, added_keys) for clean restoration if needed.
    """
    import torch

    saved: dict[str, types.ModuleType | None] = {}
    added: list[str] = []

    if "modules.shared" in sys.modules:
        opts = getattr(sys.modules["modules.shared"], "opts", None)
        if opts is not None:
            defaults = {
                "dp_auto_purge_cache": True,
                "dp_ignore_whitespace": True,
                "dp_limit_jinja_prompts": False,
                "dp_magicprompt_batch_size": 1,
                "dp_parser_variant_end": "}",
                "dp_parser_variant_start": "{",
                "dp_parser_wildcard_wrap": "__",
                "dp_wildcard_manager_no_dedupe": False,
                "dp_wildcard_manager_no_sort": False,
                "dp_wildcard_manager_shuffle": False,
                "dp_write_prompts_to_file": False,
                "dp_write_raw_template": False,
            }
            for k, v in defaults.items():
                if not hasattr(opts, k):
                    setattr(opts, k, v)
        return saved, added

    fake_webui = {
        "gradio": {"__getattr__": MagicMock()},
        "modules": {},
        "modules.scripts": {
            "Script": object,
            "AlwaysVisible": True,
            "basedir": lambda: str(wildcard_dir.parent),
        },
        "modules.devices": {"device": torch.device("cpu")},
        "modules.processing": {"fix_seed": Mock()},
        "modules.shared": {
            "opts": types.SimpleNamespace(
                dp_auto_purge_cache=True,
                dp_ignore_whitespace=True,
                dp_limit_jinja_prompts=False,
                dp_magicprompt_batch_size=1,
                dp_parser_variant_end="}",
                dp_parser_variant_start="{",
                dp_parser_wildcard_wrap="__",
                dp_wildcard_manager_no_dedupe=False,
                dp_wildcard_manager_no_sort=False,
                dp_wildcard_manager_shuffle=False,
                dp_write_prompts_to_file=False,
                dp_write_raw_template=False,
            ),
        },
        "modules.script_callbacks": {
            "ImageSaveParams": object,
            "__getattr__": MagicMock(),
        },
        "modules.generation_parameters_copypaste": {
            "parse_generation_parameters": Mock(),
        },
    }

    for module_name, contents in fake_webui.items():
        if module_name in sys.modules:
            continue
        mod = types.ModuleType(module_name)
        for name, obj in contents.items():
            setattr(mod, name, obj)
        saved[module_name] = None
        added.append(module_name)
        sys.modules[module_name] = mod

    return saved, added


def _write_wildcards(root: Path, files: dict[str, list[str]]) -> Path:
    wc_dir = root / "wildcards"
    wc_dir.mkdir(parents=True, exist_ok=True)
    for name, lines in files.items():
        path = wc_dir / f"{name}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wc_dir


def _make_script(wc_dir: Path):
    from sd_dynamic_prompts.dynamic_prompting import Script

    script = Script()
    script._wildcard_manager = WildcardManager(wc_dir)
    return script


def _run_script(script, p, **overrides):
    options = {
        "p": p,
        "is_enabled": True,
        "is_combinatorial": False,
        "combinatorial_batches": 1,
        "is_magic_prompt": False,
        "is_feeling_lucky": False,
        "is_attention_grabber": False,
        "min_attention": 0.0,
        "max_attention": 1.0,
        "magic_prompt_length": 0,
        "magic_temp_value": 1.0,
        "use_fixed_seed": False,
        "unlink_seed_from_prompt": False,
        "disable_negative_prompt": True,
        "enable_jinja_templates": False,
        "no_image_generation": False,
        "max_generations": 0,
        "magic_model": None,
        "magic_blocklist_regex": None,
        "sync_secondary_prompts": True,
    }
    options.update(overrides)
    return script.process(**options)


class TestPromptSyncPrimitives(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.wc_dir = _write_wildcards(
            self.root,
            {
                "cosas": ["espada", "escudo", "arco", "lanza", "daga", "baston"],
                "cosas2": ["bosque", "castillo", "desierto", "playa", "montana"],
                "cara": ["sonrisa", "serio", "guiño", "sorpresa", "calma", "enojo"],
                "ojos": ["verdes", "azules", "dorados", "violetas", "rojos"],
                "pelo": ["rubio", "negro", "pelirrojo"],
                "personaje": [
                    "guerrero con ojos __ojos__",
                    "maga con ojos __ojos__",
                    "arquero con ojos __ojos__",
                ],
                "personaje_multi": [
                    "__pelo__ hair, __ojos__ eyes",
                    "robot",
                ],
                "color": ["rojo", "azul", "verde", "amarillo", "morado", "celeste"],
                "lighting": ["sunset", "moonlight", "neon", "candlelight", "studio"],
            },
        )
        self.wm = WildcardManager(self.wc_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_canonical_command_key_variants_and_wildcards(self) -> None:
        from sd_dynamic_prompts.prompt_sync import canonical_command_key

        self.assertEqual(
            canonical_command_key(parse("__ojos__")),
            ("wildcard", "ojos", ()),
        )
        # Variable order does not change canonical key
        self.assertEqual(
            canonical_command_key(parse("__person(b=2, a=1)__")),
            canonical_command_key(parse("__person(a=1, b=2)__")),
        )
        # Sampling method (~ vs default vs @) shares canonical key so combo/random sync cleanly
        self.assertEqual(
            canonical_command_key(parse("{azul|blanco|negro}")),
            canonical_command_key(parse("{~azul|blanco|negro}")),
        )
        self.assertEqual(
            canonical_command_key(parse("{azul|blanco|negro}")),
            canonical_command_key(parse("{@azul|blanco|negro}")),
        )
        # Weighted variants preserve weights deterministically
        k_w1 = canonical_command_key(parse("{2::azul|1::negro}"))
        k_w2 = canonical_command_key(parse("{2::azul|1::negro}"))
        k_w_diff = canonical_command_key(parse("{1::azul|2::negro}"))
        self.assertEqual(k_w1, k_w2)
        self.assertNotEqual(k_w1, k_w_diff)
        # Nested multi-pick wildcard variant `{2$$__cosas__}`
        k_multi = canonical_command_key(parse("{2$$__cosas__}"))
        self.assertEqual(
            k_multi,
            ("variant", 2, 2, ",", ((1.0, ("wildcard", "cosas", ())),)),
        )

    def test_derive_secondary_seed_deterministic_and_salted(self) -> None:
        from sd_dynamic_prompts.prompt_sync import derive_secondary_seed

        s1 = derive_secondary_seed(12345, "hr")
        s2 = derive_secondary_seed(12345, "hr")
        s_neg = derive_secondary_seed(12345, "hr_neg")
        s_ad0 = derive_secondary_seed(12345, "ad:0:0")
        s_ad1 = derive_secondary_seed(12345, "ad:0:1")

        self.assertEqual(s1, s2)
        self.assertGreaterEqual(s1, 0)
        self.assertLessEqual(s1, 0x7FFFFFFFFFFFFFFF)
        self.assertEqual(len({12345, s1, s_neg, s_ad0, s_ad1}), 5)

    def test_cyclical_recording_and_replay(self) -> None:
        from sd_dynamic_prompts.prompt_sync import (
            expand_secondary_prompt,
            wrap_context_for_recording,
        )

        base_ctx = SamplingContext(
            default_sampling_method=SamplingMethod.CYCLICAL,
            wildcard_manager=self.wm,
            parser_config=default_parser_config,
        )
        rec_ctx, tracker = wrap_context_for_recording(base_ctx)
        prompts = [str(r) for r in rec_ctx.sample_prompts("{@__pelo__|__ojos__}, {@a|b}", 4)]
        self.assertEqual(len(prompts), 4)
        self.assertEqual(len(tracker.history), 4)

        for prompt, choices in zip(prompts, tracker.history):
            first_part, second_part = prompt.split(", ")
            replayed, _ = expand_secondary_prompt(
                "{__pelo__|__ojos__}, {a|b}",
                wildcard_manager=self.wm,
                parser_config=default_parser_config,
                seed=42,
                salt="hr",
                recorded_choices=choices,
                sync=True,
            )
            self.assertEqual(replayed, f"{first_part}, {second_part}")

    def test_nested_multi_wildcard_combinatorial_recording(self) -> None:
        from dynamicprompts.generators import CombinatorialPromptGenerator

        from sd_dynamic_prompts.prompt_sync import (
            expand_secondary_prompt,
            generate_with_choices,
        )

        gen = CombinatorialPromptGenerator(self.wm)
        prompts, choice_list = generate_with_choices(gen, "__personaje_multi__", None)
        # 3 pelo * 5 ojos + 1 robot = 16 combinations
        self.assertEqual(len(prompts), 16)
        self.assertEqual(len(choice_list), 16)

        for prompt, choices in zip(prompts, choice_list):
            if prompt == "robot":
                self.assertNotIn(("wildcard", "pelo", ()), choices)
                self.assertNotIn(("wildcard", "ojos", ()), choices)
            else:
                pelo_val = prompt.split(" hair, ")[0]
                ojos_val = prompt.split(" hair, ")[1].removesuffix(" eyes")
                replayed, _ = expand_secondary_prompt(
                    "__pelo__ / __ojos__",
                    wildcard_manager=self.wm,
                    parser_config=default_parser_config,
                    seed=99,
                    salt="hr",
                    recorded_choices=choices,
                    sync=True,
                )
                self.assertEqual(replayed, f"{pelo_val} / {ojos_val}")

    def test_nested_multi_pick_and_weighted_sync(self) -> None:
        from dynamicprompts.generators import RandomPromptGenerator

        from sd_dynamic_prompts.prompt_sync import (
            expand_secondary_prompt,
            generate_with_choices,
        )

        gen = RandomPromptGenerator(self.wm, seed=777)
        prompts, choice_list = generate_with_choices(
            gen,
            "{2::azul|1::negro} cape, {2$$__cosas__}",
            4,
            seeds=[100, 101, 102, 103],
        )
        for i, (prompt, choices) in enumerate(zip(prompts, choice_list)):
            color_part, items_part = prompt.split(" cape, ")
            hr_prompt, _ = expand_secondary_prompt(
                "{2::azul|1::negro} detail, {2$$__cosas__}, studio",
                wildcard_manager=self.wm,
                parser_config=default_parser_config,
                seed=100 + i,
                salt="hr",
                recorded_choices=choices,
                sync=True,
            )
            self.assertEqual(hr_prompt, f"{color_part} detail, {items_part}, studio")


class TestHiresAndADetailerSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_root = tempfile.TemporaryDirectory()
        cls._wc_root = Path(cls._tmp_root.name)
        cls._saved_mods, cls._added_mods = _ensure_webui_stubs(cls._wc_root / "wildcards")

    @classmethod
    def tearDownClass(cls) -> None:
        for mod_name in cls._added_mods:
            sys.modules.pop(mod_name, None)
        cls._tmp_root.cleanup()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.wc_dir = _write_wildcards(
            self.root,
            {
                "cosas": ["espada", "escudo", "arco", "lanza", "daga", "baston", "hacha", "martillo"],
                "cosas2": ["bosque", "castillo", "desierto", "playa", "montana"],
                "cara": [f"cara_{k}" for k in range(20)],
                "ojos": ["verdes", "azules", "dorados", "violetas", "rojos", "ambar"],
                "personaje": [
                    "guerrero con ojos __ojos__",
                    "maga con ojos __ojos__",
                    "arquero con ojos __ojos__",
                ],
                "color": ["rojo", "azul", "verde", "amarillo", "morado", "celeste", "blanco", "negro"],
                "lighting": ["sunset", "moonlight", "neon", "candlelight", "studio", "overcast"],
                "bad": ["blurry", "deformed", "watermark", "lowres", "jpeg artifacts", "noise"],
                "face_detail": ["freckles", "sharp lashes", "glossy lips", "soft blush", "clear skin"],
            },
        )
        self.script = _make_script(self.wc_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # Case 1: Shared choice and wildcard sync across batch (batch_size=4, sync=True vs False)
    # ------------------------------------------------------------------
    def test_hires_wildcard_sync_true_and_false(self) -> None:
        base_tpl = "pelo {azul|blanco|negro}, __cosas__, __cosas2__"
        hr_tpl = "pelo {azul|blanco|negro}, __cosas__, transparent background"

        # sync=True across batch size 4
        p_sync = _MockProcessing(seed=5000, batch_size=4, n_iter=1, enable_hr=True)
        p_sync.set_prompts(base_tpl, hr_prompt=hr_tpl, hr_prompt_was_empty=False)
        _run_script(self.script, p_sync, sync_secondary_prompts=True)

        self.assertEqual(len(p_sync.all_prompts), 4)
        self.assertEqual(len(p_sync.all_hr_prompts), 4)
        self.assertTrue(p_sync._dp_sync_prompts)

        for i in range(4):
            base_parts = p_sync.all_prompts[i].split(", ")
            hr_parts = p_sync.all_hr_prompts[i].split(", ")
            self.assertEqual(len(base_parts), 3)
            self.assertEqual(len(hr_parts), 3)
            # Exact same hair color AND exact same __cosas__ choice 1:1
            self.assertEqual(hr_parts[0], base_parts[0])
            self.assertEqual(hr_parts[1], base_parts[1])
            self.assertEqual(hr_parts[2], "transparent background")
            self.assertNotIn("{", p_sync.all_hr_prompts[i])
            self.assertNotIn("__", p_sync.all_hr_prompts[i])

        # Multi-image batch keeps raw template in hr_main_prompt
        self.assertEqual(p_sync.hr_main_prompt, hr_tpl)

        # sync=False: independent draws (diverges from base across seeds) AND deterministic per seed
        divergences = 0
        for seed_base in (5000, 6000, 7000, 8000):
            p_unsync_a = _MockProcessing(seed=seed_base, batch_size=4, n_iter=1, enable_hr=True)
            p_unsync_a.set_prompts(base_tpl, hr_prompt=hr_tpl, hr_prompt_was_empty=False)
            _run_script(self.script, p_unsync_a, sync_secondary_prompts=False)

            p_unsync_b = _MockProcessing(seed=seed_base, batch_size=4, n_iter=1, enable_hr=True)
            p_unsync_b.set_prompts(base_tpl, hr_prompt=hr_tpl, hr_prompt_was_empty=False)
            _run_script(self.script, p_unsync_b, sync_secondary_prompts=False)

            # Deterministic for the same seed!
            self.assertEqual(p_unsync_a.all_prompts, p_unsync_b.all_prompts)
            self.assertEqual(p_unsync_a.all_hr_prompts, p_unsync_b.all_hr_prompts)
            self.assertFalse(p_unsync_a._dp_sync_prompts)

            for i in range(4):
                self.assertNotIn("{", p_unsync_a.all_hr_prompts[i])
                self.assertNotIn("__", p_unsync_a.all_hr_prompts[i])
                self.assertTrue(p_unsync_a.all_hr_prompts[i].endswith(", transparent background"))
                base_prefix = ", ".join(p_unsync_a.all_prompts[i].split(", ")[:2])
                hr_prefix = ", ".join(p_unsync_a.all_hr_prompts[i].split(", ")[:2])
                if base_prefix != hr_prefix:
                    divergences += 1

        self.assertGreater(divergences, 0, "Expected independent Hires choices to diverge from base")

    # ------------------------------------------------------------------
    # Case 2: Explicitly identical prompt (`base="__cara__"`, `hr="__cara__"`)
    # ------------------------------------------------------------------
    def test_explicitly_identical_hr_prompt(self) -> None:
        # sync=True -> 1:1 identical
        p_sync = _MockProcessing(seed=100, batch_size=6, n_iter=1, enable_hr=True)
        p_sync.set_prompts("__cara__", hr_prompt="__cara__", hr_prompt_was_empty=False)
        _run_script(self.script, p_sync, sync_secondary_prompts=True)
        self.assertEqual(p_sync.all_hr_prompts, p_sync.all_prompts)

        # sync=False -> salted seed draws independently (differs from base across seeds)
        p_unsync = _MockProcessing(seed=100, batch_size=12, n_iter=1, enable_hr=True)
        p_unsync.set_prompts("__cara__", hr_prompt="__cara__", hr_prompt_was_empty=False)
        _run_script(self.script, p_unsync, sync_secondary_prompts=False)

        self.assertEqual(len(p_unsync.all_hr_prompts), 12)
        for hr_val in p_unsync.all_hr_prompts:
            self.assertTrue(hr_val.startswith("cara_"))
        diff_count = sum(
            base_v != hr_v
            for base_v, hr_v in zip(p_unsync.all_prompts, p_unsync.all_hr_prompts)
        )
        self.assertGreater(diff_count, 5, "Salted Hires draws should differ from base on identical template")

    # ------------------------------------------------------------------
    # Case 3: Blank Hires prompt always inherits expanded base (even sync=False)
    # ------------------------------------------------------------------
    def test_blank_hr_prompt_inherits_even_when_sync_false(self) -> None:
        p = _MockProcessing(seed=321, batch_size=4, n_iter=1, enable_hr=True)
        # Simulate reForge setup_prompts(): hr_prompt="" copied from prompt, _hr_prompt_was_empty=True
        p.set_prompts("__cara__, {azul|negro}", hr_prompt="", hr_prompt_was_empty=True)
        self.assertEqual(p.hr_prompt, "__cara__, {azul|negro}")
        self.assertTrue(p._hr_prompt_was_empty)

        _run_script(self.script, p, sync_secondary_prompts=False)
        self.assertEqual(p.all_hr_prompts, p.all_prompts)
        for hr_p in p.all_hr_prompts:
            self.assertNotIn("__", hr_p)
            self.assertNotIn("{", hr_p)

    # ------------------------------------------------------------------
    # Case 4: Hires-only new wildcard expands cleanly while shared syncs 1:1
    # ------------------------------------------------------------------
    def test_hires_only_new_wildcard(self) -> None:
        p = _MockProcessing(seed=404, batch_size=4, n_iter=1, enable_hr=True)
        p.set_prompts(
            "pelo {azul|blanco|negro}, portrait",
            hr_prompt="pelo {azul|blanco|negro}, __lighting__",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p, sync_secondary_prompts=True)

        lighting_values = {"sunset", "moonlight", "neon", "candlelight", "studio", "overcast"}
        for i in range(4):
            base_hair = p.all_prompts[i].split(", ")[0]
            hr_hair, hr_light = p.all_hr_prompts[i].split(", ")
            self.assertEqual(hr_hair, base_hair)
            self.assertIn(hr_light, lighting_values)
            self.assertNotIn("__lighting__", p.all_hr_prompts[i])
            # Also recorded in _dp_hr_pos_choices for downstream ADetailer fallback
            self.assertEqual(
                p._dp_hr_pos_choices[i][("wildcard", "lighting", ())],
                [hr_light],
            )

    # ------------------------------------------------------------------
    # Case 5: Nested wildcards (`__personaje__` -> `__ojos__`) sync 1:1
    # ------------------------------------------------------------------
    def test_nested_wildcards_sync_random_and_combinatorial(self) -> None:
        # Random mode
        p_rand = _MockProcessing(seed=808, batch_size=4, n_iter=1, enable_hr=True)
        p_rand.set_prompts(
            "__personaje__, full body",
            hr_prompt="close-up, ojos __ojos__, detailed",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p_rand, is_combinatorial=False, sync_secondary_prompts=True)

        for base_p, hr_p in zip(p_rand.all_prompts, p_rand.all_hr_prompts):
            expected_ojos = base_p.split("con ojos ")[1].split(", ")[0]
            self.assertEqual(hr_p, f"close-up, ojos {expected_ojos}, detailed")

        # Combinatorial mode
        p_comb = _MockProcessing(seed=808, batch_size=1, n_iter=1, enable_hr=True)
        p_comb.set_prompts(
            "__personaje__",
            hr_prompt="ojos __ojos__ closeup",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p_comb, is_combinatorial=True, sync_secondary_prompts=True)

        # 3 personajes * 6 ojos = 18 combinations
        self.assertEqual(len(p_comb.all_prompts), 18)
        self.assertEqual(len(p_comb.all_hr_prompts), 18)
        for base_p, hr_p in zip(p_comb.all_prompts, p_comb.all_hr_prompts):
            expected_ojos = base_p.split("con ojos ")[1]
            self.assertEqual(hr_p, f"ojos {expected_ojos} closeup")

    # ------------------------------------------------------------------
    # Case 6: Multiple occurrences of same wildcard preserve occurrence order
    # ------------------------------------------------------------------
    def test_multiple_occurrences_same_wildcard(self) -> None:
        # Random mode (batch_size=6)
        p_rand = _MockProcessing(seed=909, batch_size=6, n_iter=1, enable_hr=True)
        p_rand.set_prompts(
            "__color__ hair, __color__ eyes",
            hr_prompt="__color__ hair, __color__ eyes, sharp focus",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p_rand, is_combinatorial=False, sync_secondary_prompts=True)

        distinct_pairs = 0
        for base_p, hr_p in zip(p_rand.all_prompts, p_rand.all_hr_prompts):
            c0 = base_p.split(" hair, ")[0]
            c1 = base_p.split(" hair, ")[1].removesuffix(" eyes")
            if c0 != c1:
                distinct_pairs += 1
            self.assertEqual(hr_p, f"{c0} hair, {c1} eyes, sharp focus")
        self.assertGreater(distinct_pairs, 0, "Expected at least one image with distinct occurrence 0 and 1")

        # Nested + top-level occurrence ordering across multiple images
        p_nest = _MockProcessing(seed=910, batch_size=5, n_iter=1, enable_hr=True)
        p_nest.set_prompts(
            "__personaje__, __ojos__ aura",
            hr_prompt="__ojos__ eyes, __ojos__ aura",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p_nest, is_combinatorial=False, sync_secondary_prompts=True)
        for base_p, hr_p in zip(p_nest.all_prompts, p_nest.all_hr_prompts):
            part0, part1 = base_p.split(", ")
            o0 = part0.split("con ojos ")[1]
            o1 = part1.removesuffix(" aura")
            self.assertEqual(hr_p, f"{o0} eyes, {o1} aura")

        # Combinatorial mode
        p_comb = _MockProcessing(seed=911, batch_size=1, n_iter=1, enable_hr=True)
        p_comb.set_prompts(
            "{a|b} hair, {a|b} eyes",
            hr_prompt="{a|b} hair, {a|b} eyes, hr",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p_comb, is_combinatorial=True, sync_secondary_prompts=True)
        self.assertEqual(
            p_comb.all_prompts,
            ["a hair, a eyes", "a hair, b eyes", "b hair, a eyes", "b hair, b eyes"],
        )
        self.assertEqual(
            p_comb.all_hr_prompts,
            [
                "a hair, a eyes, hr",
                "a hair, b eyes, hr",
                "b hair, a eyes, hr",
                "b hair, b eyes, hr",
            ],
        )

    # ------------------------------------------------------------------
    # Case 7: Combinatorial mode base + synced Hires (including embedded `{~...}`)
    # ------------------------------------------------------------------
    def test_combinatorial_mode_hires_sync(self) -> None:
        p = _MockProcessing(seed=1234, batch_size=2, n_iter=1, enable_hr=True)
        p.set_prompts(
            "pelo {azul|blanco|negro}, {dia|noche}",
            hr_prompt="pelo {azul|blanco|negro}, {dia|noche}, __lighting__",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p, is_combinatorial=True, sync_secondary_prompts=True)

        self.assertEqual(len(p.all_prompts), 6)
        self.assertEqual(len(p.all_hr_prompts), 6)
        for base_p, hr_p in zip(p.all_prompts, p.all_hr_prompts):
            self.assertTrue(hr_p.startswith(base_p + ", "))
            self.assertNotIn("__lighting__", hr_p)

        # Combinatorial with embedded random `{~...}` (no CommandCollection lookahead bug!)
        p_mix = _MockProcessing(seed=42, batch_size=1, n_iter=1, enable_hr=True)
        p_mix.set_prompts(
            "{red|blue} {~cat|dog|bird|fox}",
            hr_prompt="{red|blue} {cat|dog|bird|fox} detailed",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p_mix, is_combinatorial=True, sync_secondary_prompts=True)
        self.assertEqual(len(p_mix.all_prompts), 2)
        for base_p, hr_p in zip(p_mix.all_prompts, p_mix.all_hr_prompts):
            self.assertEqual(hr_p, f"{base_p} detailed")

    # ------------------------------------------------------------------
    # Case 8: Hires negative prompt expansion & sync (sync=True and False)
    # ------------------------------------------------------------------
    def test_hires_negative_prompt_sync_and_unsync(self) -> None:
        # sync=True even when disable_negative_prompt=True (Prompt Magic toggle must NOT skip wildcards)
        p_sync = _MockProcessing(seed=2026, batch_size=4, n_iter=1, enable_hr=True)
        p_sync.set_prompts(
            "portrait",
            negative_prompt="__bad__, {extra fingers|bad hands}",
            hr_prompt="portrait",
            hr_negative_prompt="__bad__, {extra fingers|bad hands}, low quality",
            hr_prompt_was_empty=True,
            hr_negative_prompt_was_empty=False,
        )
        _run_script(
            self.script,
            p_sync,
            disable_negative_prompt=True,
            sync_secondary_prompts=True,
        )
        for base_neg, hr_neg in zip(p_sync.all_negative_prompts, p_sync.all_hr_negative_prompts):
            self.assertNotIn("__", hr_neg)
            self.assertNotIn("{", hr_neg)
            self.assertEqual(hr_neg, f"{base_neg}, low quality")

        # sync=False rolls independent negative Hires choices
        p_unsync = _MockProcessing(seed=2026, batch_size=10, n_iter=1, enable_hr=True)
        p_unsync.set_prompts(
            "portrait",
            negative_prompt="__bad__, {extra fingers|bad hands|mutated}",
            hr_prompt="portrait",
            hr_negative_prompt="__bad__, {extra fingers|bad hands|mutated}",
            hr_prompt_was_empty=True,
            hr_negative_prompt_was_empty=False,
        )
        _run_script(
            self.script,
            p_unsync,
            disable_negative_prompt=True,
            sync_secondary_prompts=False,
        )
        diff_neg = sum(
            b != h
            for b, h in zip(p_unsync.all_negative_prompts, p_unsync.all_hr_negative_prompts)
        )
        self.assertGreater(diff_neg, 3)

        # Single-image resolves hr_main_prompt and hr_main_negative_prompt
        p_one = _MockProcessing(seed=2027, batch_size=1, n_iter=1, enable_hr=True)
        p_one.set_prompts(
            "pelo {azul|negro}",
            negative_prompt="__bad__",
            hr_prompt="pelo {azul|negro}, __lighting__",
            hr_negative_prompt="__bad__, artifacts",
            hr_prompt_was_empty=False,
            hr_negative_prompt_was_empty=False,
        )
        _run_script(self.script, p_one, sync_secondary_prompts=True)
        self.assertEqual(p_one.hr_main_prompt, p_one.all_hr_prompts[0])
        self.assertEqual(p_one.hr_main_negative_prompt, p_one.all_hr_negative_prompts[0])
        self.assertNotIn("__", p_one.hr_main_prompt)
        self.assertNotIn("__", p_one.hr_main_negative_prompt)

    # ------------------------------------------------------------------
    # Case 9: ADetailer secondary pass & restore call
    # ------------------------------------------------------------------
    def test_adetailer_secondary_pass_sync_unsync_combo_and_restore(self) -> None:
        # 1) Primary pass generates batch_size=3 with Hires fix introducing __lighting__
        p_base = _MockProcessing(seed=3333, batch_size=3, n_iter=1, enable_hr=True)
        p_base.set_prompts(
            "pelo {azul|blanco|negro}, __cosas__, __personaje__",
            negative_prompt="__bad__",
            hr_prompt="pelo {azul|blanco|negro}, __lighting__",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p_base, sync_secondary_prompts=True)
        saved_writer_prompts = list(self.script._prompt_writer._positive_prompts)

        # 2) Secondary pass with sync=True for each image i in 0..2
        for i in range(3):
            p_ad = _MockProcessing(
                seed=p_base.all_seeds[i],
                all_seeds=[p_base.all_seeds[i]],
                all_subseeds=[p_base.all_subseeds[i]],
                batch_size=1,
                n_iter=1,
            )
            p_ad.prompt = "pelo {azul|blanco|negro}, __cosas__, ojos __ojos__, __lighting__, __face_detail__"
            p_ad.negative_prompt = "__bad__, plastic skin"
            p_ad._dp_secondary_pass = True
            p_ad._ad_inner = True
            p_ad._dp_parent_sync = p_base._dp_sync_prompts
            p_ad._dp_parent_pos_choices = p_base._dp_pos_choices[i]
            p_ad._dp_parent_hr_pos_choices = p_base._dp_hr_pos_choices[i]
            p_ad._dp_parent_neg_choices = p_base._dp_neg_choices[i]
            p_ad._dp_secondary_salt = f"ad:0:{i}"

            # Even with is_combinatorial=True and no_image_generation=True in UI,
            # ADetailer MUST emit exactly 1 prompt and keep seeds & prompt_writer intact!
            _run_script(
                self.script,
                p_ad,
                is_combinatorial=True,
                no_image_generation=True,
                sync_secondary_prompts=True,
            )

            self.assertEqual(len(p_ad.all_prompts), 1)
            self.assertEqual(len(p_ad.all_negative_prompts), 1)
            self.assertEqual(p_ad.prompt, p_ad.all_prompts[0])
            self.assertEqual(p_ad.negative_prompt, p_ad.all_negative_prompts[0])
            self.assertEqual(p_ad.all_seeds, [p_base.all_seeds[i]])
            self.assertEqual(p_ad.all_subseeds, [p_base.all_subseeds[i]])
            # _prompt_writer untouched!
            self.assertEqual(self.script._prompt_writer._positive_prompts, saved_writer_prompts)

            # Shared base choices match 1:1 (hair, __cosas__, nested __ojos__)
            base_hair, base_cosa, base_personaje = p_base.all_prompts[i].split(", ")
            base_ojos = base_personaje.split("con ojos ")[1]
            # HR-only fallback __lighting__ also matches 1:1!
            hr_lighting = p_base.all_hr_prompts[i].split(", ")[1]

            ad_parts = p_ad.prompt.split(", ")
            self.assertEqual(ad_parts[0], base_hair)
            self.assertEqual(ad_parts[1], base_cosa)
            self.assertEqual(ad_parts[2], f"ojos {base_ojos}")
            self.assertEqual(ad_parts[3], hr_lighting)
            # Brand-new ADetailer-only wildcard expanded cleanly!
            self.assertIn(
                ad_parts[4],
                {"freckles", "sharp lashes", "glossy lips", "soft blush", "clear skin"},
            )
            self.assertEqual(p_ad.negative_prompt, f"{p_base.all_negative_prompts[i]}, plastic skin")

        # 3) Secondary pass with sync=False: independent salted draws across tabs/masks
        #    and never colliding with base seed!
        mask_divergences = 0
        base_divergences = 0
        for s in range(7000, 7012):
            p_primary = _MockProcessing(seed=s, batch_size=1, n_iter=1)
            p_primary.set_prompts("__cara__")
            _run_script(self.script, p_primary, sync_secondary_prompts=False)

            p_m0 = _MockProcessing(seed=s, all_seeds=[s], all_subseeds=[s])
            p_m0.prompt = "__cara__"
            p_m0._dp_secondary_pass = True
            p_m0._ad_inner = True
            p_m0._dp_parent_sync = False
            p_m0._dp_parent_pos_choices = p_primary._dp_pos_choices[0]
            p_m0._dp_secondary_salt = "ad:0:0"
            _run_script(self.script, p_m0, sync_secondary_prompts=True)  # parent_sync=False overrides!

            p_m1 = _MockProcessing(seed=s, all_seeds=[s], all_subseeds=[s])
            p_m1.prompt = "__cara__"
            p_m1._dp_secondary_pass = True
            p_m1._ad_inner = True
            p_m1._dp_parent_sync = False
            p_m1._dp_parent_pos_choices = p_primary._dp_pos_choices[0]
            p_m1._dp_secondary_salt = "ad:0:1"
            _run_script(self.script, p_m1, sync_secondary_prompts=True)

            if p_m0.prompt != p_m1.prompt:
                mask_divergences += 1
            if p_m0.prompt != p_primary.all_prompts[0]:
                base_divergences += 1

        self.assertGreater(mask_divergences, 6)
        self.assertGreater(base_divergences, 6)

        # 4) _ad_restore_call=True is a clean no-op
        p_restore = _MockProcessing(seed=999, batch_size=1, n_iter=1)
        p_restore.set_prompts("{a|b|c} __cara__")
        p_restore._ad_restore_call = True
        writer_before = list(self.script._prompt_writer._positive_prompts)
        _run_script(self.script, p_restore, is_combinatorial=True)
        self.assertEqual(p_restore.all_prompts, ["{a|b|c} __cara__"])
        self.assertEqual(p_restore.prompt, "{a|b|c} __cara__")
        self.assertEqual(self.script._prompt_writer._positive_prompts, writer_before)

    # ------------------------------------------------------------------
    # Case 10: Backward compatibility (18 positional args) + UI index 18
    # ------------------------------------------------------------------
    def test_backward_compat_18_positional_args_and_ui_index(self) -> None:
        p = _MockProcessing(seed=4242, batch_size=3, n_iter=1, enable_hr=True)
        p.set_prompts(
            "pelo {azul|blanco|negro}, __cosas__",
            hr_prompt="pelo {azul|blanco|negro}, __cosas__, hr",
            hr_prompt_was_empty=False,
        )
        # Call Script.process with the legacy 18 positional arguments (omitting sync_secondary_prompts)
        self.script.process(
            p,
            True,   # 0: is_enabled
            False,  # 1: is_combinatorial
            1,      # 2: combinatorial_batches
            False,  # 3: is_magic_prompt
            False,  # 4: is_feeling_lucky
            False,  # 5: is_attention_grabber
            1.1,    # 6: min_attention
            1.5,    # 7: max_attention
            100,    # 8: magic_prompt_length
            0.7,    # 9: magic_temp_value
            False,  # 10: use_fixed_seed
            False,  # 11: unlink_seed_from_prompt
            True,   # 12: disable_negative_prompt
            False,  # 13: enable_jinja_templates
            False,  # 14: no_image_generation
            0,      # 15: max_generations
            None,   # 16: magic_model
            None,   # 17: magic_blocklist_regex
        )
        self.assertTrue(p._dp_sync_prompts)
        for base_p, hr_p in zip(p.all_prompts, p.all_hr_prompts):
            self.assertEqual(hr_p, f"{base_p}, hr")

    def test_freeze_prompt_with_custom_hr_prompt(self) -> None:
        p = _MockProcessing(seed=555, batch_size=4, n_iter=1, enable_hr=True, subseed_strength=0.4)
        p.set_prompts(
            "pelo {azul|blanco|negro}, __cosas__",
            hr_prompt="pelo {azul|blanco|negro}, __cosas__, __lighting__",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p, sync_secondary_prompts=True)

        self.assertEqual(len(p.all_prompts), 4)
        self.assertEqual(len(p.all_hr_prompts), 4)
        self.assertEqual(len(set(p.all_prompts)), 1)
        self.assertEqual(len(set(p.all_hr_prompts)), 1)
        self.assertTrue(p.all_hr_prompts[0].startswith(p.all_prompts[0] + ", "))
        self.assertNotIn("__lighting__", p.all_hr_prompts[0])

    def test_ui_appends_sync_checkbox_at_index_18(self) -> None:
        # Test Script.ui() return list order with real or mocked gradio
        from sd_dynamic_prompts import dynamic_prompting

        created_elem_ids: list[str | None] = []
        orig_checkbox = dynamic_prompting.gr.Checkbox

        def _capture_checkbox(*args, **kwargs):
            obj = MagicMock()
            obj.elem_id = kwargs.get("elem_id")
            obj.label = kwargs.get("label")
            obj.value = kwargs.get("value")
            created_elem_ids.append(obj.elem_id)
            return obj

        dynamic_prompting.gr.Checkbox = _capture_checkbox
        try:
            controls = self.script.ui(is_img2img=False)
        finally:
            dynamic_prompting.gr.Checkbox = orig_checkbox

        self.assertEqual(len(controls), 19)
        self.assertEqual(controls[0].elem_id, "sddp-dynamic-prompts-enabled")
        self.assertEqual(controls[1].elem_id, "sddp-is-combinatorial")
        self.assertEqual(controls[18].elem_id, "sddp-sync-secondary-prompts")
        self.assertTrue(controls[18].value)

    def test_no_cross_image_nested_choice_leakage(self) -> None:
        # Base chooses between __personaje__ (which resolves __ojos__) and plain "robot".
        # On images where "robot" is chosen, __ojos__ must NOT leak from a previous image.
        p = _MockProcessing(seed=101, batch_size=1, n_iter=1, enable_hr=True)
        p.set_prompts(
            "{__personaje__|robot}",
            hr_prompt="__ojos__ detail",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p, is_combinatorial=True, sync_secondary_prompts=True)
        # 3 * 6 = 18 personaje combinations + 1 robot = 19
        self.assertEqual(len(p.all_prompts), 19)
        self.assertEqual(p.all_prompts[-1], "robot")
        self.assertNotIn(("wildcard", "ojos", ()), p._dp_pos_choices[-1])
        self.assertNotIn("__ojos__", p.all_hr_prompts[-1])

    def test_combinatorial_batches_with_limit_and_custom_hr_pos_and_neg(self) -> None:
        p = _MockProcessing(seed=200, batch_size=2, n_iter=1, enable_hr=True)
        p.set_prompts(
            "{a|b|c}",
            negative_prompt="{x|y}",
            hr_prompt="{a|b|c}, hr",
            hr_negative_prompt="{x|y}, hrneg",
            hr_prompt_was_empty=False,
            hr_negative_prompt_was_empty=False,
        )
        _run_script(
            self.script,
            p,
            is_combinatorial=True,
            combinatorial_batches=2,
            max_generations=5,
            sync_secondary_prompts=True,
        )
        self.assertEqual(p.all_prompts, ["a", "a", "b", "b", "c"])
        self.assertEqual(p.all_negative_prompts, ["x", "y", "x", "y", "x"])
        self.assertEqual(p.all_hr_prompts, ["a, hr", "a, hr", "b, hr", "b, hr", "c, hr"])
        self.assertEqual(
            p.all_hr_negative_prompts,
            ["x, hrneg", "y, hrneg", "x, hrneg", "y, hrneg", "x, hrneg"],
        )

    def test_attention_grabber_preserves_clean_recorded_choices(self) -> None:
        p = _MockProcessing(seed=777, batch_size=3, n_iter=1, enable_hr=True)
        p.set_prompts(
            "pelo {azul|blanco|negro}, __cosas__",
            hr_prompt="pelo {azul|blanco|negro}, __cosas__, clean",
            hr_prompt_was_empty=False,
        )
        _run_script(
            self.script,
            p,
            is_attention_grabber=True,
            min_attention=1.1,
            max_attention=1.3,
            sync_secondary_prompts=True,
        )
        for i in range(3):
            # Recorded choices are captured before AttentionGrabber adds (word:weight)
            chosen_hair = p._dp_pos_choices[i][
                (
                    "variant",
                    1,
                    1,
                    ",",
                    (
                        (1.0, ("literal", "azul")),
                        (1.0, ("literal", "blanco")),
                        (1.0, ("literal", "negro")),
                    ),
                )
            ][0]
            chosen_cosa = p._dp_pos_choices[i][("wildcard", "cosas", ())][0]
            self.assertEqual(p.all_hr_prompts[i], f"pelo {chosen_hair}, {chosen_cosa}, clean")

    def test_jinja_custom_hr_and_adetailer(self) -> None:
        p = _MockProcessing(seed=88, batch_size=2, n_iter=1, enable_hr=True)
        p.sd_model = MagicMock()
        p.width = 768
        p.height = 512
        p.steps = 20
        p.cfg_scale = 7
        p.sampler_name = "Euler"
        p.set_prompts(
            "{{ 1 + 2 }} cats",
            hr_prompt="{{ 2 + 3 }} cats at {{ image.width }}",
            hr_prompt_was_empty=False,
        )
        _run_script(self.script, p, enable_jinja_templates=True)
        self.assertEqual(p.all_prompts, ["3 cats", "3 cats"])
        self.assertEqual(p.all_hr_prompts, ["5 cats at 768", "5 cats at 768"])

        p_ad = _MockProcessing(seed=88, all_seeds=[88], all_subseeds=[88])
        p_ad.width = 512
        p_ad.height = 512
        p_ad.prompt = "{{ 10 + 5 }} detail"
        p_ad.negative_prompt = ""
        p_ad._dp_secondary_pass = True
        p_ad._ad_inner = True
        _run_script(self.script, p_ad, enable_jinja_templates=True)
        self.assertEqual(p_ad.all_prompts, ["15 detail"])
        self.assertEqual(p_ad.prompt, "15 detail")
        self.assertEqual(p_ad.all_negative_prompts, [""])

    def test_invalid_hr_positive_falls_back_cleanly(self) -> None:
        for invalid_hr in ("{unclosed, __cosas__", "${undefined_var}"):
            p = _MockProcessing(seed=601, batch_size=1, n_iter=1, enable_hr=True)
            p.set_prompts(
                "pelo {azul|blanco|negro}, __cosas__",
                negative_prompt="__bad__",
                hr_prompt=invalid_hr,
                hr_negative_prompt="__bad__, artifacts",
                hr_prompt_was_empty=False,
                hr_negative_prompt_was_empty=False,
            )
            _run_script(self.script, p, sync_secondary_prompts=True)

            self.assertEqual(p.all_hr_prompts, [invalid_hr])
            self.assertEqual(p.hr_main_prompt, invalid_hr)
            self.assertEqual(p._dp_hr_pos_choices, [{}])

            # Base positive resolution, main_prompt, and _dp_pos_choices remain intact
            self.assertNotIn("{", p.all_prompts[0])
            self.assertNotIn("__", p.all_prompts[0])
            self.assertEqual(p.main_prompt, p.all_prompts[0])
            self.assertTrue(p._dp_pos_choices[0])

            # Valid hr_negative_prompt still expands normally
            self.assertNotIn("__", p.all_hr_negative_prompts[0])
            self.assertTrue(p.all_hr_negative_prompts[0].endswith(", artifacts"))
            self.assertEqual(p.hr_main_negative_prompt, p.all_hr_negative_prompts[0])

    def test_invalid_hr_negative_falls_back_cleanly(self) -> None:
        p = _MockProcessing(seed=602, batch_size=1, n_iter=1, enable_hr=True)
        p.set_prompts(
            "pelo {azul|blanco|negro}, portrait",
            negative_prompt="__bad__",
            hr_prompt="pelo {azul|blanco|negro}, __lighting__",
            hr_negative_prompt="lowres, {bad",
            hr_prompt_was_empty=False,
            hr_negative_prompt_was_empty=False,
        )
        _run_script(self.script, p, sync_secondary_prompts=True)

        self.assertEqual(p.all_hr_negative_prompts, ["lowres, {bad"])
        self.assertEqual(p.hr_main_negative_prompt, "lowres, {bad")
        self.assertEqual(p._dp_hr_neg_choices, [{}])

        # Valid positive hr_prompt still expands and syncs normally
        base_hair = p.all_prompts[0].split(", ")[0]
        self.assertTrue(p.all_hr_prompts[0].startswith(f"{base_hair}, "))
        self.assertNotIn("__", p.all_hr_prompts[0])
        self.assertEqual(p.hr_main_prompt, p.all_hr_prompts[0])
        self.assertTrue(p._dp_hr_pos_choices[0])

    def test_adetailer_secondary_pass_invalid_syntax_falls_back_independently(self) -> None:
        # Invalid positive ({unclosed and ${undefined}) does not clobber valid negative
        for invalid_pos in ("{unclosed, __cosas__", "${undefined_var}"):
            p_ad = _MockProcessing(seed=701, all_seeds=[701], all_subseeds=[701])
            p_ad.prompt = invalid_pos
            p_ad.negative_prompt = "__bad__, plastic skin"
            p_ad._dp_secondary_pass = True
            p_ad._ad_inner = True
            _run_script(self.script, p_ad, sync_secondary_prompts=True)

            self.assertEqual(p_ad.all_prompts, [invalid_pos])
            self.assertEqual(p_ad.prompt, invalid_pos)
            self.assertEqual(p_ad.main_prompt, invalid_pos)
            self.assertNotIn("__", p_ad.negative_prompt)
            self.assertTrue(p_ad.negative_prompt.endswith(", plastic skin"))

        # Valid positive still expands when negative has invalid syntax
        p_ad_neg = _MockProcessing(seed=702, all_seeds=[702], all_subseeds=[702])
        p_ad_neg.prompt = "__face_detail__"
        p_ad_neg.negative_prompt = "${undefined_neg}"
        p_ad_neg._dp_secondary_pass = True
        p_ad_neg._ad_inner = True
        _run_script(self.script, p_ad_neg, sync_secondary_prompts=True)

        self.assertIn(
            p_ad_neg.prompt,
            {"freckles", "sharp lashes", "glossy lips", "soft blush", "clear skin"},
        )
        self.assertEqual(p_ad_neg.all_negative_prompts, ["${undefined_neg}"])
        self.assertEqual(p_ad_neg.negative_prompt, "${undefined_neg}")
        self.assertEqual(p_ad_neg.main_negative_prompt, "${undefined_neg}")

    def test_api_list_prompt_starting_with_empty_string(self) -> None:
        from sd_dynamic_prompts.dynamic_prompting import _get_effective_prompt

        self.assertEqual(_get_effective_prompt(["", "a {b|c}"], ["", "a {b|c}"]), "")
        self.assertEqual(_get_effective_prompt(None, ["", "a {b|c}"]), "")
        self.assertEqual(_get_effective_prompt(None, []), "")

        p = _MockProcessing(seed=801, batch_size=2, n_iter=1)
        p.prompt = ["", "a {b|c}"]
        p.all_prompts = ["", "a {b|c}"]
        p.negative_prompt = ["", "neg"]
        p.all_negative_prompts = ["", "neg"]
        _run_script(self.script, p)

        self.assertEqual(p.all_prompts, [""])
        self.assertEqual(p.prompt, "")
        self.assertEqual(p.main_prompt, "")
        self.assertEqual(p.all_negative_prompts, ["", ""])

        # Also cover when all_prompts is None/empty and p.prompt is a list
        p2 = _MockProcessing(seed=802, batch_size=2, n_iter=1)
        p2.prompt = ["", "a {b|c}"]
        p2.all_prompts = None
        p2.negative_prompt = ["", "neg"]
        p2.all_negative_prompts = None
        _run_script(self.script, p2)

        self.assertEqual(p2.all_prompts, [""])
        self.assertEqual(p2.prompt, "")

    def test_legacy_ad_inner_without_secondary_flag_uses_main_path(self) -> None:
        # Third-party or older ADetailer sets `_ad_inner=True` without `_dp_secondary_pass`
        # or parent choice handoff; it must keep the legacy main-pass seed behavior so
        # prompts repeating the base syntax continue to align by image seed.
        tpl = "pelo {azul|blanco|negro}, __cosas__"
        for seed in (1234, 1235, 1236, 1237):
            p_base = _MockProcessing(seed=seed, batch_size=1, n_iter=1)
            p_base.set_prompts(tpl)
            _run_script(self.script, p_base, sync_secondary_prompts=True)

            p_legacy_ad = _MockProcessing(seed=seed, batch_size=1, n_iter=1)
            p_legacy_ad.set_prompts(f"face closeup, {tpl}")
            p_legacy_ad._ad_inner = True
            _run_script(self.script, p_legacy_ad, sync_secondary_prompts=True)

            self.assertEqual(
                p_legacy_ad.all_prompts[0],
                f"face closeup, {p_base.all_prompts[0]}",
            )

    def test_plain_custom_hr_prompt_preserves_whitespace_when_ignore_whitespace_enabled(self) -> None:
        from modules.shared import opts

        plain_hr = "highres,\n  detailed  face, \\(artist\\), (sharp:1.2)"
        plain_hr_neg = "blurry,\n   lowres"
        p = _MockProcessing(seed=901, batch_size=2, n_iter=1, enable_hr=True)
        p.set_prompts(
            "pelo {azul|blanco|negro}, __cosas__",
            negative_prompt="__bad__",
            hr_prompt=plain_hr,
            hr_negative_prompt=plain_hr_neg,
            hr_prompt_was_empty=False,
            hr_negative_prompt_was_empty=False,
        )
        orig_ignore = opts.dp_ignore_whitespace
        opts.dp_ignore_whitespace = True
        try:
            _run_script(self.script, p, sync_secondary_prompts=True)
        finally:
            opts.dp_ignore_whitespace = orig_ignore

        self.assertEqual(p.all_hr_prompts, [plain_hr, plain_hr])
        self.assertEqual(p.all_hr_negative_prompts, [plain_hr_neg, plain_hr_neg])

    def test_identical_plain_hr_prompt_inherits_processed_base_prompt(self) -> None:
        from modules.shared import opts

        # When Hires prompt equals base prompt and has no DP syntax, even with
        # _hr_prompt_was_empty=False (explicitly typed identical prompt), Hires
        # must inherit the parsed/normalized base prompt rather than raw text.
        for ignore_ws, base_prompt, base_neg in (
            (False, "1girl,\tblue eyes, \\_tag\\_", "lowres,\t\\_bad\\_"),
            (True, "1girl,\n  blue   eyes, portrait", "blurry,\n   lowres"),
        ):
            p = _MockProcessing(seed=915, batch_size=2, n_iter=1, enable_hr=True)
            p.set_prompts(
                base_prompt,
                negative_prompt=base_neg,
                hr_prompt=base_prompt,
                hr_negative_prompt=base_neg,
                hr_prompt_was_empty=False,
                hr_negative_prompt_was_empty=False,
            )
            orig_ignore = opts.dp_ignore_whitespace
            opts.dp_ignore_whitespace = ignore_ws
            try:
                _run_script(self.script, p, sync_secondary_prompts=True)
            finally:
                opts.dp_ignore_whitespace = orig_ignore

            self.assertEqual(p.all_hr_prompts, p.all_prompts)
            self.assertEqual(p.all_hr_negative_prompts, p.all_negative_prompts)


if __name__ == "__main__":
    unittest.main()
