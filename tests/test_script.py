from unittest.mock import MagicMock

import pytest


def run_script(p, **overrides):
    from scripts.dynamic_prompting import Script

    options = dict(
        p=p,
        is_enabled=True,
        is_combinatorial=True,
        combinatorial_batches=1,
        is_magic_prompt=False,
        is_feeling_lucky=False,
        is_attention_grabber=False,
        min_attention=0,
        max_attention=1,
        magic_prompt_length=0,
        magic_temp_value=1,
        use_fixed_seed=False,
        unlink_seed_from_prompt=False,
        disable_negative_prompt=False,
        enable_jinja_templates=False,
        no_image_generation=False,
        max_generations=0,
        magic_model="magic",
        magic_blocklist_regex=None,
    )
    options.update(overrides)
    Script().process(**options)


@pytest.mark.parametrize("enable_hr", [True, False], ids=["yes_hr", "no_hr"])
@pytest.mark.parametrize("is_combinatorial", [True, False], ids=["yes_comb", "no_comb"])
def test_script(
    monkeypatch,
    monkeypatch_webui,
    processing,
    enable_hr,
    is_combinatorial,
):
    if not is_combinatorial:
        processing.batch_size = 3
    processing.set_prompt_for_test("{red|green|blue} ball")
    processing.set_negative_prompt_for_test("ugly")
    processing.main_prompt = "{red|green|blue} ball # comment"
    processing.main_negative_prompt = "ugly # comment"
    processing.hr_main_prompt = "{red|green|blue} ball # comment"
    processing.hr_main_negative_prompt = "ugly # comment"
    processing.enable_hr = enable_hr
    run_script(processing, is_combinatorial=is_combinatorial)
    assert isinstance(processing.all_prompts, list)
    assert isinstance(processing.all_negative_prompts, list)
    assert isinstance(processing.all_hr_prompts, list)
    assert isinstance(processing.all_hr_negative_prompts, list)
    assert processing.main_prompt == "{red|green|blue} ball"
    assert processing.main_negative_prompt == "ugly"
    if enable_hr:
        assert processing.hr_main_prompt == "{red|green|blue} ball"
        assert processing.hr_main_negative_prompt == "ugly"

    if is_combinatorial:
        assert processing.all_prompts == ["red ball", "green ball", "blue ball"]
        assert processing.all_negative_prompts == ["ugly"] * 3

        if enable_hr:
            assert processing.all_hr_prompts == processing.all_prompts
            assert processing.all_hr_negative_prompts == processing.all_negative_prompts
    else:
        assert len(processing.all_prompts) == 3  # can't assert on the contents


@pytest.mark.parametrize("enable_hr", [True, False], ids=["yes_hr", "no_hr"])
def test_single_image_resolves_main_prompt(
    monkeypatch_webui,
    processing,
    enable_hr,
):
    processing.batch_size = 1
    processing.n_iter = 1
    processing.enable_hr = enable_hr
    processing.set_prompt_for_test("{red|green|blue} ball")
    processing.set_negative_prompt_for_test("{bad|ugly}")
    run_script(processing, is_combinatorial=False)

    assert len(processing.all_prompts) == 1
    assert len(processing.all_negative_prompts) == 1
    assert processing.main_prompt == processing.all_prompts[0]
    assert "{" not in processing.main_prompt
    assert processing.main_negative_prompt == processing.all_negative_prompts[0]
    assert "{" not in processing.main_negative_prompt

    if enable_hr:
        assert len(processing.all_hr_prompts) == 1
        assert len(processing.all_hr_negative_prompts) == 1
        assert processing.hr_main_prompt == processing.all_hr_prompts[0]
        assert "{" not in processing.hr_main_prompt
        assert processing.hr_main_negative_prompt == processing.all_hr_negative_prompts[0]
        assert "{" not in processing.hr_main_negative_prompt


@pytest.mark.parametrize(
    ("negative", "batches", "limit", "fixed", "unlink"),
    [
        ("bad", 2, 0, True, False),
        ("bad", 3, 0, True, False),
        ("", 3, 0, False, False),
        ("{bad|ugly}", 2, 0, True, False),
        ("{bad|ugly}", 3, 5, True, True),
        ("bad", 3, 1, True, False),
        ("bad", 3, 8, False, False),
    ],
)
def test_combinatorial_batches(
    monkeypatch_webui, processing, negative, batches, limit, fixed, unlink,
):
    p = processing
    p.n_iter = 7
    p.batch_size = 3
    p.enable_hr = True
    p.set_prompt_for_test("{red|blue}")
    p.set_negative_prompt_for_test(negative)
    run_script(
        p,
        combinatorial_batches=batches,
        use_fixed_seed=fixed,
        unlink_seed_from_prompt=unlink,
        max_generations=limit,
    )
    negatives = ["bad", "ugly"] if negative == "{bad|ugly}" else [negative]
    batch = [(color, neg) for color in ("red", "blue") for neg in negatives]
    pairs = (batch * batches)[:limit or None]
    count = len(pairs)
    assert p.all_prompts == p.all_hr_prompts == [pair[0] for pair in pairs]
    assert p.all_negative_prompts == p.all_hr_negative_prompts == [pair[1] for pair in pairs]
    assert p.all_seeds == [p.seed + (i // len(batch) if fixed else i) for i in range(count)]
    assert p.all_subseeds == [p.subseed + (0 if fixed else i) for i in range(count)]
    assert p.batch_size == 3
    assert p.n_iter == (count + 2) // 3
    if count == 1:
        assert p.main_prompt == p.all_prompts[0]
        assert p.main_negative_prompt == p.all_negative_prompts[0]
        assert p.hr_main_prompt == p.all_hr_prompts[0]
        assert p.hr_main_negative_prompt == p.all_hr_negative_prompts[0]
    else:
        assert p.main_prompt == "{red|blue}"
        assert p.main_negative_prompt == negative
        assert p.hr_main_prompt == "{red|blue}"
        assert p.hr_main_negative_prompt == negative


def test_combinatorial_variation(monkeypatch_webui, processing):
    p = processing
    p.subseed_strength = 0.5
    seed, subseed = p.all_seeds[0], p.all_subseeds[0]
    p.set_prompt_for_test("{red|blue}")
    run_script(p, combinatorial_batches=3, max_generations=2)
    assert p.all_prompts == ["red", "red"]
    assert p.all_negative_prompts == ["ugly", "ugly"]
    assert p.all_seeds == [seed, seed]
    assert p.all_subseeds == [subseed, subseed + 1]


@pytest.mark.parametrize(("combinatorial", "limit"), [(False, 0), (True, 0), (True, 2)])
def test_jinja_uses_webui_batches(monkeypatch_webui, processing, combinatorial, limit):
    p = processing
    p.n_iter = 2
    p.batch_size = 3
    p.sd_model = MagicMock()
    p.width = p.height = 512
    p.steps = 20
    p.cfg_scale = 7
    p.sampler_name = "Euler"
    p.set_prompt_for_test("{{ 1 + 2 }} cats")
    run_script(
        p,
        is_combinatorial=combinatorial,
        max_generations=limit,
        use_fixed_seed=True,
        enable_jinja_templates=True,
        combinatorial_batches=4,
    )
    assert p.all_seeds == [p.seed] * 6
    assert p.all_prompts == ["3 cats"] * 6
    assert p.all_negative_prompts == ["ugly"] * 6
    assert p.n_iter == 2
    assert p.batch_size == 3


@pytest.mark.parametrize(("batches", "limit", "expected"), [(1, 4, 4), (3, 0, 3), (3, 5, 5)])
def test_variations_freeze_once(monkeypatch_webui, processing, batches, limit, expected):
    from unittest.mock import patch

    from dynamicprompts.generators import CombinatorialPromptGenerator

    p = processing
    p.subseed_strength = 0.5
    p.set_prompt_for_test("{~red|blue}")
    p.set_negative_prompt_for_test("{~ugly|bad}")
    original = CombinatorialPromptGenerator.generate
    with patch.object(CombinatorialPromptGenerator, "generate", autospec=True, side_effect=original) as generate:
        run_script(p, combinatorial_batches=batches, max_generations=limit)
    assert generate.call_count == 2
    assert p.all_prompts == [p.all_prompts[0]] * expected
    assert p.all_negative_prompts == [p.all_negative_prompts[0]] * expected
    assert len(p.all_seeds) == len(p.all_subseeds) == expected
