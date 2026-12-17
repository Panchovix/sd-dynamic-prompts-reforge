from __future__ import annotations

import dataclasses
import hashlib
import logging
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from itertools import islice, product
from typing import Any

from dynamicprompts.commands import (
    Command,
    LiteralCommand,
    SamplingMethod,
    SequenceCommand,
    VariantCommand,
    WildcardCommand,
    WrapCommand,
)
from dynamicprompts.commands.variable_commands import (
    VariableAccessCommand,
    VariableAssignmentCommand,
)
from dynamicprompts.generators import (
    JinjaGenerator,
    PromptGenerator,
    RandomPromptGenerator,
)
from dynamicprompts.parser.config import ParserConfig, default_parser_config
from dynamicprompts.samplers.base import Sampler
from dynamicprompts.samplers.combinatorial import CombinatorialSampler
from dynamicprompts.sampling_context import SamplingContext
from dynamicprompts.sampling_result import SamplingResult
from dynamicprompts.types import ResultGen
from dynamicprompts.wildcards import WildcardManager

from sd_dynamic_prompts.helpers import repeat_iterable_to_length

logger = logging.getLogger(__name__)

CommandKey = tuple[Any, ...]
ChoiceMap = dict[CommandKey, list[str]]


def canonical_command_key(command: Command | Any) -> CommandKey:
    """Return a deterministic, hashable key for a dynamicprompts Command AST node."""
    if isinstance(command, WildcardCommand):
        if isinstance(command.wildcard, LiteralCommand):
            wc_name: Any = command.wildcard.literal
        elif isinstance(command.wildcard, Command):
            wc_name = canonical_command_key(command.wildcard)
        else:
            wc_name = str(command.wildcard)
        vars_key = tuple(
            sorted(
                (str(k), canonical_command_key(v))
                for k, v in (command.variables or {}).items()
            ),
        )
        return ("wildcard", wc_name, vars_key)

    if isinstance(command, VariantCommand):
        return (
            "variant",
            command.min_bound,
            command.max_bound,
            command.separator,
            tuple(
                (opt.weight, canonical_command_key(opt.value))
                for opt in command.variants
            ),
        )

    if isinstance(command, SequenceCommand):
        return (
            "sequence",
            command.separator,
            tuple(canonical_command_key(tok) for tok in command.tokens),
        )

    if isinstance(command, LiteralCommand):
        return ("literal", command.literal)

    if isinstance(command, VariableAccessCommand):
        default_key = (
            canonical_command_key(command.default)
            if command.default is not None
            else None
        )
        return ("var_access", command.name, default_key)

    if isinstance(command, VariableAssignmentCommand):
        return (
            "var_assign",
            command.name,
            command.immediate,
            command.overwrite,
            canonical_command_key(command.value),
        )

    if isinstance(command, WrapCommand):
        return (
            "wrap",
            canonical_command_key(command.wrapper),
            canonical_command_key(command.inner),
        )

    return ("other", type(command).__name__, repr(command))


def derive_secondary_seed(base_seed: int | None, salt: str) -> int:
    """Derive a deterministic 63-bit positive seed isolated from ``base_seed``."""
    seed_int = 0 if base_seed is None else int(base_seed)
    digest = hashlib.sha256(f"{seed_int}:{salt}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def merge_choice_maps(
    primary: ChoiceMap | None,
    fallback: ChoiceMap | None,
) -> ChoiceMap | None:
    """Merge ``fallback`` into ``primary``, keeping ``primary`` values on key conflicts."""
    if not primary and not fallback:
        return None
    merged: ChoiceMap = {}
    if fallback:
        for key, values in fallback.items():
            merged[key] = list(values)
    if primary:
        for key, values in primary.items():
            merged[key] = list(values)
    return merged


def _copy_choice_map(choices: ChoiceMap) -> ChoiceMap:
    return {key: list(values) for key, values in choices.items()}


class ChoiceTracker:
    """
    Parent-scoped live frame table that tracks resolved choices for VariantCommand
    and WildcardCommand across Random, Combinatorial, and Cyclical samplers.
    """

    def __init__(self) -> None:
        self._next_id: int = 0
        self._stack: list[int] = []
        self._live: dict[int, tuple[CommandKey, str]] = {}
        self._parent: dict[int, int | None] = {}
        self._step_seq: dict[int, int] = {}
        self._born_at_parent_step: dict[int, int] = {}
        self._closed: set[int] = set()
        self._isolated_stack: list[list[tuple[CommandKey, str]]] = []
        self.history: list[ChoiceMap] = []
        self._in_top_level: bool = False

    def reset_live(self) -> None:
        self._stack.clear()
        self._live.clear()
        self._parent.clear()
        self._step_seq.clear()
        self._born_at_parent_step.clear()
        self._closed.clear()

    def allocate(self, parent_id: int | None = None, *, use_stack_parent: bool = True) -> tuple[int, int | None]:
        self._next_id += 1
        call_id = self._next_id
        if use_stack_parent:
            parent_id = self._stack[-1] if self._stack else None
        self._parent[call_id] = parent_id
        self._step_seq[call_id] = 0
        if parent_id is not None:
            self._born_at_parent_step[call_id] = self._step_seq.get(parent_id, 0)
        return call_id, parent_id

    @contextmanager
    def capture_isolated(self) -> Iterator[list[tuple[CommandKey, str]]]:
        """Temporarily capture choices into a standalone buffer without mutating live frames."""
        buf: list[tuple[CommandKey, str]] = []
        self._isolated_stack.append(buf)
        try:
            yield buf
        finally:
            self._isolated_stack.pop()

    def _descendants(self, ancestor_id: int) -> list[int]:
        result: list[int] = []
        for cid in list(self._parent.keys()):
            cur = self._parent.get(cid)
            while cur is not None:
                if cur == ancestor_id:
                    result.append(cid)
                    break
                cur = self._parent.get(cur)
        return result

    def clear_descendants(self, call_id: int, *, closed_only: bool = False) -> None:
        for cid in self._descendants(call_id):
            if closed_only and cid not in self._closed:
                continue
            self._live.pop(cid, None)
            self._parent.pop(cid, None)
            self._step_seq.pop(cid, None)
            self._born_at_parent_step.pop(cid, None)
            self._closed.discard(cid)

    def remove_subtree(self, call_id: int) -> None:
        self.clear_descendants(call_id, closed_only=False)
        self._live.pop(call_id, None)
        self._parent.pop(call_id, None)
        self._step_seq.pop(call_id, None)
        self._born_at_parent_step.pop(call_id, None)
        self._closed.discard(call_id)

    def begin_step(
        self,
        call_id: int,
        *,
        clear_open_descendants: bool,
        parent_id: int | None = None,
    ) -> None:
        if call_id not in self._parent:
            self._parent[call_id] = parent_id
        self._step_seq[call_id] = self._step_seq.get(call_id, 0) + 1
        self.clear_descendants(call_id, closed_only=not clear_open_descendants)
        self._stack.append(call_id)

    def end_step(self, call_id: int) -> None:
        if self._stack and self._stack[-1] == call_id:
            self._stack.pop()
        elif call_id in self._stack:
            self._stack.remove(call_id)

    def record(self, call_id: int, key: CommandKey, text: str) -> None:
        if self._isolated_stack:
            self._isolated_stack[-1].append((key, text))
            return
        self._live[call_id] = (key, text)

    def set_slot_entries(
        self,
        slot_id: int,
        entries: list[tuple[CommandKey, str]],
    ) -> None:
        """Replace recorded entries attached under a synthetic sequence slot."""
        self.clear_descendants(slot_id, closed_only=False)
        for key, text in entries:
            child_id, _ = self.allocate(parent_id=slot_id, use_stack_parent=False)
            self._live[child_id] = (key, text)

    def finish(self, call_id: int, parent_id: int | None) -> None:
        if self._isolated_stack:
            self.remove_subtree(call_id)
            return
        if parent_id is None:
            self.remove_subtree(call_id)
            return
        born_step = self._born_at_parent_step.get(call_id)
        current_parent_step = self._step_seq.get(parent_id)
        if (
            born_step is not None
            and current_parent_step is not None
            and born_step == current_parent_step
        ):
            self._closed.add(call_id)
        else:
            self.remove_subtree(call_id)

    def _sort_key(self, call_id: int) -> tuple[int, ...]:
        path: list[int] = []
        cur: int | None = call_id
        while cur is not None:
            path.append(cur)
            cur = self._parent.get(cur)
        path.reverse()
        return tuple(path)

    def snapshot(self) -> ChoiceMap:
        """Return ``dict[CommandKey, list[str]]`` in deterministic left-to-right tree order."""
        result: ChoiceMap = {}
        for cid in sorted(self._live, key=self._sort_key):
            key, text = self._live[cid]
            result.setdefault(key, []).append(text)
        return result


class _RecordingNonComboCollection:
    """
    Mirrors dynamicprompts' CommandCollection for non-combinatorial commands inside a
    CombinatorialSampler SequenceCommand, while buffering each lookahead draw's choices
    in isolation so they are emitted only on the prompt that actually consumes them.
    """

    def __init__(
        self,
        commands: Iterable[Command],
        context: SamplingContext,
        tracker: ChoiceTracker,
    ) -> None:
        self._commands = list(commands)
        self._tracker = tracker
        self._generators: list[ResultGen] = []
        self._entries: list[tuple[SamplingResult | None, list[tuple[CommandKey, str]]]] = []
        for cmd in self._commands:
            with tracker.capture_isolated() as captured:
                gen = context.generator_from_command(cmd)
                try:
                    val: SamplingResult | None = next(gen)
                except StopIteration:
                    val = None
            self._generators.append(gen)
            self._entries.append((val, captured))

    def get_value(
        self,
        command: Command,
    ) -> tuple[SamplingResult | None, list[tuple[CommandKey, str]]]:
        try:
            index = self._commands.index(command)
        except ValueError:
            raise ValueError(f"Command {command} not in collection") from None

        generator = self._generators[index]
        value, captured = self._entries[index]

        with self._tracker.capture_isolated() as next_captured:
            try:
                next_value: SamplingResult | None = next(generator)
            except StopIteration:
                next_value = None
        self._entries[index] = (next_value, next_captured)
        return value, captured


def _is_combinatorial_sampler(sampler: Sampler) -> bool:
    cur: Any = sampler
    while cur is not None:
        if isinstance(cur, CombinatorialSampler):
            return True
        cur = getattr(cur, "_inner", None)
    return False


class RecordingSampler(Sampler):
    """Wraps a dynamicprompts Sampler to record VariantCommand and WildcardCommand choices."""

    def __init__(self, inner: Sampler, tracker: ChoiceTracker) -> None:
        self._inner = inner
        self._tracker = tracker
        self._is_combinatorial = _is_combinatorial_sampler(inner)

    def generator_from_command(
        self,
        command: Command,
        context: SamplingContext,
    ) -> ResultGen:
        if self._is_combinatorial and isinstance(command, SequenceCommand):
            return self._get_combinatorial_sequence(command, context)

        if not isinstance(command, (VariantCommand, WildcardCommand)):
            return self._inner.generator_from_command(command, context)

        key = canonical_command_key(command)
        tracker = self._tracker
        clear_open = not self._is_combinatorial
        call_id, parent_id = tracker.allocate()
        inner_gen = self._inner.generator_from_command(command, context)

        def _wrapped() -> ResultGen:
            try:
                while True:
                    tracker.begin_step(
                        call_id,
                        clear_open_descendants=clear_open,
                        parent_id=parent_id,
                    )
                    try:
                        res = next(inner_gen)
                    except StopIteration:
                        return
                    finally:
                        tracker.end_step(call_id)
                    tracker.record(call_id, key, res.text)
                    yield res
            finally:
                tracker.finish(call_id, parent_id)

        return _wrapped()

    def _get_combinatorial_sequence(
        self,
        command: SequenceCommand,
        context: SamplingContext,
    ) -> ResultGen:
        """
        Combinatorial sequence evaluation without upstream CommandCollection's unused
        pre-instantiation of combinatorial tokens and with step-aligned choice recording
        for embedded non-finite commands (e.g. ``{~a|b}``).
        """
        tracker = self._tracker
        tokens, context = context.process_variable_assignments(command.tokens)
        non_combo_commands = [
            c
            for c in tokens
            if context.get_effective_sampling_method(c).is_nonfinite()
        ]
        non_combo_collection = (
            _RecordingNonComboCollection(non_combo_commands, context, tracker)
            if non_combo_commands
            else None
        )

        # Allocate one synthetic slot per token in left-to-right order so recorded choices
        # sort in exact template order even when combinatorial and random tokens mix.
        parent_id = tracker._stack[-1] if tracker._stack else None
        slot_ids = [
            tracker.allocate(parent_id=parent_id, use_stack_parent=False)[0]
            for _ in tokens
        ]

        sentinel = LiteralCommand("", sampling_method=SamplingMethod.COMBINATORIAL)

        def get_sequence(
            index: int,
        ) -> Iterable[tuple[list[SamplingResult], list[tuple[int, list[tuple[CommandKey, str]]]]]]:
            if index >= len(tokens):
                yield [], []
                return

            first_command = tokens[index]
            slot_id = slot_ids[index]
            if context.get_effective_sampling_method(first_command).is_nonfinite():
                assert non_combo_collection is not None
                for rest_vals, rest_entries in get_sequence(index + 1):
                    val, captured = non_combo_collection.get_value(first_command)
                    entries = [(slot_id, captured), *rest_entries]
                    if val is not None:
                        yield [val, *rest_vals], entries
                    else:
                        yield rest_vals, entries
            else:
                tracker.begin_step(slot_id, clear_open_descendants=False)
                try:
                    gen = context.generator_from_command(first_command)
                finally:
                    tracker.end_step(slot_id)

                while True:
                    tracker.begin_step(slot_id, clear_open_descendants=False)
                    try:
                        first_val = next(gen)
                    except StopIteration:
                        break
                    finally:
                        tracker.end_step(slot_id)
                    for rest_vals, rest_entries in get_sequence(index + 1):
                        yield [first_val, *rest_vals], rest_entries

        try:
            for result_arr, non_combo_entries in get_sequence(0):
                for slot_id, captured in non_combo_entries:
                    tracker.set_slot_entries(slot_id, captured)
                padded = [
                    SamplingResult(text=sentinel.literal),
                    *result_arr,
                    SamplingResult(text=sentinel.literal),
                ]
                yield SamplingResult.joined(padded, separator=command.separator)
        finally:
            for slot_id in slot_ids:
                tracker.remove_subtree(slot_id)


class ReplayingSampler(Sampler):
    """
    Wraps a dynamicprompts Sampler to replay previously recorded choices for shared
    WildcardCommand / VariantCommand canonical keys while delegating novel commands
    to the inner sampler.
    """

    def __init__(
        self,
        inner: Sampler,
        recorded_choices: ChoiceMap,
        seen_counts: Counter[CommandKey] | None = None,
    ) -> None:
        self._inner = inner
        self._recorded_choices = recorded_choices
        self._seen_counts: Counter[CommandKey] = (
            seen_counts if seen_counts is not None else Counter()
        )

    def generator_from_command(
        self,
        command: Command,
        context: SamplingContext,
    ) -> ResultGen:
        if isinstance(command, (VariantCommand, WildcardCommand)):
            key = canonical_command_key(command)
            recorded = self._recorded_choices.get(key)
            if recorded:
                is_nonfinite = context.get_effective_sampling_method(command).is_nonfinite()
                seen_counts = self._seen_counts

                def _replay() -> ResultGen:
                    while True:
                        idx = seen_counts[key]
                        seen_counts[key] += 1
                        text = recorded[min(idx, len(recorded) - 1)]
                        yield SamplingResult(text=text)
                        if not is_nonfinite:
                            return

                return _replay()

        return self._inner.generator_from_command(command, context)


@dataclasses.dataclass(frozen=True)
class RecordingSamplingContext(SamplingContext):
    """SamplingContext subclass that snapshots ``tracker`` on each top-level prompt."""

    tracker: ChoiceTracker | None = None

    def sample_prompts(
        self,
        prompt: str | Command,
        num_prompts: int | None = None,
    ) -> Iterable[SamplingResult]:
        tracker = self.tracker
        if tracker is None or tracker._in_top_level:
            return super().sample_prompts(prompt, num_prompts)

        if not prompt:
            return []

        def _tracked() -> Iterator[SamplingResult]:
            tracker._in_top_level = True
            tracker.reset_live()
            try:
                for res in super(RecordingSamplingContext, self).sample_prompts(
                    prompt,
                    num_prompts,
                ):
                    tracker.history.append(tracker.snapshot())
                    yield res
            finally:
                tracker._in_top_level = False
                tracker.reset_live()

        return _tracked()


def wrap_context_for_recording(
    context: SamplingContext,
    tracker: ChoiceTracker | None = None,
) -> tuple[RecordingSamplingContext, ChoiceTracker]:
    """Build a RecordingSamplingContext wrapping all samplers of ``context``."""
    active_tracker = tracker if tracker is not None else ChoiceTracker()
    wrapped_samplers = {
        method: RecordingSampler(sampler, active_tracker)
        for method, sampler in context.samplers.items()
    }
    rec_ctx = RecordingSamplingContext(
        default_sampling_method=context.default_sampling_method,
        wildcard_manager=context.wildcard_manager,
        samplers=wrapped_samplers,
        ignore_whitespace=context.ignore_whitespace,
        parser_config=context.parser_config,
        rand=context.rand,
        variables=dict(context.variables),
        unknown_variable_value=context.unknown_variable_value,
        _variables_being_sampled=set(context._variables_being_sampled),
        tracker=active_tracker,
    )
    return rec_ctx, active_tracker


def wrap_context_for_replaying(
    context: SamplingContext,
    recorded_choices: ChoiceMap,
    *,
    seen_counts: Counter[CommandKey] | None = None,
) -> SamplingContext:
    """Return a SamplingContext whose samplers replay ``recorded_choices``."""
    shared_counts = seen_counts if seen_counts is not None else Counter()
    wrapped_samplers = {
        method: ReplayingSampler(sampler, recorded_choices, shared_counts)
        for method, sampler in context.samplers.items()
    }
    return dataclasses.replace(context, samplers=wrapped_samplers)


def _find_context_generator(generator: Any) -> Any | None:
    """Walk PromptGenerator wrappers to locate the underlying SamplingContext owner."""
    seen: set[int] = set()
    cur = generator
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        ctx = getattr(cur, "_context", None)
        if isinstance(ctx, SamplingContext):
            return cur
        # MagicPromptGenerator stores the inner PromptGenerator in _prompt_generator
        # (and the transformers Pipeline in _generator).
        inner = getattr(cur, "_prompt_generator", None)
        if isinstance(inner, PromptGenerator):
            cur = inner
            continue
        inner = getattr(cur, "_generator", None)
        if isinstance(inner, PromptGenerator):
            cur = inner
            continue
        break
    return None


def generate_with_choices(
    generator: PromptGenerator,
    template: str | None,
    num_prompts: int | None,
    *,
    seeds: list[int] | None = None,
) -> tuple[list[str], list[ChoiceMap]]:
    """
    Invoke ``generator.generate(...)`` while capturing a per-prompt ChoiceMap list aligned
    1:1 with the generated prompts. Works across Random, Combinatorial, Frozen, Batched,
    MagicPrompt, AttentionGrabber, and Jinja/FeelingLucky generators.
    """
    ctx_owner = _find_context_generator(generator)
    if ctx_owner is None:
        prompts = (
            generator.generate(template, num_prompts, seeds=seeds)
            if seeds is not None
            else generator.generate(template, num_prompts)
        ) or []
        return prompts, [{} for _ in prompts]

    orig_ctx: SamplingContext = ctx_owner._context
    rec_ctx, tracker = wrap_context_for_recording(orig_ctx)
    ctx_owner._context = rec_ctx
    try:
        if seeds is not None:
            prompts = generator.generate(template, num_prompts, seeds=seeds) or []
        else:
            prompts = generator.generate(template, num_prompts) or []
    finally:
        ctx_owner._context = orig_ctx

    if not prompts:
        return [], []

    if len(tracker.history) == len(prompts):
        choices = tracker.history
    elif tracker.history:
        choices = [
            _copy_choice_map(c)
            for c in repeat_iterable_to_length(tracker.history, len(prompts))
        ]
    else:
        choices = [{} for _ in prompts]

    return prompts, choices


def generate_prompts_with_choices(
    prompt_generator: PromptGenerator,
    negative_prompt_generator: PromptGenerator,
    prompt: str,
    negative_prompt: str | None,
    num_prompts: int | None,
    seeds: list[int] | None,
) -> tuple[list[str], list[str], list[ChoiceMap], list[ChoiceMap]]:
    """Generate positive/negative prompts along with per-image recorded ChoiceMaps."""
    all_prompts, pos_choices = generate_with_choices(
        prompt_generator,
        prompt,
        num_prompts,
        seeds=seeds,
    )
    if not all_prompts:
        all_prompts, pos_choices = [""], [{}]

    negative_seeds = seeds if negative_prompt else None
    all_negative_prompts, neg_choices = generate_with_choices(
        negative_prompt_generator,
        negative_prompt,
        num_prompts,
        seeds=negative_seeds,
    )
    if not all_negative_prompts:
        all_negative_prompts, neg_choices = [""], [{}]

    if num_prompts is None:
        if not (all_prompts and all_negative_prompts):
            return [], [], [], []
        pairs = list(
            product(
                zip(all_prompts, pos_choices),
                zip(all_negative_prompts, neg_choices),
            ),
        )
        return (
            [p for (p, _), _ in pairs],
            [n for _, (n, _) in pairs],
            [_copy_choice_map(pc) for (_, pc), _ in pairs],
            [_copy_choice_map(nc) for _, (_, nc) in pairs],
        )

    return (
        all_prompts,
        repeat_iterable_to_length(all_negative_prompts, num_prompts),
        [
            _copy_choice_map(c)
            for c in repeat_iterable_to_length(pos_choices, len(all_prompts))
        ],
        [
            _copy_choice_map(c)
            for c in repeat_iterable_to_length(neg_choices, num_prompts)
        ],
    )


def generate_combinatorial_batches_with_choices(
    prompt_generator: PromptGenerator,
    negative_prompt_generator: PromptGenerator,
    prompt: str,
    negative_prompt: str | None,
    batches: int,
    limit: int | None,
) -> tuple[list[str], list[str], list[ChoiceMap], list[ChoiceMap], list[int]]:
    """Cross positives and negatives within each combinatorial batch with aligned choices."""
    positives: list[str] = []
    negatives: list[str] = []
    pos_choices: list[ChoiceMap] = []
    neg_choices: list[ChoiceMap] = []
    sizes: list[int] = []

    for _ in range(batches):
        remaining = None if limit is None else limit - len(positives)
        if remaining == 0:
            break
        pos, batch_pos_choices = generate_with_choices(
            prompt_generator,
            prompt,
            remaining,
        )
        if not pos:
            pos, batch_pos_choices = [""], [{}]

        neg, batch_neg_choices = generate_with_choices(
            negative_prompt_generator,
            negative_prompt,
            remaining,
        )
        if not neg:
            neg, batch_neg_choices = [""], [{}]

        start = len(positives)
        for (positive, p_choice), (negative, n_choice) in islice(
            product(zip(pos, batch_pos_choices), zip(neg, batch_neg_choices)),
            remaining,
        ):
            positives.append(positive)
            negatives.append(negative)
            pos_choices.append(_copy_choice_map(p_choice))
            neg_choices.append(_copy_choice_map(n_choice))
        sizes.append(len(positives) - start)

    return positives, negatives, pos_choices, neg_choices, sizes


def expand_secondary_prompt(
    template: str | None,
    *,
    wildcard_manager: WildcardManager,
    parser_config: ParserConfig = default_parser_config,
    seed: int | None,
    salt: str,
    recorded_choices: ChoiceMap | None = None,
    sync: bool = True,
    unlink_seed: bool = False,
    ignore_whitespace: bool = False,
    is_jinja: bool = False,
    jinja_context: dict[str, Any] | None = None,
) -> tuple[str, ChoiceMap]:
    """
    Expand a single secondary prompt (Hires fix or ADetailer) for one image.

    When ``sync=True`` and ``recorded_choices`` is provided, wildcards and variants whose
    canonical keys match recorded base choices replay 1:1 without consuming RNG, while new
    wildcards/variants draw deterministically from ``derive_secondary_seed(seed, salt)``
    (or unseeded random if ``unlink_seed=True``).
    When ``sync=False``, all choices draw independently with the salted seed.

    Returns ``(expanded_text, recorded_snapshot)``.
    """
    if not template:
        return "", {}

    derived_seed = (
        None if (unlink_seed or seed is None) else derive_secondary_seed(seed, salt)
    )

    if is_jinja:
        jinja_gen = JinjaGenerator(
            wildcard_manager,
            context=jinja_context,
            parser_config=parser_config,
            unlink_seed_from_prompt=unlink_seed,
            ignore_whitespace=ignore_whitespace,
            limit_prompts=True,
        )
        jinja_seeds = None if derived_seed is None else [derived_seed]
        prompts = jinja_gen.generate(template, 1, seeds=jinja_seeds)
        return (prompts[0] if prompts else ""), {}

    gen = RandomPromptGenerator(
        wildcard_manager=wildcard_manager,
        seed=derived_seed,
        unlink_seed_from_prompt=unlink_seed,
        ignore_whitespace=ignore_whitespace,
        parser_config=parser_config,
    )
    ctx = gen._context
    if sync and recorded_choices:
        ctx = wrap_context_for_replaying(ctx, recorded_choices)

    rec_ctx, tracker = wrap_context_for_recording(ctx)
    results = list(rec_ctx.sample_prompts(template, 1))
    expanded = str(results[0]) if results else ""
    snapshot = tracker.history[0] if tracker.history else {}
    return expanded, snapshot
