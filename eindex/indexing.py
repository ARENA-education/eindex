"""Fast, compile-once `eindex` (einops-style tensor indexing).

Drop-in for the original `eindex` (https://www.perfectlynormal.co.uk/blog-eindex): same signature,
same pattern grammar, same results -- but the pattern is parsed **once** into a closure of native
torch ops, so calling it in a hot loop costs the same as a hand-written `torch.gather`.

    from eindex import eindex, compile_eindex

    out = eindex(logprobs, labels, "batch seq [batch seq]")   # drop-in; pattern compiled once + cached
    pick = compile_eindex("batch [batch]")                    # or compile explicitly for a hot loop
    out = pick(arr, idx)

Supported grammar (a superset of the original's):
  - bare axes (kept in the output)       "batch"
  - bracketed indexed axes               "[batch seq]"          (each bracket consumes one index tensor)
  - multiple index tensors               "... [batch seq] [batch seq]"   (1:1 with the brackets)
  - single tensor, integer-slot brackets "... [batch seq 0] [batch seq 1]"
  - offsets                              "[batch seq+1]"        (autoregressive; shrinks that axis)
  - offsets outside the brackets, e.g. "batch seq+1 [batch seq]" gives out[b,s] = arr[b, s+1, idx[b,s]]. The
    original ignored them: it returned arr[b, s, idx[b,s]] without the last position.
  - "-> ..." output reorder; "-> batch seq-1" also states (and checks) that an offset shrinks seq by 1
  - numpy arrays in / out (converted at the boundary)
  - repeated bare axes -> diagonal, e.g. "b s [b s k2] b s [b s k1] -> b s k2 k1" on a (b,s,f,b,s,f)
    jacobian gives out[b,s,k2,k1] = jac[b,s,oi[b,s,k2],b,s,ii[b,s,k1]]. The original raised on this
    (github.com/callummcdougall/eindex/issues/4).
Whether brackets share one index tensor (integer-slot case) or map one-each (multi-tensor case) is
decided by the number of index tensors passed -- exactly as the original does.

Validation: shape/pattern mismatches raise `EindexError` (a `ValueError` *and* an `AssertionError`, for
compatibility with the original) with a message in the spirit of the original. It uses only Python-int
comparisons (no `.item()` device syncs), so the closures stay `torch.compile(fullgraph=True)`-clean and
the check runs once per distinct shape signature (memoised), so a fixed-shape loop pays ~0.5 us per call.

Why the original is ~30-50x slower (profiled on CPU, "batch [batch]", B=4096): not the regex parse
(~3 us) but the `torch.tensor(shape).prod().item()` device-sync asserts, unconditional error-string
building per axis, and indexing with a Python *list* (`arr[full_idx]` -- torch's slow, deprecated
non-tuple path: ~450 us vs ~30 us for `gather`).
"""

from __future__ import annotations

from typing import Callable, Union

import numpy as np
import torch
from torch import Tensor

Array = Union[Tensor, np.ndarray]


class EindexError(ValueError, AssertionError):
    """Raised on a pattern / shape mismatch. Subclasses `AssertionError` too, because the original
    `eindex` raised `AssertionError` and existing code (e.g. `demo.ipynb`) catches that."""


# ---------------------------------------------------------------------------------------------------
# Pattern parsing (done once per pattern, in `compile_eindex`)
# ---------------------------------------------------------------------------------------------------


def _split_axes(lhs: str) -> list[str]:
    """'batch seq [batch seq]' -> ['batch', 'seq', '[batch seq]'] (bracket-aware split on whitespace)."""
    parts, buf, depth = [], "", 0
    for ch in lhs.strip():
        if ch == "[":
            depth += 1
            buf += ch
        elif ch == "]":
            depth -= 1
            buf += ch
        elif ch.isspace() and depth == 0:
            if buf:
                parts.append(buf)
                buf = ""
        else:
            buf += ch
    if buf:
        parts.append(buf)
    if depth != 0:
        raise EindexError(f"Unbalanced brackets in pattern {lhs!r}")
    return parts


def _parse_out_axis(tok: str, pattern: str, names: list[str]) -> tuple[str, int | None]:
    """An output axis after '->': 'seq' -> ('seq', None); 'seq-1' -> ('seq', 1), the axis shrunk by an offset.
    A token that is one of the pattern's names is that name, even with a '-' in it (names like 'seq-len')."""
    name, minus, k = tok.rpartition("-")
    if tok in names or not minus:
        return (tok, None)
    if not name or not k.isdigit():
        raise EindexError(
            f"Can't read {tok!r} after '->' in pattern {pattern!r}: write a dimension name, or 'name-k' for a "
            "dimension that an offset makes k shorter"
        )
    return (name, int(k))


def _parse_entry(tok: str) -> tuple[str, int, bool]:
    """'seq' -> ('seq', 0, False); 'seq+1' -> ('seq', 1, False); '0' -> ('0', 0, True) (integer slot)."""
    if tok.isdigit():
        return (tok, 0, True)
    name, _, off = tok.partition("+")
    if not name or (off and not off.isdigit()):
        raise EindexError(f"Bad axis token {tok!r} (expected 'name', 'name+k' or an integer slot)")
    return (name, int(off) if off else 0, False)


def _np_wrap(run: Callable) -> Callable:
    """Allow numpy arrays in/out (convert at the boundary), like the original."""

    def f(arr: Array, *idx: Array) -> Array:
        np_in = isinstance(arr, np.ndarray)
        a = torch.as_tensor(arr) if np_in else arr
        ii = [torch.as_tensor(x) if isinstance(x, np.ndarray) else x for x in idx]
        out = run(a, *ii)
        return out.numpy() if np_in else out

    return f


# ---------------------------------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------------------------------


def compile_eindex(pattern: str, verbose: bool = False, validate: bool = True) -> Callable:
    """Parse `pattern` once; return `f(arr, *index_tensors)` that indexes `arr` with no re-parsing.

    verbose=True prints the inferred per-axis sizes and output shape on each call (like the original's
    `verbose`); it bypasses the gather fast path so the sizes are available to print.
    validate=False skips the (cheap, shape-only) argument checks; errors then surface as raw torch
    indexing errors.
    """
    lhs, arrow, rhs = pattern.partition("->")
    if arrow and not rhs.strip():
        raise EindexError(f"Pattern {pattern!r} has '->' but nothing after it")

    # per arr-axis token: ("bare", name, offset) | ("idx", [(name, offset, is_digit), ...], bracket_i)
    axis_tokens: list[tuple] = []
    n_brackets = 0
    for part in _split_axes(lhs):
        if part.startswith("["):
            entries = [_parse_entry(t) for t in part[1:-1].split()]
            if not entries:
                raise EindexError(f"Empty brackets in pattern {pattern!r}")
            axis_tokens.append(("idx", entries, n_brackets))
            n_brackets += 1
        else:
            name, offset, _ = _parse_entry(part)
            axis_tokens.append(("bare", name, offset))
    if n_brackets == 0:
        raise EindexError(f"Pattern {pattern!r} has no [indexed] axes -- nothing to index")
    n_arr_axes = len(axis_tokens)

    def _entries(tok):
        return [(tok[1], tok[2], False)] if tok[0] == "bare" else tok[1]

    # max offset per name -> how much that output axis shrinks
    offset_size: dict[str, int] = {}
    for tok in axis_tokens:
        for name, off, is_digit in _entries(tok):
            if not is_digit:
                offset_size[name] = max(offset_size.get(name, 0), off)

    inferred_axes: list[str] = []
    for tok in axis_tokens:
        for name, _off, is_digit in _entries(tok):
            if not is_digit and name not in inferred_axes:
                inferred_axes.append(name)
    # 'seq-1' is a name like any other (e.g. for tensors that are already sliced), but next to 'seq' it was meant as
    # an offset: raise, rather than silently add a dimension called 'seq-1' to the output
    split = [name.rpartition("-") for name in inferred_axes]
    negative = [(int(k), base) for base, _, k in split if base in inferred_axes and k.isdigit()]
    if negative:
        k, base = max(negative)  # the largest k: when it's added to all offsets of this name, none stays negative
        raise EindexError(
            f"Pattern {pattern!r} has both '{base}' and '{base}-{k}', but an offset can't be negative. Add {k} to "
            f"every offset of '{base}' instead: '{base}' becomes '{base}+{k}', and '{base}-{k}' becomes '{base}'. "
            f"(If '{base}-{k}' is a separate dimension, give it another name.)"
        )
    if rhs.strip():
        out_parsed = [_parse_out_axis(tok, pattern, inferred_axes) for tok in rhs.split()]
        out_axes = [name for name, _ in out_parsed]
        for name, shrink in out_parsed:
            # 'seq-1' after '->' states how much the offsets shrink seq: check it, so it can't be out of date
            if shrink is not None and name in inferred_axes and shrink != offset_size.get(name, 0):
                have = offset_size.get(name, 0)
                raise EindexError(
                    f"'{name}-{shrink}' after '->' in pattern {pattern!r}, but "
                    + (f"the offsets make {name} {have} shorter, so write '{name}-{have}'"
                       if have else f"no offset makes {name} shorter, so write '{name}'")
                )
        if sorted(out_axes) != sorted(inferred_axes):
            raise EindexError(
                "The dimensions after '->' don't match the inferred output dimensions of your indexing operation."
                f"\nInferred output dimensions: {inferred_axes}\nYour '->' dimensions: {out_axes}"
            )
    else:
        out_axes = inferred_axes
    out_pos = {nm: k for k, nm in enumerate(out_axes)}
    nout = len(out_axes)
    has_offset = any(v > 0 for v in offset_size.values())
    has_digit = any(tok[0] == "idx" and any(e[2] for e in tok[1]) for tok in axis_tokens)

    idx_axes = [ax for ax, tok in enumerate(axis_tokens) if tok[0] == "idx"]
    bare_names = [tok[1] for tok in axis_tokens if tok[0] == "bare"]

    # (bracket_i, entry_pos, name, is_digit) for every bracket entry: used by the shape checks
    bracket_shapes = [(tok[2], len(tok[1])) for tok in axis_tokens if tok[0] == "idx"]

    def _inferred(arr: Tensor, idx_tensors: tuple) -> str:
        multi = len(idx_tensors) > 1
        parts = []
        for ax, tok in enumerate(axis_tokens):
            if tok[0] == "bare":
                parts.append(f"{tok[1]}={arr.shape[ax]}")
            else:
                t = idx_tensors[tok[2] if multi else 0]
                inner = " ".join(e[0] if e[2] else f"{e[0]}={t.shape[p]}" for p, e in enumerate(tok[1]))
                parts.append(f"[{inner}]")
        return " ".join(parts)

    validated: set = set()  # shape signatures already checked: a loop with fixed shapes validates once

    def _check(arr: Tensor, idx_tensors: tuple) -> None:
        """Shape-only validation (Python ints; no device syncs), memoised on the shapes involved."""
        if len(idx_tensors) == 1:
            key = (arr.shape, idx_tensors[0].shape)
        else:
            key = (arr.shape, *[t.shape for t in idx_tensors])
        if key in validated:
            return
        _check_full(arr, idx_tensors)
        if len(validated) > 64:  # unbounded growth guard (e.g. a new shape every call)
            validated.clear()
        validated.add(key)

    def _check_full(arr: Tensor, idx_tensors: tuple) -> None:
        if arr.ndim != n_arr_axes:
            raise EindexError(
                f"Invalid indices: pattern {pattern!r} has {n_arr_axes} terms but the array to index into has "
                f"{arr.ndim} dimensions (shape {tuple(arr.shape)})."
            )
        n_idx = len(idx_tensors)
        if n_idx == 0:
            raise EindexError("You need to pass at least one index tensor.")
        if n_idx != 1 and n_idx != n_brackets:
            raise EindexError(
                f"Pattern {pattern!r} has {n_brackets} bracketed groups but you passed {n_idx} index tensors "
                "(pass one tensor per group, or a single shared tensor with integer slots)."
            )
        multi = n_idx > 1
        for bi, n_entries in bracket_shapes:
            t = idx_tensors[bi if multi else 0]
            if t.ndim != n_entries:
                raise EindexError(
                    f"Bracket #{bi} in pattern {pattern!r} has {n_entries} terms but the corresponding index "
                    f"tensor has {t.ndim} dimensions (shape {tuple(t.shape)})."
                )
        size: dict[str, int] = {}
        for ax, tok in enumerate(axis_tokens):
            if tok[0] == "bare":
                pairs = ((tok[1], arr.shape[ax]),)
            else:
                t = idx_tensors[tok[2] if multi else 0]
                pairs = tuple((e[0], t.shape[p]) for p, e in enumerate(tok[1]) if not e[2])
            for name, n in pairs:
                prev = size.setdefault(name, n)
                if prev != n:
                    raise EindexError(
                        f"Incompatible sizes for {name!r} dimension: got {prev} and {n}.\n"
                        f"Based on your inputs, the inferred dimension sizes are {_inferred(arr, idx_tensors)!r}.\n"
                        "Note - inputs in square brackets are the shapes of the index tensors, the rest are the shape "
                        "of the array being indexed."
                    )
        for name, m in offset_size.items():
            if m and size[name] <= m:
                raise EindexError(
                    f"Offset '{name}+{m}' in pattern {pattern!r} is too large: dimension {name!r} has size "
                    f"{size[name]}, so there is nothing left after shifting by {m}."
                )
        if has_digit:
            t = idx_tensors[0]
            for tok in axis_tokens:
                if tok[0] == "idx":
                    for p, (name, _o, is_digit) in enumerate(tok[1]):
                        if is_digit and int(name) >= t.shape[p]:
                            raise EindexError(
                                f"Integer slot {name} in pattern {pattern!r} is out of range for index tensor axis "
                                f"{p} of size {t.shape[p]}."
                            )

    # Fast path: one bracket, no integer slots, no verbose, and both the bare axes and the bracket's
    # names are exactly the output axes -> a plain torch.gather along the bracket axis. Offsets in the
    # bracket ("[batch seq+1]") are handled by slicing the index first, so this still costs one gather,
    # forwards and backwards (this is the next-token-logprob pattern, which sits in training loops).
    # An offset outside the bracket ("batch seq+1 [batch seq]") goes to the generic path: gather would need a slice
    # of `arr`, which makes the backward pass slower (see `_gather`).
    bare_offsets_zero = all(tok[2] == 0 for tok in axis_tokens if tok[0] == "bare")
    if (
        n_brackets == 1
        and not has_digit
        and not verbose
        and bare_offsets_zero
        and bare_names == out_axes
        and [e[0] for e in axis_tokens[idx_axes[0]][1]] == out_axes
    ):
        gather_dim = idx_axes[0]
        # idx: slice each axis `off : off-m` (None when off == m), so its axes have the output's lengths
        # (size-m for an axis whose name carries an offset). Built once here.
        idx_sl = tuple(
            slice(off, (off - offset_size[name]) if off != offset_size[name] else None)
            for name, off, _d in axis_tokens[gather_dim][1]
        )
        if not has_offset:
            idx_sl = None

        def _gather(arr: Tensor, idx: Tensor) -> Tensor:
            if idx.device != arr.device:  # advanced indexing (the original) accepts a CPU index on a CUDA array
                idx = idx.to(arr.device)  # gather does not; keep that behaviour (no-op when they already match)
            if idx_sl is not None:
                # Slice only the index, not `arr`: the output keeps the first size-m positions of each offset
                # axis, and torch.gather only needs index.size(d) <= input.size(d) for d != gather_dim, so
                # gathering from the whole `arr` gives the same result. Slicing `arr` too would add a
                # SliceBackward0 that zero-fills and copies an `arr`-sized gradient in the backward pass.
                idx = idx[idx_sl]
            return arr.gather(gather_dim, idx.unsqueeze(gather_dim)).squeeze(gather_dim)

        if validate:

            def run(arr: Tensor, *idx: Tensor) -> Tensor:
                _check(arr, idx)
                return _gather(arr, idx[0])

        else:

            def run(arr: Tensor, idx: Tensor) -> Tensor:
                return _gather(arr, idx)

        return _np_wrap(run)

    # Generic path (several brackets, integer slots, diagonals, verbose). Like einops'
    # `_reconstruct_from_shape` cache, everything that depends only on the *shapes* -- the inferred sizes,
    # the slice/permute/reshape bookkeeping for each index tensor, and the `arange` tensors for the bare
    # axes -- is computed once per (shapes, device) and reused; per call only the data-dependent
    # `idx[slices].permute(...).reshape(...)` views and the final index remain.
    def _make_plan(arr: Tensor, idx_tensors: tuple, device) -> tuple:
        multi = len(idx_tensors) > 1  # one tensor per bracket vs one shared tensor with integer slots
        size: dict[str, int] = {}
        for ax, tok in enumerate(axis_tokens):
            if tok[0] == "bare":
                size[tok[1]] = arr.shape[ax]
            else:
                t = idx_tensors[tok[2] if multi else 0]
                for pos, (name, _off, is_digit) in enumerate(tok[1]):
                    if not is_digit:
                        size[name] = t.shape[pos]
        true = {nm: size[nm] - offset_size.get(nm, 0) for nm in out_axes}
        summary = (
            f"eindex {pattern!r}: sizes "
            + ", ".join(f"{nm}={size[nm]}" for nm in out_axes)
            + " | output shape "
            + str(tuple(true[nm] for nm in out_axes))
        )
        steps = []  # per arr-axis: ("arange", tensor) | ("idx", which_tensor, slices, perm, shape)
        for ax, tok in enumerate(axis_tokens):
            if tok[0] == "bare":
                p = out_pos[tok[1]]
                shp = [true[tok[1]] if j == p else 1 for j in range(nout)]
                arange = torch.arange(tok[2], tok[2] + true[tok[1]], device=device)  # "seq+1" starts at position 1
                steps.append(("arange", arange.reshape(shp)))
            else:
                sl: list = []  # slice / int per index-tensor axis
                for name, off, is_digit in tok[1]:
                    if is_digit:
                        sl.append(int(name))
                    else:
                        os_ = offset_size.get(name, 0)
                        sl.append(slice(off, (off - os_) if off != os_ else None))
                names = [e[0] for e in tok[1] if not e[2]]  # the bracket's non-digit names, in order
                perm = sorted(range(len(names)), key=lambda k: out_pos[names[k]])
                pos2size = {out_pos[nm]: true[nm] for nm in names}
                shp = [pos2size.get(j, 1) for j in range(nout)]
                # drop the view ops that would be identities (the common case): no slicing, no permute,
                # and the sliced/permuted shape already equals the broadcast shape
                sl_t = None if all(x == slice(None) for x in sl) else tuple(sl)
                perm_t = None if perm == list(range(len(perm))) else perm
                shp_t = None if [true[names[k]] for k in perm] == shp else shp
                steps.append(("idx", tok[2] if multi else 0, sl_t, perm_t, shp_t))
        return steps, summary

    def _index_view(t: Tensor, st: tuple) -> Tensor:
        if st[2] is not None:
            t = t[st[2]]
        if st[3] is not None:
            t = t.permute(st[3])
        if st[4] is not None:
            t = t.reshape(st[4])
        return t

    plans: dict = {}

    def run(arr: Tensor, *idx_tensors: Tensor) -> Tensor:
        if validate:
            _check(arr, idx_tensors)
        if torch.compiler.is_compiling():  # trace functionally; no cross-call tensor cache in the graph
            steps, summary = _make_plan(arr, idx_tensors, arr.device)
        else:
            key = (arr.shape, *[t.shape for t in idx_tensors], arr.device)
            plan = plans.get(key)
            if plan is None:
                if len(plans) > 64:
                    plans.clear()
                plan = plans[key] = _make_plan(arr, idx_tensors, arr.device)
            steps, summary = plan
        if verbose:
            print(summary)
        index_arrays = [st[1] if st[0] == "arange" else _index_view(idx_tensors[st[1]], st) for st in steps]
        return arr[tuple(index_arrays)]

    return _np_wrap(run)


# A plain dict, not @lru_cache: cloudpickle can ship a registered module's functions and dicts by value, but always
# pickles an lru_cache wrapper as an import, which fails on a server without eindex (e.g. NDIF remote traces)
_CACHE: dict[str, Callable] = {}


def _compiled(pattern: str) -> Callable:
    fn = _CACHE.get(pattern)
    if fn is None:
        fn = _CACHE[pattern] = compile_eindex(pattern)
    return fn


def eindex(*tensors_and_pattern, **kwargs) -> Array:
    """`eindex(arr, *index_tensors, pattern, verbose=False)` -- einops-style indexing.

    Same call signature as the original `eindex`. The pattern is compiled once (see `compile_eindex`)
    and cached, so repeated calls with the same pattern pay no parse cost.

    Example: `eindex(logprobs, labels, "batch seq [batch seq]")` is
             `output[b, s] = logprobs[b, s, labels[b, s]]`.
    """
    verbose = kwargs.pop("verbose", False)
    if kwargs:
        raise TypeError(f"Unexpected keyword arguments: {list(kwargs)}")
    if len(tensors_and_pattern) < 3:
        raise TypeError("eindex needs at least an array, one index tensor, and a pattern string.")
    *tensors, pattern = tensors_and_pattern
    if not isinstance(pattern, str):
        raise TypeError("Last argument must be the pattern string.")
    arr, *index_tensors = tensors
    fn = compile_eindex(pattern, verbose=True) if verbose else _compiled(pattern)
    return fn(arr, *index_tensors)
