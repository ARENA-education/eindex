"""Tests for the compile-once `eindex` against the original implementation (vendored, unmodified, in
`tests/reference/` -- eindex-callum 0.1.1) and against ground-truth loops.

Covers: the six blog examples (basic, reorder, integer slots, multiple tensors, mid-axis index,
bracket-introduced axes, offsets), numpy I/O, every pattern used in the ARENA course, a random-shape
fuzzer, the issue-#4 repeated-axis / diagonal case (the reference raises; we check against a loop),
offsets outside the brackets (the reference ignores them; a loop again), error messages (and their
`AssertionError` compatibility), caching, `verbose`, and torch.compile.

    pip install -e ".[test]" && pytest
"""

import contextlib
import io

import numpy as np
import pytest
import torch
from reference import eindex as ref_eindex  # the original (tests/reference, see conftest.py)

from eindex import EindexError, compile_eindex, eindex
from eindex.indexing import _CACHE

G = torch.Generator().manual_seed(0)


def _rn(*shape):
    return torch.randn(*shape, generator=G)


def _ri(hi, shape):
    return torch.randint(0, hi, shape, generator=G)


def _same(a, b):
    return a.shape == b.shape and torch.equal(a, b)


# --------------------------------------------------------------------------------------------------
# The documented examples (https://www.perfectlynormal.co.uk/blog-eindex)
# --------------------------------------------------------------------------------------------------


def test_example1_basic():
    lp, lab = _rn(32, 5, 100), _ri(100, (32, 5))
    assert _same(eindex(lp, lab, "batch seq [batch seq]"), ref_eindex(lp, lab, "batch seq [batch seq]"))


@pytest.mark.parametrize("p", ["batch seq [batch seq] -> seq batch", "batch seq [batch seq] -> batch seq"])
def test_example1_reorder(p):
    lp, lab = _rn(32, 5, 100), _ri(100, (32, 5))
    assert _same(eindex(lp, lab, p), ref_eindex(lp, lab, p))


def test_example2a_integer_slots():
    lp = _rn(32, 5, 100, 50)
    lab = torch.stack([_ri(100, (32, 5)), _ri(50, (32, 5))], dim=-1)
    p = "batch seq [batch seq 0] [batch seq 1]"
    assert _same(eindex(lp, lab, p), ref_eindex(lp, lab, p))


def test_example2b_multiple_tensors():
    lp, l1, l2 = _rn(32, 5, 100, 50), _ri(100, (32, 5)), _ri(50, (32, 5))
    p = "batch seq [batch seq] [batch seq]"
    assert _same(eindex(lp, l1, l2, p), ref_eindex(lp, l1, l2, p))


def test_example3_mid_axis_index():
    lp, lab = _rn(32, 5, 100), _ri(5, (32,))
    p = "batch [batch] d_vocab"
    assert _same(eindex(lp, lab, p), ref_eindex(lp, lab, p))


def test_example4_bracket_introduces_axes():
    arr, idx = _rn(32, 7), _ri(7, (32, 4, 3))
    p = "batch [batch seqQ k]"
    assert _same(eindex(arr, idx, p), ref_eindex(arr, idx, p))


def test_example5_offset():
    lp, tok = _rn(32, 5, 100), _ri(100, (32, 5))
    p = "batch seq [batch seq+1]"
    out = eindex(lp, tok, p)
    assert out.shape == (32, 4)
    assert _same(out, ref_eindex(lp, tok, p))
    assert _same(out, eindex(lp[:, :-1], tok[:, 1:], "batch seq [batch seq]"))



@pytest.mark.parametrize(
    "pattern, arr_shape, idx_shape, manual",
    [
        ("batch seq [batch seq+1]", (6, 9, 13), (6, 9), lambda a, i: a[:, :-1].gather(2, i[:, 1:, None]).squeeze(2)),
        ("batch seq [batch seq+2]", (6, 9, 13), (6, 9), lambda a, i: a[:, :-2].gather(2, i[:, 2:, None]).squeeze(2)),
        ("seq batch [seq+1 batch]", (9, 6, 13), (9, 6), lambda a, i: a[:-1].gather(2, i[1:, :, None]).squeeze(2)),
        ("batch seq+1 [batch seq]", (6, 9, 13), (6, 9), lambda a, i: a[:, 1:].gather(2, i[:, :-1, None]).squeeze(2)),
    ],
)
def test_offset_gradients_match_manual_slice(pattern, arr_shape, idx_shape, manual):
    """Offsets must give the same values *and gradients* as slicing by hand (the gradient is zero on the
    positions the offset drops)."""
    a1 = _rn(*arr_shape).requires_grad_(True)
    a2 = a1.detach().clone().requires_grad_(True)
    idx = _ri(arr_shape[-1], idx_shape)
    w = _rn(*manual(a1.detach(), idx).shape)  # a non-uniform upstream gradient
    out1, out2 = eindex(a1, idx, pattern), manual(a2, idx)
    assert torch.equal(out1, out2)
    (out1 * w).sum().backward()
    (out2 * w).sum().backward()
    assert torch.equal(a1.grad, a2.grad)


def test_offset_backward_does_not_slice_arr():
    """The offset fast path slices only the index, so the backward pass scatters straight into an
    `arr`-sized gradient: no SliceBackward0 on `arr` (which would zero-fill and copy a whole extra
    `arr`-sized tensor -- e.g. ~1.8 ms on [8, 401, 152k] fp32 log-probs on an RTX 5090)."""
    arr = _rn(4, 7, 11).requires_grad_(True)
    out = eindex(arr, _ri(11, (4, 7)), "batch seq [batch seq+1]")
    seen, stack = set(), [out.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        stack.extend(next_fn for next_fn, _ in fn.next_functions)
    assert "SliceBackward0" not in {type(fn).__name__ for fn in seen}

def test_numpy_io():
    lp = np.random.randn(8, 5, 20).astype(np.float32)
    lab = np.random.randint(0, 20, (8, 5))
    out = eindex(lp, lab, "batch seq [batch seq]")
    assert isinstance(out, np.ndarray)
    np.testing.assert_allclose(out, ref_eindex(lp, lab, "batch seq [batch seq]"))


# --------------------------------------------------------------------------------------------------
# Every pattern used in the ARENA course material
# --------------------------------------------------------------------------------------------------

ARENA_PATTERNS = [
    ("batch [batch] -> batch", lambda: (_rn(64, 7), [_ri(7, (64,))])),
    ("b s [b s+1]", lambda: (_rn(8, 16, 50), [_ri(50, (8, 16))])),
    ("game pos row col [game pos row col]", lambda: (_rn(4, 10, 8, 8, 3), [_ri(3, (4, 10, 8, 8))])),
    ("env time [env time] -> env time", lambda: (_rn(4, 128, 2), [_ri(2, (4, 128))])),
    ("s [s] s_new -> s s_new", lambda: (_rn(16, 4, 16), [_ri(4, (16,))])),
]


@pytest.mark.parametrize("p,make", ARENA_PATTERNS, ids=[p for p, _ in ARENA_PATTERNS])
def test_arena_course_patterns(p, make):
    arr, idx = make()
    assert _same(eindex(arr, *idx, p), ref_eindex(arr, *idx, p))


# --------------------------------------------------------------------------------------------------
# Fuzz over random shapes
# --------------------------------------------------------------------------------------------------

FUZZ_PATTERNS = {
    "batch seq [batch seq]": lambda B, S, V: (_rn(B, S, V), [_ri(V, (B, S))]),
    "batch seq [batch seq] -> seq batch": lambda B, S, V: (_rn(B, S, V), [_ri(V, (B, S))]),
    "batch seq [batch seq] [batch seq]": lambda B, S, V: (_rn(B, S, V, V), [_ri(V, (B, S)), _ri(V, (B, S))]),
    "batch seq [batch seq 0] [batch seq 1]": lambda B, S, V: (_rn(B, S, V, V), [_ri(V, (B, S, 2))]),
    "batch seq [batch seq+1]": lambda B, S, V: (_rn(B, S, V), [_ri(V, (B, S))]),
    "batch [batch] d": lambda B, S, V: (_rn(B, S, V), [_ri(S, (B,))]),
    "batch [batch seqQ k]": lambda B, S, V: (_rn(B, V), [_ri(V, (B, S, 3))]),
}


@pytest.mark.parametrize("p", list(FUZZ_PATTERNS))
def test_fuzz_random_shapes(p):
    make = FUZZ_PATTERNS[p]
    for _ in range(40):
        B, S, V = int(_ri(8, (1,)) + 1), int(_ri(8, (1,)) + 2), int(_ri(12, (1,)) + 1)
        arr, idx = make(B, S, V)
        assert _same(eindex(arr, *idx, p), ref_eindex(arr, *idx, p)), (p, B, S, V)


# --------------------------------------------------------------------------------------------------
# Issue #4: repeated bare axis (diagonal). The reference raises on this; check against a loop.
# --------------------------------------------------------------------------------------------------


def test_issue4_repeated_axis_diagonal():
    b, s, k, feat = 2, 3, 5, 7
    jac = _rn(b, s, feat, b, s, feat)
    oi, ii = _ri(feat, (b, s, k)), _ri(feat, (b, s, k))
    gt = torch.empty(b, s, k, k)
    for bb in range(b):
        for ss in range(s):
            for k2 in range(k):
                for k1 in range(k):
                    gt[bb, ss, k2, k1] = jac[bb, ss, oi[bb, ss, k2], bb, ss, ii[bb, ss, k1]]
    p = "b s [b s k2] b s [b s k1] -> b s k2 k1"
    assert torch.equal(eindex(jac, oi, ii, p), gt)
    with pytest.raises(AssertionError):  # the reference can't do this
        ref_eindex(jac, oi, ii, p)


def test_repeated_axis_plain_diagonal():
    # out[i, k] = A[i, i, idx[i, k]]
    n, m, k = 6, 9, 4
    A, idx = _rn(n, n, m), _ri(m, (n, k))
    gt = torch.stack([A[i, i, idx[i]] for i in range(n)])
    assert torch.equal(eindex(A, idx, "i i [i k]"), gt)


# --------------------------------------------------------------------------------------------------
# Offsets outside the brackets. The reference ignores them ("batch seq+1 [batch seq]" gives it
# arr[b, s, idx[b, s]], without the last position); check against a loop.
# --------------------------------------------------------------------------------------------------

OUTSIDE_OFFSETS = {  # pattern: (arr shape, index shapes, output shape, the formula for one element of the output)
    "batch seq+1 [batch seq]": ((2, 5, 7), [(2, 5)], (2, 4), lambda a, i, b, s: a[b, s + 1, i[b, s]]),
    "batch seq+2 [batch seq+1]": ((2, 5, 7), [(2, 5)], (2, 3), lambda a, i, b, s: a[b, s + 2, i[b, s + 1]]),
    "batch seq+1 [batch seq+2]": ((2, 5, 7), [(2, 5)], (2, 3), lambda a, i, b, s: a[b, s + 1, i[b, s + 2]]),
    "batch seq+1 [batch seq+1]": ((2, 5, 7), [(2, 5)], (2, 4), lambda a, i, b, s: a[b, s + 1, i[b, s + 1]]),
    "batch seq+1 [batch seq] -> seq-1 batch": ((2, 5, 7), [(2, 5)], (4, 2), lambda a, i, s, b: a[b, s + 1, i[b, s]]),
    "batch [batch] d+1": ((4, 7, 3), [(4,)], (4, 2), lambda a, i, b, d: a[b, i[b], d + 1]),
    "[batch] batch+1 d": ((7, 4, 3), [(4,)], (3, 3), lambda a, i, b, d: a[i[b], b + 1, d]),
    "i i+1 [i k]": ((5, 5, 7), [(5, 3)], (4, 3), lambda a, i, n, k: a[n, n + 1, i[n, k]]),
    "batch seq+1 [batch seq 0] [batch seq 1]": (
        (2, 5, 7, 7), [(2, 5, 2)], (2, 4), lambda a, i, b, s: a[b, s + 1, i[b, s, 0], i[b, s, 1]],
    ),
    "batch seq+1 [batch seq] [batch seq+2]": (
        (2, 5, 7, 7), [(2, 5), (2, 5)], (2, 3), lambda a, i, j, b, s: a[b, s + 1, i[b, s], j[b, s + 2]],
    ),
}


@pytest.mark.parametrize("p", list(OUTSIDE_OFFSETS))
def test_offset_outside_the_brackets(p):
    arr_shape, idx_shapes, out_shape, element = OUTSIDE_OFFSETS[p]
    arr, idx = _rn(*arr_shape), [_ri(7, shape) for shape in idx_shapes]
    gt = torch.empty(out_shape)
    for pos in np.ndindex(*out_shape):
        gt[pos] = element(arr, *idx, *pos)
    assert _same(eindex(arr, *idx, p), gt)


def test_name_with_minus_k_is_still_a_name():
    # 'seq-1' is an error only next to 'seq' (see BAD_CALLS): for tensors that are already sliced it's just a name
    logprobs, tokens = _rn(3, 6, 5), _ri(5, (3, 6))
    out = eindex(logprobs[:, :-1], tokens[:, 1:], "batch seq-1 [batch seq-1]")
    assert _same(out, eindex(logprobs, tokens, "batch seq [batch seq+1]"))
    # 'seq-len' is never an offset, not even next to 'seq'
    assert eindex(logprobs, _ri(5, (3, 4)), "batch seq [batch seq-len]").shape == (3, 6, 4)


# --------------------------------------------------------------------------------------------------
# Fast path, caching, compile-cleanliness, verbose
# --------------------------------------------------------------------------------------------------


def test_gather_fast_path_matches_native():
    nc, a = _ri(50, (256, 7)), _ri(7, (256,))
    assert torch.equal(eindex(nc, a, "batch [batch]"), nc.gather(1, a.unsqueeze(1)).squeeze(1))
    lp, lab = _rn(32, 5, 100), _ri(100, (32, 5))
    assert torch.equal(eindex(lp, lab, "batch seq [batch seq]"), lp.gather(2, lab.unsqueeze(2)).squeeze(2))


def test_pattern_cached():
    _CACHE.clear()
    a, i = _ri(7, (4, 7)), _ri(7, (4,))
    eindex(a, i, "batch [batch]")
    fn = _CACHE["batch [batch]"]
    eindex(a, i, "batch [batch]")
    assert _CACHE["batch [batch]"] is fn and len(_CACHE) == 1, "repeated pattern should reuse the compiled closure"


def test_torch_compile_clean():
    nc, a = _ri(7, (64, 7)), _ri(7, (64,))
    f = compile_eindex("batch [batch]")
    assert torch.equal(torch.compile(f, fullgraph=True)(nc, a), f(nc, a))  # fullgraph errors on any break
    lp, tk = _rn(8, 5, 10), _ri(10, (8, 5))
    g = compile_eindex("batch seq [batch seq+1]")
    assert torch.equal(torch.compile(g, fullgraph=True)(lp, tk), g(lp, tk))


def test_compile_eindex_validate_flag():
    lp, lab = _rn(4, 5, 10), _ri(10, (4, 5))
    for validate in (True, False):
        f = compile_eindex("batch seq [batch seq]", validate=validate)
        assert torch.equal(f(lp, lab), ref_eindex(lp, lab, "batch seq [batch seq]"))


def test_verbose():
    lp, tok = _rn(4, 5, 10), _ri(10, (4, 5))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = eindex(lp, tok, "batch seq [batch seq+1]", verbose=True)
    assert out.shape == (4, 4)
    assert "output shape" in buf.getvalue()


# --------------------------------------------------------------------------------------------------
# Errors: helpful messages, raised as EindexError (a ValueError AND an AssertionError, so code written
# against the original's `except AssertionError` keeps working)
# --------------------------------------------------------------------------------------------------

BAD_CALLS = {
    "array ndim mismatch": (lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 5)), "batch [batch seq]"), "3 dimensions"),
    "index ndim mismatch": (lambda: eindex(_rn(4, 5, 6), _ri(6, (4,)), "batch seq [batch seq]"), "Bracket #0"),
    "contradictory sizes": (
        lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 7)), "batch seq [batch seq]"),
        "Incompatible sizes",
    ),
    "offset too large": (
        lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 5)), "batch seq [batch seq+5]"),
        "too large",
    ),
    "bad -> names": (lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 5)), "batch seq [batch seq] -> batch foo"), "'->'"),
    "-> shrink that the offsets don't give": (
        lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 5)), "batch seq [batch seq+1] -> batch seq-2"),
        "make seq 1 shorter, so write 'seq-1'",
    ),
    "-> shrink with no offset": (
        lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 5)), "batch seq [batch seq] -> batch seq-1"),
        "no offset makes seq shorter",
    ),
    "-> shrink that an offset outside the brackets doesn't give": (
        lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 5)), "batch seq+1 [batch seq] -> batch seq-2"),
        "the offsets make seq 1 shorter, so write 'seq-1'",
    ),
    "negative offset in the brackets": (
        lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 5)), "batch seq [batch seq-1]"),
        r"Add 1 to every offset of 'seq' instead: 'seq' becomes 'seq\+1', and 'seq-1' becomes 'seq'",
    ),
    "negative offset outside the brackets": (
        lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 5)), "batch seq-2 [batch seq]"),
        "Add 2 to every offset of 'seq'",
    ),
    "two negative offsets of one name": (  # -> "batch seq+2 [batch seq+1] [batch seq]"
        lambda: eindex(_rn(4, 5, 6, 6), _ri(6, (4, 5)), _ri(6, (4, 5)), "batch seq [batch seq-1] [batch seq-2]"),
        "Add 2 to every offset of 'seq'",
    ),
    "unreadable -> axis": (lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 5)), "batch seq [batch seq] -> batch seq-x"), "Can't read"),
    "too many tensors": (
        lambda: eindex(_rn(4, 5, 6), _ri(6, (4, 5)), _ri(6, (4, 5)), "batch seq [batch seq]"),
        "2 index tensors",
    ),
    "no brackets": (lambda: eindex(_rn(4, 5), _ri(4, (4,)), "batch seq"), "nothing to index"),
    "slot out of range": (lambda: eindex(_rn(4, 5, 6), _ri(5, (4, 1)), "batch [batch 0] [batch 1]"), "out of range"),
    "unbalanced brackets": (lambda: eindex(_rn(4, 5), _ri(5, (4,)), "batch [batch"), "Unbalanced"),
}


@pytest.mark.parametrize("name", list(BAD_CALLS))
def test_errors_are_helpful(name):
    fn, needle = BAD_CALLS[name]
    with pytest.raises(EindexError, match=needle):
        fn()
    with pytest.raises(AssertionError):  # backwards compatible with the original
        fn()
    with pytest.raises(ValueError):
        fn()


def test_type_errors():
    with pytest.raises(TypeError):
        eindex(_rn(4, 5), _ri(5, (4,)))  # no pattern
    with pytest.raises(TypeError):
        eindex(_rn(4, 5), _ri(5, (4,)), "b [b]", foo=1)  # unknown kwarg


def test_demo_notebook_error_cells():
    # exactly what demo.ipynb does: catch AssertionError and print the message
    lp, lab = _rn(32, 5, 100), _ri(100, (33, 5))
    with pytest.raises(AssertionError, match="Incompatible sizes"):
        eindex(lp, lab, "batch seq [batch seq]")
    with pytest.raises(AssertionError, match="2 terms"):
        eindex(lp, _ri(100, (32, 5)), "batch [batch seq]")


def test_generic_path_plan_cache_and_shape_change():
    # multi-bracket -> generic path; the per-shape plan must not leak between shapes or devices
    p = "batch seq [batch seq] [batch seq]"
    for B, S, V in [(4, 5, 6), (3, 7, 6), (4, 5, 6)]:
        lp, l1, l2 = _rn(B, S, V, V), _ri(V, (B, S)), _ri(V, (B, S))
        assert _same(eindex(lp, l1, l2, p), ref_eindex(lp, l1, l2, p))
    with pytest.raises(EindexError):
        eindex(_rn(4, 5, 6, 6), _ri(6, (4, 5)), _ri(6, (4, 9)), p)


def test_generic_path_torch_compile_clean():
    lp, l1, l2 = _rn(4, 5, 6, 6), _ri(6, (4, 5)), _ri(6, (4, 5))
    g = compile_eindex("batch seq [batch seq] [batch seq]")
    assert torch.equal(torch.compile(g, fullgraph=True)(lp, l1, l2), g(lp, l1, l2))
    jac = _rn(2, 3, 7, 2, 3, 7)
    oi, ii = _ri(7, (2, 3, 5)), _ri(7, (2, 3, 5))
    h = compile_eindex("b s [b s k2] b s [b s k1] -> b s k2 k1")
    assert torch.equal(torch.compile(h, fullgraph=True)(jac, oi, ii), h(jac, oi, ii))


def test_offset_outside_the_brackets_torch_compile_clean():
    torch.compiler.reset()  # Dynamo's state is per code object, and all closures share those: start afresh
    lp, tok = _rn(4, 5, 6), _ri(6, (4, 5))
    f = compile_eindex("batch seq+1 [batch seq]")
    assert torch.equal(torch.compile(f, fullgraph=True)(lp, tok), f(lp, tok))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_generic_path_cuda_matches_cpu():
    p = "batch seq [batch seq 0] [batch seq 1]"
    lp, lab = _rn(4, 5, 6, 6), _ri(6, (4, 5, 2))
    cpu = eindex(lp, lab, p)
    assert torch.equal(eindex(lp.cuda(), lab.cuda(), p).cpu(), cpu)
    assert torch.equal(eindex(lp, lab, p), cpu)  # cpu plan still intact after the cuda call


def test_error_message_shows_inferred_sizes_like_original():
    # the original's message: "... inferred dimension sizes are 'batch=32 seq=5 [batch=33 seq=5]'"
    lp, lab = _rn(32, 5, 100), _ri(100, (33, 5))
    with pytest.raises(EindexError, match=r"'batch=32 seq=5 \[batch=33 seq=5\]'"):
        eindex(lp, lab, "batch seq [batch seq]")
    with pytest.raises(AssertionError, match=r"'batch=32 seq=5 \[batch=33 seq=5\]'"):
        ref_eindex(lp, lab, "batch seq [batch seq]")


def test_one_tensor_shared_across_brackets_like_original():
    lp, lab = _rn(8, 5, 9, 9), _ri(9, (8, 5))
    p = "batch seq [batch seq] [batch seq]"
    assert _same(eindex(lp, lab, p), ref_eindex(lp, lab, p))
    assert _same(eindex(lp, lab, p), eindex(lp, lab, lab, p))


def test_whitespace_in_pattern():
    lp, lab = _rn(8, 5, 9), _ri(9, (8, 5))
    ref = ref_eindex(lp, lab, "batch seq [batch seq]")
    patterns = [
        "batch  seq [batch seq]",
        "batch\tseq [batch\tseq]",
        "  batch seq [batch seq]  ",
        "batch seq [ batch seq ]",
    ]
    for p in patterns:
        assert _same(eindex(lp, lab, p), ref), repr(p)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cpu_index_on_cuda_array_like_original():
    # [1.5.3] OthelloGPT indexes CUDA probe logprobs with a CPU `state` tensor; the original accepts this
    # (advanced indexing moves the index), so both paths here must too.
    lp, lab = _rn(4, 6, 7).cuda(), _ri(7, (4, 6))
    out = eindex(lp, lab, "b s [b s]")  # gather fast path
    assert out.device == lp.device and torch.equal(out.cpu(), ref_eindex(lp, lab, "b s [b s]").cpu())
    lp2, l1, l2 = _rn(4, 6, 7, 8).cuda(), _ri(7, (4, 6)), _ri(8, (4, 6))
    out2 = eindex(lp2, l1, l2, "b s [b s] [b s]")  # generic path
    assert out2.device == lp2.device and torch.equal(out2.cpu(), ref_eindex(lp2, l1, l2, "b s [b s] [b s]").cpu())
    out3 = eindex(lp, lab, "b s [b s+1]")  # offset fast path
    assert torch.equal(out3.cpu(), ref_eindex(lp, lab, "b s [b s+1]").cpu())


@pytest.mark.parametrize("rhs", ["batch seq-1", "batch seq", "seq-1 batch"])
def test_arrow_states_the_offset_shrink(rhs):
    """'-> batch seq-1' says (and has checked) that seq comes out one shorter; plain 'seq' still works."""
    logprobs, tokens = _rn(3, 6, 5), _ri(5, (3, 6))
    out = eindex(logprobs, tokens, f"batch seq [batch seq+1] -> {rhs}")
    ref = eindex(logprobs, tokens, "batch seq [batch seq+1]")
    assert torch.equal(out, ref if rhs.startswith("batch") else ref.T)


def test_arrow_name_with_a_hyphen_is_still_a_name():
    out = eindex(_rn(3, 6, 5), _ri(5, (3, 6)), "batch seq-len [batch seq-len] -> seq-len batch")
    assert out.shape == (6, 3)
