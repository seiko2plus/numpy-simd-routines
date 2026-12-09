"""Normalized sinc, ``sin(pi*x) / (pi*x)``: accuracy, IEEE specials and fenv
discipline.

Bounds
------

========  =======  =======
Accuracy  float32  float64
========  =======  =======
High      1 ULP    1 ULP
Low       3 ULP    3 ULP
========  =======  =======

The hard inputs
---------------

The kernel splits ``|x| = n + r`` exactly, with ``n = rint(|x|)`` and
``|r| <= 1/2``, then divides ``r * sinc(r)`` by ``|x|``. The error peaks where
``|r|`` is near 1/2 and the result is relatively largest for its ``n``, so the
tests aim at the half-integers, and at the integers, where the result goes
through an exact zero.

- ``test_random``: random inputs, log-uniform so every binade gets the same
  share, split into 8 binade groups. A new seed on every run.
- ``test_grid``: per binade from 1/2 up to ``2**(p-1)``, past which every
  float is an integer, random half-integers and integers with their ±2 ULP
  neighbors and both signs.
- ``test_worst_adaptive`` (float64): starts from the grid and hill-climbs:
  score against the oracle, keep the worst 512, probe ±3 ULP around them and
  add fresh random inputs, 128 rounds. The winners are then checked with
  their ±2 ULP neighbors and both signs.
- ``test_basic``: small half-integers and integers, the cutover to the
  integers at ``2**(p-1)``, the smallest normal and subnormal and the largest
  float, their ±2 ULP neighbors and both signs.
- ``test_exhaustive`` (float32): every float, with ``f(-x) == f(x)``.

Both dtypes: bit-exact
----------------------

- ``test_parity``: ``f(-x) == f(x)``.
- ``test_tiny``: ±0, subnormals and anything below ``sqrt(eps) / 8``, where
  ``(pi*x)**2 / 6`` is under a quarter ULP of 1, give 1.
- ``test_integers``: every nonzero integer, up to the largest float, and ±inf
  give +0.
- ``test_special``: qNaN and sNaN give a quiet NaN, inf gives +0, and ±0 and
  subnormals in the same vectors still give 1.
- ``test_context``: each result depends on its input alone: the same bits when
  the element is computed by itself, in a block at any lane or next to any
  neighbor.
- ``test_fp_errors``: across normals, zeros, subnormals, NaNs, inf and a mix
  of them, the only flag raised is ``INVALID``, and only when there is an sNaN
  in the input.
"""

import functools
from itertools import product
from typing import Any, ClassVar

import numpy as np
import numpy_sr as sr
from numpy_sr import utils
from numpy_sr.testing import assert_bits, assert_ulp, ulp_error
from pytest import fixture, mark, param


class TestSinc:
    operation = "sinc"

    rand: utils.Rand
    oracle: Any
    targets: list
    accuracies: list

    BOUNDS: ClassVar[dict] = {
        sr.Accuracy.High: {np.float32: 1.0, np.float64: 1.0},
        sr.Accuracy.Low: {np.float32: 3.0, np.float64: 3.0},
    }
    DTYPES = (np.float32, np.float64)
    # Odd, so the last vector of the bit-exact and fenv blocks is partial on
    # every target: 7 lanes at 8 lanes or more, 3 at 4, 1 at 2.
    MIN_BLOCK = 4096 + 7
    MAX_BLOCK = 2**16
    GROUPS = 8
    # Grid points per binade, half-integers and integers each.
    GRID = 256
    HUNT_ROUNDS = 128
    HUNT_KEEP = 512
    HUNT_RADIUS = 3
    MAX_LANES = 64

    @fixture(autouse=True)
    def _tools(self, rand, oracle, targets, accuracies):
        self.rand, self.oracle = rand, oracle
        self.targets, self.accuracies = targets, accuracies

    def kernel(self, target, accuracy):
        return functools.partial(target.sinc, accuracy=accuracy)

    def ref(self, x):
        return self.oracle.sinc(x)

    def verify(self, target, accuracy, x, ref):
        """Score against the bound; |sinc| <= 1 everywhere."""
        __tracebackhide__ = True
        return assert_ulp(
            target.sinc,
            x,
            ref,
            self.BOUNDS[accuracy][x.dtype.type],
            accuracy=accuracy,
            limits=(-1, 1),
        )

    def combos(self, dtype):
        name = np.dtype(dtype).name
        pairs = product(self.targets, self.accuracies)
        return [
            (t, a) for t, a in pairs if name in t.DTYPES and hasattr(t, self.operation)
        ]

    @classmethod
    def group(cls, dtype, group):
        return utils.binades(dtype, subnormals=True)[group :: cls.GROUPS]

    @staticmethod
    def top(dtype) -> int:
        """p - 1: from 2**(p-1) on every float is an integer."""
        return np.finfo(dtype).nmant

    def grid(self, dtype, per_binade):
        """Random half-integers and integers in each binade [2**e, 2**(e+1))
        for e from -1 to p - 2, exact in `dtype`."""
        gen = np.random.default_rng(list(self.rand.seed))
        points = []
        for e in range(-1, self.top(dtype)):
            lo, hi = 2.0**e, 2.0 ** (e + 1)
            n = gen.integers(int(lo), int(hi), size=per_binade)
            points += [n + 0.5, n.astype(np.float64)]
        x = np.concatenate(points)
        return x[x >= 0.5].astype(dtype)

    @classmethod
    def basic(cls, dtype) -> np.ndarray:
        fi = np.finfo(dtype)
        top = 2.0 ** cls.top(dtype)
        named = [0.5, 1.0, 1.5, 2.0, 2.5, 10.5, 20.5, 100.5, top / 2 + 0.5]
        named += [top, 2 * top, fi.tiny, fi.smallest_subnormal, fi.max]
        x = utils.ulp_neighbors(np.array(named, dtype=dtype))
        return utils.both_signs(x[x > 0])

    def hunt_worst(self, combos, dtype, seeds):
        """Hill-climb the ULP landscape: score vs the oracle, keep top-KEEP, probe."""
        binades = utils.binades(dtype)
        centers = pool = np.asarray(seeds, dtype=dtype)
        for _ in range(self.HUNT_ROUNDS):
            fresh = self.rand(dtype, binades, self.MAX_BLOCK, sign=utils.Rand.POSITIVE)
            pool = np.concatenate([pool, fresh])
            pool = np.unique(pool[np.isfinite(pool) & (pool > 0)])
            ref = self.ref(pool)
            tops = []
            for target, accuracy in combos:
                err = np.abs(ulp_error(self.kernel(target, accuracy)(pool), ref))
                tops.append(pool[np.argsort(-err, kind="stable")[: self.HUNT_KEEP]])
            centers = np.unique(np.concatenate(tops))
            near = utils.ulp_neighbors(centers, self.HUNT_RADIUS)
            pool = np.concatenate([centers, near])
        return centers

    @mark.parametrize("dtype", DTYPES)
    def test_basic(self, target, accuracy, dtype):
        x = self.basic(dtype)
        self.verify(target, accuracy, x, self.ref(x))

    @mark.parametrize("dtype", DTYPES)
    def test_grid(self, target, accuracy, dtype):
        x = utils.both_signs(utils.ulp_neighbors(self.grid(dtype, self.GRID)))
        self.verify(target, accuracy, x, self.ref(x))

    @mark.parametrize("dtype", DTYPES)
    @mark.parametrize("group", range(GROUPS))
    def test_random(self, target, accuracy, dtype, group):
        x = self.rand(dtype, self.group(dtype, group), self.MAX_BLOCK)
        self.verify(target, accuracy, x, self.ref(x))

    @mark.parametrize("dtype", [np.float64])
    def test_worst_adaptive(self, dtype):
        """`hunt_worst` seeded from the grid, +-2 ULP window at the end."""
        combos = self.combos(dtype)
        champions = self.hunt_worst(combos, dtype, self.grid(dtype, 16))
        x = utils.both_signs(utils.ulp_neighbors(champions, radius=2))
        ref = self.ref(x)
        for target, accuracy in combos:
            self.verify(target, accuracy, x, ref)

    @mark.exhaustive
    @mark.parametrize("group", range(GROUPS))
    @mark.parametrize("dtype", [np.float32])
    def test_exhaustive(self, dtype, group):
        """Every float of binade group `group`, scored for x >= 0; on an NPSR
        target, sinc(-x) must equal sinc(x) bit for bit."""
        combos = self.combos(dtype)
        for lo, hi in self.group(dtype, group):
            x = utils.float_range(dtype, lo, hi)
            ref = self.ref(x)
            for target, accuracy in combos:
                got = self.verify(target, accuracy, x, ref)
                if not target.IS_REFERENCE:
                    where = f"on {target.NAME} {accuracy.name}"
                    assert_bits(
                        self.kernel(target, accuracy)(-x),
                        got,
                        -x,
                        f"sinc(-x) parity {where}",
                    )
            del x, ref

    @mark.parametrize("dtype", DTYPES)
    def test_parity(self, npsr_target, accuracy, dtype):
        """Even: sinc(-x) must equal sinc(x) bit for bit."""
        op = self.kernel(npsr_target, accuracy)
        x = self.rand(
            dtype,
            utils.binades(dtype),
            self.MIN_BLOCK,
            sign=utils.Rand.POSITIVE,
            subnormal=0.25,
        )
        assert_bits(op(-x), op(x), -x, "sinc(-x) parity")

    @mark.parametrize("dtype", DTYPES)
    def test_tiny(self, npsr_target, accuracy, dtype):
        """Below sqrt(eps) / 8, sinc(x) == 1 bit-exactly."""
        cap = np.sqrt(np.finfo(dtype).eps) / 8
        tiny = np.finfo(dtype).smallest_subnormal
        x = self.rand(dtype, [(tiny, cap)], self.MIN_BLOCK, subnormal=0.5, zero=0.1)
        x = np.concatenate([x, np.array([cap, -cap], dtype)])
        got = self.kernel(npsr_target, accuracy)(x)
        assert_bits(got, np.ones_like(x), x, "sinc tiny identity")

    @mark.parametrize("dtype", DTYPES)
    def test_integers(self, npsr_target, accuracy, dtype):
        """Nonzero integers, small and huge, and ±inf give +0 bit-exactly."""
        gen = np.random.default_rng(list(self.rand.seed))
        small = np.arange(1, 4097, dtype=np.float64)
        # log-uniform from 2**12 to the largest float, rounded to integers
        top = np.log2(float(np.finfo(dtype).max))
        large = np.rint(2.0 ** gen.uniform(12, top, self.MIN_BLOCK))
        x = np.concatenate([small, large]).astype(dtype)
        x = np.concatenate([utils.both_signs(x), np.array([np.inf, -np.inf], dtype)])
        got = self.kernel(npsr_target, accuracy)(x)
        assert_bits(got, np.zeros_like(x), x, "sinc of an integer")

    @mark.parametrize("dtype", DTYPES)
    def test_special(self, npsr_target, accuracy, dtype):
        """Specials scattered through a normal block: qNaN and sNaN give a quiet
        NaN, inf gives +0, and ±0 and subnormals still give 1 bit-exactly."""
        specials = dict.fromkeys(("zero", "subnormal", "qnan", "snan", "inf"), 0.15)
        x = self.rand(dtype, utils.binades(dtype), self.MIN_BLOCK, **specials)
        got = self.kernel(npsr_target, accuracy)(x)
        nan = np.isnan(x)
        assert np.isnan(got[nan]).all(), "sinc: NaN input -> non-NaN"
        assert not utils.is_snan(got[nan]).any(), "sinc: NaN input -> sNaN"
        inf = np.isinf(x)
        assert_bits(got[inf], np.zeros_like(x[inf]), x[inf], "sinc(±inf)")
        small = np.isfinite(x) & (np.abs(x) < np.finfo(dtype).tiny)
        assert_bits(got[small], np.ones_like(x[small]), x[small], "sinc sub-tiny")

    @mark.parametrize("dtype", DTYPES)
    def test_context(self, npsr_target, accuracy, dtype):
        """Each result depends on its input alone: the same bits when the element
        is computed by itself, in a block at any lane or next to any neighbor."""
        op = self.kernel(npsr_target, accuracy)
        mix = dict.fromkeys(("subnormal", "zero", "qnan", "inf"), 0.1)
        x = self.rand(dtype, utils.binades(dtype), self.MIN_BLOCK, **mix)
        block = op(x)
        alone = np.concatenate([op(x[i : i + 1]) for i in range(x.size)])
        assert_bits(block, alone, x, "sinc in a block vs alone")
        for k in range(1, self.MAX_LANES + 1):
            assert_bits(op(x[k:]), block[k:], x[k:], f"sinc shifted by {k}")

    @mark.parametrize("dtype", DTYPES)
    @mark.parametrize(
        "specials",
        [
            param({}, id="normals"),
            param({"zero": 1.0}, id="zeros"),
            param({"subnormal": 1.0}, id="subnormals"),
            param({"qnan": 1.0}, id="qnan"),
            param({"snan": 1.0}, id="snan"),
            param({"inf": 1.0}, id="inf"),
            param({"subnormal": 0.1, "qnan": 0.1, "snan": 0.1, "inf": 0.1}, id="mixed"),
        ],
    )
    def test_fp_errors(self, npsr_target, accuracy, dtype, specials):
        """fenv discipline: spurious flags suppressed, INVALID set only for
        sNaN."""
        x = self.rand(dtype, utils.binades(dtype), self.MIN_BLOCK, **specials)
        with sr.FPEnv() as f:
            self.kernel(npsr_target, accuracy)(x)
        assert f.errors == (sr.FPEnv.INVALID if utils.is_snan(x).any() else 0)
