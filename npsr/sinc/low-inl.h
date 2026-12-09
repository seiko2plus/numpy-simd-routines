#if defined(NPSR_SINC_LOW_INL_H_) == defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef NPSR_SINC_LOW_INL_H_
#undef NPSR_SINC_LOW_INL_H_
#else
#define NPSR_SINC_LOW_INL_H_
#endif

#include <cstddef>
#include <utility>

#include "npsr/hwy.h"
#include "npsr/sinc/data/approx.h"

HWY_BEFORE_NAMESPACE();

namespace npsr::HWY_NAMESPACE::sinc {

template <typename V, typename T, size_t N, size_t... I>
NPSR_INTRIN V HornerImpl(V t, const T (&c)[N], std::index_sequence<I...>) {
  using namespace hn;
  const DFromV<V> d;
  V q = Set(d, c[0]);
  ((q = MulAdd(q, t, Set(d, c[I + 1]))), ...);
  return q;
}

// Unrolled at compile time: with -ftrapping-math compilers keep the loop.
template <typename V, typename T, size_t N>
NPSR_INTRIN V Horner(V t, const T (&c)[N]) {
  return HornerImpl(t, c, std::make_index_sequence<N - 1>());
}

// |x| = n + r exactly, with n = rint(|x|), |r| <= 1/2 and the sign (-1)^n
// folded into r, so sinc(x) = sinc(r) * r / |x|. |x| is clamped to
// [2^-30, 2^(p-1)]: below, sinc rounds to 1, and r = |x| makes r / |x| = 1
// with no branch for n == 0; above, every float is an integer, so huge and
// infinite x give r = 0, hence +0. x must not be NaN.
template <typename V>
NPSR_INTRIN void Reduce(V x, V& ax, V& r) {
  using namespace hn;
  using T = TFromV<V>;
  const DFromV<V> d;
  const RebindToUnsigned<decltype(d)> du;
  const V int_min = Set(d, T(1) / hwy::Epsilon<T>());
  ax = Clamp(Abs(x), Set(d, T(0x1p-30)), int_min);
  // ax + 2^(p-1) rounds to the nearest even integer, and its lowest
  // mantissa bit is the parity of n
  const V big = Add(ax, int_min);
  const V n = Sub(big, int_min);
  const V odd = BitCast(d, ShiftLeft<sizeof(T) * 8 - 1>(BitCast(du, big)));
  // + 0 turns -0 at odd integers into +0
  r = Add(Xor(Sub(ax, n), odd), Zero(d));
}

// sinc(x) = (r + r*t*Q(t)) / |x|, rounded at each step and divided once.
template <typename V>
NPSR_INTRIN V Low(V x) {
  using namespace hn;
  using T = TFromV<V>;
  V ax, r;
  Reduce(x, ax, r);
  const V t = Mul(r, r);
  const V tq = Mul(t, Horner(t, ::npsr::sinc::data::kPoly<T, kNativeFMA>));
  return Div(MulAdd(r, tq, r), ax);
}

}  // namespace npsr::HWY_NAMESPACE::sinc

HWY_AFTER_NAMESPACE();

#endif  // NPSR_SINC_LOW_INL_H_
