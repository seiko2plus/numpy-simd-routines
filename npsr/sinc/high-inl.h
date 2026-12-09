#if defined(NPSR_SINC_HIGH_INL_H_) == defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef NPSR_SINC_HIGH_INL_H_
#undef NPSR_SINC_HIGH_INL_H_
#else
#define NPSR_SINC_HIGH_INL_H_
#endif

#include <cstddef>
#include <iterator>
#include <utility>

#include "npsr/hwy.h"
#include "npsr/sinc/data/approx.h"
#include "npsr/sinc/low-inl.h"  // Horner, HornerImpl, Reduce

HWY_BEFORE_NAMESPACE();

namespace npsr::HWY_NAMESPACE::sinc {

// Low's evaluation in double lanes: the reduction is exact in either format,
// and double's rounding errors vanish in the final demotion. One f32
// reciprocal, refined once in double, stands in for two double divisions.
template <typename V, HWY_IF_F32(TFromV<V>)>
NPSR_INTRIN V High(V x) {
  using namespace hn;
  namespace data = ::npsr::sinc::data;
  const DFromV<V> d;
  const Half<decltype(d)> dh;
  const RepartitionToWide<decltype(d)> dw;
  using VW = Vec<decltype(dw)>;
  V ax, r;
  Reduce(x, ax, r);
  const V rcp = Div(Set(d, 1.0f), ax);
  auto wide = [](VW r, VW ax, VW rcp) -> VW {
    const VW t = Mul(r, r);
    const VW tq = Mul(t, Horner(t, data::kWidePoly));
    const VW num = MulAdd(r, tq, r);
    const VW q0 = Mul(num, rcp);
    return MulAdd(NegMulAdd(q0, ax, num), rcp, q0);
  };
  const VW lo = wide(PromoteLowerTo(dw, r), PromoteLowerTo(dw, ax),
                     PromoteLowerTo(dw, rcp));
  const VW up = wide(PromoteUpperTo(dw, r), PromoteUpperTo(dw, ax),
                     PromoteUpperTo(dw, rcp));
  return Combine(d, DemoteTo(dh, up), DemoteTo(dh, lo));
}

// sinc(r) = S + S_lo, from 1 + t*Q(t) with t = r*r and kPoly's Q, whose last
// Horner step, Q = c1 + t*R(t), is kept as q + q_lo. And
// r / |x| = q0 + rem/|x|, so sinc(x) = q0*S + (q0*S_lo + rem/|x|*S).
template <typename V, HWY_IF_F64(TFromV<V>)>
NPSR_INTRIN V High(V x) {
  using namespace hn;
  namespace data = ::npsr::sinc::data;
  const DFromV<V> d;
  const V one = Set(d, 1.0);
  V ax, r;
  Reduce(x, ax, r);
  const V rcp = Div(one, ax);
  const V q0 = Mul(r, rcp);

  V t, t_lo, q, q_lo, s, s_lo, rem, ret;
  if constexpr (kNativeFMA) {
    t = Mul(r, r);
    t_lo = MulSub(r, r, t);
  } else {
    V h, h_rest;
    SplitMul(r, r, h, h_rest);
    t = Add(h, h_rest);
    t_lo = Add(Sub(h, t), h_rest);
  }
  constexpr auto& kQ = data::kPoly<double, kNativeFMA>;
  constexpr size_t kN = std::size(kQ);
  const V c1 = Set(d, kQ[kN - 1]);
  const V rest = HornerImpl(t, kQ, std::make_index_sequence<kN - 2>());
  // |t*rest| <= 0.21 and |t*q| <= 0.37, so c1 - q and 1 - s are exact
  if constexpr (kNativeFMA) {
    q = MulAdd(rest, t, c1);
    q_lo = MulAdd(rest, t, Sub(c1, q));
    s = MulAdd(t, q, one);
    s_lo = MulAdd(t, q, Sub(one, s));
    rem = NegMulAdd(q0, ax, r);
  } else {
    const V tr = Mul(t, rest);
    q = Add(c1, tr);
    q_lo = Add(Sub(c1, q), tr);
    V h, h_rest;
    SplitMul(t, q, h, h_rest);
    s = Add(one, h);
    s_lo = Add(Add(Sub(one, s), h), h_rest);
    SplitMul(q0, ax, h, h_rest);
    rem = Sub(Sub(r, h), h_rest);
  }
  s_lo = MulAdd(t, q_lo, MulAdd(t_lo, q, s_lo));
  const V corr = MulAdd(q0, s_lo, Mul(Mul(rem, rcp), s));
  if constexpr (kNativeFMA) {
    ret = MulAdd(q0, s, corr);
  } else {
    V h, h_rest;
    SplitMul(q0, s, h, h_rest);
    ret = Add(h, Add(h_rest, corr));
  }
  return ret;
}

}  // namespace npsr::HWY_NAMESPACE::sinc

HWY_AFTER_NAMESPACE();

#endif  // NPSR_SINC_HIGH_INL_H_
