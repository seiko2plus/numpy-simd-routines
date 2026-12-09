// Normalized sinc, sin(pi*x) / (pi*x), with configurable precision:
// 1. Low precision: one rounded numerator, one division, fastest.
// 2. High precision: f32 evaluates in double lanes and f64 carries sinc(r)
//    as S + S_lo; both correct the quotient once. Under 1 ULP.
// Both reduce |x| exactly, so they stay accurate near the nonzero integers,
// where sinc is exactly +0, and need no large-argument path.

#if defined(NPSR_SINC_INL_H_) == defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef NPSR_SINC_INL_H_
#undef NPSR_SINC_INL_H_
#else
#define NPSR_SINC_INL_H_
#endif

#include "npsr/hwy.h"
#include "npsr/precise.h"
#include "npsr/sinc/high-inl.h"
#include "npsr/sinc/low-inl.h"

HWY_BEFORE_NAMESPACE();

namespace npsr::HWY_NAMESPACE {

/**
 * @brief Compute the normalized sinc, sin(pi*x) / (pi*x), of vector elements
 *
 * sinc(±0) = 1, sinc(n) = +0 for every nonzero integer n, sinc(±inf) = +0.
 * Without kNoSpecialCases a NaN gives a quiet NaN; with it, x must not be
 * NaN. With exceptions on, INVALID is raised only for a signaling NaN.
 *
 * @tparam Prec  Precise configuration (e.g., Precise{kLowAccuracy})
 * @tparam V     Highway vector type
 * @param prec   Precise object managing FP environment
 * @param x      Input vector
 * @return       sinc(x) for each element
 */
template <typename Prec, typename V>
NPSR_INTRIN V Sinc(Prec &prec, V x) {
  using namespace hn;
  using T = TFromV<V>;
  const DFromV<V> d;
  const RebindToUnsigned<decltype(d)> du;
  using TU = TFromD<decltype(du)>;
  const auto quiet_bit = Set(du, TU{1} << (hwy::MantissaBits<T>() - 1));
  const V quiet = BitCast(d, quiet_bit);

  const auto is_nan = IsNaN(x);
  V in = x;
  if constexpr (Prec::kSpecialCases) {
    // keeps NaN out of the arithmetic, so it raises no INVALID
    in = IfThenZeroElse(is_nan, x);
  }
  V ret;
  if constexpr (Prec::kLowAccuracy) {
    ret = sinc::Low(in);
  } else {
    ret = sinc::High(in);
  }
  if constexpr (Prec::kSpecialCases) {
    ret = IfThenElse(is_nan, Or(x, quiet), ret);
  }
  if constexpr (Prec::kExceptions) {
    const auto is_quiet = RebindMask(d, TestBit(BitCast(du, x), quiet_bit));
    const auto is_snan = AndNot(is_quiet, is_nan);
    prec.Raise(AllFalse(d, is_snan) ? 0 : FPExceptions::kInvalid);
  }
  return ret;
}

}  // namespace npsr::HWY_NAMESPACE

HWY_AFTER_NAMESPACE();

#endif  // NPSR_SINC_INL_H_
