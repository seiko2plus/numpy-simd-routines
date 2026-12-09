// Minimax polynomials for the normalized sinc on the reduced argument,
//   sinc(r) = sin(pi*r) / (pi*r),  |r| <= 1/2,  t = r^2,
// fitted for relative error with fpminimax. The constant term is fixed to 1.
//
// kPoly:     sinc(r) = 1 + t*Q(t), every coefficient in the working type.
//            Low<> uses it for both types, f64 High<> too, carrying the
//            rounding of 1 + t*Q(t). f32 pins its leading coefficients per
//            FMA mode (see below).
// kWidePoly: f32 High<> evaluates the same form in double.
//
// The arrays hold the coefficients of Q highest degree first, the order
// Horner's scheme consumes them.

// 333/346/368 are recoverable Remez warnings the fits and the constrained
// refits below trip; the driver would treat them as errors.
suppressmessage(346, 333, 368);

f = sin(pi*x) / (pi*x);

// Fits 1 + c1*x^2 + ... + cN*x^(2N) on [pLo, 1/2].
procedure Fit_(pFmt, pDeg, pLo) {
  var mon, fmt, i;
  mon = [||];
  fmt = [||];
  for i from 1 to pDeg do { mon = mon :. (2*i); fmt = fmt :. pFmt; };
  return fpminimax(f, mon, fmt, [pLo; 1/2], relative, floating, 1);
};

// Coefficients pFrom..pTo of pP (in t), highest degree first.
procedure Coefs_(pP, pFrom, pTo) {
  var r, i;
  r = [||];
  for i from pTo to pFrom by -1 do r = r :. coeff(pP, 2*i);
  return r;
};

// Degrees in t. kPoly keeps the fewest terms whose approximation error stays
// well under the rounding of the evaluation; kWidePoly needs it far below half
// an ULP of float, though evaluated in double.
F32 = Fit_(single, 4, 2^-30);
F64 = Fit_(double, 8, 2^-60);
WIDE_F32 = Fit_(double, 5, 2^-30);

I_F32 = [2^-30; 1/2];
// Relative error in ULP at 1 (= 2^-24); guards regeneration against a worse fit.
procedure ErrULP_(pP) { return dirtyinfnorm(pP(x)/f(x) - 1, I_F32) * 2^24; };
Assert(ErrULP_(F32) < 0.11, "f32 free fit error regressed: " @ ErrULP_(F32));

// One f32 ULP at a coefficient's scale.
procedure Ulp_(pC) { return 2^(floor(log2(abs(pC))) - 23); };

// Pin c1 pK1 ULPs off the free fit and refit c2..c4 under the pin, then pin
// c2 pJ2 ULPs off that refit and refit c3, c4. Pins come from exhaustive
// measurement of the compiled Low<> over every f32 in [2^-20, 2^23); no
// analytic criterion sees the rounding of the evaluation.
procedure Pinned_(pK1, pJ2) {
  var vC1, vP2, vC2, vP3;
  vC1 = round(coeff(F32, 2) + pK1 * Ulp_(coeff(F32, 2)), single, RN);
  vP2 = fpminimax(f, [|4, 6, 8|], [|single...|], I_F32, relative, floating,
                  1 + vC1 * x^2);
  vC2 = round(coeff(vP2, 4) + pJ2 * Ulp_(coeff(vP2, 4)), single, RN);
  vP3 = fpminimax(f, [|6, 8|], [|single...|], I_F32, relative, floating,
                  1 + vC1 * x^2 + vC2 * x^4);
  Assert(ErrULP_(vP3) < 0.16, "pinned set (" @ pK1 @ "," @ pJ2 @ ") analytic error drifted");
  return vP3;
};

// Exhaustive worst case, pinned vs free fit, in ulp(exact):
//   FMA:     2.073 (free 2.164)
//   non-FMA: 2.428 (free 2.497)
// The rest is the evaluation's f32 rounding: an exact numerator rounded once,
// then the division, is 1.49. c1 pins scanned over -20..20 (c2 -6..6 for c1
// within 6, -2..4 beyond) peak at these; pinning c3 as well gains nothing. f64 has no such set: pins scored on
// sampled inputs moved the worst case only within the sampling noise.
F32_FMA = Pinned_(1, 2);
F32_NOFMA = Pinned_(2, 2);

Append(
  "template <typename T, bool FMA> inline constexpr char kPoly[] = {};",
  "template <> inline constexpr float kPoly<float, true>[] = " @
  CArrayT(Float32, Coefs_(F32_FMA, 1, 4), 4) @ ";",
  "template <> inline constexpr float kPoly<float, false>[] = " @
  CArrayT(Float32, Coefs_(F32_NOFMA, 1, 4), 4) @ ";",
  "template <bool FMA> inline constexpr double kPoly<double, FMA>[] = " @
  CArrayT(Float64, Coefs_(F64, 1, 8), 4) @ ";",
  "",
  "inline constexpr double kWidePoly[] = " @
  CArrayT(Float64, Coefs_(WIDE_F32, 1, 5), 4) @ ";",
  ""
);

WriteCPPHeader("npsr::sinc::data");
