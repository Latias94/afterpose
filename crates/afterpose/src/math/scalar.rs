//! Scalar transcendental and numerical guard routing (`libm` vs `std`).

/// Default numerical epsilon for length/determinant checks.
pub const EPS: f32 = 1.0e-6;
/// Default squared epsilon for squared-length checks.
pub const EPS_SQ: f32 = 1.0e-12;
/// Software deadzone threshold preventing spring/damper decays from entering subnormal range.
pub const DEADZONE_EPS: f32 = 1.0e-6;

/// Magnitude with the sign bit cleared, including for negative zero.
#[inline]
pub fn abs(x: f32) -> f32 {
    x.abs()
}

/// Bound `x` to the ordered interval `[min, max]`. NaN and both infinities map to `min`.
#[inline]
pub fn clamp(x: f32, min: f32, max: f32) -> f32 {
    if !x.is_finite() {
        return min;
    }
    if x < min {
        min
    } else if x > max {
        max
    } else {
        x
    }
}

/// Software deadzone: flushes tiny residual magnitudes to exact `0.0` before they can
/// decay into IEEE-754 subnormals (`< 1.175e-38`) and diverge under FTZ/DAZ FPU modes.
#[inline]
pub fn deadzone(x: f32, threshold: f32) -> f32 {
    if !x.is_finite() || abs(x) < threshold {
        0.0
    } else {
        x
    }
}

/// Divide finite values, returning `fallback` for a denominator of magnitude at most [`EPS_SQ`] or
/// any non-finite operand or quotient.
#[inline]
pub fn safe_div(num: f32, denom: f32, fallback: f32) -> f32 {
    if !num.is_finite() || !denom.is_finite() || abs(denom) <= EPS_SQ {
        fallback
    } else {
        let q = num / denom;
        if q.is_finite() { q } else { fallback }
    }
}

/// Positive square root. Non-positive and non-finite inputs yield zero.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn sqrt(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    #[cfg(feature = "libm")]
    {
        libm::sqrtf(x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.sqrt()
    }
}

/// Double-precision square root with the same zero fallback as [`sqrt`].
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn sqrt_f64(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    #[cfg(feature = "libm")]
    {
        libm::sqrt(x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.sqrt()
    }
}

/// Sine of an angle in radians.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn sin(x: f32) -> f32 {
    #[cfg(feature = "libm")]
    {
        libm::sinf(x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.sin()
    }
}

/// Cosine of an angle in radians.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn cos(x: f32) -> f32 {
    #[cfg(feature = "libm")]
    {
        libm::cosf(x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.cos()
    }
}

/// Sine and cosine of the same radian angle, in that order.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn sin_cos(x: f32) -> (f32, f32) {
    #[cfg(feature = "libm")]
    {
        libm::sincosf(x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.sin_cos()
    }
}

/// Tangent of an angle in radians, unbounded near odd multiples of π/2.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn tan(x: f32) -> f32 {
    #[cfg(feature = "libm")]
    {
        libm::tanf(x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.tan()
    }
}

/// Principal arcsine in radians after clamping to `[-1, 1]`. Non-finite inputs map to −π/2.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn asin(x: f32) -> f32 {
    let c = clamp(x, -1.0, 1.0);
    #[cfg(feature = "libm")]
    {
        libm::asinf(c)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        c.asin()
    }
}

/// Principal arccosine in radians after clamping to `[-1, 1]`. Non-finite inputs map to π.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn acos(x: f32) -> f32 {
    let c = clamp(x, -1.0, 1.0);
    #[cfg(feature = "libm")]
    {
        libm::acosf(c)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        c.acos()
    }
}

/// Principal arctangent of a slope in radians, in `[-π/2, π/2]`.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn atan(x: f32) -> f32 {
    #[cfg(feature = "libm")]
    {
        libm::atanf(x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.atan()
    }
}

/// Signed angle in radians from +X to `(x, y)`, preserving the quadrant.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn atan2(y: f32, x: f32) -> f32 {
    #[cfg(feature = "libm")]
    {
        libm::atan2f(y, x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        y.atan2(x)
    }
}

/// Natural exponential, which can overflow to positive infinity.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn exp(x: f32) -> f32 {
    #[cfg(feature = "libm")]
    {
        libm::expf(x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.exp()
    }
}

/// Natural logarithm. Zero yields negative infinity and negative inputs yield NaN.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn ln(x: f32) -> f32 {
    #[cfg(feature = "libm")]
    {
        libm::logf(x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.ln()
    }
}

/// Raise `x` to the power `y`. A negative base with a finite nonintegral exponent yields NaN.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn powf(x: f32, y: f32) -> f32 {
    #[cfg(feature = "libm")]
    {
        libm::powf(x, y)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.powf(y)
    }
}

/// Greatest integer no larger than `x`, represented as a float.
#[inline]
#[allow(clippy::disallowed_methods)]
pub fn floor(x: f32) -> f32 {
    #[cfg(feature = "libm")]
    {
        libm::floorf(x)
    }
    #[cfg(all(feature = "std", not(feature = "libm")))]
    {
        x.floor()
    }
}

#[test]
fn safe_div_rejects_overflow() {
    assert_eq!(safe_div(f32::MAX, 0.5, 0.0), 0.0);
}
