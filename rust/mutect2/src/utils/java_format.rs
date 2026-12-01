//! Numbers written as Java writes them, for outputs that GATK's tools and Permutect read.

/// A double as Java's `Double.toString` writes it: the shortest digits that identify it, with at least one digit after
/// the point, in scientific notation such as 3.5E-4 or 2.8E9 outside [0.001, 10,000,000)
pub fn java_double(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    } else if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    let magnitude = value.abs();
    if magnitude == 0.0 || (1e-3..1e7).contains(&magnitude) {
        return format!("{value:?}");
    }
    let (digits, exponent) = decimal_digits(value);
    let sign = if value < 0.0 { "-" } else { "" };
    let (first, rest) = digits.split_at(1);
    let rest = if rest.is_empty() { "0" } else { rest };
    format!("{sign}{first}.{rest}E{exponent}")
}

/// A number with a fixed number of decimal places, as Java's `String.format("%.Nf")` writes it: rounded half up from the
/// shortest decimal digits that identify the double, rather than from its exact binary value, so that 0.125 becomes
/// 0.13 and 2.675 becomes 2.68, and with the sign of negative numbers that round to zero, including -0.0.
pub fn java_fixed(value: f64, places: usize) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value.is_infinite() {
        return format!("{sign}Infinity");
    }
    // the value is 0.d1d2d3... times 10 to the power `exponent`
    let (digits, power) = decimal_digits(value);
    let mut digits: Vec<u8> = digits.bytes().map(|digit| digit - b'0').collect();
    let mut exponent = power + 1;

    // keep the digits before the last decimal place, rounding half up on the first digit dropped
    let kept = exponent + places as i64;
    if kept < 0 {
        digits.clear();
    } else if (kept as usize) < digits.len() {
        let kept = kept as usize;
        let round_up = digits[kept] >= 5;
        digits.truncate(kept);
        if round_up {
            match digits.iter().rposition(|&digit| digit < 9) {
                Some(last) => {
                    digits[last] += 1;
                    digits.truncate(last + 1);
                }
                None => {
                    digits = vec![1];
                    exponent += 1;
                }
            }
        }
    }

    let digit_at = |position: i64| {
        let digit = usize::try_from(position).ok().and_then(|position| digits.get(position)).copied().unwrap_or(0);
        char::from(b'0' + digit)
    };
    let integer: String = if exponent <= 0 { "0".to_string() } else { (0..exponent).map(digit_at).collect() };
    let fraction: String = (exponent..exponent + places as i64).map(digit_at).collect();
    if places == 0 { format!("{sign}{integer}") } else { format!("{sign}{integer}.{fraction}") }
}

/// The shortest decimal digits that identify the magnitude of a finite double, without a point, and the power of ten of
/// the first digit's place: 35 and -5 for -0.000035
fn decimal_digits(value: f64) -> (String, i64) {
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("scientific notation has an exponent");
    (mantissa.replace('.', ""), exponent.parse().expect("an integer exponent"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubles_as_java_writes_them() {
        assert_eq!(java_double(83277.0), "83277.0");
        assert_eq!(java_double(0.02), "0.02");
        assert_eq!(java_double(0.001), "0.001");
        assert_eq!(java_double(0.0), "0.0");
        assert_eq!(java_double(-0.0), "-0.0");
        assert_eq!(java_double(9_999_999.5), "9999999.5");
        assert_eq!(java_double(1e7), "1.0E7");
        assert_eq!(java_double(2_834_567_890.0), "2.83456789E9");
        assert_eq!(java_double(3.18471e-5), "3.18471E-5");
        assert_eq!(java_double(-0.0002), "-2.0E-4");
        assert_eq!(java_double(f64::NAN), "NaN");
        assert_eq!(java_double(f64::NEG_INFINITY), "-Infinity");
    }

    #[test]
    fn java_fixed_point() {
        let cases: &[(f64, usize, &str)] = &[
            (0.0, 3, "0.000"),
            (-0.0, 3, "-0.000"),
            (0.125, 2, "0.13"),
            (0.375, 2, "0.38"),
            (2.675, 3, "2.675"),
            (2.675, 2, "2.68"),
            (-0.0005, 3, "-0.001"),
            (0.0004, 3, "0.000"),
            (-1e-10, 3, "-0.000"),
            (9.995, 2, "10.00"),
            (0.996, 2, "1.00"),
            (123456789.125, 3, "123456789.125"),
            (1e20, 3, "100000000000000000000.000"),
            (-68.7329, 3, "-68.733"),
            (5e-324, 3, "0.000"),
            (7.0, 0, "7"),
            (f64::NAN, 3, "NaN"),
            (f64::NEG_INFINITY, 3, "-Infinity"),
        ];
        for &(value, places, expected) in cases {
            assert_eq!(java_fixed(value, places), expected, "{value} to {places} places");
        }
        // the variant features are floats, whose widening to doubles changes the rounding: 2.675f is 2.67499995...
        assert_eq!(java_fixed(2.675f32 as f64, 2), "2.67");
        assert_eq!(java_fixed(1e20f32 as f64, 2), "100000002004087730000.00");
    }
}
