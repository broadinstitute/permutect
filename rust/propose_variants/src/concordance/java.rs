//! Java's ways with numbers and hash maps, as GATK's Concordance shows them in its outputs: how Java writes doubles,
//! how GATK rounds the summary's ratios, and the order in which a `java.util.HashMap` of strings lists its keys.

/// `Double.toString`, for doubles of at most 10^7 in magnitude, which is all Concordance writes this way: the shortest
/// decimal that reads as the double, with at least one digit after the point, in scientific notation below 10^-3.
/// JDK 17's digits are the shortest for every ratio the summary writes, the thousandths from 0 to 1.
pub fn double_to_string(x: f64) -> String {
    debug_assert!(x.is_nan() || x.abs() < 1e7, "{x} is too large for plain notation");
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x == 0.0 || x.abs() >= 1e-3 {
        let text = format!("{x}");
        return if text.contains('.') { text } else { format!("{text}.0") };
    }
    let text = format!("{x:e}");
    let (mantissa, exponent) = text.split_once('e').expect("Rust writes an exponent");
    let point = if mantissa.contains('.') { "" } else { ".0" };
    format!("{mantissa}{point}E{exponent}")
}

/// `String.format("%.2f", x)`: unlike C, which rounds the double's exact value half to even, Java rounds the double's
/// shortest decimal half up, so that 2.675, whose double is just below it, is written as 2.68
pub fn format_two_decimals(x: f64) -> String {
    if !x.is_finite() {
        return if x.is_nan() {
            "NaN"
        } else if x > 0.0 {
            "Infinity"
        } else {
            "-Infinity"
        }
        .to_string();
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    // the shortest decimal's significant digits, d.ddd, and the power of ten of the first
    let scientific = format!("{:e}", x.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("Rust writes an exponent");
    let mut digits: Vec<u8> = mantissa.bytes().filter(|&byte| byte != b'.').map(|byte| byte - b'0').collect();
    let exponent: i64 = exponent.parse().expect("Rust writes an integer exponent");
    // the number of digits before the point, and of the digits kept, which may be none
    let mut integer_digits = exponent + 1;
    let kept = integer_digits + 2;
    if kept < 0 {
        digits.clear();
    } else if (kept as usize) < digits.len() {
        let round_up = digits[kept as usize] >= 5;
        digits.truncate(kept as usize);
        if round_up {
            let carried = digits.iter_mut().rev().try_for_each(|digit| {
                if *digit == 9 {
                    *digit = 0;
                    Some(())
                } else {
                    *digit += 1;
                    None
                }
            });
            if carried.is_some() {
                digits.insert(0, 1);
                integer_digits += 1;
            }
        }
    }
    // the digits at each power of ten from the integer part's first down to hundredths
    let digit_at = |position: i64| -> u8 {
        let index = integer_digits - 1 - position;
        if index >= 0 && (index as usize) < digits.len() { digits[index as usize] } else { 0 }
    };
    let integer: String = if integer_digits > 0 {
        (0..integer_digits).rev().map(|position| char::from(b'0' + digit_at(position))).collect()
    } else {
        "0".to_string()
    };
    format!("{sign}{integer}.{}{}", digit_at(-1), digit_at(-2))
}

/// `Math.round`: the nearest integer, ties rounding up, with NaN as 0
pub fn round(x: f64) -> i64 {
    if x.is_nan() {
        return 0;
    }
    // x less its floor is exact, where x + 0.5 may round up
    let floor = x.floor();
    (if x - floor >= 0.5 { floor + 1.0 } else { floor }) as i64
}

/// GATK's `MathUtils.roundToNDecimalPlaces`, with which its tables write ratios: `Math.round((x + ulp(x)) * 10^n) /
/// 10^n`, which is zero for NaN
pub fn round_to_decimal_places(x: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    round((x + ulp(x)) * scale) as f64 / scale
}

/// `Math.ulp`: the distance from a double to the next larger in magnitude
fn ulp(x: f64) -> f64 {
    let magnitude = x.abs();
    magnitude.next_up() - magnitude
}

/// `String.hashCode`
fn string_hash_code(text: &str) -> i32 {
    text.encode_utf16().fold(0i32, |hash, unit| hash.wrapping_mul(31).wrapping_add(i32::from(unit)))
}

/// The order in which a `java.util.HashMap` lists the distinct keys put into it in the given order.  A key's bucket
/// is its hash code, with the high half folded into the low, modulo the number of buckets, which starts at 16 and
/// doubles whenever the keys outnumber three quarters of it.  The map lists its buckets in order and the keys of each
/// in the order they were first put.  (HashMap makes a tree of a bucket of more than eight keys once it has 64 buckets,
/// which a VCF header's few filters never fill.)
pub fn hash_map_order<'a>(keys: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    let mut distinct: Vec<&str> = Vec::new();
    for key in keys {
        if !distinct.contains(&key) {
            distinct.push(key);
        }
    }
    let mut buckets = 16;
    while distinct.len() > buckets * 3 / 4 {
        buckets *= 2;
    }
    let bucket = |key: &str| {
        let hash = string_hash_code(key) as u32;
        (hash ^ (hash >> 16)) as usize % buckets
    };
    // a stable sort keeps the keys of a bucket in the order they were put
    distinct.sort_by_key(|key| bucket(key));
    distinct
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubles_are_written_as_java_writes_them() {
        assert_eq!(double_to_string(0.0), "0.0");
        assert_eq!(double_to_string(1.0), "1.0");
        assert_eq!(double_to_string(0.5), "0.5");
        assert_eq!(double_to_string(0.001), "0.001");
        assert_eq!(double_to_string(0.123), "0.123");
        assert_eq!(double_to_string(123.25), "123.25");
        assert_eq!(double_to_string(1e-4), "1.0E-4");
        assert_eq!(double_to_string(1.5e-5), "1.5E-5");
        assert_eq!(double_to_string(f64::NAN), "NaN");
    }

    #[test]
    fn two_decimals_round_the_shortest_decimal_half_up() {
        // JDK 17's results
        for (x, expected) in [
            (0.0, "0.00"),
            (-0.0, "-0.00"),
            (0.005, "0.01"),
            (0.015, "0.02"),
            (0.125, "0.13"),
            (1.005, "1.01"),
            (2.675, "2.68"),
            (45.125, "45.13"),
            (99.995, "100.00"),
            (1e-7, "0.00"),
            (123456.785, "123456.79"),
            (0.30000000000000004, "0.30"),
            (1.0 / 3.0, "0.33"),
            (100.0, "100.00"),
            (12.5, "12.50"),
            (0.0049999, "0.00"),
            (-2.675, "-2.68"),
            (f64::NAN, "NaN"),
        ] {
            assert_eq!(format_two_decimals(x), expected, "{x}");
        }
    }

    #[test]
    fn ratios_round_to_thousandths_as_gatk_rounds_them() {
        assert_eq!(round_to_decimal_places(30745.0 / (30745.0 + 8702.0), 3), 0.779);
        assert_eq!(round_to_decimal_places(972.0 / (972.0 + 296.0), 3), 0.767);
        assert_eq!(round_to_decimal_places(0.0625, 3), 0.063);
        assert_eq!(round_to_decimal_places(1.0, 3), 1.0);
        // 0 / 0
        assert_eq!(round_to_decimal_places(f64::NAN, 3), 0.0);
        assert_eq!((round(0.49999999999999994), round(2.5), round(-2.5), round(-2.6)), (0, 3, -2, -3));
    }

    #[test]
    fn hash_map_order_is_that_of_java() {
        // the eval VCF's filters in its header's order, and the order in which GATK listed them
        let filters = [
            "PASS",
            "hairpin",
            "multiallelic_indel",
            "artifact",
            "seq_error",
            "germline",
            "normal_artifact",
            "contamination",
            "slippage",
            "read_orientation",
        ];
        let java = [
            "artifact",
            "normal_artifact",
            "PASS",
            "multiallelic_indel",
            "germline",
            "hairpin",
            "read_orientation",
            "slippage",
            "seq_error",
            "contamination",
        ];
        assert_eq!(hash_map_order(filters), java);
        assert_eq!(string_hash_code("PASS"), 2448401);
        // a key put twice keeps its first place
        assert_eq!(hash_map_order(["b", "a", "b"]), ["a", "b"]);
    }
}
