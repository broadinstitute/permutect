//! Numbers as GATK reads and writes them: doubles parsed from VCF text as htsjdk parses them, and doubles written as
//! Java's Double.toString writes them, in the tables of GATK's TableWriter.

use std::borrow::Cow;

/// A double written as Java 17's Double.toString writes it: NaN, Infinity or -Infinity; in decimal notation, with at
/// least one digit after the point, from 10^-3 up to 10^7; and otherwise in scientific notation, such as 3.18471E-5.  The
/// digits are the fewest that read back as the same double, as Java writes them for doubles from 10^-323 to 10^16, which
/// include all allele frequencies.  Java 17 writes some larger doubles, such as 10^23, and the least subnormal double
/// with more digits than needed.
pub fn java_double_to_string(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value.is_infinite() {
        return format!("{sign}Infinity");
    }
    if value == 0.0 {
        return format!("{sign}0.0");
    }
    // Rust writes the fewest digits that read back as the same double, as d.ddde<exponent>
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("Rust writes an exponent");
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    // the value is 0.<digits> times 10 to the power of this
    let decimal_exponent = exponent.parse::<i32>().expect("the exponent is an integer") + 1;
    let length = digits.len() as i32;
    let text = if 0 < decimal_exponent && decimal_exponent < 8 {
        if length <= decimal_exponent {
            format!("{digits}{}.0", "0".repeat((decimal_exponent - length) as usize))
        } else {
            let (whole, fraction) = digits.split_at(decimal_exponent as usize);
            format!("{whole}.{fraction}")
        }
    } else if -3 < decimal_exponent && decimal_exponent <= 0 {
        format!("0.{}{digits}", "0".repeat(-decimal_exponent as usize))
    } else {
        let (first, rest) = digits.split_at(1);
        format!("{first}.{}E{}", if rest.is_empty() { "0" } else { rest }, decimal_exponent - 1)
    };
    format!("{sign}{text}")
}

/// A double of a VCF field as htsjdk's VCFUtils.parseVcfDouble parses it, or None where it throws: Java's
/// Double.parseDouble, which takes decimals with an optional exponent and an optional f, F, d or D suffix, NaN and
/// Infinity, and failing that Inf, Infinity or NaN in any case, with an optional sign.  Java's hexadecimal doubles, such
/// as 0x1p-3, aren't parsed.
pub fn parse_vcf_double(text: &str) -> Option<f64> {
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    let negative = text.starts_with('-');
    if unsigned.eq_ignore_ascii_case("nan") {
        return Some(f64::NAN);
    } else if unsigned.eq_ignore_ascii_case("inf") || unsigned.eq_ignore_ascii_case("infinity") {
        return Some(if negative { f64::NEG_INFINITY } else { f64::INFINITY });
    }
    // Java's decimals have the grammar of Rust's, whose words for infinity and NaN no longer reach it
    let number = match unsigned.strip_suffix(['f', 'F', 'd', 'D']) {
        Some(stripped) if stripped.ends_with(|c: char| c.is_ascii_digit() || c == '.') => &text[..text.len() - 1],
        _ => text,
    };
    if number.contains(|c: char| c.is_ascii_alphabetic() && c != 'e' && c != 'E') {
        return None;
    }
    number.parse().ok()
}

/// A field of a line of a GATK table as GATK's TableWriter writes it with opencsv: in quotes, and with a backslash before
/// each quote and backslash, if it has a quote, a backslash, a tab or a line break
pub fn table_field(field: &str) -> Cow<'_, str> {
    if !field.contains(['"', '\\', '\t', '\n', '\r']) {
        return Cow::Borrowed(field);
    }
    let mut quoted = String::with_capacity(field.len() + 4);
    quoted.push('"');
    for c in field.chars() {
        if c == '"' || c == '\\' {
            quoted.push('\\');
        }
        quoted.push(c);
    }
    quoted.push('"');
    Cow::Owned(quoted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubles_are_written_as_java_writes_them() {
        // what Java 17's Double.toString writes for each
        let cases = [
            (0.5, "0.5"),
            (1.0, "1.0"),
            (100.0, "100.0"),
            (0.001, "0.001"),
            (0.001638, "0.001638"),
            (0.00333333, "0.00333333"),
            (3.4e-5, "3.4E-5"),
            (3.18471e-5, "3.18471E-5"),
            (1e-4, "1.0E-4"),
            (9.99e-4, "9.99E-4"),
            (0.12345678901234567, "0.12345678901234566"),
            (1234567.5, "1234567.5"),
            (9999999.0, "9999999.0"),
            (1e7, "1.0E7"),
            (12345678.0, "1.2345678E7"),
            (1e22, "1.0E22"),
            (1e-323, "1.0E-323"),
            (-0.25, "-0.25"),
            (-2.5e-8, "-2.5E-8"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "Infinity"),
            (f64::NEG_INFINITY, "-Infinity"),
        ];
        for (value, expected) in cases {
            assert_eq!(java_double_to_string(value), expected, "{value:e}");
        }
    }

    #[test]
    fn vcf_doubles_are_parsed_as_htsjdk_parses_them() {
        let parsed = |text: &str| parse_vcf_double(text).map(java_double_to_string);
        for (text, expected) in [
            ("0.5", "0.5"),
            (".5", "0.5"),
            ("5.", "5.0"),
            ("+0.5", "0.5"),
            ("5E-1", "0.5"),
            ("1e-05", "1.0E-5"),
            ("1.5f", "1.5"),
            ("2d", "2.0"),
            ("1e400", "Infinity"),
            ("NaN", "NaN"),
            ("nan", "NaN"),
            ("-NAN", "NaN"),
            ("inf", "Infinity"),
            ("-Inf", "-Infinity"),
            ("+INFINITY", "Infinity"),
            ("0.12345678901234567", "0.12345678901234566"),
        ] {
            assert_eq!(parsed(text).as_deref(), Some(expected), "{text}");
        }
        for text in [".", "", "e5", "1e", "1.5ff", "infinityd", "nanf", "0x1p-3", "1,5", "--1", "0.5 "] {
            assert_eq!(parse_vcf_double(text), None, "{text}");
        }
    }

    #[test]
    fn fields_with_special_characters_are_quoted() {
        assert_eq!(table_field("tumor sample"), "tumor sample");
        assert_eq!(table_field("a\"b\\c"), "\"a\\\"b\\\\c\"");
        assert_eq!(table_field("a\tb"), "\"a\tb\"");
    }
}
