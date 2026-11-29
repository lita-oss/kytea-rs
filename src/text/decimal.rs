use super::invalid;

use std::io::{self, Write};
use std::str;

/// Writes a confidence using the original KyTea significant-digit precision.
pub(crate) fn write_decimal(dst: &mut impl Write, value: f64) -> io::Result<()> {
    // Upstream configures streams before the quantization setting is in scope.
    write_decimal_with_precision(dst, value, 6)
}

/// Writes a number in KyTea's general decimal format with 1 to 17 significant digits.
pub fn write_decimal_with_precision<W: Write>(
    dst: &mut W,
    value: f64,
    precision: usize,
) -> io::Result<()> {
    if value.is_sign_negative() {
        dst.write_all(b"-")?;
    }
    if value.is_nan() {
        return dst.write_all(b"nan");
    }
    if value.is_infinite() {
        return dst.write_all(b"inf");
    }

    // A rounded mantissa of at most 17 digits and the exponent of a finite
    // f64 need at most 23 bytes in Rust's lower exponential format.
    let precision = precision.clamp(1, 17);
    let mut scratch = [0; 24];
    let mut output = &mut scratch[..];
    let after_point = precision - 1;
    write!(output, "{:.after_point$e}", value.abs())?;
    let length = 24usize
        .checked_sub(output.len())
        .ok_or_else(|| invalid("KyTea decimal buffer length overflow"))?;
    let rounded =
        str::from_utf8(scratch.get(..length).unwrap_or_default()).map_err(io::Error::other)?;
    let (mantissa, exponent) = rounded
        .split_once('e')
        .ok_or_else(|| invalid("Missing exponent in rounded KyTea decimal"))?;
    let exponent: i32 = exponent.parse().map_err(io::Error::other)?;
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let fraction = fraction.trim_end_matches('0').as_bytes();

    if exponent < -4 || exponent >= precision as i32 {
        dst.write_all(whole.as_bytes())?;
        if !fraction.is_empty() {
            dst.write_all(b".")?;
            dst.write_all(fraction)?;
        }
        return write!(dst, "e{exponent:+03}");
    }
    if exponent < 0 {
        dst.write_all(b"0.")?;
        let zeros = exponent.unsigned_abs().saturating_sub(1);
        for _ in 0..zeros {
            dst.write_all(b"0")?;
        }
        dst.write_all(whole.as_bytes())?;
        return dst.write_all(fraction);
    }

    let exponent = exponent as usize;
    dst.write_all(whole.as_bytes())?;
    if let Some((integer, fractional)) = fraction.split_at_checked(exponent) {
        dst.write_all(integer)?;
        if !fractional.is_empty() {
            dst.write_all(b".")?;
            dst.write_all(fractional)?;
        }
    } else {
        dst.write_all(fraction)?;
        for _ in fraction.len()..exponent {
            dst.write_all(b"0")?;
        }
    }
    Ok(())
}

pub(crate) fn parse_decimal(input: &[u8]) -> io::Result<f64> {
    fn space(byte: u8) -> bool {
        matches!(byte, b'\t'..=b'\r' | b' ')
    }

    let bytes = input.trim_ascii_start();
    let bytes = bytes
        .iter()
        .position(|&byte| !space(byte))
        .and_then(|start| bytes.get(start..))
        .unwrap_or_default();
    let (negative, unsigned) = match bytes {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        _ => (false, bytes),
    };
    let prefix = unsigned.get(..3);

    let value = if prefix.is_some_and(|value| value.eq_ignore_ascii_case(b"inf")) {
        f64::INFINITY
    } else if prefix.is_some_and(|value| value.eq_ignore_ascii_case(b"nan")) {
        let payload = unsigned.get(3..).and_then(nan_payload).unwrap_or(0);
        let quiet_nan_bits = 0x7ff8_0000_0000_0000;
        f64::from_bits(quiet_nan_bits | (payload & 0x0007_ffff_ffff_ffff))
    } else if let Some(hex) = unsigned
        .strip_prefix(b"0x")
        .or_else(|| unsigned.strip_prefix(b"0X"))
        && let Some(value) = parse_hex(hex)
    {
        value
    } else if let Some((digits, rest)) = significand(unsigned, u8::is_ascii_digit) {
        let rest = exponent_suffix(rest, b'e');
        let prefix_len = unsigned.len().saturating_sub(rest.len()).max(digits);
        let prefix = unsigned.get(..prefix_len).unwrap_or_default();
        let prefix = str::from_utf8(prefix).map_err(io::Error::other)?;
        prefix.parse().map_err(io::Error::other)?
    } else {
        return Err(invalid(format!(
            "Bad floating-point value '{}'",
            String::from_utf8_lossy(input)
        )));
    };
    Ok(if negative { -value } else { value })
}

fn significand(bytes: &[u8], is_digit: impl Fn(&u8) -> bool) -> Option<(usize, &[u8])> {
    let before = bytes.iter().take_while(|byte| is_digit(byte)).count();
    let rest = bytes.get(before..)?;
    if let Some(after_point) = rest.strip_prefix(b".") {
        let after = after_point.iter().take_while(|byte| is_digit(byte)).count();
        (before != 0 || after != 0).then_some((before, after_point.get(after..)?))
    } else {
        (before != 0).then_some((before, rest))
    }
}

fn exponent_suffix(bytes: &[u8], exponent: u8) -> &[u8] {
    let [marker, rest @ ..] = bytes else {
        return bytes;
    };
    if marker.to_ascii_lowercase() != exponent {
        return bytes;
    }
    let rest = match rest {
        [b'+' | b'-', rest @ ..] => rest,
        _ => rest,
    };
    let digits = rest.iter().take_while(|byte| byte.is_ascii_digit()).count();
    if digits == 0 {
        bytes
    } else {
        rest.get(digits..).unwrap_or_default()
    }
}

fn parse_hex(bytes: &[u8]) -> Option<f64> {
    let (before_point, rest) = significand(bytes, u8::is_ascii_hexdigit)?;
    let mantissa_len = bytes.len().checked_sub(rest.len())?;
    let mantissa = bytes.get(..mantissa_len)?;
    let exp_rest = exponent_suffix(rest, b'p');
    let consumed = rest.len().checked_sub(exp_rest.len())?;
    let exponent = if consumed == 0 {
        0
    } else {
        let prefix = rest.get(1..consumed)?;
        let prefix = str::from_utf8(prefix).ok()?;
        prefix.parse::<i64>().unwrap_or_else(|_| {
            if prefix.starts_with('-') {
                i64::MIN
            } else {
                i64::MAX
            }
        })
    };
    let before_point = i64::try_from(before_point).ok()?;

    let mut mantissa = mantissa
        .iter()
        .filter(|&&b| b != b'.')
        .map(|&b| char::from(b).to_digit(16).unwrap_or_default())
        .enumerate();
    let Some((start, first)) = mantissa.find(|(_, digit)| *digit != 0) else {
        return Some(0.0);
    };
    let start = i64::try_from(start).ok()?;
    let nibble_scale = before_point.saturating_sub(start).saturating_sub(1);
    let first_bit = i64::from(first.ilog2());
    let exponent = exponent
        .saturating_add(nibble_scale.saturating_mul(4))
        .saturating_add(first_bit);

    // At most 16 hex digits fit in 64 bits. Keep the leading digits and
    // record whether the remaining digits contain any nonzero bit.
    let packed = mantissa
        .by_ref()
        .take(15)
        .fold(u64::from(first), |acc, (_, digit)| {
            acc << 4 | u64::from(digit)
        });
    let sticky = mantissa.any(|(_, digit)| digit != 0);

    if exponent > 1023 {
        return Some(f64::INFINITY);
    }
    if exponent < -1075 {
        return Some(0.0);
    }

    // The first hex digit is nonzero, so this left shift is below 64.
    let aligned = packed << packed.leading_zeros();
    let round_bit = 1u64 << 63;
    if exponent == -1075 {
        return Some(f64::from_bits(u64::from(aligned > round_bit || sticky)));
    }

    let significant_bits = if exponent >= -1022 {
        53
    } else {
        exponent + 1075
    };
    let dropped = 64 - significant_bits;
    // For -1074 <= exponent <= 1023, dropped is between 11 and 63.
    let significant = aligned >> dropped;
    let halfway = 1u64 << (dropped - 1);
    let discarded = aligned & ((1u64 << dropped) - 1);
    let rounded = significant
        + u64::from(
            discarded > halfway || (discarded == halfway && (sticky || significant & 1 != 0)),
        );
    let exponent_bits = (exponent + 1022).max(0) as u64;
    // The exponent is at most 1023, and rounding may carry into exponent 2047.
    Some(f64::from_bits((exponent_bits << 52) + rounded))
}

fn nan_payload(bytes: &[u8]) -> Option<u64> {
    let bytes = bytes.strip_prefix(b"(")?;
    let close = bytes.iter().position(|&byte| byte == b')')?;
    let bytes = bytes.get(..close)?;
    let (radix, bytes) = match bytes {
        [b'0', b'x' | b'X', rest @ ..] => (16, rest),
        [b'0', ..] => (8, bytes),
        _ => (10, bytes),
    };

    bytes.iter().try_fold(0u64, |acc, &byte| {
        let digit = char::from(byte).to_digit(radix)?;
        Some(
            acc.saturating_mul(u64::from(radix))
                .saturating_add(u64::from(digit)),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_six_digits_in_both_model_variants() -> io::Result<()> {
        let mut output = Vec::new();
        write_decimal(&mut output, 1.23456789)?;
        assert_eq!(output, b"1.23457");
        Ok(())
    }

    #[test]
    fn parses_numeric_prefixes_and_legacy_strtod_forms() {
        let cases: [(&[u8], u64); 9] = [
            (b"1.5&2", 1.5f64.to_bits()),
            (b"\x0b -2e+0!", (-2.0f64).to_bits()),
            (b"3e-", 3.0f64.to_bits()),
            (b"+.5", 0.5f64.to_bits()),
            (b"-0", (-0.0f64).to_bits()),
            (b"inFiniTy", f64::INFINITY.to_bits()),
            (b"-NaN(0x42)", 0xfff8_0000_0000_0042),
            (b"0x1.8p+2&1", 6.0f64.to_bits()),
            (b"0x1.000000000001p-1075", 1),
        ];
        for (bytes, expected) in cases {
            assert_eq!(
                parse_decimal(bytes).unwrap().to_bits(),
                expected,
                "{bytes:?}"
            );
        }
        assert_eq!(
            parse_decimal(b"no-number").unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn writes_original_general_numeric_format() {
        let cases: [(f64, &[u8]); 6] = [
            (0.001_234_567, b"0.00123457"),
            (1.234_567e-5, b"1.23457e-05"),
            (999_999.5, b"1e+06"),
            (1.2e4, b"12000"),
            (-0.0, b"-0"),
            (f64::NEG_INFINITY, b"-inf"),
        ];
        for (value, expected) in cases {
            let mut output = Vec::new();
            write_decimal_with_precision(&mut output, value, 6).unwrap();

            assert_eq!(output, expected, "{value}");
        }
    }
}
