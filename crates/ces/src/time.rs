//! Timestamps as Monopole's Python code holds them: an aware `datetime` that keeps the offset it
//! was written with, read by `datetime.fromisoformat` (a missing offset meaning UTC,
//! `models.parse_utc`) and printed by `isoformat()`. Comparisons use the instant, so the earliest
//! of several keeps its own offset, as Python's `min` does.

use std::cmp::Ordering;

/// An instant in microseconds since the Unix epoch, with the UTC offset it was written in.
#[derive(Clone, Copy, Debug)]
pub struct DateTime {
    pub micros: i64,
    pub offset_seconds: i32,
}

impl PartialEq for DateTime {
    fn eq(&self, other: &Self) -> bool {
        self.micros == other.micros
    }
}
impl Eq for DateTime {}
impl PartialOrd for DateTime {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for DateTime {
    fn cmp(&self, other: &Self) -> Ordering {
        self.micros.cmp(&other.micros)
    }
}

/// Days from 1970-01-01 to the given civil date (proleptic Gregorian).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

fn digits(text: &str, count: usize) -> Option<i64> {
    (text.len() >= count && text.as_bytes()[..count].iter().all(u8::is_ascii_digit))
        .then(|| text[..count].parse().ok())
        .flatten()
}

/// `HH[:MM[:SS[.f+]]]` or `HHMMSS[.f+]` (seconds and microseconds of the day), as
/// `fromisoformat` reads a time or an offset; the rest of the text must be empty.
fn parse_clock(text: &str, fraction: bool) -> Option<(i64, i64)> {
    let hour = digits(text, 2)?;
    let mut rest = &text[2..];
    let extended = rest.starts_with(':');
    let mut minute = 0;
    let mut second = 0;
    let mut micros = 0;
    let take = |rest: &mut &str| -> Option<Option<i64>> {
        if rest.is_empty() {
            return Some(None);
        }
        if extended {
            *rest = rest.strip_prefix(':')?;
        }
        let value = digits(rest, 2)?;
        *rest = &rest[2..];
        Some(Some(value))
    };
    if let Some(value) = take(&mut rest)? {
        minute = value;
        if !rest.is_empty() && !rest.starts_with(['.', ',']) {
            second = take(&mut rest)?.unwrap_or(0);
        }
    }
    if let Some(after) = rest.strip_prefix(['.', ',']) {
        let count = after.bytes().take_while(u8::is_ascii_digit).count();
        if !fraction || count == 0 || count != after.len() {
            return None;
        }
        let kept = &after[..count.min(6)];
        micros = kept.parse::<i64>().ok()? * 10_i64.pow(6 - kept.len() as u32);
        rest = "";
    }
    if !rest.is_empty() || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    Some(((hour * 60 + minute) * 60 + second, micros))
}

impl DateTime {
    /// `models.parse_utc`: an ISO 8601 text as `datetime.fromisoformat` reads it, UTC when it
    /// has no offset; None when it isn't one.
    pub fn parse(text: &str) -> Option<DateTime> {
        DateTime::parse_zoned(text).map(|(parsed, _)| parsed)
    }

    /// `parse`, and whether the text gave an offset (`Z` or `±HH:MM`): `fromisoformat` reads a
    /// text without one as a naive datetime.
    pub fn parse_zoned(text: &str) -> Option<(DateTime, bool)> {
        if !text.is_ascii() {
            return None;
        }
        let (year, month, day, rest) = if text.len() >= 10 && text.as_bytes()[4] == b'-' {
            if text.as_bytes()[7] != b'-' {
                return None;
            }
            (
                digits(text, 4)?,
                digits(&text[5..], 2)?,
                digits(&text[8..], 2)?,
                &text[10..],
            )
        } else {
            (
                digits(text, 4)?,
                digits(&text[4..], 2)?,
                digits(&text[6..], 2)?,
                &text[8..],
            )
        };
        if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) || year < 1 {
            return None;
        }
        let mut seconds = 0;
        let mut micros = 0;
        let mut offset = 0;
        let mut zoned = false;
        if !rest.is_empty() {
            let time = &rest[1..];
            let split = time.find(['Z', '+', '-']).unwrap_or(time.len());
            let (clock, zone) = time.split_at(split);
            (seconds, micros) = parse_clock(clock, true)?;
            zoned = !zone.is_empty();
            if zone == "Z" {
            } else if let Some(sign) = zone.chars().next() {
                let (zone_seconds, zone_micros) = parse_clock(&zone[1..], true)?;
                if zone_micros != 0 {
                    return None;
                }
                offset = if sign == '-' {
                    -zone_seconds
                } else {
                    zone_seconds
                } as i32;
            }
        }
        let local = days_from_civil(year, month, day) * 86_400 + seconds;
        Some((
            DateTime {
                micros: (local - i64::from(offset)) * 1_000_000 + micros,
                offset_seconds: offset,
            },
            zoned,
        ))
    }

    /// This instant plus `micros` microseconds, in the same offset.
    pub fn plus_micros(self, micros: i64) -> DateTime {
        DateTime {
            micros: self.micros + micros,
            ..self
        }
    }

    /// The instant's UTC date as YYYY-MM-DD (`astimezone(timezone.utc).date().isoformat()`).
    pub fn utc_date(&self) -> String {
        let (year, month, day) = civil_from_days(self.micros.div_euclid(86_400_000_000));
        format!("{year:04}-{month:02}-{day:02}")
    }

    /// The instant now, in UTC.
    pub fn now() -> DateTime {
        let since = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        DateTime {
            micros: since.as_micros() as i64,
            offset_seconds: 0,
        }
    }

    /// `datetime.isoformat()`: `YYYY-MM-DDTHH:MM:SS`, `.ffffff` when there are microseconds,
    /// and the offset as `+HH:MM` (with `:SS` when it has seconds).
    pub fn isoformat(&self) -> String {
        let local = self.micros + i64::from(self.offset_seconds) * 1_000_000;
        let (seconds, micros) = (local.div_euclid(1_000_000), local.rem_euclid(1_000_000));
        let (days, clock) = (seconds.div_euclid(86_400), seconds.rem_euclid(86_400));
        let (year, month, day) = civil_from_days(days);
        let mut out = format!(
            "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}",
            clock / 3600,
            clock / 60 % 60,
            clock % 60
        );
        if micros != 0 {
            out.push_str(&format!(".{micros:06}"));
        }
        let sign = if self.offset_seconds < 0 { '-' } else { '+' };
        let offset = self.offset_seconds.abs();
        out.push_str(&format!(
            "{sign}{:02}:{:02}",
            offset / 3600,
            offset / 60 % 60
        ));
        if offset % 60 != 0 {
            out.push_str(&format!(":{:02}", offset % 60));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iso(text: &str) -> Option<String> {
        DateTime::parse(text).map(|value| value.isoformat())
    }

    #[test]
    fn parses_and_prints_as_python_does() {
        assert_eq!(
            iso("2026-07-15T12:00:01.5Z").unwrap(),
            "2026-07-15T12:00:01.500000+00:00"
        );
        assert_eq!(
            iso("2026-07-15T12:00:00").unwrap(),
            "2026-07-15T12:00:00+00:00"
        );
        assert_eq!(
            iso("2026-07-15 12:00:04.1234567+05:30").unwrap(),
            "2026-07-15T12:00:04.123456+05:30"
        );
        assert_eq!(
            iso("20260717T010203Z").unwrap(),
            "2026-07-17T01:02:03+00:00"
        );
        assert_eq!(
            iso("2026-07-16T00:00:00-07:00").unwrap(),
            "2026-07-16T00:00:00-07:00"
        );
        assert_eq!(iso("2026-07-16").unwrap(), "2026-07-16T00:00:00+00:00");
        assert_eq!(iso("2026-07-16T05").unwrap(), "2026-07-16T05:00:00+00:00");
        assert_eq!(iso("not a time"), None);
        assert_eq!(iso("2026-02-30"), None);
        let early = DateTime::parse("2026-07-15T12:00:00+05:30").unwrap();
        let late = DateTime::parse("2026-07-15T07:00:00Z").unwrap();
        assert!(early < late);
    }
}
