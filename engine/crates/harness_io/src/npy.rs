use anyhow::{Context, Result, bail};
use std::fs::File;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
struct NpyHeader {
    descr: String,
    shape: Vec<usize>,
}

/// Read a little-endian, C-order NumPy float32 array (format v1.0 or v2.0).
pub fn read_npy_f32(path: impl AsRef<Path>) -> Result<(Vec<f32>, Vec<usize>)> {
    let (payload, shape) = read_payload(path, "<f4")?;
    let values = payload
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    Ok((values, shape))
}

/// Read a little-endian, C-order NumPy int64 array (format v1.0 or v2.0).
pub fn read_npy_i64(path: impl AsRef<Path>) -> Result<(Vec<i64>, Vec<usize>)> {
    let (payload, shape) = read_payload(path, "<i8")?;
    let values = payload
        .chunks_exact(8)
        .map(|chunk| {
            i64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ])
        })
        .collect();
    Ok((values, shape))
}

/// Read a little-endian, C-order NumPy float16 array as raw IEEE-754 bits.
///
/// Returning `u16` keeps the conversion bit-exact without adding a dependency
/// on a half-float crate to `harness-io`.
pub fn read_npy_f16(path: impl AsRef<Path>) -> Result<(Vec<u16>, Vec<usize>)> {
    let (payload, shape) = read_payload(path, "<f2")?;
    let values = payload
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect();
    Ok((values, shape))
}

/// Write a little-endian, C-order NumPy float32 array.
pub fn write_npy_f32(path: impl AsRef<Path>, values: &[f32], shape: &[usize]) -> Result<()> {
    let expected = element_count(shape)?;
    if values.len() != expected {
        bail!(
            "npy data length mismatch: got {} values, shape {:?} requires {}",
            values.len(),
            shape,
            expected
        );
    }

    let shape_text = shape_tuple(shape);
    let mut header = make_header(&shape_text, 1)?;
    if header.len() > u16::MAX as usize {
        header = make_header(&shape_text, 2)?;
    }
    if header.len() > u32::MAX as usize {
        bail!("npy v2.0 header is too large: {} bytes", header.len());
    }

    let path = path.as_ref();
    let mut file =
        File::create(path).with_context(|| format!("create NumPy output {}", path.display()))?;
    file.write_all(b"\x93NUMPY")?;
    if header.len() <= u16::MAX as usize {
        file.write_all(&[1, 0])?;
        file.write_all(&(header.len() as u16).to_le_bytes())?;
    } else {
        file.write_all(&[2, 0])?;
        file.write_all(&(header.len() as u32).to_le_bytes())?;
    }
    file.write_all(&header)?;
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

fn element_count(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |count, &dimension| {
        count
            .checked_mul(dimension)
            .context("npy shape element count overflow")
    })
}

fn shape_tuple(shape: &[usize]) -> String {
    match shape {
        [] => "()".to_string(),
        [single] => format!("({single},)"),
        _ => {
            let dimensions = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("({dimensions},)")
        }
    }
}

fn make_header(shape_text: &str, major: u8) -> Result<Vec<u8>> {
    let prefix_len = match major {
        1 => 10usize,
        2 => 12usize,
        _ => bail!("unsupported npy writer version {major}"),
    };
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_text}, }}").into_bytes();
    let unpadded = prefix_len + header.len() + 1;
    let padding = (64 - (unpadded % 64)) % 64;
    header.resize(header.len() + padding, b' ');
    header.push(b'\n');
    Ok(header)
}

fn read_payload(path: impl AsRef<Path>, expected_descr: &str) -> Result<(Vec<u8>, Vec<usize>)> {
    let path = path.as_ref();
    let bytes =
        std::fs::read(path).with_context(|| format!("read NumPy array {}", path.display()))?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        bail!("{} is not a NumPy .npy file", path.display());
    }
    let major = bytes[6];
    let minor = bytes[7];
    if minor != 0 || !matches!(major, 1 | 2) {
        bail!(
            "unsupported npy version {major}.{minor} in {}; expected v1.0 or v2.0",
            path.display()
        );
    }
    let (header_len, header_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 => {
            if bytes.len() < 12 {
                bail!("truncated npy v2.0 preamble in {}", path.display());
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        _ => unreachable!(),
    };
    let header_end = header_start
        .checked_add(header_len)
        .context("npy header length overflow")?;
    if header_end > bytes.len() {
        bail!(
            "truncated npy header in {}: header ends at {}, file has {} bytes",
            path.display(),
            header_end,
            bytes.len()
        );
    }
    let header_text = std::str::from_utf8(&bytes[header_start..header_end])
        .with_context(|| format!("non-UTF-8 npy header in {}", path.display()))?;
    let header = Parser::new(header_text)
        .parse_header()
        .map_err(|error| anyhow::anyhow!("invalid npy header in {}: {error}", path.display()))?;
    if header.descr != expected_descr {
        bail!(
            "npy dtype mismatch in {}: got {:?}, expected little-endian {:?}",
            path.display(),
            header.descr,
            expected_descr
        );
    }
    let element_size = match expected_descr {
        "<f2" => 2usize,
        "<f4" => 4usize,
        "<i8" => 8usize,
        _ => bail!("internal unsupported npy descriptor {expected_descr}"),
    };
    let payload = &bytes[header_end..];
    let expected_bytes = element_count(&header.shape)?
        .checked_mul(element_size)
        .context("npy payload size overflow")?;
    if payload.len() != expected_bytes {
        bail!(
            "npy payload size mismatch in {}: got {} bytes, shape {:?} and dtype {} require {}",
            path.display(),
            payload.len(),
            header.shape,
            expected_descr,
            expected_bytes
        );
    }
    Ok((payload.to_vec(), header.shape))
}

struct Parser<'a> {
    input: &'a [u8],
    cursor: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input: input.as_bytes(),
            cursor: 0,
        }
    }

    fn parse_header(mut self) -> Result<NpyHeader> {
        self.skip_whitespace();
        self.expect(b'{')?;
        let mut descr = None;
        let mut fortran_order = None;
        let mut shape = None;
        self.skip_whitespace();
        if self.consume(b'}') {
            bail!("empty npy header dictionary");
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect(b':')?;
            self.skip_whitespace();
            match key.as_str() {
                "descr" => {
                    if descr.is_some() {
                        bail!("duplicate descr field");
                    }
                    descr = Some(self.parse_string()?);
                }
                "fortran_order" => {
                    if fortran_order.is_some() {
                        bail!("duplicate fortran_order field");
                    }
                    let value = self.parse_bool()?;
                    if value {
                        bail!("fortran_order=True is not supported; expected C-order");
                    }
                    fortran_order = Some(value);
                }
                "shape" => {
                    if shape.is_some() {
                        bail!("duplicate shape field");
                    }
                    shape = Some(self.parse_shape()?);
                }
                other => bail!("unsupported npy header field {other:?}"),
            }
            self.skip_whitespace();
            if self.consume(b',') {
                self.skip_whitespace();
                if self.consume(b'}') {
                    break;
                }
                continue;
            }
            self.expect(b'}')?;
            break;
        }
        self.skip_whitespace();
        if self.cursor != self.input.len() {
            bail!("unexpected trailing data in npy header");
        }
        Ok(NpyHeader {
            descr: descr.context("missing descr field")?,
            shape: shape.context("missing shape field")?,
        })
    }

    fn parse_string(&mut self) -> Result<String> {
        let quote = self.next_byte()?;
        if !matches!(quote, b'\'' | b'"') {
            bail!("expected quoted string at byte {}", self.cursor - 1);
        }
        let mut output = String::new();
        loop {
            let byte = self.next_byte()?;
            match byte {
                b if b == quote => return Ok(output),
                b'\\' => {
                    let escaped = self.next_byte()?;
                    if !escaped.is_ascii() {
                        bail!("non-ASCII escape in npy header string");
                    }
                    output.push(escaped as char);
                }
                b if b.is_ascii() => output.push(b as char),
                _ => bail!("non-ASCII byte in npy header string"),
            }
        }
    }

    fn parse_bool(&mut self) -> Result<bool> {
        if self.input[self.cursor..].starts_with(b"True") {
            self.cursor += 4;
            Ok(true)
        } else if self.input[self.cursor..].starts_with(b"False") {
            self.cursor += 5;
            Ok(false)
        } else {
            bail!("expected True or False at byte {}", self.cursor);
        }
    }

    fn parse_shape(&mut self) -> Result<Vec<usize>> {
        self.expect(b'(')?;
        self.skip_whitespace();
        let mut shape = Vec::new();
        if self.consume(b')') {
            return Ok(shape);
        }
        loop {
            self.skip_whitespace();
            shape.push(self.parse_usize()?);
            self.skip_whitespace();
            if self.consume(b',') {
                self.skip_whitespace();
                if self.consume(b')') {
                    break;
                }
                continue;
            }
            self.expect(b')')?;
            break;
        }
        Ok(shape)
    }

    fn parse_usize(&mut self) -> Result<usize> {
        let start = self.cursor;
        let mut value = 0usize;
        while let Some(&byte) = self.input.get(self.cursor) {
            if !byte.is_ascii_digit() {
                break;
            }
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add((byte - b'0') as usize))
                .context("npy shape dimension overflow")?;
            self.cursor += 1;
        }
        if self.cursor == start {
            bail!("expected shape dimension at byte {start}");
        }
        Ok(value)
    }

    fn skip_whitespace(&mut self) {
        while self
            .input
            .get(self.cursor)
            .is_some_and(|byte| byte.is_ascii_whitespace())
        {
            self.cursor += 1;
        }
    }

    fn expect(&mut self, expected: u8) -> Result<()> {
        let actual = self.next_byte()?;
        if actual != expected {
            bail!(
                "expected {:?} at byte {}, got {:?}",
                expected as char,
                self.cursor - 1,
                actual as char
            );
        }
        Ok(())
    }

    fn consume(&mut self, expected: u8) -> bool {
        if self.input.get(self.cursor) == Some(&expected) {
            self.cursor += 1;
            true
        } else {
            false
        }
    }

    fn next_byte(&mut self) -> Result<u8> {
        let byte = self
            .input
            .get(self.cursor)
            .copied()
            .context("unexpected end of npy header")?;
        self.cursor += 1;
        Ok(byte)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

    fn temp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "llmh-npy-{}-{}-{tag}.npy",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn test_npy(major: u8, descr: &str, fortran: bool, payload: &[u8]) -> Vec<u8> {
        let prefix_len = if major == 1 { 10 } else { 12 };
        let mut header = format!(
            "{{\"descr\": \"{descr}\", \"fortran_order\": {}, \"shape\": (2, 2),}}",
            if fortran { "True" } else { "False" }
        )
        .into_bytes();
        let padding = (64 - ((prefix_len + header.len() + 1) % 64)) % 64;
        header.resize(header.len() + padding, b' ');
        header.push(b'\n');
        let mut output = b"\x93NUMPY".to_vec();
        output.extend_from_slice(&[major, 0]);
        if major == 1 {
            output.extend_from_slice(&(header.len() as u16).to_le_bytes());
        } else {
            output.extend_from_slice(&(header.len() as u32).to_le_bytes());
        }
        output.extend_from_slice(&header);
        output.extend_from_slice(payload);
        output
    }

    #[test]
    fn f32_round_trip_is_bit_exact() {
        let path = temp_path("f32-roundtrip");
        let values = [0.0, -0.0, 1.5, f32::from_bits(0x7fc0abcd)];
        write_npy_f32(&path, &values, &[2, 2]).unwrap();
        let (actual, shape) = read_npy_f32(&path).unwrap();
        assert_eq!(shape, vec![2, 2]);
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn i64_v1_is_bit_exact() {
        let path = temp_path("i64-v1");
        let values = [i64::MIN, -1, 0, i64::MAX];
        let payload = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        std::fs::write(&path, test_npy(1, "<i8", false, &payload)).unwrap();
        let (actual, shape) = read_npy_i64(&path).unwrap();
        assert_eq!(shape, vec![2, 2]);
        assert_eq!(actual, values);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn f16_v2_preserves_raw_bits() {
        let path = temp_path("f16-v2");
        let values: [u16; 4] = [0x0000, 0x8000, 0x3c00, 0x7e01];
        let payload = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        std::fs::write(&path, test_npy(2, "<f2", false, &payload)).unwrap();
        let (actual, shape) = read_npy_f16(&path).unwrap();
        assert_eq!(shape, vec![2, 2]);
        assert_eq!(actual, values);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_fortran_order_and_big_endian() {
        let fortran_path = temp_path("fortran");
        std::fs::write(&fortran_path, test_npy(1, "<f4", true, &[0; 16])).unwrap();
        let error = read_npy_f32(&fortran_path).unwrap_err().to_string();
        assert!(error.contains("fortran_order=True"), "{error}");
        std::fs::remove_file(fortran_path).unwrap();

        let big_endian_path = temp_path("big-endian");
        std::fs::write(&big_endian_path, test_npy(1, ">f4", false, &[0; 16])).unwrap();
        let error = read_npy_f32(&big_endian_path).unwrap_err().to_string();
        assert!(error.contains("expected little-endian"), "{error}");
        std::fs::remove_file(big_endian_path).unwrap();
    }

    #[test]
    fn real_embed_dump_matches_numpy_checksum() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../docs/tasks/TASK-002-artifacts/dumps/embed_out.npy");
        let (values, shape) = read_npy_f32(&path).unwrap();
        assert_eq!(shape, vec![2048]);
        let checksum = values.iter().map(|&value| value as f64).sum::<f64>();
        let expected = -0.4860963821411133f64;
        let tolerance = expected.abs() * 1e-6;
        assert!(
            (checksum - expected).abs() <= tolerance,
            "checksum {checksum:.17} differs from NumPy {expected:.17} by more than {tolerance}"
        );
    }
}
