use burgq_core::BurgQCoreError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const CHECKPOINT_MAGIC: &[u8; 8] = b"BQCKPT01";
pub const CHECKPOINT_VERSION: u32 = 1;
pub const CHECKPOINT_MAGIC_V2: &[u8; 8] = b"BQCKPT02";
pub const CHECKPOINT_VERSION_V2: u32 = 2;
const V2_PREFIX_LEN: usize = 8 + 4 + 4 + 8 + 32; // 56 bytes

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub version: u32,
    pub sha256_hex: String,
    pub metadata_len: usize,
    pub buffer_names: Vec<String>,
}

/// Save a versioned, SHA-256-verified BURG Q checkpoint file.
/// Layout: MAGIC(8) | VERSION(u32 LE) | SHA256(32) | PAYLOAD_LEN(u64 LE) | PAYLOAD
/// Payload: META_LEN(u64 LE) | META_JSON | NUM_BUFFERS(u32 LE) | [NAME_LEN(u32 LE) | NAME | DATA_LEN(u64 LE) | DATA]...
pub fn save_checkpoint(
    path: impl AsRef<Path>,
    metadata_json: &str,
    buffers: &BTreeMap<String, Vec<u8>>,
) -> Result<String, BurgQCoreError> {
    let mut payload = Vec::new();
    let meta_bytes = metadata_json.as_bytes();
    payload.extend_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
    payload.extend_from_slice(meta_bytes);
    payload.extend_from_slice(&(buffers.len() as u32).to_le_bytes());
    for (name, data) in buffers {
        let nb = name.as_bytes();
        payload.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        payload.extend_from_slice(nb);
        payload.extend_from_slice(&(data.len() as u64).to_le_bytes());
        payload.extend_from_slice(data);
    }

    let mut hasher = Sha256::new();
    hasher.update(&payload);
    let digest = hasher.finalize();
    let digest_hex = hex::encode(digest);

    let mut file_bytes = Vec::with_capacity(8 + 4 + 32 + 8 + payload.len());
    file_bytes.extend_from_slice(CHECKPOINT_MAGIC);
    file_bytes.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
    file_bytes.extend_from_slice(&digest);
    file_bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&payload);

    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| BurgQCoreError::IoError(format!("Failed to create checkpoint dir: {e}")))?;
        }
    }
    fs::write(path, &file_bytes)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to write checkpoint: {e}")))?;
    Ok(digest_hex)
}

/// Loaded checkpoint tuple: `(metadata_json, named_buffers, sha256_hex)`.
pub type LoadedCheckpoint = (String, BTreeMap<String, Vec<u8>>, String);

/// Load and cryptographically verify a BURG Q checkpoint file.
pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<LoadedCheckpoint, BurgQCoreError> {
    let bytes = fs::read(path)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read checkpoint: {e}")))?;
    if bytes.len() < 52 {
        return Err(BurgQCoreError::IntegrityError(
            "Checkpoint file is truncated (< 52 byte header)".into(),
        ));
    }
    if &bytes[0..8] != CHECKPOINT_MAGIC {
        return Err(BurgQCoreError::IntegrityError(
            "Invalid checkpoint magic header (expected BQCKPT01)".into(),
        ));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != CHECKPOINT_VERSION {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Unsupported checkpoint format version {version} (expected {CHECKPOINT_VERSION})"
        )));
    }
    let expected_digest = &bytes[12..44];
    let payload_len = u64::from_le_bytes(bytes[44..52].try_into().unwrap()) as usize;
    if 52 + payload_len != bytes.len() {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Payload length mismatch: header declares {payload_len} bytes, found {}",
            bytes.len() - 52
        )));
    }
    let payload = &bytes[52..];
    let mut hasher = Sha256::new();
    hasher.update(payload);
    let actual_digest = hasher.finalize();
    if actual_digest.as_slice() != expected_digest {
        return Err(BurgQCoreError::IntegrityError(
            "SHA-256 checksum mismatch; checkpoint file is corrupted or tampered".into(),
        ));
    }
    let digest_hex = hex::encode(actual_digest);

    let mut cur = 0usize;
    let meta_len = read_u64(payload, &mut cur)? as usize;
    let meta_bytes = read_slice(payload, &mut cur, meta_len)?;
    let metadata_json = std::str::from_utf8(meta_bytes)
        .map_err(|e| BurgQCoreError::SerializationError(format!("Invalid UTF-8 metadata: {e}")))?
        .to_string();

    let num_buffers = read_u32(payload, &mut cur)? as usize;
    let mut buffers = BTreeMap::new();
    for _ in 0..num_buffers {
        let name_len = read_u32(payload, &mut cur)? as usize;
        let name_bytes = read_slice(payload, &mut cur, name_len)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|e| BurgQCoreError::SerializationError(format!("Invalid UTF-8 buffer name: {e}")))?
            .to_string();
        let data_len = read_u64(payload, &mut cur)? as usize;
        let data = read_slice(payload, &mut cur, data_len)?.to_vec();
        buffers.insert(name, data);
    }
    Ok((metadata_json, buffers, digest_hex))
}

/// Save a zero-pickle `BQCKPT02` checkpoint with 64-byte aligned raw tensor storage and SHA-256 integrity.
/// Layout: MAGIC(8) | VERSION(u32 LE) | FLAGS(u32 LE) | HEADER_LEN(u64 LE) | SHA256(32) | HEADER_JSON | PAD_64B | DATA
pub fn save_checkpoint_v2(
    path: impl AsRef<Path>,
    header_json: &str,
    data_region: &[u8],
) -> Result<String, BurgQCoreError> {
    let header_bytes = header_json.as_bytes();
    let header_end = V2_PREFIX_LEN + header_bytes.len();
    let pad_len = (64 - (header_end % 64)) % 64;
    let pad = vec![0u8; pad_len];

    let mut hasher = Sha256::new();
    hasher.update(header_bytes);
    hasher.update(&pad);
    hasher.update(data_region);
    let digest = hasher.finalize();
    let digest_hex = hex::encode(digest);

    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| BurgQCoreError::IoError(format!("Failed to create checkpoint dir: {e}")))?;
        }
    }
    let tmp_path = path.as_ref().with_extension("bqckpt.tmp");
    let mut file = fs::File::create(&tmp_path)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to create temp checkpoint: {e}")))?;
    file.write_all(CHECKPOINT_MAGIC_V2)
        .and_then(|_| file.write_all(&CHECKPOINT_VERSION_V2.to_le_bytes()))
        .and_then(|_| file.write_all(&0u32.to_le_bytes())) // flags
        .and_then(|_| file.write_all(&(header_bytes.len() as u64).to_le_bytes()))
        .and_then(|_| file.write_all(&digest))
        .and_then(|_| file.write_all(header_bytes))
        .and_then(|_| file.write_all(&pad))
        .and_then(|_| file.write_all(data_region))
        .and_then(|_| file.flush())
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to write BQCKPT02 checkpoint: {e}")))?;
    drop(file);
    fs::rename(&tmp_path, path.as_ref())
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to finalize checkpoint rename: {e}")))?;
    Ok(digest_hex)
}

/// Inspect a `BQCKPT02` checkpoint header in O(1) RAM (streaming SHA-256 via 64 KB stack buffer).
/// Returns `(magic, header_json, digest_hex, file_size_bytes)`.
pub fn inspect_checkpoint_v2(
    path: impl AsRef<Path>,
    verify_hash: bool,
) -> Result<(String, String, String, u64), BurgQCoreError> {
    let mut file = fs::File::open(path)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to open checkpoint: {e}")))?;
    let file_size = file
        .metadata()
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to stat checkpoint: {e}")))?
        .len();
    let mut prefix = [0u8; V2_PREFIX_LEN];
    if file_size < V2_PREFIX_LEN as u64 {
        return Err(BurgQCoreError::IntegrityError(
            "Checkpoint file is truncated (< 56-byte BQCKPT02 header)".into(),
        ));
    }
    file.read_exact(&mut prefix)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read header: {e}")))?;

    let magic = &prefix[0..8];
    if magic != CHECKPOINT_MAGIC_V2 {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Unsupported checkpoint magic header (expected BQCKPT02, got {:?})",
            String::from_utf8_lossy(magic)
        )));
    }
    let version = u32::from_le_bytes(prefix[8..12].try_into().unwrap());
    if version != CHECKPOINT_VERSION_V2 {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Unsupported BQCKPT02 version {version}"
        )));
    }
    let header_len = u64::from_le_bytes(prefix[16..24].try_into().unwrap()) as usize;
    if header_len > 64 * 1024 * 1024 || V2_PREFIX_LEN as u64 + header_len as u64 > file_size {
        return Err(BurgQCoreError::IntegrityError(
            "Invalid BQCKPT02 header length".into(),
        ));
    }
    let expected_digest = &prefix[24..56];
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read header JSON: {e}")))?;
    let header_json = std::str::from_utf8(&header_bytes)
        .map_err(|e| BurgQCoreError::SerializationError(format!("Invalid UTF-8 header JSON: {e}")))?
        .to_string();

    let digest_hex = if verify_hash {
        file.seek(SeekFrom::Start(V2_PREFIX_LEN as u64))
            .map_err(|e| BurgQCoreError::IoError(format!("Seek failed: {e}")))?;
        let mut hasher = Sha256::new();
        let mut chunk = [0u8; 65536];
        loop {
            let n = file
                .read(&mut chunk)
                .map_err(|e| BurgQCoreError::IoError(format!("Streaming hash read failed: {e}")))?;
            if n == 0 {
                break;
            }
            hasher.update(&chunk[..n]);
        }
        let actual = hasher.finalize();
        if actual.as_slice() != expected_digest {
            return Err(BurgQCoreError::IntegrityError(
                "SHA-256 checksum mismatch; BQCKPT02 checkpoint is corrupted or tampered".into(),
            ));
        }
        hex::encode(actual)
    } else {
        hex::encode(expected_digest)
    };
    Ok(("BQCKPT02".into(), header_json, digest_hex, file_size))
}

/// Verify and load a zero-pickle `BQCKPT02` checkpoint returning `(header_json, data_region, sha256_hex)`.
pub fn load_checkpoint_v2(
    path: impl AsRef<Path>,
) -> Result<(String, Vec<u8>, String), BurgQCoreError> {
    let (_, header_json, digest_hex, _) = inspect_checkpoint_v2(path.as_ref(), true)?;
    let header_len = header_json.len();
    let header_end = V2_PREFIX_LEN + header_len;
    let pad_len = (64 - (header_end % 64)) % 64;
    let data_offset = (header_end + pad_len) as u64;

    let mut file = fs::File::open(path.as_ref())
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to open checkpoint data: {e}")))?;
    file.seek(SeekFrom::Start(data_offset))
        .map_err(|e| BurgQCoreError::IoError(format!("Seek to data failed: {e}")))?;
    let mut data_region = Vec::new();
    file.read_to_end(&mut data_region)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read tensor data region: {e}")))?;
    Ok((header_json, data_region, digest_hex))
}

fn read_u32(buf: &[u8], cur: &mut usize) -> Result<u32, BurgQCoreError> {
    let s = read_slice(buf, cur, 4)?;
    Ok(u32::from_le_bytes(s.try_into().unwrap()))
}

fn read_u64(buf: &[u8], cur: &mut usize) -> Result<u64, BurgQCoreError> {
    let s = read_slice(buf, cur, 8)?;
    Ok(u64::from_le_bytes(s.try_into().unwrap()))
}

fn read_slice<'a>(buf: &'a [u8], cur: &mut usize, len: usize) -> Result<&'a [u8], BurgQCoreError> {
    if *cur + len > buf.len() {
        return Err(BurgQCoreError::IntegrityError(
            "Unexpected EOF while decoding checkpoint payload".into(),
        ));
    }
    let out = &buf[*cur..*cur + len];
    *cur += len;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_checkpoint_roundtrip_and_tamper_detection() {
        let tmp = std::env::temp_dir().join("burgq_test_ckpt.bqckpt");
        let mut buffers = BTreeMap::new();
        buffers.insert("quantum.weights".into(), vec![1u8, 2, 3, 4, 5, 6, 7, 8]);
        let meta = r#"{"epoch":3,"loss":0.25}"#;
        let digest = save_checkpoint(&tmp, meta, &buffers).unwrap();
        assert_eq!(digest.len(), 64);

        let (loaded_meta, loaded_bufs, loaded_digest) = load_checkpoint(&tmp).unwrap();
        assert_eq!(loaded_meta, meta);
        assert_eq!(loaded_bufs, buffers);
        assert_eq!(loaded_digest, digest);

        // Tamper with a single payload byte
        let mut raw = fs::read(&tmp).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&tmp, &raw).unwrap();
        assert!(matches!(load_checkpoint(&tmp), Err(BurgQCoreError::IntegrityError(_))));
        let _ = fs::remove_file(&tmp);
    }
}
