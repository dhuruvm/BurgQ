use burgq_core::BurgQCoreError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const CHECKPOINT_MAGIC: &[u8; 8] = b"BQCKPT01";
pub const CHECKPOINT_VERSION: u32 = 1;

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
