//! Hardened zero-pickle checkpointing (`BQCKPT01`, `BQCKPT02`, **`BQCKPT03`**) and
//! pure-Rust **GGML K-Quant super-block encoders** (`F32`, `F16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
//!
//! Fixes `BUG-12` and `BUG-13`:
//! - `file.sync_all()` (`fsync`) before atomic rename
//! - PID + atomic counter unique temp filename (eliminates concurrent writer race)
//! - Windows `ERROR_ACCESS_DENIED` (`WinError 5`) exponential retry backoff (5 attempts)
//! - Zero-copy `memmap2::Mmap` reading for multi-GB checkpoints
//! - `checked_add` overflow guards on every header/offset arithmetic path
//! - Optional **Ed25519** cryptographic signature creation & verification (`ed25519-dalek`)

use burgq_core::BurgQCoreError;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

pub const CHECKPOINT_MAGIC: &[u8; 8] = b"BQCKPT01";
pub const CHECKPOINT_VERSION: u32 = 1;
pub const CHECKPOINT_MAGIC_V2: &[u8; 8] = b"BQCKPT02";
pub const CHECKPOINT_VERSION_V2: u32 = 2;
pub const CHECKPOINT_MAGIC_V3: &[u8; 8] = b"BQCKPT03";
pub const CHECKPOINT_VERSION_V3: u32 = 3;

const V2_PREFIX_LEN: usize = 8 + 4 + 4 + 8 + 32; // 56 bytes
// BQCKPT03 prefix: MAGIC(8) | VER(4) | FLAGS(4) | HDR_LEN(8) | SHA256(32) | PUBKEY(32) | SIG(64) = 152 bytes
const V3_PREFIX_LEN: usize = V2_PREFIX_LEN + 32 + 64;
const FLAG_ED25519_SIGNED: u32 = 1;
const FLAG_PREFIX_AUTH: u32 = 2;
const KNOWN_V3_FLAGS: u32 = FLAG_ED25519_SIGNED | FLAG_PREFIX_AUTH;
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub version: u32,
    pub sha256_hex: String,
    pub metadata_len: usize,
    pub buffer_names: Vec<String>,
}

fn unique_tmp_path(target: &Path) -> PathBuf {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let fname = target
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ckpt".into());
    target.with_file_name(format!(".{fname}.{pid}.{seq}.tmp"))
}

fn atomic_rename_with_retry(tmp: &Path, dst: &Path) -> Result<(), BurgQCoreError> {
    let delays_ms = [10u64, 20, 40, 80, 160];
    let mut last_err = None;
    for (attempt, &delay) in delays_ms.iter().enumerate() {
        match fs::rename(tmp, dst) {
            Ok(()) => return Ok(()),
            Err(e) => {
                // On Windows, AV/indexers briefly lock target files causing ERROR_ACCESS_DENIED (5) / SHARING_VIOLATION (32)
                last_err = Some(e);
                if attempt + 1 < delays_ms.len() {
                    thread::sleep(Duration::from_millis(delay));
                }
            }
        }
    }
    let _ = fs::remove_file(tmp);
    Err(BurgQCoreError::IoError(format!(
        "Failed to finalize atomic checkpoint rename after retries: {:?}",
        last_err
    )))
}

/// Generate a fresh Ed25519 keypair returning `(secret_key_hex, public_key_hex)`.
pub fn generate_ed25519_keypair() -> (String, String) {
    use rand::RngCore;
    let mut secret = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut secret);
    let sk = SigningKey::from_bytes(&secret);
    let pk = sk.verifying_key();
    (hex::encode(sk.to_bytes()), hex::encode(pk.to_bytes()))
}

fn decode_hex_fixed<const N: usize>(s: &str, label: &str) -> Result<[u8; N], BurgQCoreError> {
    let bytes = hex::decode(s.trim())
        .map_err(|e| BurgQCoreError::IntegrityError(format!("Invalid hex for {label}: {e}")))?;
    if bytes.len() != N {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Invalid {label} byte length: expected {N}, got {}",
            bytes.len()
        )));
    }
    let mut arr = [0u8; N];
    arr.copy_from_slice(&bytes);
    Ok(arr)
}

/// Save a legacy versioned `BQCKPT01` SHA-256-verified checkpoint file.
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

    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| BurgQCoreError::IoError(format!("Failed to create checkpoint dir: {e}")))?;
        }
    }
    let tmp = unique_tmp_path(path.as_ref());
    let mut file = fs::File::create(&tmp)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to create temp checkpoint: {e}")))?;
    file.write_all(CHECKPOINT_MAGIC)
        .and_then(|_| file.write_all(&CHECKPOINT_VERSION.to_le_bytes()))
        .and_then(|_| file.write_all(&digest))
        .and_then(|_| file.write_all(&(payload.len() as u64).to_le_bytes()))
        .and_then(|_| file.write_all(&payload))
        .and_then(|_| file.sync_all())
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to write checkpoint: {e}")))?;
    drop(file);
    atomic_rename_with_retry(&tmp, path.as_ref())?;
    Ok(digest_hex)
}

pub type LoadedCheckpoint = (String, BTreeMap<String, Vec<u8>>, String);

/// Load and cryptographically verify a legacy `BQCKPT01` checkpoint file with overflow-safe bounds checks.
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
    let payload_len = usize::try_from(u64::from_le_bytes(bytes[44..52].try_into().unwrap()))
        .map_err(|_| BurgQCoreError::IntegrityError("Payload length overflows usize".into()))?;
    let total_expected = 52usize
        .checked_add(payload_len)
        .ok_or_else(|| BurgQCoreError::IntegrityError("Payload length integer overflow".into()))?;
    if total_expected != bytes.len() {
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
    let meta_len = usize::try_from(read_u64(payload, &mut cur)?)
        .map_err(|_| BurgQCoreError::IntegrityError("Metadata length overflows usize".into()))?;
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
        let data_len = usize::try_from(read_u64(payload, &mut cur)?)
            .map_err(|_| BurgQCoreError::IntegrityError("Buffer length overflows usize".into()))?;
        let data = read_slice(payload, &mut cur, data_len)?.to_vec();
        buffers.insert(name, data);
    }
    Ok((metadata_json, buffers, digest_hex))
}

/// Save a crash-safe zero-pickle `BQCKPT02` checkpoint (`fsync` + unique tmp + Windows retry).
pub fn save_checkpoint_v2(
    path: impl AsRef<Path>,
    header_json: &str,
    data_region: &[u8],
) -> Result<String, BurgQCoreError> {
    let header_bytes = header_json.as_bytes();
    let header_end = V2_PREFIX_LEN
        .checked_add(header_bytes.len())
        .ok_or_else(|| BurgQCoreError::IntegrityError("Header length overflow".into()))?;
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
    let tmp_path = unique_tmp_path(path.as_ref());
    let mut file = fs::File::create(&tmp_path)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to create temp checkpoint: {e}")))?;
    file.write_all(CHECKPOINT_MAGIC_V2)
        .and_then(|_| file.write_all(&CHECKPOINT_VERSION_V2.to_le_bytes()))
        .and_then(|_| file.write_all(&0u32.to_le_bytes()))
        .and_then(|_| file.write_all(&(header_bytes.len() as u64).to_le_bytes()))
        .and_then(|_| file.write_all(&digest))
        .and_then(|_| file.write_all(header_bytes))
        .and_then(|_| file.write_all(&pad))
        .and_then(|_| file.write_all(data_region))
        .and_then(|_| file.sync_all())
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to write BQCKPT02 checkpoint: {e}")))?;
    drop(file);
    atomic_rename_with_retry(&tmp_path, path.as_ref())?;
    Ok(digest_hex)
}

/// Save a hardened **`BQCKPT03`** checkpoint with prefix-authenticated SHA-256 and optional Ed25519 signature.
pub fn save_checkpoint_v3(
    path: impl AsRef<Path>,
    header_json: &str,
    data_region: &[u8],
    signing_key_hex: Option<&str>,
) -> Result<(String, Option<String>), BurgQCoreError> {
    let header_bytes = header_json.as_bytes();
    let header_end = V3_PREFIX_LEN
        .checked_add(header_bytes.len())
        .ok_or_else(|| BurgQCoreError::IntegrityError("BQCKPT03 header length overflow".into()))?;
    let pad_len = (64 - (header_end % 64)) % 64;
    let pad = vec![0u8; pad_len];

    let flags: u32 = FLAG_PREFIX_AUTH
        | if signing_key_hex.is_some() {
            FLAG_ED25519_SIGNED
        } else {
            0
        };

    let mut hasher = Sha256::new();
    hasher.update(CHECKPOINT_MAGIC_V3);
    hasher.update(CHECKPOINT_VERSION_V3.to_le_bytes());
    hasher.update(flags.to_le_bytes());
    hasher.update((header_bytes.len() as u64).to_le_bytes());
    hasher.update(header_bytes);
    hasher.update(&pad);
    hasher.update(data_region);
    let digest = hasher.finalize();
    let digest_hex = hex::encode(digest);

    let (pub_bytes, sig_bytes, pub_hex_opt) = if let Some(sk_hex) = signing_key_hex {
        let sk_raw = decode_hex_fixed::<32>(sk_hex, "Ed25519 signing key")?;
        let sk = SigningKey::from_bytes(&sk_raw);
        let pk = sk.verifying_key();
        let sig = sk.sign(&digest);
        (pk.to_bytes(), sig.to_bytes(), Some(hex::encode(pk.to_bytes())))
    } else {
        ([0u8; 32], [0u8; 64], None)
    };

    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| BurgQCoreError::IoError(format!("Failed to create checkpoint dir: {e}")))?;
        }
    }
    let tmp_path = unique_tmp_path(path.as_ref());
    let mut file = fs::File::create(&tmp_path)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to create temp BQCKPT03 checkpoint: {e}")))?;
    file.write_all(CHECKPOINT_MAGIC_V3)
        .and_then(|_| file.write_all(&CHECKPOINT_VERSION_V3.to_le_bytes()))
        .and_then(|_| file.write_all(&flags.to_le_bytes()))
        .and_then(|_| file.write_all(&(header_bytes.len() as u64).to_le_bytes()))
        .and_then(|_| file.write_all(&digest))
        .and_then(|_| file.write_all(&pub_bytes))
        .and_then(|_| file.write_all(&sig_bytes))
        .and_then(|_| file.write_all(header_bytes))
        .and_then(|_| file.write_all(&pad))
        .and_then(|_| file.write_all(data_region))
        .and_then(|_| file.sync_all())
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to write BQCKPT03 checkpoint: {e}")))?;
    drop(file);
    atomic_rename_with_retry(&tmp_path, path.as_ref())?;
    Ok((digest_hex, pub_hex_opt))
}

/// Inspect either `BQCKPT02` or `BQCKPT03` in O(1) RAM (streaming SHA-256 + overflow checks).
pub fn inspect_checkpoint_v2(
    path: impl AsRef<Path>,
    verify_hash: bool,
) -> Result<(String, String, String, u64), BurgQCoreError> {
    let (magic, hdr, digest, size, _) = inspect_checkpoint_any(path, verify_hash, None)?;
    Ok((magic, hdr, digest, size))
}

/// Inspect `BQCKPT02` or `BQCKPT03`, verifying SHA-256 and optional Ed25519 signature.
/// Returns `(magic, header_json, digest_hex, file_size_bytes, signer_pubkey_hex_opt)`.
pub fn inspect_checkpoint_any(
    path: impl AsRef<Path>,
    verify_hash: bool,
    expected_pubkey_hex: Option<&str>,
) -> Result<(String, String, String, u64, Option<String>), BurgQCoreError> {
    let mut file = fs::File::open(path)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to open checkpoint: {e}")))?;
    let file_size = file
        .metadata()
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to stat checkpoint: {e}")))?
        .len();
    if file_size < V2_PREFIX_LEN as u64 {
        return Err(BurgQCoreError::IntegrityError(
            "Checkpoint file is truncated (< 56-byte header)".into(),
        ));
    }
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read magic: {e}")))?;

    let is_v3 = &magic == CHECKPOINT_MAGIC_V3;
    let is_v2 = &magic == CHECKPOINT_MAGIC_V2;
    if !is_v2 && !is_v3 {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Unsupported checkpoint magic header (expected BQCKPT02/BQCKPT03, got {:?})",
            String::from_utf8_lossy(&magic)
        )));
    }
    let prefix_len = if is_v3 { V3_PREFIX_LEN } else { V2_PREFIX_LEN };
    if file_size < prefix_len as u64 {
        return Err(BurgQCoreError::IntegrityError(
            "Checkpoint file is truncated below prefix length".into(),
        ));
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|e| BurgQCoreError::IoError(format!("Seek failed: {e}")))?;
    let mut prefix = vec![0u8; prefix_len];
    file.read_exact(&mut prefix)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read header prefix: {e}")))?;

    let version = u32::from_le_bytes(prefix[8..12].try_into().unwrap());
    let expected_ver = if is_v3 { CHECKPOINT_VERSION_V3 } else { CHECKPOINT_VERSION_V2 };
    if version != expected_ver {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Unsupported checkpoint version {version} (expected {expected_ver})"
        )));
    }
    let flags = u32::from_le_bytes(prefix[12..16].try_into().unwrap());
    if (!is_v3 && flags != 0) || (is_v3 && (flags & !KNOWN_V3_FLAGS) != 0) {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Unsupported or tampered checkpoint flags: 0x{flags:08x}"
        )));
    }
    let header_len_u64 = u64::from_le_bytes(prefix[16..24].try_into().unwrap());
    let header_end = (prefix_len as u64)
        .checked_add(header_len_u64)
        .ok_or_else(|| BurgQCoreError::IntegrityError("Header length integer overflow".into()))?;
    let pad_len = ((64 - (header_end % 64)) % 64) as usize;
    let data_offset = header_end
        .checked_add(pad_len as u64)
        .ok_or_else(|| BurgQCoreError::IntegrityError("Data offset integer overflow".into()))?;
    if header_len_u64 > MAX_HEADER_BYTES || data_offset > file_size {
        return Err(BurgQCoreError::IntegrityError("Invalid checkpoint header length".into()));
    }
    let header_len = header_len_u64 as usize;
    let expected_digest = &prefix[24..56];

    let is_signed = is_v3 && (flags & FLAG_ED25519_SIGNED) != 0;
    let mut signer_hex: Option<String> = None;
    if is_signed {
        let pk_bytes: [u8; 32] = prefix[56..88].try_into().unwrap();
        let sig_bytes: [u8; 64] = prefix[88..152].try_into().unwrap();
        let vk = VerifyingKey::from_bytes(&pk_bytes)
            .map_err(|e| BurgQCoreError::IntegrityError(format!("Invalid Ed25519 pubkey: {e}")))?;
        let sig = Signature::from_bytes(&sig_bytes);
        vk.verify(expected_digest, &sig).map_err(|_| {
            BurgQCoreError::IntegrityError("Ed25519 signature verification failed; checkpoint tampered".into())
        })?;
        let pk_hex = hex::encode(pk_bytes);
        if let Some(exp_pk) = expected_pubkey_hex {
            if !pk_hex.eq_ignore_ascii_case(exp_pk.trim()) {
                return Err(BurgQCoreError::IntegrityError(
                    "Ed25519 signer public key does not match trusted expected key".into(),
                ));
            }
        }
        signer_hex = Some(pk_hex);
    } else if expected_pubkey_hex.is_some() {
        return Err(BurgQCoreError::IntegrityError(
            "Checkpoint is unsigned, but trusted Ed25519 pubkey verification was required".into(),
        ));
    }

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read header JSON: {e}")))?;
    let mut pad_bytes = vec![0u8; pad_len];
    if pad_len > 0 {
        file.read_exact(&mut pad_bytes)
            .map_err(|e| BurgQCoreError::IoError(format!("Failed to read header padding: {e}")))?;
        if pad_bytes.iter().any(|&b| b != 0) {
            return Err(BurgQCoreError::IntegrityError(
                "Non-zero bytes in checkpoint header alignment padding".into(),
            ));
        }
    }
    let header_json = std::str::from_utf8(&header_bytes)
        .map_err(|e| BurgQCoreError::SerializationError(format!("Invalid UTF-8 header JSON: {e}")))?
        .to_string();

    // Always verify full payload SHA-256 whenever Ed25519 signing or expected_pubkey_hex is active
    let effective_verify_hash = verify_hash || expected_pubkey_hex.is_some() || is_signed;
    let digest_hex = if effective_verify_hash {
        let mut hasher = Sha256::new();
        if is_v3 && (flags & FLAG_PREFIX_AUTH) != 0 {
            hasher.update(&prefix[0..24]);
        }
        hasher.update(&header_bytes);
        hasher.update(&pad_bytes);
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
                "SHA-256 checksum mismatch; checkpoint is corrupted or tampered".into(),
            ));
        }
        hex::encode(actual)
    } else {
        hex::encode(expected_digest)
    };

    let magic_str = if is_v3 { "BQCKPT03" } else { "BQCKPT02" };
    Ok((magic_str.into(), header_json, digest_hex, file_size, signer_hex))
}

/// Streaming single-FD verification & load for `BQCKPT02` / `BQCKPT03`.
pub fn load_checkpoint_v2(
    path: impl AsRef<Path>,
) -> Result<(String, Vec<u8>, String), BurgQCoreError> {
    let (hdr, data, digest, _) = load_checkpoint_v3(path, None)?;
    Ok((hdr, data, digest))
}

/// Single-FD streaming verify & load for `BQCKPT02` / `BQCKPT03` with optional Ed25519 pubkey pinning.
/// Eliminates double-open TOCTOU races and `unsafe` mmap SIGBUS hazards.
pub fn load_checkpoint_v3(
    path: impl AsRef<Path>,
    expected_pubkey_hex: Option<&str>,
) -> Result<(String, Vec<u8>, String, Option<String>), BurgQCoreError> {
    let mut file = fs::File::open(path.as_ref())
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to open checkpoint: {e}")))?;
    let file_size = file
        .metadata()
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to stat checkpoint: {e}")))?
        .len();
    if file_size < V2_PREFIX_LEN as u64 {
        return Err(BurgQCoreError::IntegrityError(
            "Checkpoint file is truncated (< 56-byte header)".into(),
        ));
    }
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read magic: {e}")))?;
    let is_v3 = &magic == CHECKPOINT_MAGIC_V3;
    let is_v2 = &magic == CHECKPOINT_MAGIC_V2;
    if !is_v2 && !is_v3 {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Unsupported checkpoint magic header (expected BQCKPT02/BQCKPT03, got {:?})",
            String::from_utf8_lossy(&magic)
        )));
    }
    let prefix_len = if is_v3 { V3_PREFIX_LEN } else { V2_PREFIX_LEN };
    if file_size < prefix_len as u64 {
        return Err(BurgQCoreError::IntegrityError(
            "Checkpoint file is truncated below prefix length".into(),
        ));
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|e| BurgQCoreError::IoError(format!("Seek failed: {e}")))?;
    let mut prefix = vec![0u8; prefix_len];
    file.read_exact(&mut prefix)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read header prefix: {e}")))?;

    let version = u32::from_le_bytes(prefix[8..12].try_into().unwrap());
    let expected_ver = if is_v3 { CHECKPOINT_VERSION_V3 } else { CHECKPOINT_VERSION_V2 };
    if version != expected_ver {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Unsupported checkpoint version {version} (expected {expected_ver})"
        )));
    }
    let flags = u32::from_le_bytes(prefix[12..16].try_into().unwrap());
    if (!is_v3 && flags != 0) || (is_v3 && (flags & !KNOWN_V3_FLAGS) != 0) {
        return Err(BurgQCoreError::IntegrityError(format!(
            "Unsupported or tampered checkpoint flags: 0x{flags:08x}"
        )));
    }
    let header_len_u64 = u64::from_le_bytes(prefix[16..24].try_into().unwrap());
    let header_end = (prefix_len as u64)
        .checked_add(header_len_u64)
        .ok_or_else(|| BurgQCoreError::IntegrityError("Header length integer overflow".into()))?;
    let pad_len = ((64 - (header_end % 64)) % 64) as usize;
    let data_offset = header_end
        .checked_add(pad_len as u64)
        .ok_or_else(|| BurgQCoreError::IntegrityError("Data offset integer overflow".into()))?;
    if header_len_u64 > MAX_HEADER_BYTES || data_offset > file_size {
        return Err(BurgQCoreError::IntegrityError("Invalid checkpoint header length".into()));
    }
    let expected_digest = &prefix[24..56];

    let is_signed = is_v3 && (flags & FLAG_ED25519_SIGNED) != 0;
    let mut signer_hex: Option<String> = None;
    if is_signed {
        let pk_bytes: [u8; 32] = prefix[56..88].try_into().unwrap();
        let sig_bytes: [u8; 64] = prefix[88..152].try_into().unwrap();
        let vk = VerifyingKey::from_bytes(&pk_bytes)
            .map_err(|e| BurgQCoreError::IntegrityError(format!("Invalid Ed25519 pubkey: {e}")))?;
        let sig = Signature::from_bytes(&sig_bytes);
        vk.verify(expected_digest, &sig).map_err(|_| {
            BurgQCoreError::IntegrityError("Ed25519 signature verification failed; checkpoint tampered".into())
        })?;
        let pk_hex = hex::encode(pk_bytes);
        if let Some(exp_pk) = expected_pubkey_hex {
            if !pk_hex.eq_ignore_ascii_case(exp_pk.trim()) {
                return Err(BurgQCoreError::IntegrityError(
                    "Ed25519 signer public key does not match trusted expected key".into(),
                ));
            }
        }
        signer_hex = Some(pk_hex);
    } else if expected_pubkey_hex.is_some() {
        return Err(BurgQCoreError::IntegrityError(
            "Checkpoint is unsigned, but trusted Ed25519 pubkey verification was required".into(),
        ));
    }

    let mut header_bytes = vec![0u8; header_len_u64 as usize];
    file.read_exact(&mut header_bytes)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read header JSON: {e}")))?;
    let mut pad_bytes = vec![0u8; pad_len];
    if pad_len > 0 {
        file.read_exact(&mut pad_bytes)
            .map_err(|e| BurgQCoreError::IoError(format!("Failed to read header padding: {e}")))?;
        if pad_bytes.iter().any(|&b| b != 0) {
            return Err(BurgQCoreError::IntegrityError(
                "Non-zero bytes in checkpoint header alignment padding".into(),
            ));
        }
    }
    let header_json = std::str::from_utf8(&header_bytes)
        .map_err(|e| BurgQCoreError::SerializationError(format!("Invalid UTF-8 header JSON: {e}")))?
        .to_string();

    let remaining_est = usize::try_from(file_size - data_offset).unwrap_or(0);
    let mut data_region = Vec::with_capacity(remaining_est);
    file.read_to_end(&mut data_region)
        .map_err(|e| BurgQCoreError::IoError(format!("Failed to read checkpoint payload: {e}")))?;

    let mut hasher = Sha256::new();
    if is_v3 && (flags & FLAG_PREFIX_AUTH) != 0 {
        hasher.update(&prefix[0..24]);
    }
    hasher.update(&header_bytes);
    hasher.update(&pad_bytes);
    hasher.update(&data_region);
    let actual = hasher.finalize();
    if actual.as_slice() != expected_digest {
        return Err(BurgQCoreError::IntegrityError(
            "SHA-256 checksum mismatch; checkpoint is corrupted or tampered".into(),
        ));
    }
    let digest_hex = hex::encode(actual);
    Ok((header_json, data_region, digest_hex, signer_hex))
}

/// Convert IEEE-754 `f32` to IEEE-754 binary16 (`f16` bits as `u16`).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let raw_exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if raw_exp == 0xFF {
        return if mant != 0 {
            sign | 0x7E00 | ((mant >> 13) as u16)
        } else {
            sign | 0x7C00
        };
    }
    let exp = raw_exp - 127 + 15;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        sign | (((m + 0x0000_1000) >> 13) as u16)
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        let rounded = mant + 0x0000_1000;
        if rounded >= 0x0080_0000 {
            let next_exp = exp + 1;
            if next_exp >= 31 {
                sign | 0x7C00
            } else {
                sign | ((next_exp as u16) << 10)
            }
        } else {
            sign | ((exp as u16) << 10) | ((rounded >> 13) as u16)
        }
    }
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // IEEE-754 binary16 subnormal: (-1)^s * mant * 2^-24
        let val = (mant as f32) * f32::from_bits(0x3380_0000);
        if sign != 0 { -val } else { val }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
    }
}

/// Pure-Rust GGML quantization encoders (`F32`, `F16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) matching `llama.cpp` block layouts.
/// Returns `(encoded_bytes, ggml_type_id)`.
pub fn quantize_ggml_f32(data: &[f32], qtype: &str) -> Result<(Vec<u8>, u32), BurgQCoreError> {
    let qt = qtype.to_ascii_lowercase();
    if matches!(qt.as_str(), "q8_0" | "q4_k" | "q4_k_m" | "q5_k" | "q5_k_m" | "q6_k")
        && data.iter().any(|v| !v.is_finite())
    {
        return Err(BurgQCoreError::NonFiniteValue {
            context: format!("quantize_ggml_f32({qt})"),
        });
    }
    let f16_min_pos = f16_bits_to_f32(0x0001);
    match qt.as_str() {
        "f32" => {
            let mut out = Vec::with_capacity(data.len() * 4);
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok((out, 0))
        }
        "f16" => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &v in data {
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            Ok((out, 1))
        }
        "q8_0" => {
            let n_blocks = data.len().div_ceil(32);
            let mut out = Vec::with_capacity(n_blocks * 34);
            for blk in 0..n_blocks {
                let start = blk * 32;
                let mut buf = [0.0f32; 32];
                let mut amax = 0.0f32;
                for i in 0..32 {
                    if start + i < data.len() {
                        let v = data[start + i];
                        buf[i] = v;
                        amax = amax.max(v.abs());
                    }
                }
                let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                let d16 = f32_to_f16_bits(d);
                let d_eff = f16_bits_to_f32(d16);
                let inv = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
                out.extend_from_slice(&d16.to_le_bytes());
                for v in buf {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
            Ok((out, 8))
        }
        "q4_k" | "q4_k_m" => {
            // GGML block_q4_K: 256 weights -> d(f16) + dmin(f16) + scales(12B) + qs(128B) = 144 bytes
            let n_super = data.len().div_ceil(256);
            let mut out = Vec::with_capacity(n_super * 144);
            for sb in 0..n_super {
                let base = sb * 256;
                let mut sub_scales = [0.0f32; 8];
                let mut sub_mins = [0.0f32; 8];
                let mut max_scale = 0.0f32;
                let mut max_min = 0.0f32;
                for j in 0..8 {
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for i in 0..32 {
                        let v = data.get(base + j * 32 + i).copied().unwrap_or(0.0);
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                    let mn_pos = (-mn).max(0.0);
                    let sc = ((mx + mn_pos) / 15.0).max(0.0);
                    sub_scales[j] = sc;
                    sub_mins[j] = mn_pos;
                    max_scale = max_scale.max(sc);
                    max_min = max_min.max(mn_pos);
                }
                let d_bits = f32_to_f16_bits(if max_scale > 0.0 {
                    (max_scale / 63.0).max(f16_min_pos)
                } else {
                    0.0
                });
                let dmin_bits = f32_to_f16_bits(if max_min > 0.0 {
                    (max_min / 63.0).max(f16_min_pos)
                } else {
                    0.0
                });
                let d = f16_bits_to_f32(d_bits);
                let dmin = f16_bits_to_f32(dmin_bits);
                let mut sc_q = [0u8; 8];
                let mut mn_q = [0u8; 8];
                for j in 0..8 {
                    sc_q[j] = if d > 0.0 { (sub_scales[j] / d).round().clamp(0.0, 63.0) as u8 } else { 0 };
                    mn_q[j] = if dmin > 0.0 { (sub_mins[j] / dmin).round().clamp(0.0, 63.0) as u8 } else { 0 };
                }
                let mut packed_scales = [0u8; 12];
                for j in 0..4 {
                    packed_scales[j] = sc_q[j] & 63;
                    packed_scales[j + 4] = mn_q[j] & 63;
                }
                for j in 4..8 {
                    packed_scales[j + 4] = (sc_q[j] & 0x0F) | ((mn_q[j] & 0x0F) << 4);
                    packed_scales[j - 4] |= (sc_q[j] >> 4) << 6;
                    packed_scales[j] |= (mn_q[j] >> 4) << 6;
                }
                let mut qs = [0u8; 128];
                for g in 0..4 {
                    let s0 = d * (sc_q[2 * g] as f32);
                    let m0 = dmin * (mn_q[2 * g] as f32);
                    let s1 = d * (sc_q[2 * g + 1] as f32);
                    let m1 = dmin * (mn_q[2 * g + 1] as f32);
                    let inv0 = if s0 > 0.0 { 1.0 / s0 } else { 0.0 };
                    let inv1 = if s1 > 0.0 { 1.0 / s1 } else { 0.0 };
                    for l in 0..32 {
                        let v0 = data.get(base + g * 64 + l).copied().unwrap_or(0.0);
                        let v1 = data.get(base + g * 64 + 32 + l).copied().unwrap_or(0.0);
                        let q0 = ((v0 + m0) * inv0).round().clamp(0.0, 15.0) as u8;
                        let q1 = ((v1 + m1) * inv1).round().clamp(0.0, 15.0) as u8;
                        qs[g * 32 + l] = q0 | (q1 << 4);
                    }
                }
                out.extend_from_slice(&d_bits.to_le_bytes());
                out.extend_from_slice(&dmin_bits.to_le_bytes());
                out.extend_from_slice(&packed_scales);
                out.extend_from_slice(&qs);
            }
            Ok((out, 12))
        }
        "q5_k" | "q5_k_m" => {
            // GGML block_q5_K: 256 weights -> d(2) + dmin(2) + scales(12) + qh(32) + qs(128) = 176 bytes
            let n_super = data.len().div_ceil(256);
            let mut out = Vec::with_capacity(n_super * 176);
            for sb in 0..n_super {
                let base = sb * 256;
                let mut sub_scales = [0.0f32; 8];
                let mut sub_mins = [0.0f32; 8];
                let mut max_scale = 0.0f32;
                let mut max_min = 0.0f32;
                for j in 0..8 {
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for i in 0..32 {
                        let v = data.get(base + j * 32 + i).copied().unwrap_or(0.0);
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                    let mn_pos = (-mn).max(0.0);
                    let sc = ((mx + mn_pos) / 31.0).max(0.0);
                    sub_scales[j] = sc;
                    sub_mins[j] = mn_pos;
                    max_scale = max_scale.max(sc);
                    max_min = max_min.max(mn_pos);
                }
                let d_bits = f32_to_f16_bits(if max_scale > 0.0 {
                    (max_scale / 63.0).max(f16_min_pos)
                } else {
                    0.0
                });
                let dmin_bits = f32_to_f16_bits(if max_min > 0.0 {
                    (max_min / 63.0).max(f16_min_pos)
                } else {
                    0.0
                });
                let d = f16_bits_to_f32(d_bits);
                let dmin = f16_bits_to_f32(dmin_bits);
                let mut sc_q = [0u8; 8];
                let mut mn_q = [0u8; 8];
                for j in 0..8 {
                    sc_q[j] = if d > 0.0 { (sub_scales[j] / d).round().clamp(0.0, 63.0) as u8 } else { 0 };
                    mn_q[j] = if dmin > 0.0 { (sub_mins[j] / dmin).round().clamp(0.0, 63.0) as u8 } else { 0 };
                }
                let mut packed_scales = [0u8; 12];
                for j in 0..4 {
                    packed_scales[j] = sc_q[j] & 63;
                    packed_scales[j + 4] = mn_q[j] & 63;
                }
                for j in 4..8 {
                    packed_scales[j + 4] = (sc_q[j] & 0x0F) | ((mn_q[j] & 0x0F) << 4);
                    packed_scales[j - 4] |= (sc_q[j] >> 4) << 6;
                    packed_scales[j] |= (mn_q[j] >> 4) << 6;
                }
                let mut qh = [0u8; 32];
                let mut qs = [0u8; 128];
                for g in 0..4 {
                    let s0 = d * (sc_q[2 * g] as f32);
                    let m0 = dmin * (mn_q[2 * g] as f32);
                    let s1 = d * (sc_q[2 * g + 1] as f32);
                    let m1 = dmin * (mn_q[2 * g + 1] as f32);
                    let inv0 = if s0 > 0.0 { 1.0 / s0 } else { 0.0 };
                    let inv1 = if s1 > 0.0 { 1.0 / s1 } else { 0.0 };
                    let u1 = 1u8 << (2 * g);
                    let u2 = 1u8 << (2 * g + 1);
                    for l in 0..32 {
                        let v0 = data.get(base + g * 64 + l).copied().unwrap_or(0.0);
                        let v1 = data.get(base + g * 64 + 32 + l).copied().unwrap_or(0.0);
                        let q0 = ((v0 + m0) * inv0).round().clamp(0.0, 31.0) as u8;
                        let q1 = ((v1 + m1) * inv1).round().clamp(0.0, 31.0) as u8;
                        qs[g * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                        if (q0 & 16) != 0 {
                            qh[l] |= u1;
                        }
                        if (q1 & 16) != 0 {
                            qh[l] |= u2;
                        }
                    }
                }
                out.extend_from_slice(&d_bits.to_le_bytes());
                out.extend_from_slice(&dmin_bits.to_le_bytes());
                out.extend_from_slice(&packed_scales);
                out.extend_from_slice(&qh);
                out.extend_from_slice(&qs);
            }
            Ok((out, 13))
        }
        "q6_k" => {
            // GGML block_q6_K: 256 weights -> ql(128) + qh(64) + scales(16 i8) + d(2 f16) = 210 bytes
            let n_super = data.len().div_ceil(256);
            let mut out = Vec::with_capacity(n_super * 210);
            for sb in 0..n_super {
                let base = sb * 256;
                let mut sub_sc = [0.0f32; 16];
                let mut max_abs_sc = 0.0f32;
                for (j, slot) in sub_sc.iter_mut().enumerate() {
                    let mut amax = 0.0f32;
                    for i in 0..16 {
                        amax = amax.max(data.get(base + j * 16 + i).copied().unwrap_or(0.0).abs());
                    }
                    let sc = amax / 31.0;
                    *slot = sc;
                    max_abs_sc = max_abs_sc.max(sc);
                }
                let d_bits = f32_to_f16_bits(if max_abs_sc > 0.0 {
                    (max_abs_sc / 127.0).max(f16_min_pos)
                } else {
                    0.0
                });
                let d = f16_bits_to_f32(d_bits);
                let mut sc_i8 = [0i8; 16];
                for j in 0..16 {
                    sc_i8[j] = if d > 0.0 { (sub_sc[j] / d).round().clamp(-127.0, 127.0) as i8 } else { 0 };
                }
                let mut ql = [0u8; 128];
                let mut qh = [0u8; 64];
                for half in 0..2 {
                    let h_base = base + half * 128;
                    let ql_off = half * 64;
                    let qh_off = half * 32;
                    let sc_off = half * 8;
                    for l in 0..32 {
                        let is = l / 16;
                        let s0 = d * (sc_i8[sc_off + is] as f32);
                        let s1 = d * (sc_i8[sc_off + is + 2] as f32);
                        let s2 = d * (sc_i8[sc_off + is + 4] as f32);
                        let s3 = d * (sc_i8[sc_off + is + 6] as f32);
                        let q = |v: f32, s: f32| -> u8 {
                            if s == 0.0 {
                                32
                            } else {
                                ((v / s).round() + 32.0).clamp(0.0, 63.0) as u8
                            }
                        };
                        let q1 = q(data.get(h_base + l).copied().unwrap_or(0.0), s0);
                        let q2 = q(data.get(h_base + l + 32).copied().unwrap_or(0.0), s1);
                        let q3 = q(data.get(h_base + l + 64).copied().unwrap_or(0.0), s2);
                        let q4 = q(data.get(h_base + l + 96).copied().unwrap_or(0.0), s3);
                        ql[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                        ql[ql_off + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                        qh[qh_off + l] = ((q1 >> 4) & 3)
                            | (((q2 >> 4) & 3) << 2)
                            | (((q3 >> 4) & 3) << 4)
                            | (((q4 >> 4) & 3) << 6);
                    }
                }
                out.extend_from_slice(&ql);
                out.extend_from_slice(&qh);
                for &sc in &sc_i8 {
                    out.push(sc as u8);
                }
                out.extend_from_slice(&d_bits.to_le_bytes());
            }
            Ok((out, 14))
        }
        other => Err(BurgQCoreError::SerializationError(format!(
            "Unsupported GGML quantization '{other}'. Expected: f32, f16, q8_0, q4_k_m, q5_k_m, q6_k"
        ))),
    }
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
    let end = cur
        .checked_add(len)
        .ok_or_else(|| BurgQCoreError::IntegrityError("Integer overflow decoding checkpoint".into()))?;
    if end > buf.len() {
        return Err(BurgQCoreError::IntegrityError(
            "Unexpected EOF while decoding checkpoint payload".into(),
        ));
    }
    let out = &buf[*cur..end];
    *cur = end;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_checkpoint_roundtrip_and_tamper_detection() {
        let tmp = std::env::temp_dir().join("burgq_test_ckpt_v1.bqckpt");
        let mut buffers = BTreeMap::new();
        buffers.insert("quantum.weights".into(), vec![1u8, 2, 3, 4, 5, 6, 7, 8]);
        let meta = r#"{"epoch":3,"loss":0.25}"#;
        let digest = save_checkpoint(&tmp, meta, &buffers).unwrap();
        assert_eq!(digest.len(), 64);

        let (loaded_meta, loaded_bufs, loaded_digest) = load_checkpoint(&tmp).unwrap();
        assert_eq!(loaded_meta, meta);
        assert_eq!(loaded_bufs, buffers);
        assert_eq!(loaded_digest, digest);

        let mut raw = fs::read(&tmp).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&tmp, &raw).unwrap();
        assert!(matches!(load_checkpoint(&tmp), Err(BurgQCoreError::IntegrityError(_))));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn test_bqckpt03_ed25519_signed_mmap_and_tamper_reject() {
        let tmp = std::env::temp_dir().join("burgq_test_ckpt_v3.bqckpt");
        let (sk_hex, pk_hex) = generate_ed25519_keypair();
        let payload = b"BURG_Q_V3_TENSOR_DATA_64BYTE_ALIGNED_TEST";
        let (digest, signer) = save_checkpoint_v3(&tmp, r#"{"v":3}"#, payload, Some(&sk_hex)).unwrap();
        assert_eq!(signer.as_deref(), Some(pk_hex.as_str()));

        let (hdr, data, dig2, sig_pk) = load_checkpoint_v3(&tmp, Some(&pk_hex)).unwrap();
        assert_eq!(hdr, r#"{"v":3}"#);
        assert_eq!(data.as_slice(), payload);
        assert_eq!(dig2, digest);
        assert_eq!(sig_pk.as_deref(), Some(pk_hex.as_str()));

        // Wrong pubkey MUST fail
        let (_, wrong_pk) = generate_ed25519_keypair();
        assert!(load_checkpoint_v3(&tmp, Some(&wrong_pk)).is_err());

        // Single-byte tamper MUST fail
        let mut raw = fs::read(&tmp).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        fs::write(&tmp, &raw).unwrap();
        assert!(load_checkpoint_v3(&tmp, Some(&pk_hex)).is_err());
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn test_ggml_kquant_block_sizes() {
        let data: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.013).sin()).collect();
        let (b_q4, t4) = quantize_ggml_f32(&data, "q4_k_m").unwrap();
        let (b_q5, t5) = quantize_ggml_f32(&data, "q5_k_m").unwrap();
        let (b_q6, t6) = quantize_ggml_f32(&data, "q6_k").unwrap();
        let (b_q8, t8) = quantize_ggml_f32(&data, "q8_0").unwrap();
        assert_eq!((t4, b_q4.len()), (12, 2 * 144));
        assert_eq!((t5, b_q5.len()), (13, 2 * 176));
        assert_eq!((t6, b_q6.len()), (14, 2 * 210));
        assert_eq!((t8, b_q8.len()), (8, 16 * 34));
    }

    #[test]
    fn test_f16_subnormal_and_small_weight_q4k_accuracy() {
        for &bits in &[0x0001u16, 0x0200, 0x03FF, 0x0400, 0x8200] {
            let v = f16_bits_to_f32(bits);
            assert_eq!(f32_to_f16_bits(v), bits, "roundtrip failed for f16 bits {bits:#06x}");
        }
        // Small 4B-scale deterministic pseudo-Gaussian weights (std ~ 0.01)
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut data = Vec::with_capacity(512);
        for _ in 0..512 {
            let mut sum = 0.0f32;
            for _ in 0..12 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                sum += ((state >> 40) as f32) / ((1u32 << 24) as f32);
            }
            data.push((sum - 6.0) * 0.01);
        }
        let (bytes, tid) = quantize_ggml_f32(&data, "q4_k_m").unwrap();
        assert_eq!((tid, bytes.len()), (12, 2 * 144));
        let mut decoded = [0.0f32; 512];
        for sb in 0..2 {
            let o = sb * 144;
            let d = f16_bits_to_f32(u16::from_le_bytes([bytes[o], bytes[o + 1]]));
            let dmin = f16_bits_to_f32(u16::from_le_bytes([bytes[o + 2], bytes[o + 3]]));
            let sc = &bytes[o + 4..o + 16];
            let qs = &bytes[o + 16..o + 144];
            let get_sm = |j: usize| -> (f32, f32) {
                if j < 4 {
                    ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
                } else {
                    (
                        ((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4)) as f32,
                        ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f32,
                    )
                }
            };
            for g in 0..4 {
                let (s0, m0) = get_sm(2 * g);
                let (s1, m1) = get_sm(2 * g + 1);
                let d1 = d * s0;
                let min1 = dmin * m0;
                let d2 = d * s1;
                let min2 = dmin * m1;
                for l in 0..32 {
                    let qv = qs[g * 32 + l];
                    decoded[sb * 256 + g * 64 + l] = d1 * ((qv & 0x0F) as f32) - min1;
                    decoded[sb * 256 + g * 64 + 32 + l] = d2 * ((qv >> 4) as f32) - min2;
                }
            }
        }
        let in_mean: f32 = data.iter().sum::<f32>() / 512.0;
        let out_mean: f32 = decoded.iter().sum::<f32>() / 512.0;
        assert!((out_mean - in_mean).abs() < 1e-3, "mean drift too large: in={in_mean}, out={out_mean}");
        let mut cov = 0.0f64;
        let mut vx = 0.0f64;
        let mut vy = 0.0f64;
        for i in 0..512 {
            let dx = (data[i] - in_mean) as f64;
            let dy = (decoded[i] - out_mean) as f64;
            cov += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
        let corr = cov / (vx.sqrt() * vy.sqrt());
        assert!(corr > 0.99, "Q4_K correlation too low on std=0.01 weights: {corr}");
    }

    #[test]
    fn test_red_team_f16_overflow_ggml_nan_and_bqckpt03_prefix_auth() {
        // Finite f32 overflow must become +/-Inf (0x7C00 / 0xFC00), NEVER NaN (0x7E00)
        assert_eq!(f32_to_f16_bits(100_000.0), 0x7C00);
        assert_eq!(f32_to_f16_bits(-100_000.0), 0xFC00);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert!((f32_to_f16_bits(f32::NAN) & 0x7C00) == 0x7C00 && (f32_to_f16_bits(f32::NAN) & 0x03FF) != 0);

        // Non-finite weights must be rejected by GGML block quantizers
        let bad = vec![0.1f32, f32::NAN, 0.2f32];
        assert!(quantize_ggml_f32(&bad, "q4_k_m").is_err());
        assert!(quantize_ggml_f32(&[f32::INFINITY; 32], "q8_0").is_err());

        // Small-scale q6_k block must not collapse d to zero
        let tiny = vec![1e-4f32; 256];
        let (q6_bytes, _) = quantize_ggml_f32(&tiny, "q6_k").unwrap();
        let d_bits = u16::from_le_bytes([q6_bytes[208], q6_bytes[209]]);
        assert!(d_bits != 0, "q6_k scale underflowed to zero on 1e-4 block");

        // BQCKPT03 must reject tampered prefix flags and verify_hash=false forgery on signed files
        let tmp = std::env::temp_dir().join("burgq_test_rt_v3_prefix.bqckpt");
        let (sk_hex, pk_hex) = generate_ed25519_keypair();
        save_checkpoint_v3(&tmp, r#"{"ok":1}"#, b"PAYLOAD_1234", Some(&sk_hex)).unwrap();
        // Tamper body and test inspect_checkpoint_any(verify_hash=false, Some(pk_hex))
        let mut raw = fs::read(&tmp).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&tmp, &raw).unwrap();
        assert!(inspect_checkpoint_any(&tmp, false, Some(&pk_hex)).is_err());
        assert!(inspect_checkpoint_any(&tmp, false, None).is_err());

        // Restore body and tamper FLAG_PREFIX_AUTH bit -> must fail SHA-256
        raw[last] ^= 0xFF;
        raw[12] &= !(FLAG_PREFIX_AUTH as u8);
        fs::write(&tmp, &raw).unwrap();
        assert!(load_checkpoint_v3(&tmp, Some(&pk_hex)).is_err());
        let _ = fs::remove_file(&tmp);
    }
}
