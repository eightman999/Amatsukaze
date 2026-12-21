//! Linux x64, single llama-server scheduler thread. The opaque payload is a
//! b13171 sequence (positions + native Q8 K/V), never a pre-RoPE float page.
use mugen_core::manifest::{MugenModelSignature, SIG_FLAG_ROPE_INTERLEAVED};
use mugen_core::storage::PageBlockFile;
use mugen_core::types::QuantType;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

const CHUNK: usize = 8 * 1024 * 1024;
const O_TMPFILE: i32 = 0o20200000; // Linux x86_64 __O_TMPFILE | O_DIRECTORY
const SIGNATURE: MugenModelSignature = MugenModelSignature {
    // The launcher pins this exact GGUF including its vocabulary.
    model_weights_hash: [
        0x63, 0x8b, 0xff, 0x03, 0xd0, 0x1a, 0x73, 0xb9, 0xa6, 0xef, 0xb8, 0x69, 0xf8, 0x04, 0x4e,
        0x62,
    ],
    vocab_hash: 0x9f42664e947d1fc4,
    n_layer: 52,
    n_head_kv: 2,
    head_dim: 128,
    page_tokens: 1,
    quant_type: QuantType::Q8_0,
    flags: SIG_FLAG_ROPE_INTERLEAVED,
    rope_freq_base: 500000.0,
    rope_freq_scale: 1.0,
};

pub struct Snapshot {
    file: PageBlockFile,
    chunks: Vec<(u64, u32)>,
    len: usize,
}

impl Snapshot {
    fn save(dir: &Path, bytes: &[u8]) -> Option<Self> {
        let meta = dir.symlink_metadata().ok()?;
        if !meta.is_dir() || meta.mode() & 0o077 != 0 || bytes.is_empty() {
            return None;
        }
        // No pathname, no reopen across restarts, and no orphan on SIGKILL.
        let fd: File = OpenOptions::new()
            .read(true)
            .write(true)
            .mode(0o600)
            .custom_flags(O_TMPFILE)
            .open(dir)
            .ok()?;
        if fd.metadata().ok()?.nlink() != 0 {
            return None;
        }
        let stride = bytes.len().min(CHUNK).next_multiple_of(4096);
        let mut file = PageBlockFile::from_exclusive_file(fd, SIGNATURE, stride as u64).ok()?;
        let mut chunks = Vec::new();
        for (i, chunk) in bytes.chunks(CHUNK).enumerate() {
            chunks.push(file.write_slot(i as u64, chunk).ok()?);
        }
        Some(Self {
            file,
            chunks,
            len: bytes.len(),
        })
    }

    fn read(&mut self, dest: &mut [u8]) -> Option<()> {
        if self.len != dest.len() || self.chunks.len() != dest.len().div_ceil(CHUNK) {
            return None;
        }
        for (&(offset, crc), buf) in self.chunks.iter().zip(dest.chunks_mut(CHUNK)) {
            let page = self.file.read_slot(offset, buf.len(), crc).ok()?;
            buf.copy_from_slice(&page);
        }
        Some(())
    }
}

// SAFETY: C++ owns these buffers for the duration of the call. Exactly one
// shared_ptr deleter drops each non-null handle. No reads race with release.
#[no_mangle]
pub unsafe extern "C" fn mio_page_save(src: *const u8, len: usize) -> *mut Snapshot {
    if src.is_null() || len == 0 || len > isize::MAX as usize {
        return std::ptr::null_mut();
    }
    let result = std::panic::catch_unwind(|| {
        let path = std::env::var_os("MIO_MUGEN_DIR")?;
        Snapshot::save(Path::new(&path), std::slice::from_raw_parts(src, len))
    });
    result
        .ok()
        .flatten()
        .map_or(std::ptr::null_mut(), |s| Box::into_raw(Box::new(s)))
}

#[no_mangle]
pub unsafe extern "C" fn mio_page_read(page: *mut Snapshot, dst: *mut u8, len: usize) -> bool {
    if page.is_null() || dst.is_null() || len > isize::MAX as usize {
        return false;
    }
    std::panic::catch_unwind(|| {
        (*page)
            .read(std::slice::from_raw_parts_mut(dst, len))
            .is_some()
    })
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn mio_page_drop(page: *mut Snapshot) {
    if !page.is_null() {
        drop(Box::from_raw(page));
    }
}

#[test]
fn round_trip_and_reject_corruption() {
    let dir = std::env::current_dir().unwrap();
    let bytes = vec![37; CHUNK + 113];
    let mut saved = Snapshot::save(&dir, &bytes).unwrap();
    let mut out = vec![0; bytes.len()];
    assert!(saved.read(&mut out[..CHUNK]).is_none());
    saved.read(&mut out).unwrap();
    assert_eq!(out, bytes);
    saved.chunks[1].1 ^= 1;
    assert!(saved.read(&mut out).is_none());
}
