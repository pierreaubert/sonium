//! Native simulation adapters for the standalone GPUI demo applications.

// Rust guideline compliant 2026-10-09

pub mod adapters;
pub mod catalog;
pub(crate) use sonium_speaker_contract::lab as data;

/// Complete the output in the destination directory before replacing the published file.
///
/// # Errors
/// Returns an I/O error if creating, writing, flushing, or persisting the temporary file fails.
pub fn publish(
    path: &std::path::Path,
    write: impl FnOnce(&mut std::io::BufWriter<&mut std::fs::File>) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::io::Write;
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    let mut pending = tempfile::NamedTempFile::new_in(folder)?;
    {
        let mut writer = std::io::BufWriter::new(pending.as_file_mut());
        write(&mut writer)?;
        writer.flush()?;
    }
    pending.persist(path)?;
    Ok(())
}
