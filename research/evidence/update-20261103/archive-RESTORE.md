# CAN Security Central cold archive — 2026-11-03

Drive folder: https://drive.google.com/drive/folders/1XCSyDRIWITCVbzdDOkM0KsIIN3YeMIYX

Archived scope (inactive historical results, no model checkpoints):
- C:\Users\mitch\Documents\Codex\2026-10-20\can-security-central\outputs\detector-engineering\autonomous\experiments\004-fixed-probability-ensemble
- C:\Users\mitch\Documents\Codex\2026-10-20\can-security-central\outputs\road-id-feasibility\diagnosis

MANIFEST.json lists all 2,185 original paths, byte sizes, modification times and SHA-256 hashes (1,184,919,432 source bytes). PARTS.json lists all 28 ordered archive fragments and their Drive IDs, sizes and SHA-256 hashes. These fragments form one gzip-compressed TAR stream; do not extract fragments independently.

Recovery evidence: CLOUD_RESTORE_VERIFIED.json records a complete second download of the fragments, full TAR parsing, every member's size/SHA-256 comparison, and a physical small-file restore/readback check. Transfer receipts contain stable Drive IDs, not expiring download credentials.

## Restore
1. Download MANIFEST.json, PARTS.json, RESTORE.py and all archive.tar.gz.part0001 through part0028 from this folder. Keep the fragment names unchanged in one folder, for example this project's storage-archive-20261103\downloaded-parts.
2. Keep the active project and installed Python environments in place. Restoration requires only Python 3 standard library (tested with C:\Python312\python.exe). The archive contains result data; the project's existing NumPy/PyTorch environments remain local for later analysis.
3. Run this from PowerShell, replacing the --parts directory if needed:

& C:\Python312\python.exe -B -I 'C:\Users\mitch\Documents\Codex\2026-10-20\can-security-central\storage-archive-20261103\RESTORE.py' --parts 'C:\Users\mitch\Documents\Codex\2026-10-20\can-security-central\storage-archive-20261103\downloaded-parts'

The script streams fragments without making a combined TAR file, verifies fragment and member checksums, recreates the exact original paths and modification times, and refuses to overwrite a differing existing file. Allow 1.19 GB for restored files plus a 512 MiB buffer, in addition to already downloaded fragments (about916 MB). Use --destination with another workspace root for an isolated recovery. Keep this handoff, manifests and the Drive copy after restoration.

Preserved locally: current detector work/bank/calibration, baseline006, unfinished005, experiments001/002/003/007/008, all source code, dependencies/environments, credentials/shared tools, and every file in cav-security-lab. No shared caches or other projects were selected. The numerical goal remains checkpointed; cleanup does not restart training.
