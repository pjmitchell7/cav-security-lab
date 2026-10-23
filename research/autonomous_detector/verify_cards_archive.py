"""Independent full-file checksum and outer-directory check, no decompression."""
import hashlib
import json
import time
import zipfile
from pathlib import Path, PurePosixPath

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / 'outputs/detector-engineering/autonomous/resource_qualification/cards_recovery'


def main():
    out = ROOT / 'INDEPENDENT_ARCHIVE_CHECK.json'
    if out.exists():
        raise FileExistsError('Preserve existing verification')
    receipt = json.loads((ROOT / 'ASSEMBLY_RECEIPT.json').read_text())
    metadata = json.loads((ROOT / 'publisher_bitstream_metadata.json').read_text())
    archive = (ROOT / 'CAN.publisher-verified.zip').resolve()
    assert archive.parent == ROOT.resolve() and archive.is_file()
    before = archive.stat()
    assert before.st_size == metadata['sizeBytes'] == 3628841816
    assert metadata['checkSum']['checkSumAlgorithm'].upper() == 'MD5'
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    start = time.monotonic()
    with archive.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            md5.update(block)
            sha256.update(block)
            if time.monotonic() - start > 600:
                raise RuntimeError('Ten-minute verification guard')
    assert md5.hexdigest() == metadata['checkSum']['value']
    assert sha256.hexdigest() == 'fd5ef917b3caf56bacd945d201e7bcaebf702bfef34d3716c5925057a290ee4d'
    names = []
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            path = PurePosixPath(entry.filename)
            assert not path.is_absolute() and '..' not in path.parts and ':' not in entry.filename
            names.append(dict(name=entry.filename, compressed_bytes=entry.compress_size,
                              uncompressed_bytes=entry.file_size, crc32=entry.CRC))
    after = archive.stat()
    assert before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
    result = dict(passed=True, archive=str(archive), size_bytes=after.st_size,
        publisher_md5=md5.hexdigest(), independently_read_sha256=sha256.hexdigest(),
        full_file_read=True, outer_entries=names, decompression_performed=False,
        wall_seconds=time.monotonic() - start,
        publisher_metadata_sha256=hashlib.sha256((ROOT / 'publisher_bitstream_metadata.json').read_bytes()).hexdigest(),
        assembly_receipt_sha256=hashlib.sha256((ROOT / 'ASSEMBLY_RECEIPT.json').read_bytes()).hexdigest(),
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        qualification='Byte-complete publisher archive only. Recording groups, labels, release transformations, bus/schema, rights and reserved confirmation roles still need qualification; no model or frames accessed.')
    with out.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(dict(passed=True, size_bytes=after.st_size, outer_entries=len(names), seconds=result['wall_seconds'])))


if __name__ == '__main__':
    main()
