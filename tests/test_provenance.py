import hashlib
import json
from importlib.resources import files


def test_all_packaged_operators_match_distribution_integrity_manifest():
    root = files('celldatum')
    records = json.loads(root.joinpath('_core/provenance.json').read_text())
    assert len(records) == 8
    for relative, digest in records.items():
        data = root.joinpath(relative.removeprefix('celldatum/')).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
