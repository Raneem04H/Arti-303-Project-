import hashlib
from pathlib import Path


def compute_dataset_hash(dataset_path):
    """Compute a SHA-256 hash with normalized line endings."""
    data = Path(dataset_path).read_bytes()
    normalized_data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(normalized_data).hexdigest()