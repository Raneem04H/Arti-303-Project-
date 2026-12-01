from src.dataset_hash import compute_dataset_hash


def test_hash_ignores_line_endings(tmp_path):
    lf_file = tmp_path / "lf.csv"
    crlf_file = tmp_path / "crlf.csv"

    lf_file.write_bytes(b"subject,body\nhello,world\n")
    crlf_file.write_bytes(b"subject,body\r\nhello,world\r\n")

    assert compute_dataset_hash(lf_file) == compute_dataset_hash(crlf_file)


def test_hash_detects_content_changes(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"

    first.write_bytes(b"hello,world\n")
    second.write_bytes(b"hello,python\n")

    assert compute_dataset_hash(first) != compute_dataset_hash(second)