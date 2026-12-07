from zipfile import ZipFile

import numpy as np
from omegaconf import OmegaConf

from recsys.data.download import download
from recsys.data.sequences import training_tensors


def test_training_pairs_are_left_padded_and_truncated():
    seqs = [np.array(seq) for seq in ([9], [2, 4], [1, 2, 3, 4, 5])]
    x, y = training_tensors(seqs, 3, "cpu")
    assert x.tolist() == [[0, 0, 2], [2, 3, 4]]
    assert y.tolist() == [[0, 0, 4], [3, 4, 5]]


def test_download_prepares_text_and_zip_and_resumes(tmp_path, configure):
    files = tmp_path / "source"
    files.mkdir()
    txt = files / "ratings.txt"
    txt.write_text("1 1\n1 2\n2 1\n2 2\n")
    archive = files / "dataset.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("source/ratings.dat", "1::1::5::1\n1::2::5::2\n2::1::5::3\n2::2::5::4\n")
    output = tmp_path / "processed"
    task = configure("task=download", f"data.dir={output}", f"task.raw_dir={tmp_path / 'raw'}").task
    fixtures = {
        "text": {"url": txt.as_uri(), "format": "txt", "k": 1},
        "archive": {"url": archive.as_uri(), "member": "source/ratings.dat", "format": "ml-1m", "k": 1},
    }
    task.datasets = OmegaConf.create(fixtures)
    task.include = list(fixtures)
    download(task)
    with np.load(output / "text.npz") as text, np.load(output / "archive.npz") as zipped:
        np.testing.assert_array_equal(text["seq_items"], zipped["seq_items"])
        assert text["offsets"].tolist() == [0, 2, 4]
    first = (output / "text.npz").stat().st_mtime_ns
    download(task)
    assert (output / "text.npz").stat().st_mtime_ns == first
