"""Fetch the declared source files and prepare the requested datasets."""
from pathlib import Path
from shutil import copyfileobj
from urllib.parse import urlsplit
from urllib.request import urlretrieve
from zipfile import ZipFile

from .prepare import prepare


def source_file(spec, raw):
    archive = raw / Path(urlsplit(spec.url).path).name
    if not archive.is_file():
        temp = archive.with_suffix(archive.suffix + ".part")
        urlretrieve(spec.url, temp)
        temp.replace(archive)
    if "member" not in spec:
        return archive
    path = raw / spec.member
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".part")
        with ZipFile(archive) as source, source.open(spec.member) as member, temp.open("wb") as target:
            copyfileobj(member, target)
        temp.replace(path)
    return path


def download(cfg):
    raw = Path(cfg.raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    for name in cfg.include:
        if all((Path(cfg.out_dir) / f"{name}.{ext}").is_file() for ext in ("json", "npz")):
            continue
        spec = cfg.datasets[name]
        prepare(name=name, input=str(source_file(spec, raw)), format=spec.format,
                k_user=spec.k, k_item=spec.k, out_dir=cfg.out_dir)
