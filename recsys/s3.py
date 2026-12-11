"""Publish a results directory using S3 managed transfers."""
import json
import os
from pathlib import Path

import boto3


def upload_results(cfg, source):
    source = Path(source)
    if not source.is_dir() or source.is_symlink():
        raise ValueError(f"Missing results directory: {source}")
    credentials_file = Path(cfg.credentials_file)
    secret = os.environ.get("RECSYS_S3_JSON")
    credentials = json.loads(secret if secret is not None else credentials_file.read_text())
    access = credentials.get("aws_access_key_id") or credentials.get("access_key")
    key = credentials.get("aws_secret_access_key") or credentials.get("secret_key")
    bucket = cfg.bucket or credentials.get("bucket")
    if not (access and key and bucket):
        raise ValueError("S3 upload requires an access key, a secret key and a bucket")
    prefix = cfg.prefix if cfg.prefix is not None else credentials.get("prefix", "recsys")
    destination = "/".join(part for part in (prefix.strip("/"), source.resolve().name) if part)
    client = boto3.client(
        "s3", aws_access_key_id=access, aws_secret_access_key=key,
        aws_session_token=credentials.get("aws_session_token"),
        endpoint_url=credentials.get("endpoint_url"), region_name=credentials.get("region_name"),
    )
    count = 0
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if path.is_symlink() or not path.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        if path.resolve() == credentials_file.resolve() or path.suffix in {".tmp", ".part"}:
            continue
        client.upload_file(str(path), bucket, f"{destination}/{relative.as_posix()}")
        count += 1
    if not count:
        raise ValueError(f"No result files to upload in {source}")
    print(f"Uploaded {count} files to s3://{bucket}/{destination}/")
