import json
from unittest.mock import patch

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from recsys.__main__ import main
from recsys.s3 import upload_results


@pytest.fixture(autouse=True)
def isolated_s3_settings(monkeypatch):
    for key in ("RECSYS_UPLOAD", "RECSYS_S3_JSON", "S3_BUCKET", "S3_PREFIX"):
        monkeypatch.delenv(key, raising=False)


def test_s3_preserves_keys_and_skips_private_files(tmp_path, configure, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "results"
    (root / "tables").mkdir(parents=True)
    (root / ".secrets").mkdir()
    result = root / "tables" / "summary.csv"
    result.write_text("tag,ndcg\nce,0.3\n")
    (root / "partial.tmp").write_text("unfinished")
    (root / ".secrets" / "hidden").write_text("excluded")
    credentials = tmp_path / ".secrets" / "s3.json"
    credentials.parent.mkdir()
    credentials.write_text(json.dumps({"aws_access_key_id": "test", "aws_secret_access_key": "test",
                                       "bucket": "test-bucket", "prefix": "test-study"}))
    (root / "link").symlink_to(credentials)
    cfg = configure("task=upload", f"upload.source={root}")
    client = boto3.client("s3", aws_access_key_id="test", aws_secret_access_key="test", region_name="us-east-1")
    with Stubber(client) as stub, patch("recsys.s3.boto3.client", return_value=client), \
         patch.object(client, "upload_file", wraps=client.upload_file) as transfer:
        stub.add_response("put_object", {})
        main.__wrapped__(cfg)
        transfer.assert_called_once_with(str(result), "test-bucket", "test-study/results/tables/summary.csv")
        stub.assert_no_pending_responses()


def test_upload_error_propagates_with_vault_credentials(tmp_path, configure, monkeypatch):
    monkeypatch.setenv("RECSYS_S3_JSON", json.dumps({"access_key": "test", "secret_key": "test"}))
    (tmp_path / "summary.csv").write_text("ndcg\n0.3\n")
    cfg = configure("upload.bucket=test-bucket").upload
    client = boto3.client("s3", aws_access_key_id="test", aws_secret_access_key="test", region_name="us-east-1")
    with Stubber(client) as stub, patch("recsys.s3.boto3.client", return_value=client):
        stub.add_client_error("put_object", service_error_code="AccessDenied", http_status_code=403)
        with pytest.raises((boto3.exceptions.S3UploadFailedError, ClientError), match="AccessDenied"):
            upload_results(cfg, tmp_path)


def test_completed_run_does_not_read_credentials_by_default(tmp_path, configure):
    (tmp_path / "saved").mkdir()
    (tmp_path / "saved" / "result.json").write_text("{}")
    cfg = configure(f"output_dir={tmp_path}", "run_name=saved", f"upload.credentials_file={tmp_path}/absent")
    with patch("recsys.s3.upload_results") as upload:
        main.__wrapped__(cfg)
        upload.assert_not_called()
