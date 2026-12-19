import os
from datetime import datetime
from unittest.mock import Mock, patch

import pytest
import torch
from pfns.run_logger import download_model_from_wandb


@pytest.mark.parametrize("local_id,remote_id,offset,downloads", [
    ("abc", "abc", -60, 1),
    ("abc", "abc", 0, 0),
    ("abc", "abc", 60, 0),
    ("other", "abc", -60, 0),
    ("abc", "other", -60, 1),
])
@patch("wandb.Api")
def test_checkpoint_replacement(api, tmp_path, local_id, remote_id, offset, downloads):
    local = tmp_path / "local.pt"
    remote = tmp_path / "download" / "model.pt"
    remote.parent.mkdir()
    for epoch, (path, run_id) in enumerate([(local, local_id), (remote, remote_id)]):
        torch.save({"config": {"wandb_run_id": run_id}, "model_state_dict": {}, "epoch": epoch}, path)

    artifact = Mock(type="model", aliases=["latest"], created_at="2023-11-14T00:00:00Z")
    artifact.download.return_value = str(remote.parent)
    api.return_value.run.return_value.logged_artifacts.return_value = [artifact]
    timestamp = datetime.fromisoformat(artifact.created_at).timestamp()
    os.utime(local, (timestamp + offset,) * 2)

    expected = remote if local_id == remote_id and offset < 0 else local
    expected_bytes = expected.read_bytes()
    if local_id != remote_id:
        with pytest.raises(ValueError, match="abc"):
            download_model_from_wandb("team/project/abc", str(local))
    else:
        for _ in range(2):
            download_model_from_wandb("team/project/abc", str(local))
        assert local.stat().st_mtime == timestamp + max(0, offset)
    assert local.read_bytes() == expected_bytes
    assert artifact.download.call_count == downloads
