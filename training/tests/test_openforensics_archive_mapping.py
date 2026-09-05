from __future__ import annotations

import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import training.openforensics_archive_mapping as mapping
import training.probe_remote_archive as probe_cli
from training.openforensics_archive_mapping import ArchiveMappingError, ArchiveSpec, ControlledRangeSession, RangeBudget, RedirectBlocked, immutable_write, load_annotation_member_path_transform, map_selected_rows, safe_member_index, validate_map_rows
from remotezip import RemoteZip


class RangeHandler(BaseHTTPRequestHandler):
    payload = b""
    ignore_range = False
    ranges: list[str] = []
    redirect_to = ""

    def do_GET(self) -> None:
        requested = self.headers.get("Range", "")
        self.ranges.append(requested)
        if self.redirect_to:
            self.send_response(302); self.send_header("Location", self.redirect_to); self.end_headers(); return
        if self.ignore_range or not requested:
            self.send_response(200); self.send_header("Content-Length", str(len(self.payload))); self.end_headers(); self.wfile.write(self.payload); return
        if requested.startswith("bytes=-"):
            start, end = max(0, len(self.payload) - int(requested[7:])), len(self.payload) - 1
        else:
            start, end = (int(value) for value in requested.removeprefix("bytes=").split("-"))
        body = self.payload[start:end + 1]
        self.send_response(206); self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.payload)}"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *_: object) -> None: pass


@pytest.fixture
def range_server() -> str:
    RangeHandler.payload = b"x" * 1024; RangeHandler.ignore_range = False
    RangeHandler.ranges = []
    RangeHandler.redirect_to = ""
    server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/archive.zip"
    finally:
        server.shutdown(); thread.join()


def test_bounded_range_response_and_ignored_range_abort(range_server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mapping, "_validate_url", lambda _: None)  # Local transport fixture only.
    session = ControlledRangeSession(RangeBudget(response_max_bytes=64, total_max_bytes=64, max_requests=1))
    response = session.get(range_server, headers={"Range": "bytes=0-63"})
    assert response.raw.read() == b"x" * 64
    response.close(); session.close()
    RangeHandler.ignore_range = True
    with pytest.raises(ArchiveMappingError, match="206"):
        ControlledRangeSession(RangeBudget(response_max_bytes=64)).get(range_server, headers={"Range": "bytes=0-63"})


def test_redirect_budget_and_unexpected_host_are_rejected(range_server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ArchiveMappingError):
        mapping._validate_url("https://127.0.0.1/archive.zip")
    monkeypatch.setattr(mapping, "_validate_url", lambda _: None)  # Local transport fixture only.
    RangeHandler.redirect_to = "https://unapproved.example/archive.zip"
    with pytest.raises(RedirectBlocked, match="unapproved.example"):
        ControlledRangeSession(RangeBudget(response_max_bytes=64)).get(range_server, headers={"Range": "bytes=0-63"})
    RangeHandler.redirect_to = ""
    with pytest.raises(ArchiveMappingError, match="exceeds"):
        RangeBudget(response_max_bytes=63).charge(64)


def test_safe_member_index_rejects_traversal_and_duplicate_normalized_names() -> None:
    unsafe = zipfile.ZipInfo("../escape.jpg")
    with pytest.raises(ArchiveMappingError, match="Unsafe"):
        safe_member_index([unsafe])
    first, second = zipfile.ZipInfo("Images\\Train\\one.jpg"), zipfile.ZipInfo("Images/Train/one.jpg")
    with pytest.raises(ArchiveMappingError, match="Duplicate"):
        safe_member_index([first, second])


def test_zip64_metadata_fixture_has_safe_offsets_without_member_content() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", allowZip64=True) as archive:
        with archive.open("Images/Train/one.jpg", "w", force_zip64=True) as member:
            member.write(b"jpeg")
    with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
        info = archive.infolist()[0]
        assert info.file_size == 4 and info.compress_size == 4 and info.header_offset >= 0
        assert safe_member_index([info])["Images/Train/one.jpg"] is info


def test_remotezip_infolist_is_metadata_only_and_budgeted(range_server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", allowZip64=True) as archive:
        archive.writestr("padding.bin", b"x" * 70_000)
        archive.writestr("Images/Train/one.jpg", b"jpeg")
    RangeHandler.payload = buffer.getvalue(); RangeHandler.ranges = []
    monkeypatch.setattr(mapping, "_validate_url", lambda _: None)  # Local transport fixture only.
    budget = RangeBudget(response_max_bytes=65_536, total_max_bytes=65_536, max_requests=1)
    session = ControlledRangeSession(budget)
    with RemoteZip(range_server, session=session, initial_buffer_size=65_536) as archive:
        assert [info.filename for info in archive.infolist()] == ["padding.bin", "Images/Train/one.jpg"]
    session.close()
    assert RangeHandler.ranges == ["bytes=-65536"]
    assert budget.requests == 1 and budget.metadata_bytes == 65_536


def test_exact_mapping_is_deterministic_and_rejects_cross_archive_duplicates() -> None:
    info = zipfile.ZipInfo("Images/Train/a.jpg"); info.file_size = info.compress_size = 1; info.CRC = 1; info.compress_type = 0
    specs = [ArchiveSpec("Train_part_1.zip", 1, "a"), ArchiveSpec("Train_part_2.zip", 2, "b")]
    selected = [{"parent_image_id": str(index), "file_name": "Images/Train/a.jpg", "label": "real" if index < 400 else "fake"} for index in range(800)]
    rows = map_selected_rows(selected, specs, {specs[0].name: {info.filename: info}, specs[1].name: {}})
    assert rows == map_selected_rows(list(reversed(selected)), specs, {specs[0].name: {info.filename: info}, specs[1].name: {}})
    with pytest.raises(ArchiveMappingError, match="multiple archives"):
        map_selected_rows(selected, specs, {specs[0].name: {info.filename: info}, specs[1].name: {info.filename: info}})
    validate_map_rows(rows)


def test_audited_images_prefix_transform_is_exact_and_never_falls_back_to_basename() -> None:
    config = Path(__file__).parents[1] / "configs" / "dataset-v1.yaml"
    transform = load_annotation_member_path_transform(config)
    assert transform("Images/Train/a.jpg") == "Train/a.jpg"
    with pytest.raises(ArchiveMappingError, match="Images/ prefix"):
        transform("Train/a.jpg")

    info = zipfile.ZipInfo("elsewhere/a.jpg"); info.file_size = info.compress_size = 1; info.CRC = 1; info.compress_type = 0
    specs = [ArchiveSpec("Train_part_1.zip", 1, "a")]
    selected = [{"parent_image_id": str(index), "file_name": "Images/Train/a.jpg", "label": "real" if index < 400 else "fake"} for index in range(800)]
    with pytest.raises(ArchiveMappingError, match="mapped exactly once"):
        map_selected_rows(selected, specs, {specs[0].name: {info.filename: info}}, annotation_to_member_path=transform)


def test_immutable_outputs_reject_non_identical_replacement(tmp_path) -> None:
    path = tmp_path / "map.csv"
    immutable_write({path: b"first\n"})
    immutable_write({path: b"first\n"})
    with pytest.raises(ArchiveMappingError, match="immutable"):
        immutable_write({path: b"second\n"})


def test_probe_reports_are_atomic_immutable_and_require_all_success(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = Path(__file__).parents[1] / "configs" / "dataset-v1.yaml"
    specs = mapping.load_archive_specs(config)
    def successful_probe(spec: ArchiveSpec) -> dict[str, object]:
        return {"content_length": spec.size_bytes, "http_status": 206, "content_range": f"bytes 0-65535/{spec.size_bytes}", "requested_bytes": 65536, "returned_bytes": 65536, "range_supported": True}
    monkeypatch.setattr(probe_cli, "probe_archive", successful_probe)
    results = probe_cli.run_probes(config)
    assert len(results) == 5 and all(result["probe_status"] == "pass" for result in results)
    json_path, markdown_path = tmp_path / "probe.json", tmp_path / "probe.md"
    payloads = {json_path: b"{}\n", markdown_path: probe_cli._markdown(results)}
    probe_cli._atomic_immutable_write(payloads)
    probe_cli._atomic_immutable_write(payloads)
    with pytest.raises(ArchiveMappingError, match="immutable"):
        probe_cli._atomic_immutable_write({json_path: b"different\n", markdown_path: payloads[markdown_path]})
    monkeypatch.setattr(probe_cli, "probe_archive", lambda _: {"content_length": 1})
    with pytest.raises(ArchiveMappingError, match="sizes differ"):
        probe_cli.run_probes(config)
