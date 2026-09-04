from __future__ import annotations

import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import training.openforensics_archive_mapping as mapping
from training.openforensics_archive_mapping import ArchiveMappingError, ArchiveSpec, ControlledRangeSession, RangeBudget, map_selected_rows, safe_member_index
from remotezip import RemoteZip


class RangeHandler(BaseHTTPRequestHandler):
    payload = b""
    ignore_range = False
    ranges: list[str] = []

    def do_GET(self) -> None:
        requested = self.headers.get("Range", "")
        self.ranges.append(requested)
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
