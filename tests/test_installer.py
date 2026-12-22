"""installer.py without network: requests is replaced by a fake server."""
import hashlib
import io
import zipfile

import click
import pytest

import installer

DATA = bytes(range(256)) * 400          # 102400 bytes
SHA = hashlib.sha256(DATA).hexdigest()


class FakeResponse:
    def __init__(self, body=b"", status=200, json_data=None):
        self.body, self.status_code, self._json = body, status, json_data
        self.headers = {"content-length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self.body), 4096):
            yield self.body[i:i + 4096]

    def json(self):
        return self._json


class FakeServer:
    """Serves files by URL; honours Range unless ranges=False."""

    def __init__(self, files=None, json=None, ranges=True):
        self.files, self.json, self.ranges = files or {}, json or {}, ranges
        self.requests = []

    def get(self, url, headers=None, **kwargs):
        headers = headers or {}
        self.requests.append((url, headers))
        if url in self.json:
            return FakeResponse(json_data=self.json[url])
        body = self.files[url]
        rng = headers.get("Range")
        if rng and self.ranges:
            start = int(rng.split("=")[1].rstrip("-"))
            return FakeResponse(body[start:], status=206)
        return FakeResponse(body)


@pytest.fixture
def server(monkeypatch):
    srv = FakeServer()
    monkeypatch.setattr(installer.requests, "get", srv.get)
    return srv


def item(tmp_path, sha=SHA, size=len(DATA)):
    return installer.Item("file.bin", "https://x/file.bin",
                          tmp_path / "dl" / "file.bin", size, sha)


# ---- download ---------------------------------------------------------------

def test_fresh_download(server, tmp_path):
    server.files["https://x/file.bin"] = DATA
    it = item(tmp_path)
    installer.download(it)
    assert it.dest.read_bytes() == DATA
    assert not it.dest.with_name("file.bin.part").exists()
    assert "Range" not in server.requests[0][1]


def test_resume_from_part_file(server, tmp_path):
    server.files["https://x/file.bin"] = DATA
    it = item(tmp_path)
    it.dest.parent.mkdir(parents=True)
    it.dest.with_name("file.bin.part").write_bytes(DATA[:30000])
    installer.download(it)
    assert server.requests[0][1]["Range"] == "bytes=30000-"
    assert it.dest.read_bytes() == DATA


def test_server_ignoring_range_restarts(monkeypatch, tmp_path):
    srv = FakeServer({"https://x/file.bin": DATA}, ranges=False)
    monkeypatch.setattr(installer.requests, "get", srv.get)
    it = item(tmp_path)
    it.dest.parent.mkdir(parents=True)
    it.dest.with_name("file.bin.part").write_bytes(DATA[:30000])
    installer.download(it)
    assert it.dest.read_bytes() == DATA          # not 30000 bytes twice


def test_checksum_mismatch_deletes_download(server, tmp_path):
    server.files["https://x/file.bin"] = DATA[:-1] + b"X"   # corrupted
    it = item(tmp_path)
    with pytest.raises(click.ClickException, match="checksum mismatch"):
        installer.download(it)
    assert not it.dest.exists()
    assert not it.dest.with_name("file.bin.part").exists()


def test_existing_file_is_not_downloaded(server, tmp_path):
    it = item(tmp_path)
    it.dest.parent.mkdir(parents=True)
    it.dest.write_bytes(b"already here")
    installer.download(it)
    assert server.requests == []


def test_oversized_part_file_restarts(server, tmp_path):
    server.files["https://x/file.bin"] = DATA
    it = item(tmp_path)
    it.dest.parent.mkdir(parents=True)
    it.dest.with_name("file.bin.part").write_bytes(DATA + b"extra")
    installer.download(it)
    assert "Range" not in server.requests[0][1]
    assert it.dest.read_bytes() == DATA


def test_complete_part_file_is_only_verified(server, tmp_path):
    it = item(tmp_path)
    it.dest.parent.mkdir(parents=True)
    it.dest.with_name("file.bin.part").write_bytes(DATA)
    installer.download(it)
    assert server.requests == []
    assert it.dest.read_bytes() == DATA


def test_no_checksum_still_downloads_with_a_warning(server, tmp_path,
                                                   capsys):
    server.files["https://x/file.bin"] = DATA
    it = item(tmp_path, sha=None, size=0)
    installer.download(it)
    assert it.dest.read_bytes() == DATA
    out = capsys.readouterr().out
    assert "warning: no SHA-256 is published for file.bin" in out
    assert "checking" not in out


def test_verified_download_has_no_warning(server, tmp_path, capsys):
    server.files["https://x/file.bin"] = DATA
    installer.download(item(tmp_path))
    assert "warning" not in capsys.readouterr().out


def test_existing_file_without_checksum_has_no_warning(tmp_path, capsys):
    it = item(tmp_path, sha=None)
    it.dest.parent.mkdir(parents=True)
    it.dest.write_bytes(b"already here")
    installer.download(it)
    assert "warning" not in capsys.readouterr().out


# ---- disk space -------------------------------------------------------------

def test_check_space(monkeypatch, tmp_path):
    class Usage:
        free = 1_000_000
    monkeypatch.setattr(installer.shutil, "disk_usage", lambda p: Usage)
    small = installer.Item("s", "u", tmp_path / "s", 500_000)
    big = installer.Item("b", "u", tmp_path / "b", 2_000_000)
    installer.check_space([small], tmp_path / "not" / "yet" / "there")
    with pytest.raises(click.ClickException, match="Not enough disk space"):
        installer.check_space([big], tmp_path)
    big.dest.write_bytes(b"x")              # already downloaded: no need
    installer.check_space([big], tmp_path)


# ---- what to download -------------------------------------------------------

def test_model_items_use_api_sha256(server, tmp_path):
    for repo, path in installer.MODEL_FILES.values():
        server.json[f"https://huggingface.co/api/models/{repo}"] = {
            "siblings": [{"rfilename": "other.txt", "size": 1},
                         {"rfilename": path, "size": 135,
                          "lfs": {"sha256": "ab" * 32, "size": 4321}}]}
    (tmp_path / "Qwen3-4B-Q4_K_M.gguf").write_text("present")
    items = installer.model_items(tmp_path)
    assert [i.label for i in items] == ["flux-2-klein-4b-Q8_0.gguf",
                                        "flux2-vae.safetensors"]
    vae = items[1]
    assert (vae.size, vae.sha256) == (4321, "ab" * 32)   # lfs, not pointer
    assert vae.url.endswith(
        "FLUX.2-klein-4B/resolve/main/vae/diffusion_pytorch_model."
        "safetensors")


def release(*names, digest=True):
    return {"assets": [
        {"name": n, "browser_download_url": f"https://gh/{n}", "size": 10,
         **({"digest": "sha256:" + "cd" * 32} if digest else {})}
        for n in names]}


def test_build_items_cuda_needs_runtime(server, tmp_path, monkeypatch):
    monkeypatch.setattr(installer.sys, "platform", "win32")
    server.json[installer.RELEASES_API] = release(
        "sd-master-abc-bin-win-cpu-x64.zip",
        "sd-master-abc-bin-win-cuda12-x64.zip",
        "cudart-sd-bin-win-cu12-x64.zip")
    items = installer.build_items("cuda", tmp_path)
    assert [i.label for i in items] == ["sd-master-abc-bin-win-cuda12-x64.zip",
                                        "cudart-sd-bin-win-cu12-x64.zip"]
    assert items[0].sha256 == "cd" * 32
    assert items[0].dest == tmp_path / items[0].label


def test_build_items_without_digest(server, tmp_path, monkeypatch):
    monkeypatch.setattr(installer.sys, "platform", "win32")
    server.json[installer.RELEASES_API] = release(
        "sd-x-bin-win-cpu-x64.zip", digest=False)
    assert installer.build_items("cpu", tmp_path)[0].sha256 is None


def test_build_items_missing_asset(server, tmp_path, monkeypatch):
    monkeypatch.setattr(installer.sys, "platform", "win32")
    server.json[installer.RELEASES_API] = release("something-else.zip")
    with pytest.raises(click.ClickException, match="No release asset"):
        installer.build_items("vulkan", tmp_path)


def test_build_items_windows_only(tmp_path, monkeypatch):
    monkeypatch.setattr(installer.sys, "platform", "linux")
    with pytest.raises(click.ClickException, match="Windows builds only"):
        installer.build_items("cpu", tmp_path)


# ---- unpack and the whole build install ------------------------------------

def make_zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_unpack_finds_sd_cli_in_subfolder(tmp_path):
    zip_path = tmp_path / "build.zip"
    zip_path.write_bytes(make_zip({"bin/sd-cli.exe": "exe",
                                   "bin/ggml.dll": "dll"}))
    exe = installer.unpack(zip_path, tmp_path / "sd")
    assert exe == tmp_path / "sd" / "bin" / "sd-cli.exe"
    assert not zip_path.exists()


def test_install_build_end_to_end(server, tmp_path, monkeypatch):
    monkeypatch.setattr(installer.sys, "platform", "win32")
    build = make_zip({"sd-cli.exe": "exe", "ggml.dll": "dll"})
    runtime = make_zip({"cudart64_12.dll": "rt"})
    assets = {"sd-m-bin-win-cuda12-x64.zip": build,
              "cudart-sd-bin-win-cu12-x64.zip": runtime}
    server.json[installer.RELEASES_API] = {"assets": [
        {"name": n, "browser_download_url": f"https://gh/{n}",
         "size": len(b), "digest": "sha256:" + hashlib.sha256(b).hexdigest()}
        for n, b in assets.items()]}
    server.files.update({f"https://gh/{n}": b for n, b in assets.items()})
    target = tmp_path / "tools" / "sd-cuda"
    exe = installer.install_build("cuda", target)
    assert exe == target / "sd-cli.exe"
    assert (target / "cudart64_12.dll").exists()        # runtime unpacked
    assert not (tmp_path / "tools" / ".downloads").exists()


def test_install_build_without_sd_cli(server, tmp_path, monkeypatch):
    monkeypatch.setattr(installer.sys, "platform", "win32")
    body = make_zip({"readme.txt": "no exe here"})
    server.json[installer.RELEASES_API] = {"assets": [
        {"name": "x-bin-win-cpu-x64.zip", "size": len(body),
         "browser_download_url": "https://gh/x.zip"}]}
    server.files["https://gh/x.zip"] = body
    with pytest.raises(click.ClickException, match="No sd-cli.exe"):
        installer.install_build("cpu", tmp_path / "sd")


# ---- releases, versions, updates --------------------------------------------

def test_latest_release_rate_limited(monkeypatch):
    resp = FakeResponse(status=403)
    resp.headers.update({"x-ratelimit-remaining": "0",
                         "x-ratelimit-reset": "1798000000"})
    monkeypatch.setattr(installer.requests, "get", lambda *a, **k: resp)
    with pytest.raises(click.ClickException, match="GITHUB_TOKEN"):
        installer.latest_release()


def test_latest_release_sends_token(monkeypatch):
    seen = {}

    def get(url, headers=None, **kwargs):
        seen.update(headers)
        return FakeResponse(json_data={"tag_name": "master-1-abc1234"})
    monkeypatch.setattr(installer.requests, "get", get)
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    assert installer.latest_commit() == "abc1234"
    assert seen["Authorization"] == "Bearer secret"


def test_latest_commit_none_when_offline(monkeypatch):
    def get(*a, **k):
        raise installer.requests.ConnectionError("offline")
    monkeypatch.setattr(installer.requests, "get", get)
    assert installer.latest_commit() is None


def test_installed_commit(monkeypatch):
    class Done:
        stdout = "stable-diffusion.cpp version unknown, commit 96eeca1\n"
        stderr = ""
    monkeypatch.setattr(installer.subprocess, "run", lambda *a, **k: Done)
    assert installer.installed_commit("sd-cli.exe") == "96eeca1"
    Done.stdout = "something else"
    assert installer.installed_commit("sd-cli.exe") is None


@pytest.mark.parametrize("a, b, same", [
    ("96eeca1", "96eeca1", True), ("96EECA1", "96eeca1", True),
    ("96eeca1", "96eeca1f00d", True), ("96eeca1", "9c4cbc6", False),
    (None, "9c4cbc6", False), ("96eeca1", "", False)])
def test_same_commit(a, b, same):
    assert installer.same_commit(a, b) is same


@pytest.mark.parametrize("dlls, kind", [
    (["ggml.dll", "ggml-cpu-haswell.dll"], "cpu"),
    (["ggml.dll", "ggml-cuda.dll"], "cuda"),
    (["ggml.dll", "ggml-vulkan.dll"], "vulkan"),
    (["ggml.dll", "ggml-hip.dll"], None)])
def test_build_kind(tmp_path, dlls, kind):
    for name in dlls:
        (tmp_path / name).write_text("dll")
    assert installer.build_kind(tmp_path) == kind


@pytest.fixture
def old_build(tmp_path, monkeypatch):
    folder = tmp_path / "tools" / "sd"
    folder.mkdir(parents=True)
    for name, text in (("sd-cli.exe", "old"), ("ggml.dll", "old"),
                       ("ggml-cpu-x64.dll", "old")):
        (folder / name).write_text(text)
    monkeypatch.setattr(installer, "installed_commit", lambda exe: "96eeca1")

    def fake_install(build, target):
        target.mkdir(parents=True)
        (target / "sd-cli.exe").write_text("new")
        (target / "ggml.dll").write_text("new")
        return target / "sd-cli.exe"
    monkeypatch.setattr(installer, "install_build", fake_install)
    return folder


def test_update_build_swaps_folder_and_keeps_backup(old_build):
    exe, backup = installer.update_build("cpu", old_build / "sd-cli.exe")
    assert exe == old_build / "sd-cli.exe"
    assert exe.read_text() == "new"
    assert backup == old_build.with_name("sd.96eeca1")
    assert (backup / "sd-cli.exe").read_text() == "old"
    assert not old_build.with_name("sd.new").exists()


def test_update_build_refuses_foreign_folder(tmp_path):
    (tmp_path / "sd-cli.exe").write_text("exe")     # no ggml*.dll here
    with pytest.raises(click.ClickException, match="doesn't look like"):
        installer.update_build("cpu", tmp_path / "sd-cli.exe")


def test_update_build_refuses_to_overwrite_backup(old_build):
    old_build.with_name("sd.96eeca1").mkdir()
    with pytest.raises(click.ClickException, match="already exists"):
        installer.update_build("cpu", old_build / "sd-cli.exe")
    assert (old_build / "sd-cli.exe").read_text() == "old"   # untouched


def test_update_build_folder_in_use(old_build, monkeypatch):
    real_rename = type(old_build).rename

    def rename(self, target):
        if self == old_build:
            raise PermissionError("in use")
        return real_rename(self, target)
    monkeypatch.setattr(type(old_build), "rename", rename)
    with pytest.raises(click.ClickException, match="still running"):
        installer.update_build("cpu", old_build / "sd-cli.exe")
    assert (old_build / "sd-cli.exe").read_text() == "old"
    assert not old_build.with_name("sd.new").exists()      # cleaned up
