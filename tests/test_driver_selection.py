"""Driver admission checks, including offline PCI boards and confirmation drift."""
import subprocess
from unittest import mock

import pytest

from cosmicvllm import drivers as d, plugins, runtimes
from cosmicvllm.config import CosmicConfig

RTX = dict(name="RTX 4070", device_hex="2786", gpu_uuid="GPU-A", pci_bus_id="0000:04:00.0")
V100 = dict(name="V100", device_hex="1DB1", pci_bus_id="0000:06:00.0")
GTX = dict(name="GTX 1080", device_hex="1B80")
BLACKWELL = dict(name="RTX 5090", device_hex="2B85")


def host(*cards, n=1, version="580.196.07", flavor="open", **kw):
    return dict(bare_gpus=list(cards), gpus=list(cards[:n]), unavailable_gpus=list(cards[n:]),
                driver_version=version if n else None, gpu_inventory_complete=True,
                has_volta_gpu=V100 in cards, nvidia_kernel_flavor=flavor, **kw)


def pkg(name, *cards, version=None, description="NVIDIA driver metapackage"):
    aliases = ", ".join("pci:v000010DEd0000" + c["device_hex"] + "sv*sd*bc03sc*i*" for c in cards)
    return (f"Package: nvidia-driver-{name}\nVersion: {version or name[:3]+'.196.07-0ubuntu1'}\n"
            f"Description-en: {description}\nModaliases: nvidia({aliases})\n\n")


CATALOG = (pkg("620-open", RTX, BLACKWELL, V100) + pkg("595", RTX, V100)
           + pkg("580-open", RTX, BLACKWELL) + pkg("580-server", RTX, V100, GTX)
           + pkg("580", RTX, V100, GTX, BLACKWELL))
SIM = ("Remv nvidia-driver-580-open [580.196]\n"
       "Inst nvidia-driver-580 (580.196.07-0ubuntu1 Ubuntu [amd64])\n"
       "Conf nvidia-driver-580 (580.196.07-0ubuntu1 Ubuntu [amd64])\n")


@pytest.fixture()
def apt(monkeypatch):
    monkeypatch.setattr(d.platform, "system", lambda: "Linux")
    monkeypatch.setattr(d, "_catalog", lambda: CATALOG)
    fake = mock.Mock(return_value=SIM)
    monkeypatch.setattr(d, "_read", fake)
    return fake


@pytest.mark.parametrize("cards", [(RTX, V100), (V100, RTX), (GTX, RTX)])
def test_all_cards_and_proprietary_cap(apt, cards):
    result = plugins.check_nvidia_driver(host(*cards), "linux")
    assert result["can_install"] and not result["ok"]
    assert result["available_packages"] == ["nvidia-driver-580", "nvidia-driver-580-server"]
    assert result["changes"] == ["- nvidia-driver-580-open", "+ nvidia-driver-580"]
    apt.assert_called_once_with(["/usr/bin/apt-get", "-s", "install", "nvidia-driver-580=580.196.07-0ubuntu1"])


def test_prefer_open_when_required_no_legacy():
    cards = host(RTX, BLACKWELL, n=0)
    assert [c.package for c in d.compatible(cards, CATALOG)] == ["nvidia-driver-620-open", "nvidia-driver-580-open"]


@pytest.mark.parametrize("devices", [(V100, BLACKWELL), (BLACKWELL, GTX)])
def test_no_common_kernel(apt, devices):
    result = d.plan_driver(host(*devices), "linux")
    assert result["status"] == "blocked" and "没有共同" in result["message"]
    assert all(c["name"] in result["message"] for c in devices)
    assert not result["can_install"] and not result["plan_id"] and not result["recommended_package"]
    apt.assert_not_called()


@pytest.mark.parametrize("catalog", [
    pkg("580", RTX), pkg("580", V100), pkg("580", RTX, V100, version="590.0"),
    pkg("580", RTX, V100, version="580.1;echo"), pkg("580", RTX, V100, description="transitional package"),
    pkg("580-custom", RTX, V100), pkg("580", RTX, V100).replace("1DB1sv*", "1DB1sv00000001"),
    pkg("580", RTX, V100).replace("bc03", "bc04"), pkg("570", RTX, V100),
])
def test_bad_package_rejected(catalog):
    assert not d.compatible(host(RTX, V100), catalog)


def test_epoch_and_duplicate_models(apt):
    h = host(RTX, dict(RTX, gpu_uuid="GPU-B", pci_bus_id="0000:08:00.0"))
    assert d.compatible(h, pkg("580-open", RTX, version="1:580.12-1"))[0].version == "1:580.12-1"
    assert len(d.plan_driver(h, "linux")["gpus"]) == 2


@pytest.mark.parametrize("change", [
    {"gpu_inventory_complete": False}, {"gpu_inventory_complete": None}, {"bare_gpus": [RTX]},
    {"bare_gpus": [RTX, {"device_hex": "FFFF", "name": "unknown"}]},
])
def test_uncertain_inventory(apt, change):
    r = d.plan_driver({**host(RTX, V100), **change}, "linux")
    assert not r["can_install"] and not r["plan_id"]
    apt.assert_not_called()


@pytest.mark.parametrize("sim", [
    SIM + "Remv ubuntu-desktop [1]\n", SIM + "Purg other\n",
    SIM + "Remv linux-image-6.8 [6.8]\n", "The following packages will be DOWNGRADED:\n" + SIM, "",
])
def test_refuse_unsafe_changes(apt, sim):
    apt.return_value = sim
    assert not d.plan_driver(host(RTX, V100), "linux")["can_install"]


def test_no_blind_fallback_on_timeout(apt):
    apt.side_effect = subprocess.TimeoutExpired("apt", 12)
    assert d.plan_driver(host(RTX, V100), "linux")["status"] == "blocked"


def test_pending_reboot_no_reinstall_loop(apt):
    apt.return_value = "0 upgraded, 0 newly installed, 0 to remove and 0 not upgraded.\n"
    report = d.plan_driver(host(RTX, V100), "linux")
    assert report["status"] == "reboot" and not report["can_install"]


def test_stable_driver_no_disruptive_change(apt):
    assert d.plan_driver(host(RTX, V100, n=2, flavor="proprietary"), "linux")["status"] == "ready"
    assert d.plan_driver(host(RTX, BLACKWELL, n=2, version="610.88"), "linux")["status"] == "ready"
    assert d.plan_driver(host(RTX), "windows")["status"] == "ready"
    assert d.plan_driver(host(RTX, V100), "windows")["status"] == "manual"
    assert not d.plan_driver(host(), "linux")["can_install"]
    assert "Metal" in plugins.check_nvidia_driver({"is_apple_silicon": True}, "macos")["message"]
    apt.assert_not_called()


def test_replacement_and_changed_dependencies_invalidate_plan(apt):
    original = host(RTX, V100)
    signature = d.plan_driver(original, "linux")["plan_id"]
    for field in ("gpu_uuid", "pci_bus_id"):
        assert d.plan_driver(host({**RTX, field: "changed"}, V100), "linux")["plan_id"] != signature
    assert d.plan_driver(host(dict(RTX, temperature_c=60), V100), "linux")["plan_id"] == signature
    apt.return_value = SIM + "Inst nvidia-dkms-580 (580.196)\n"
    assert d.plan_driver(original, "linux")["plan_id"] != signature


@pytest.mark.parametrize("scenario", ["missing", "wrong", "replaced", "approved"])
def test_install_revalidates_and_pins(apt, scenario):
    h = host(RTX, V100)
    approved = d.plan_driver(h, "linux")["plan_id"]
    with mock.patch.object(plugins, "_can_sudo_nopasswd", return_value=True), \
         mock.patch.object(plugins, "get_hardware_snapshot",
                           return_value=host(RTX) if scenario == "replaced" else h) as hardware, \
         mock.patch.object(plugins, "_run_privileged_stream", return_value=0) as install, \
         mock.patch.object(plugins.threading, "Thread") as thread:
        thread.side_effect = lambda target, **kw: mock.Mock(start=target)
        result = plugins.install_addon("nvidia_driver", CosmicConfig(), "linux",
                                       driver_plan={"missing": "", "wrong": "x"}.get(scenario, approved))
        if scenario != "missing":
            hardware.assert_called_once_with(force=True)
            outcome = plugins.ADDON_TASKS.get(result["task"]["id"])
            assert outcome["status"] == ("completed" if scenario == "approved" else "failed")
        if scenario == "approved":
            assert install.call_count == 1
            assert install.call_args.args[0] == ["/usr/bin/apt-get", "install", "-y",
                                                 "nvidia-driver-580=580.196.07-0ubuntu1"]
        else:
            install.assert_not_called()


def test_no_hyper_core_guess_on_offline_card(apt, tmp_path):
    with pytest.raises(RuntimeError, match="未确认"):
        runtimes._install_cosmic_hyper_dedicated(tmp_path, host(RTX, V100))


def test_driver_check_and_confirmation_http_contract(apt, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from cosmicvllm import api
    (tmp_path / "config.json").write_text('{"cosmic_account":{"logged_in":true},"auto_bind_cloud":false}')
    snapshot = mock.Mock(return_value=host(RTX, V100))
    submit = mock.Mock(return_value={"ok": True})
    monkeypatch.setattr(api, "get_hardware_snapshot", snapshot)
    monkeypatch.setattr(api, "install_addon", submit)
    client = TestClient(api.create_app(tmp_path), client=("127.0.0.1", 50000))
    res = client.post("/api/addons/check-driver?edition=linux")
    assert res.status_code == 200 and res.json()["can_install"]
    assert snapshot.call_args.kwargs["force"]
    signature = res.json()["plan_id"]
    assert signature and not submit.called
    assert client.post("/api/addons/install", json={"addon_id":"nvidia_driver", "edition":"linux",
                       "driver_plan":signature}).status_code == 200
    assert submit.call_args.kwargs["driver_plan"] == signature


def test_no_install_after_degraded_read(apt):
    r = d.plan_driver(host(RTX, V100, gpu_driver_degraded=True), "linux")
    assert r["status"] == "blocked" and not r["can_install"]
    apt.assert_not_called()


def test_gpu_unlock_excludes_mixed_legacy_or_unloaded_module(apt):
    gpu = dict(RTX, gpu_unlock_supported=True)
    for inventory in (host(gpu, GTX), host(gpu, flavor="proprietary"), host(gpu, flavor=None)):
        r = plugins.get_gpu_unlock_status(inventory, "linux")
        assert not r["hardware_supported"] and not r["linux_install_commands"]
