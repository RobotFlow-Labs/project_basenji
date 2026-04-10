from anima_basenji.device import resolve_backend


def test_explicit_cpu_backend():
    info = resolve_backend("cpu")
    assert info.resolved == "cpu"
    assert "CPU" in info.reason or "cpu" in info.reason.lower()
