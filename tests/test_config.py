from anima_basenji.config import load_config


def test_load_default_config():
    cfg = load_config("configs/default.toml")
    assert cfg.paper.arxiv_id == "2506.23575"
    assert cfg.paper.venue == "ICCV 2025"
    assert cfg.model.stc_k == 3
