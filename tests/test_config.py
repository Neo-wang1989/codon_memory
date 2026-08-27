"""配置持久化与默认值测试。"""

from codon_memory.config import Config


def test_config_defaults_sane():
    cfg = Config()
    assert cfg.num_families * cfg.members_per_family >= 1
    assert cfg.min_per_family <= cfg.max_per_family
    assert cfg.max_genome_size >= cfg.num_families * cfg.max_per_family


def test_config_json_roundtrip(tmp_path):
    cfg = Config()
    cfg.input_dim = 64
    cfg.train_steps = 100
    cfg.decision_min_support = 0.08
    path = tmp_path / "cfg.json"
    cfg.to_json(path)
    loaded = Config.from_json(path)
    assert loaded == cfg


def test_config_ignores_unknown_keys(tmp_path):
    import json

    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"input_dim": 32, "unknown_key": 1}), encoding="utf-8")
    cfg = Config.from_json(path)
    assert cfg.input_dim == 32
