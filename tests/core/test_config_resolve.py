import pytest
from muse.core import config as cfg


@pytest.fixture(autouse=True)
def _reset():
    cfg.reset_config()
    yield
    cfg.reset_config()


def _cfg(tmp_path, text=None):
    p = tmp_path / "config.yaml"
    if text is not None:
        p.write_text(text)
    return cfg.Config(path=p)


def test_default_when_nothing_set(tmp_path):
    c = _cfg(tmp_path)
    assert c.get("limits.rerank_max_documents") == 1000
    assert c.source("limits.rerank_max_documents") == "default"


def test_env_overrides_default(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_RERANK_MAX_DOCUMENTS", "5")
    c = _cfg(tmp_path)
    assert c.get("limits.rerank_max_documents") == 5
    assert c.source("limits.rerank_max_documents") == "env"


def test_file_overrides_default(tmp_path):
    c = _cfg(tmp_path, "limits:\n  rerank_max_documents: 7\n")
    assert c.get("limits.rerank_max_documents") == 7
    assert c.source("limits.rerank_max_documents") == "file"


def test_env_beats_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_RERANK_MAX_DOCUMENTS", "9")
    c = _cfg(tmp_path, "limits:\n  rerank_max_documents: 7\n")
    assert c.get("limits.rerank_max_documents") == 9


def test_override_beats_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_RERANK_MAX_DOCUMENTS", "9")
    c = _cfg(tmp_path)
    assert c.get("limits.rerank_max_documents", override=3) == 3
    assert c.source("limits.rerank_max_documents") == "env"  # source ignores per-call override


def test_env_live_reread(tmp_path, monkeypatch):
    c = _cfg(tmp_path)
    assert c.get("limits.rerank_max_documents") == 1000
    monkeypatch.setenv("MUSE_RERANK_MAX_DOCUMENTS", "11")
    assert c.get("limits.rerank_max_documents") == 11  # not cached


def test_bad_env_warns_and_defaults(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("MUSE_RERANK_MAX_DOCUMENTS", "abc")
    c = _cfg(tmp_path)
    with caplog.at_level("WARNING"):
        assert c.get("limits.rerank_max_documents") == 1000  # lenient
    assert any("MUSE_RERANK_MAX_DOCUMENTS" in r.message for r in caplog.records)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf"])
def test_non_finite_env_warns_and_defaults(
    tmp_path, monkeypatch, caplog, raw,
):
    monkeypatch.setenv("MUSE_TELEMETRY_LOG_TICKET_TTL_SECONDS", raw)
    c = _cfg(tmp_path)
    with caplog.at_level("WARNING"):
        assert c.get("telemetry.log_ticket_ttl_seconds") == 60.0
    assert any("must be finite" in r.message for r in caplog.records)


def test_out_of_domain_env_warns_and_defaults(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("MUSE_TELEMETRY_LOG_TICKET_TTL_SECONDS", "0")
    c = _cfg(tmp_path)
    with caplog.at_level("WARNING"):
        assert c.get("telemetry.log_ticket_ttl_seconds") == 60.0
    assert any("must be > 0" in r.message for r in caplog.records)


def test_max_request_body_env_is_validated(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("MUSE_MAX_REQUEST_BODY_MB", "32")
    c = _cfg(tmp_path)
    assert c.get("server.max_request_body_mb") == 32

    monkeypatch.setenv("MUSE_MAX_REQUEST_BODY_MB", "0")
    with caplog.at_level("WARNING"):
        assert c.get("server.max_request_body_mb") == 64
    assert any("MUSE_MAX_REQUEST_BODY_MB" in r.message for r in caplog.records)


def test_out_of_domain_file_warns_and_defaults(tmp_path, caplog):
    c = _cfg(tmp_path, "telemetry:\n  sample_interval_seconds: -1\n")
    with caplog.at_level("WARNING"):
        assert c.get("telemetry.sample_interval_seconds") == 10.0
    assert any("must be > 0" in r.message for r in caplog.records)


def test_invalid_programmatic_override_warns_and_defaults(tmp_path, caplog):
    c = _cfg(tmp_path)
    with caplog.at_level("WARNING"):
        assert c.get("server.max_queue_depth", override=-1) == 256
    assert any("must be >= 0" in r.message for r in caplog.records)


def test_enum_env_is_canonicalized_and_invalid_value_defaults(
    tmp_path, monkeypatch, caplog,
):
    monkeypatch.setenv("MUSE_DEVICE", " CUDA ")
    c = _cfg(tmp_path)
    assert c.get("server.device") == "cuda"

    monkeypatch.setenv("MUSE_DEVICE", "tpu")
    with caplog.at_level("WARNING"):
        assert c.get("server.device") == "auto"
    assert any("must be one of" in r.message for r in caplog.records)


def test_legacy_video_offload_false_alias_still_forces_off(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("MUSE_VIDEO_CPU_OFFLOAD", "0")
    c = _cfg(tmp_path)
    assert c.get("server.video_cpu_offload") == "0"

    cfg.reset_config()
    from muse.modalities._common.offload import (
        resolve_offload_mode,
    )

    assert resolve_offload_mode("sequential") is None


def test_documented_zero_and_negative_disable_values_are_preserved(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("MUSE_QUEUE_TIMEOUT_SECONDS", "0")
    monkeypatch.setenv("MUSE_DEFAULT_IDLE_TIMEOUT_SECONDS", "-1")
    c = _cfg(tmp_path)
    assert c.get("server.queue_timeout_seconds") == 0.0
    assert c.get("server.idle_timeout_seconds") == -1.0


def test_opt_float_empty_is_none(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_SHUTDOWN_GRACE_SECONDS", "")
    c = _cfg(tmp_path)
    assert c.get("server.shutdown_grace_seconds") is None


def test_idle_timeout_default_600(tmp_path, monkeypatch):
    monkeypatch.delenv("MUSE_DEFAULT_IDLE_TIMEOUT_SECONDS", raising=False)
    c = _cfg(tmp_path)
    assert c.get("server.idle_timeout_seconds") == 600.0


def test_unknown_file_key_ignored_with_warning(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        c = _cfg(tmp_path, "limits:\n  bogus_key: 1\nnope:\n  x: 2\n")
        c.file_values()
    msgs = " ".join(r.message for r in caplog.records)
    assert "bogus_key" in msgs and "nope" in msgs


def test_unknown_key_raises_keyerror(tmp_path):
    c = _cfg(tmp_path)
    with pytest.raises(KeyError):
        c.get("no.such.key")


def test_singleton_and_reset(monkeypatch):
    a = cfg.get_config()
    b = cfg.get_config()
    assert a is b
    cfg.reset_config()
    assert cfg.get_config() is not a


def test_yaml_null_opt_setting_is_none(tmp_path):
    c = _cfg(tmp_path, "server:\n  idle_timeout_seconds: null\n")
    assert c.get("server.idle_timeout_seconds") is None
    assert c.source("server.idle_timeout_seconds") == "file"


def test_yaml_null_non_opt_setting_warns_and_defaults(tmp_path, caplog):
    c = _cfg(tmp_path, "server:\n  gpu_headroom_gb: null\n")
    with caplog.at_level("WARNING"):
        assert c.get("server.gpu_headroom_gb") == 1.0  # default
    assert any("gpu_headroom_gb" in r.message for r in caplog.records)


def test_strict_config_rejects_malformed_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("server: [\n")

    with pytest.raises(cfg.ConfigError, match="cannot parse"):
        cfg.Config(path=path, strict=True).validate()


def test_strict_config_rejects_unknown_key(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("server:\n  typo_headroom_gb: 1\n")

    with pytest.raises(cfg.ConfigError, match="unknown config key"):
        cfg.Config(path=path, strict=True).validate()


def test_strict_config_validates_every_file_value(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("telemetry:\n  sample_interval_seconds: -1\n")

    with pytest.raises(cfg.ConfigError, match="must be > 0"):
        cfg.Config(path=path, strict=True).validate()


def test_strict_config_rejects_invalid_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_MAX_REQUEST_BODY_MB", "not-an-int")

    with pytest.raises(cfg.ConfigError, match="MUSE_MAX_REQUEST_BODY_MB"):
        cfg.Config(
            path=tmp_path / "missing.yaml", strict=True,
        ).validate()


def test_config_path_is_directory_degrades_to_empty(tmp_path):
    c = cfg.Config(path=tmp_path)
    assert c.file_values() == {}
    assert c.get("limits.rerank_max_documents") == 1000


def test_owned_config_read_hardens_legacy_permissions(tmp_path):
    import stat

    path = tmp_path / "config.yaml"
    path.write_text("limits:\n  rerank_max_documents: 7\n")
    path.chmod(0o644)

    c = cfg.Config(path=path)

    assert c.get("limits.rerank_max_documents") == 7
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_owned_group_writable_config_is_hardened_before_use(tmp_path):
    import stat

    path = tmp_path / "config.yaml"
    path.write_text("limits:\n  rerank_max_documents: 7\n")
    path.chmod(0o660)

    c = cfg.Config(path=path)

    assert c.get("limits.rerank_max_documents") == 7
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_symlink_config_read_degrades_to_defaults_without_following(tmp_path):
    external = tmp_path / "external.yaml"
    external.write_text("limits:\n  rerank_max_documents: 7\n")
    path = tmp_path / "config.yaml"
    path.symlink_to(external)

    c = cfg.Config(path=path)

    assert c.get("limits.rerank_max_documents") == 1000
    assert path.is_symlink()


# --- bootstrap-key invariant: paths.catalog_dir / paths.config_file are
# documented as env+default ONLY (the file cannot redirect the path that
# locates itself). Config.get and .source must never let a config.yaml
# value win for these two keys.


def test_bootstrap_catalog_dir_ignores_file_value(tmp_path, monkeypatch):
    monkeypatch.delenv("MUSE_CATALOG_DIR", raising=False)
    c = _cfg(tmp_path, "paths:\n  catalog_dir: /tmp/somewhere-else\n")
    assert c.get("paths.catalog_dir") == "~/.muse"
    assert c.source("paths.catalog_dir") == "default"


def test_bootstrap_config_file_ignores_file_value(tmp_path, monkeypatch):
    monkeypatch.delenv("MUSE_CONFIG", raising=False)
    c = _cfg(tmp_path, "paths:\n  config_file: /tmp/other-config.yaml\n")
    assert c.get("paths.config_file") is None
    assert c.source("paths.config_file") == "default"


def test_bootstrap_catalog_dir_env_still_wins_over_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CATALOG_DIR", "/env/dir")
    c = _cfg(tmp_path, "paths:\n  catalog_dir: /tmp/somewhere-else\n")
    assert c.get("paths.catalog_dir") == "/env/dir"
    assert c.source("paths.catalog_dir") == "env"


def test_non_bootstrap_key_still_reads_file(tmp_path):
    """Sanity: the bootstrap-key skip must not disable file reads for
    ordinary settings."""
    c = _cfg(tmp_path, "limits:\n  rerank_max_documents: 7\n")
    assert c.get("limits.rerank_max_documents") == 7
    assert c.source("limits.rerank_max_documents") == "file"


@pytest.mark.parametrize("raw, expected", [
    ("77", 77),
    ("0", 1024),
    ("-5", 1024),
])
def test_get_positive_falls_back_on_non_positive(monkeypatch, raw, expected):
    monkeypatch.setenv("MUSE_UPSCALE_MAX_INPUT_SIDE", raw)
    assert cfg.get_positive("limits.upscale_max_input_side") == expected


def test_get_positive_falls_back_on_none(monkeypatch):
    monkeypatch.setenv("MUSE_AUDIO_CLS_MAX_BYTES", "")
    assert cfg.get_positive("limits.audio_cls_max_bytes") == (
        cfg.SETTINGS_BY_KEY["limits.audio_cls_max_bytes"].default
    )


@pytest.mark.parametrize("env_var,value", [
    ("MUSE_ADMIN_TOKEN", "legacy-secret"),
    ("MUSE_INFERENCE_TOKEN", "legacy-secret"),
    ("MUSE_TELEMETRY_REQUIRE_AUTH", "true"),
    ("MUSE_ADMIN_TRUSTED_CIDRS", "127.0.0.1/32"),
])
def test_strict_config_rejects_removed_071_env_vars(tmp_path, monkeypatch, env_var, value):
    monkeypatch.setenv(env_var, value)
    with pytest.raises(cfg.ConfigError) as exc_info:
        cfg.Config(path=tmp_path / "missing.yaml", strict=True).validate()
    msg = str(exc_info.value)
    assert env_var in msg
    assert "MUSE_TOKEN" in msg and "auth.token" in msg


def test_empty_removed_env_var_is_not_treated_as_set(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_ADMIN_TOKEN", "")
    cfg.Config(path=tmp_path / "missing.yaml", strict=True).validate()


@pytest.mark.parametrize("yaml_body,legacy_key", [
    ("admin:\n  token: old\n", "admin.token"),
    ("admin:\n  trusted_cidrs:\n    - 127.0.0.1/32\n", "admin.trusted_cidrs"),
    ("server:\n  inference_token: old\n", "server.inference_token"),
    ("telemetry:\n  require_auth: true\n", "telemetry.require_auth"),
])
def test_strict_config_rejects_removed_071_yaml_keys(tmp_path, yaml_body, legacy_key):
    path = tmp_path / "config.yaml"
    path.write_text(yaml_body)
    with pytest.raises(cfg.ConfigError) as exc_info:
        cfg.Config(path=path, strict=True).validate()
    msg = str(exc_info.value)
    assert legacy_key in msg
    assert "auth.token" in msg and "MUSE_TOKEN" in msg


def test_serve_cli_handles_removed_config_cleanly_even_with_host_and_port_env(
    tmp_path, monkeypatch,
):
    from typer.testing import CliRunner

    from muse.cli import app

    config_file = tmp_path / "config.yaml"
    config_file.write_text("admin:\n  token: old-secret\n")
    monkeypatch.setenv("MUSE_CONFIG", str(config_file))
    monkeypatch.setenv("MUSE_HOST", "127.0.0.1")
    monkeypatch.setenv("MUSE_PORT", "8000")

    result = CliRunner().invoke(app, ["serve"])
    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "admin.token" in result.output
    assert "MUSE_TOKEN" in result.output
    assert "Traceback" not in result.output


def test_serve_cli_help_shows_loopback_default():
    from typer.testing import CliRunner

    from muse.cli import app

    result = CliRunner().invoke(app, ["serve", "--help"])
    assert result.exit_code == 0
    assert "default 127.0.0.1" in result.output
    assert "default 0.0.0.0" not in result.output


def test_serve_cli_warns_when_closed_with_zero_tokens(tmp_path, monkeypatch, caplog):
    from typer.testing import CliRunner

    from muse.cli import app
    from muse.core import auth

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    monkeypatch.delenv("MUSE_CONFIG", raising=False)
    monkeypatch.delenv("MUSE_TOKEN", raising=False)
    monkeypatch.delenv("MUSE_ANONYMOUS_SCOPE", raising=False)
    monkeypatch.delenv("MUSE_AUTH_DB", raising=False)
    monkeypatch.delenv("MUSE_AUTH_TOKENS_FILE", raising=False)
    monkeypatch.setattr("muse.cli_impl.serve.run_serve", lambda **kw: 0)
    auth.reset_policy_cache()

    try:
        with caplog.at_level("WARNING", logger="muse"):
            res = CliRunner().invoke(app, ["serve"])
        assert res.exit_code == 0, res.output
        assert any("no configured tokens" in r.message for r in caplog.records)

        caplog.clear()
        monkeypatch.setenv("MUSE_TOKEN", "configured-secret")
        auth.reset_policy_cache()
        with caplog.at_level("WARNING", logger="muse"):
            res2 = CliRunner().invoke(app, ["serve"])
        assert res2.exit_code == 0, res2.output
        assert not any("no configured tokens" in r.message for r in caplog.records)
    finally:
        auth.reset_policy_cache()
