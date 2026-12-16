"""Tests for the vault secrets scanner (``memora secrets``)."""

from pathlib import Path

import pytest

from memora.security.secrets import (
    SecretFinding,
    Severity,
    at_least,
    mask_secret,
    scan_text,
    scan_vault,
    shannon_entropy,
    summarize,
)


def scan(text: str):
    return scan_text(text, "note.md")


def rule_ids(text: str):
    return {f.rule_id for f in scan(text)}


class TestHelpers:
    def test_mask_short(self) -> None:
        assert mask_secret("abc") == "****"
        assert mask_secret("abcdefgh") == "********"

    def test_mask_long(self) -> None:
        assert mask_secret("abcdefghij") == "abcd…ghij"

    def test_shannon_entropy(self) -> None:
        assert shannon_entropy("") == 0.0
        assert shannon_entropy("aaaa") == 0.0
        assert shannon_entropy("ab") == 1.0
        assert shannon_entropy("abcd") == 2.0
        assert shannon_entropy("aB3xK9mQ2pL7vN4rT8wY6zC1dF5gH0jS") > 4.0

    def test_severity_parse(self) -> None:
        assert Severity.parse("HIGH") == Severity.HIGH
        assert Severity.parse(" critical ") == Severity.CRITICAL
        with pytest.raises(ValueError):
            Severity.parse("nope")

    def test_at_least_filters(self) -> None:
        findings = [
            SecretFinding("a", "A", Severity.HIGH, "f", 1, 1, "x"),
            SecretFinding("b", "B", Severity.LOW, "f", 2, 1, "x"),
            SecretFinding("c", "C", Severity.CRITICAL, "f", 3, 1, "x"),
        ]
        assert [f.rule_id for f in at_least(findings, Severity.HIGH)] == ["a", "c"]

    def test_summarize(self) -> None:
        findings = [
            SecretFinding("a", "A", Severity.HIGH, "f", 1, 1, "x"),
            SecretFinding("b", "B", Severity.HIGH, "f", 2, 1, "x"),
            SecretFinding("c", "C", Severity.LOW, "f", 3, 1, "x"),
        ]
        counts = summarize(findings)
        assert counts["high"] == 2
        assert counts["low"] == 1
        assert counts["critical"] == 0


class TestDetection:
    def test_aws_access_key(self) -> None:
        assert "aws-access-key" in rule_ids("creds=AKIAIOSFODNN7EXAMPLE")

    def test_aws_secret_key(self) -> None:
        text = "aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
        findings = scan(text)
        assert any(f.rule_id == "aws-secret-key" for f in findings)

    def test_private_key_block(self) -> None:
        findings = scan("-----BEGIN RSA PRIVATE KEY-----\nMIIEow...")
        pk = next(f for f in findings if f.rule_id == "private-key")
        assert pk.severity == Severity.CRITICAL
        assert pk.masked.startswith("-----BEGIN RSA PRIVATE KEY-----")

    def test_github_token(self) -> None:
        assert "github-token" in rule_ids(
            "token: ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
        )

    def test_openai_key(self) -> None:
        assert "openai-key" in rule_ids(
            "OPENAI_API_KEY=sk-A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
        )

    def test_anthropic_key_not_openai(self) -> None:
        ids = rule_ids("key=sk-ant-api03-A1b2C3d4E5f6G7h8I9j0K1l2")
        assert "anthropic-key" in ids
        assert "openai-key" not in ids

    def test_google_api_key(self) -> None:
        key = "AIza" + ("A1b2C3d4E5f6G7h8" * 3)[:35]
        assert "google-api-key" in rule_ids(f"key={key}")

    def test_slack_token(self) -> None:
        assert "slack-token" in rule_ids("xoxb-1234567890-abcdef")

    def test_stripe_key(self) -> None:
        assert "stripe-key" in rule_ids(
            "sk_live_" + "a1B2c3D4e5F6g7H8i9J0k1L2"
        )

    def test_twilio_key(self) -> None:
        assert "twilio-key" in rule_ids(
            "SK" + "0123456789abcdef" * 2
        )

    def test_sendgrid_key(self) -> None:
        assert "sendgrid-key" in rule_ids(
            "SG.A1b2C3d4E5f6G7h8.I9j0K1l2M3n4O5p6"
        )

    def test_jwt(self) -> None:
        jwt = (
            "eyJhbGciOiJIUzI1NiJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
            "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
        )
        assert "jwt" in rule_ids(jwt)

    def test_connection_string(self) -> None:
        findings = scan("DATABASE_URL=postgres://admin:s3cretPass@db.example.com:5432/app")
        conn = next(f for f in findings if f.rule_id == "conn-string")
        assert conn.severity == Severity.HIGH
        assert conn.masked == "s3cr…Pass"

    def test_generic_password_assignment(self) -> None:
        findings = scan('password = "hunter2!"')
        assert any(f.rule_id == "generic-secret" for f in findings)

    def test_findings_are_masked(self) -> None:
        secret = "sk-A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
        findings = scan(secret)
        assert findings
        assert all(secret not in f.masked for f in findings)
        openai = next(f for f in findings if f.rule_id == "openai-key")
        assert openai.masked.startswith("sk-A")
        assert openai.masked.endswith("M3n4")

    @pytest.mark.parametrize("text", [
        'api_key = "your_api_key_here"',
        "password: changeme",
        "X-API-Key: <key>",
        'token = "${TOKEN}"',
        'secret = os.environ["SECRET"]',
        'self.token = "abc12345"',
    ])
    def test_placeholders_and_code_are_not_flagged(self, text: str) -> None:
        assert scan(text) == []


class TestEntropy:
    def test_high_entropy_flagged(self) -> None:
        token = "aB3xK9mQ2pL7vN4rT8wY6zC1dF5gH0jS"
        findings = scan(f"blob={token}")
        assert any(f.rule_id == "high-entropy" for f in findings)

    def test_hex_digest_not_flagged(self) -> None:
        digest = "0123456789abcdef" * 4
        findings = [f for f in scan(digest) if f.rule_id == "high-entropy"]
        assert findings == []

    def test_entropy_can_be_disabled(self) -> None:
        token = "aB3xK9mQ2pL7vN4rT8wY6zC1dF5gH0jS"
        assert scan_text(f"blob={token}", include_entropy=False) == []


class TestScanVault:
    def test_scan_vault_and_exclude(self, tmp_path: Path) -> None:
        (tmp_path / "a.md").write_text('password = "hunter2!"', encoding="utf-8")
        archive = tmp_path / "Archive"
        archive.mkdir()
        (archive / "old.md").write_text('password = "hunter3!"', encoding="utf-8")
        (tmp_path / "skip.txt").write_text('password = "hunter4!"', encoding="utf-8")

        all_findings = scan_vault(tmp_path)
        assert {f.file for f in all_findings} == {"a.md", "Archive/old.md"}

        filtered = scan_vault(tmp_path, exclude=["Archive/*"])
        assert {f.file for f in filtered} == {"a.md"}

    def test_scan_vault_missing_dir(self, tmp_path: Path) -> None:
        assert scan_vault(tmp_path / "nope") == []
