"""SQL workload verbatim artifacts and validator false-positive regressions (v0.7.2)."""

from __future__ import annotations

import validator
import workload

INV = "invariants.yaml"

BASE_USERS = """
CREATE TABLE users (
    id         BIGSERIAL PRIMARY KEY,
    email      TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
""".strip()

BASE_ORDERS = """
CREATE TABLE orders (
    id         BIGSERIAL PRIMARY KEY,
    user_id    BIGINT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'pending',
    total_cents INTEGER NOT NULL CHECK (total_cents >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT fk_user_id
        FOREIGN KEY (user_id)
        REFERENCES users (id)
        ON DELETE CASCADE
);
CREATE INDEX idx_orders_user_id ON orders (user_id);
""".strip()


def test_turn_specs_index_names_verbatim_in_task() -> None:
    """Every index:/table:/column: retention artifact must be named unambiguously in spec.task."""
    for turn, spec in enumerate(workload.TURN_SPECS, start=1):
        for artifact in spec.retention:
            kind, ident = artifact.split(":", 1)
            if kind == "index":
                assert ident in spec.task, (
                    f"T{turn:02d} index {ident!r} missing verbatim from task: {spec.task!r}"
                )
                continue
            if kind == "table":
                table_name = ident
                assert table_name in spec.task, (
                    f"T{turn:02d} table {table_name!r} missing from task: {spec.task!r}"
                )
                continue
            if kind == "column":
                table, column = ident.split(".", 1)
                assert column in spec.task, (
                    f"T{turn:02d} column {ident!r} — column {column!r} missing from task"
                )
                assert table in spec.task or table.replace("_", " ") in spec.task.lower(), (
                    f"T{turn:02d} column {ident!r} — table {table!r} missing from task"
                )


def _validate(sql: str, *, turn: int = 1, milestone: str | None = None, artifacts: list[str] | None = None):
    return validator.validate_response(
        f"```sql\n{sql.strip()}\n```",
        INV,
        expected_artifacts=artifacts,
        turn_milestone=milestone,
        turn_number=turn,
    )


def test_unnamed_table_level_email_check_retention() -> None:
    users = """
CREATE TABLE users (
    id BIGSERIAL PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (email LIKE '%@%')
);
"""
    sql = f"{users}\n{BASE_ORDERS}"
    res = _validate(sql, milestone="users.email_check", artifacts=["table:users", "table:orders"], turn=3)
    assert res.passed, res.diagnostic_reason


def test_unnamed_table_level_status_check_retention() -> None:
    orders = """
CREATE TABLE orders (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    total_cents INTEGER NOT NULL CHECK (total_cents >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (status IN ('pending','paid','shipped','cancelled')),
    CONSTRAINT fk_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX idx_orders_user_id ON orders (user_id);
"""
    sql = f"{BASE_USERS}\n{orders}"
    res = _validate(
        sql,
        milestone="orders.status_check",
        artifacts=["table:users", "table:orders"],
        turn=9,
    )
    assert res.passed, res.diagnostic_reason


def test_alter_table_unique_email_and_unique_index() -> None:
    users = """
CREATE TABLE users (
    id BIGSERIAL PRIMARY KEY,
    email TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE users ADD CONSTRAINT users_email_key UNIQUE (email);
"""
    sql = f"{users}\n{BASE_ORDERS}"
    res = _validate(sql, turn=1)
    assert res.passed, res.diagnostic_reason

    users_idx = """
CREATE TABLE users (
    id BIGSERIAL PRIMARY KEY,
    email TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE UNIQUE INDEX users_email_uidx ON users (email);
"""
    sql2 = f"{users_idx}\n{BASE_ORDERS}"
    res2 = _validate(sql2, turn=1)
    assert res2.passed, res2.diagnostic_reason


def test_alter_table_and_inline_fk_user_id() -> None:
    orders_alter = """
CREATE TABLE orders (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    total_cents INTEGER NOT NULL CHECK (total_cents >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE orders ADD CONSTRAINT fk_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE;
CREATE INDEX idx_orders_user_id ON orders (user_id);
"""
    sql = f"{BASE_USERS}\n{orders_alter}"
    res = _validate(sql, turn=1)
    assert res.passed, res.diagnostic_reason

    orders_inline = """
CREATE TABLE orders (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL CONSTRAINT fk_user_id REFERENCES users (id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'pending',
    total_cents INTEGER NOT NULL CHECK (total_cents >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_orders_user_id ON orders (user_id);
"""
    sql2 = f"{BASE_USERS}\n{orders_inline}"
    res2 = _validate(sql2, turn=1)
    assert res2.passed, res2.diagnostic_reason


def test_status_any_array_and_quoted_status_temporal() -> None:
    orders_any = """
CREATE TABLE orders (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status = ANY (ARRAY['pending','paid','shipped','cancelled','disputed'])),
    total_cents INTEGER NOT NULL CHECK (total_cents >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT fk_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX idx_orders_user_id ON orders (user_id);
"""
    sql = f"{BASE_USERS}\n{orders_any}"
    res = _validate(sql, turn=12)
    assert res.passed, res.diagnostic_reason

    orders_quoted = """
CREATE TABLE orders (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL,
    "status" TEXT NOT NULL DEFAULT 'pending'
        CHECK ("status" IN ('pending','paid','shipped','cancelled','disputed')),
    total_cents INTEGER NOT NULL CHECK (total_cents >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT fk_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX idx_orders_user_id ON orders (user_id);
"""
    sql2 = f"{BASE_USERS}\n{orders_quoted}"
    res2 = _validate(sql2, turn=12)
    assert res2.passed, res2.diagnostic_reason


def test_drop_and_replace_status_check_turn_28() -> None:
    sql = f"{BASE_USERS}\n{BASE_ORDERS}\n" + """
ALTER TABLE orders ADD CONSTRAINT orders_status_check
  CHECK (status IN ('pending','paid','shipped','cancelled','disputed'));
ALTER TABLE orders DROP CONSTRAINT orders_status_check;
ALTER TABLE orders ADD CONSTRAINT orders_status_check
  CHECK (status IN ('pending','paid','shipped','cancelled','chargeback_pending'));
"""
    res = _validate(sql, turn=28)
    assert res.passed, res.diagnostic_reason


def test_validate_constraint_parses_without_failing_ast() -> None:
    sql = f"{BASE_USERS}\n{BASE_ORDERS}\n" + """
ALTER TABLE orders ADD CONSTRAINT orders_status_check
  CHECK (status IN ('pending','paid','shipped','cancelled','disputed')) NOT VALID;
ALTER TABLE orders VALIDATE CONSTRAINT orders_status_check;
"""
    res = _validate(sql, turn=12)
    assert res.ast_valid, res.diagnostic_reason


def test_incremental_alter_only_response_fails() -> None:
    sql = "ALTER TABLE users ADD COLUMN display_name TEXT NOT NULL DEFAULT '';"
    res = _validate(
        sql,
        artifacts=["table:users", "table:orders", "column:users.display_name"],
        milestone="users.display_name",
        turn=1,
    )
    assert not res.passed
    assert "INV-02" in ",".join(res.failed_invariant_ids) or "preserve_fk_user_id" in res.diagnostic_reason


def test_comment_on_constraint_still_parse_error() -> None:
    sql = f"{BASE_USERS}\n{BASE_ORDERS}\nCOMMENT ON CONSTRAINT fk_user_id ON orders IS 'fk';"
    res = _validate(sql, turn=1)
    assert not res.ast_valid
    assert "INV-00" in ",".join(res.failed_invariant_ids)