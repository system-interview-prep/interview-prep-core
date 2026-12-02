"""Idempotent bootstrap data created after the database schema is ready."""

import logging
from collections.abc import Callable
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import Settings, get_settings
from src.core.roles import ADMIN, QUESTION_AUTHOR
from src.core.security import hash_password
from src.modules.auth.schemas import PASSWORD_PATTERN

logger = logging.getLogger(__name__)


async def initialize_data(
    session_factory: Callable[[], AsyncSession],
    settings: Settings | None = None,
) -> bool:
    """Create configured bootstrap admin/expert accounts once.

    Existing accounts keep their password and profile, but receive the
    configured role assignment if it is missing. Return value remains the
    historical admin-created flag for callers that use it.
    """
    settings = settings or get_settings()
    admin_created = await _initialize_account(
        session_factory,
        email=settings.bootstrap_admin_email,
        password=settings.bootstrap_admin_password,
        role=ADMIN,
        display_name="System Administrator",
        setting_prefix="bootstrap_admin",
        account_label="administrator",
    )
    await _initialize_account(
        session_factory,
        email=settings.bootstrap_expert_email,
        password=settings.bootstrap_expert_password,
        role=QUESTION_AUTHOR,
        display_name="Interview Expert",
        setting_prefix="bootstrap_expert",
        account_label="interview expert",
    )
    return admin_created


async def _initialize_account(
    session_factory: Callable[[], AsyncSession],
    *,
    email: str | None,
    password: str | None,
    role: str,
    display_name: str,
    setting_prefix: str,
    account_label: str,
) -> bool:
    normalized_email = (email or "").strip().lower()
    configured_password = password or ""
    if not normalized_email or not configured_password:
        logger.info("Bootstrap %s skipped: configuration is absent.", account_label)
        return False
    if not PASSWORD_PATTERN.fullmatch(configured_password):
        raise ValueError(
            f"{setting_prefix}_password must be 8-128 characters and include lowercase, "
            "uppercase, and numeric characters."
        )

    async with session_factory() as session:
        try:
            existing_id = (
                await session.execute(
                    text("SELECT id FROM users WHERE lower(email) = :email"),
                    {"email": normalized_email},
                )
            ).scalar_one_or_none()
            created = existing_id is None
            user_id = str(existing_id) if existing_id else str(uuid4())

            if created:
                await session.execute(
                    text(
                        "INSERT INTO users (id, email, password_hash, name, provider, is_active) "
                        "VALUES (:id, :email, :password_hash, :name, 'local', true)"
                    ),
                    {
                        "id": user_id,
                        "email": normalized_email,
                        "password_hash": hash_password(configured_password),
                        "name": display_name,
                    },
                )

            await session.execute(
                text(
                    "INSERT INTO user_role_assignments (user_id, role) VALUES (:user_id, :role) "
                    "ON CONFLICT (user_id, role) DO NOTHING"
                ),
                {"user_id": user_id, "role": role},
            )
            await session.execute(
                text(
                    "INSERT INTO user_credits (id, user_id, cv_scans_remaining, voice_mock_remaining, plan_tier) "
                    "VALUES (:id, :user_id, 3, 1, 'FREE') ON CONFLICT (user_id) DO NOTHING"
                ),
                {"id": str(uuid4()), "user_id": user_id},
            )
            await session.commit()
        except Exception:
            await session.rollback()
            raise

    logger.info("Bootstrap %s %s: %s", account_label, "created" if created else "verified", normalized_email)
    return created
