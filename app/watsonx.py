"""Shared watsonx.ai credentials (SaaS or software / CPD), from environment settings."""

from __future__ import annotations

from functools import lru_cache

from app.config import get_settings


@lru_cache
def credentials():
    from ibm_watsonx_ai import Credentials

    s = get_settings()
    kw = {"url": s.watsonx_url, "api_key": s.watsonx_apikey.get_secret_value()}
    if s.watsonx_username:  # watsonx.ai software (Cloud Pak for Data)
        kw.update(username=s.watsonx_username, instance_id=s.watsonx_instance_id or "openshift",
                  version=s.watsonx_version or None, verify=s.watsonx_verify_ssl)
    return Credentials(**kw)


def scope() -> dict:
    s = get_settings()
    return {"project_id": s.watsonx_project_id} if s.watsonx_project_id else {"space_id": s.watsonx_space_id}
