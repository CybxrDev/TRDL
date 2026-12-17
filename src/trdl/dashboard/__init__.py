"""Local single-user dashboard (M6). Binds 127.0.0.1 only; see `security` for the hardening."""

from trdl.dashboard.app import create_app, serve

__all__ = ["create_app", "serve"]
