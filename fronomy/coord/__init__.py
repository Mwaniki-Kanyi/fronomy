"""Economic Flight Controller (EFC) MVP: traffic-and-charging coordination middleware.

Advisory / shadow-mode only (dossier s.17.1). It is NOT an autopilot, a safety system or
an air-traffic service. Hard safety constraints live outside this package.
"""
from .config import CoordConfig
from .coordinator import Coordinator
from .auditlog import AuditLog
from .security import OperatorClient, sign, canonical

__all__ = ["CoordConfig", "Coordinator", "AuditLog", "OperatorClient", "sign", "canonical"]
