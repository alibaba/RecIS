"""Configure storage access without deployment-name heuristics."""

import os
from typing import Dict, Tuple


# Configuration alias retained for callers in earlier supported versions.
X_CLUSTER_TUNNEL_ENDPOINT = os.environ.get("ODPS_TUNNEL_ENDPOINT")


def is_external_cluster():
    """Read an explicit access capability instead of a deployment name."""
    return os.environ.get("IS_EXTERNAL_CLUSTER", "").lower() == "true"


def get_odps_access_info(config: Dict) -> Tuple[list, dict, bool]:
    """Return credentials, explicit endpoints and the table-creation policy.

    Set access_mode to direct or tunnel. Supply end_point/tunnel_endpoint in
    config, or set ODPS_ENDPOINT/ODPS_TUNNEL_ENDPOINT in the deployment.
    """
    default_mode = "tunnel" if is_external_cluster() else "direct"
    mode = config.get(
        "access_mode", os.environ.get("RECIS_ODPS_ACCESS_MODE", default_mode)
    )
    if mode not in ("direct", "tunnel"):
        raise ValueError("Storage access_mode must be direct or tunnel")
    endpoint = config.get("end_point") or os.environ.get("ODPS_ENDPOINT")
    tunnel = config.get("tunnel_endpoint") or os.environ.get("ODPS_TUNNEL_ENDPOINT")
    if mode == "direct" and not endpoint:
        raise ValueError("Direct storage access requires an explicit endpoint")
    if mode == "tunnel" and not tunnel:
        raise ValueError("Tunnel storage access requires an explicit tunnel endpoint")
    if mode == "tunnel" and not endpoint:
        endpoint = "http://127.0.0.1:1/api"
    create_table = config.get("create_table", mode == "direct")
    if not isinstance(create_table, bool):
        raise ValueError("Storage create_table must be a boolean")
    kwargs = {}
    if endpoint:
        kwargs["endpoint"] = endpoint
    if tunnel:
        kwargs["tunnel_endpoint"] = tunnel
    args = [config["access_id"], config["access_key"], config["project"]]
    return args, kwargs, create_table
