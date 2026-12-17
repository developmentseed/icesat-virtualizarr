"""Earthdata access for parsing (obstore) and for reading virtual chunks (Icechunk).

References in the store are **relative**: ``vcc://atl06/<version>/<yyyy>/<mm>/<dd>/<file>.h5``.
Icechunk resolves them against the ``url_prefix`` of the container named
``atl06`` in the config used to open the repo, so one store can be read:

- over NSIDC HTTPS with an Earthdata bearer token (works anywhere),
- from NSIDC's S3 bucket with temporary Earthdata S3 credentials (us-west-2 only),
- from a local mirror that keeps the same ``<version>/<yyyy>/<mm>/<dd>/`` layout.

No credentials are ever saved in the repository; they are supplied when it is opened.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import earthaccess_auth
import icechunk
from earthaccess_auth.adapters.icechunk import earthdata_s3_credentials
from earthaccess_auth.adapters.obstore import http_client_options
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import HTTPStore

NSIDC_HTTPS_PREFIX = "https://data.nsidc.earthdatacloud.nasa.gov/"

CONTAINER = "atl06"
ATL06_HTTPS_PREFIX = f"{NSIDC_HTTPS_PREFIX}nsidc-cumulus-prod-protected/ATLAS/ATL06/"
ATL06_S3_PREFIX = "s3://nsidc-cumulus-prod-protected/ATLAS/ATL06/"
RELATIVE_PREFIX = f"vcc://{CONTAINER}/"

Access = Literal["https", "s3", "local"]


def earthdata_auth() -> earthaccess_auth.Auth:
    """Log in to Earthdata with earthaccess-auth (environment, then ~/.netrc, then interactive)."""
    auth = earthaccess_auth.login()
    if not auth.authenticated:
        raise RuntimeError("Earthdata login failed")
    return auth


def earthdata_token() -> str:
    """Bearer token for HTTPS access to Earthdata."""
    return earthdata_auth().token["access_token"]


def _auth_headers(token: str | None) -> dict[str, str] | None:
    return {"Authorization": f"Bearer {token}"} if token else None


def http_store(token: str) -> HTTPStore:
    """obstore HTTP store for NSIDC with an Earthdata bearer token (used for parsing)."""
    return HTTPStore.from_url(
        NSIDC_HTTPS_PREFIX, client_options={"default_headers": _auth_headers(token)}
    )


def http_registry(token: str) -> ObjectStoreRegistry:
    """Registry that parses straight over HTTPS (one request per HDF5 metadata read: slow)."""
    return ObjectStoreRegistry({NSIDC_HTTPS_PREFIX: http_store(token)})


def relative_path(url: str) -> str:
    """``https://…/ATLAS/ATL06/007/…h5`` or ``s3://…/ATLAS/ATL06/007/…h5`` → ``vcc://atl06/007/…h5``."""
    for prefix in (ATL06_HTTPS_PREFIX, ATL06_S3_PREFIX):
        if url.startswith(prefix):
            return RELATIVE_PREFIX + url[len(prefix):]
    if url.startswith(RELATIVE_PREFIX):
        return url
    raise ValueError(f"not an NSIDC ATL06 URL: {url}")


def _container(access: Access, token: str | None, mirror: str | Path | None):
    """The ``atl06`` container for one way of reading, and the credential that authorizes it."""
    if access == "https":
        return (
            icechunk.VirtualChunkContainer(
                ATL06_HTTPS_PREFIX, icechunk.http_store(headers=_auth_headers(token)), name=CONTAINER
            ),
            icechunk.Credentials.HttpAccess(),
        )
    if access == "s3":
        return (
            icechunk.VirtualChunkContainer(
                ATL06_S3_PREFIX, icechunk.s3_store(region="us-west-2"), name=CONTAINER
            ),
            earthdata_s3_credentials("nsidc-cumulus-prod-protected"),  # refreshed before expiry
        )
    if access == "local":
        if mirror is None:
            raise ValueError("access='local' needs mirror=<directory holding <version>/<yyyy>/<mm>/<dd>/*.h5>")
        root = Path(mirror).resolve()
        return (
            icechunk.VirtualChunkContainer(
                root.as_uri() + "/", icechunk.local_filesystem_store(str(root)), name=CONTAINER
            ),
            icechunk.Credentials.LocalFileSystemAccess(),
        )
    raise ValueError(f"unknown access mode: {access}")


def _open_args(access: Access, token: str | None, mirror) -> dict:
    container, credential = _container(access, token, mirror)
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(container)
    return {
        "config": config,
        "authorize_virtual_chunk_access": icechunk.containers_credentials(
            {container.url_prefix: credential}
        ),
    }


def create_repo(path: str) -> icechunk.Repository:
    """Create a local Icechunk repo. Its saved config names the HTTPS container, without credentials."""
    return icechunk.Repository.create(
        icechunk.local_filesystem_storage(path), **_open_args("https", None, None)
    )


def open_repo(
    path: str, token: str | None = None, access: Access = "https", mirror: str | Path | None = None
) -> icechunk.Repository:
    """Open the repo, resolving ``vcc://atl06/…`` references for the chosen ``access`` mode.

    ``https`` needs ``token`` to read chunks; ``s3`` must run in us-west-2 with
    Earthdata credentials available to earthaccess-auth; ``local`` needs ``mirror``. Nothing is persisted.
    """
    return icechunk.Repository.open(
        icechunk.local_filesystem_storage(path), **_open_args(access, token, mirror)
    )
