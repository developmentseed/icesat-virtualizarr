"""Cells shared by both notebook generators: hub-friendly installs and Earthdata login."""

CORE = [
    "icechunk==2.4.2",
    "zarr==3.4.2",
    "xarray==2026.12.0",
    "earthaccess-auth[icechunk,obstore]==0.4.0",
    "obstore==0.12.1",
]
COMMON = ["numpy>=2.1", "pandas>=2.2", "matplotlib>=3.8", "pyproj>=3.6"]
BUILD = [
    "virtualizarr==2.8.0",
    "obspec-utils==0.9.0",
    "earthaccess==1.0.0",
    "h5py>=3.12",
]


def running_on_a_hub(what_you_need_extra: str) -> str:
    return rf"""
### Running it on a JupyterHub (for example VEDA's hub)

The notebook needs none of this repo's code. The first cell installs any pinned packages the kernel is missing (Python 3.12 or newer is required by Icechunk and Zarr). If it installs something that was already imported, restart the kernel.

You need:

* **An Earthdata login** (https://urs.earthdata.nasa.gov). The login cell tries `EARTHDATA_TOKEN` (or `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`), then `~/.netrc`. If neither is set, which is usual on a fresh hub, it asks for a token, or for your username and password if you leave the token blank.
* **A way to reach the chunks**, set with `ATL06_ACCESS` or by editing `ACCESS` below. `"https"` works from anywhere. `"s3"` reads NSIDC's bucket directly. It's faster and skips NSIDC's HTTPS redirect service, but it only works from AWS `us-west-2`, which is where VEDA's hub runs. `"local"` reads a copy of the granules from the folder named by `ATL06_MIRROR` (laid out `<mirror>/007/YYYY/MM/DD/<granule>.h5`), with no network access to NSIDC; it is the default when `ATL06_MIRROR` is set.
{what_you_need_extra}
""".strip()


def install_cell(requirements: list[str]) -> str:
    reqs = "\n".join(f'    "{r}",' for r in requirements)
    return rf"""
import importlib.metadata
import subprocess
import sys

assert sys.version_info >= (3, 12), "icechunk and zarr need Python 3.12 or newer"

try:
    from packaging.requirements import Requirement
except ImportError:  # every Jupyter kernel has it (ipykernel needs it); a bare Python may not
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "packaging"])
    from packaging.requirements import Requirement

REQUIREMENTS = [
{reqs}
]


def satisfied(requirement):
    req = Requirement(requirement)
    try:
        return importlib.metadata.version(req.name) in req.specifier
    except importlib.metadata.PackageNotFoundError:
        return False


missing = [r for r in REQUIREMENTS if not satisfied(r)]
if missing:
    # The kernel's own pip, so packages land where this kernel imports from (like %pip).
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *missing])
    print("installed:", ", ".join(missing))
    print("If any of these were already imported, restart the kernel.")
else:
    print("all pinned packages are already installed")
""".strip()


LOGIN_MD = r"""
Log in to Earthdata with `earthaccess-auth`. Non-interactive sources come first, so the notebook can run unattended: `EARTHDATA_TOKEN` (or `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`), then `~/.netrc`. If neither is there, it asks with `getpass`: paste a token, or leave it blank to type a username and password. The secrets stay in this kernel's memory. They are never put in `os.environ`, printed, or written into the store.

`set_default_auth(auth)` registers the login for S3 access: with `ACCESS = "s3"`, the temporary NSIDC S3 keys are issued for this login and refreshed before they expire.
""".strip()

LOGIN_CELL = r"""
from getpass import getpass

from earthaccess_auth import Auth
from earthaccess_auth.credentials import set_default_auth
from earthaccess_auth.exceptions import LoginStrategyUnavailable

auth = Auth()
for strategy in ("environment", "netrc"):
    try:
        auth.login(strategy=strategy)
    except LoginStrategyUnavailable:
        continue
    if auth.authenticated:
        break

if not auth.authenticated:  # e.g. a fresh JupyterHub session: ask
    token = getpass("Earthdata token (blank to sign in with username/password): ").strip()
    if token:
        # What the "environment" strategy does with EARTHDATA_TOKEN.
        auth.token = {"access_token": token}
        auth.authenticated = True
    else:
        auth.login(strategy="interactive")  # password hidden; username is echoed
    del token

assert auth.authenticated, "Earthdata login failed"
set_default_auth(auth)
print("Earthdata: signed in")
""".strip()
