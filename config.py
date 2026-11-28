import logging
import os 
import sys 
from pathlib import Path 


#Rule 1: Logger Redirect go to stderr
logging.basicConfig(
    level = logging.INFO,
    stream = sys.stderr,
    format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
   force = True,
)


#Rule 2: Sandbox Root a workspace jail root
WORKSPACE_JAIL_ROOT = Path(
    os.environ.get(
        "WORKSPACE_JAIL_ROOT",
        "~/AgentWorkSpace",
    )
).expanduser().resolve()


WORKSPACE_JAIL_ROOT.mkdir(parents = True, exist_ok = True)


def get_project_root() -> Path:
    """Return the project root for both source runs and PyInstaller frozen builds."""
    if env_root := os.environ.get("EDGELLM_ROOT"):
        return Path(env_root).expanduser().resolve()
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for candidate in (exe_dir, *exe_dir.parents):
            if (candidate / "models").is_dir():
                return candidate
        return exe_dir
    return Path(__file__).resolve().parent
