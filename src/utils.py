"""
Utility Module
--------------
Provides general helper functions, such as directory verification and creation,
and output export helpers.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def verify_and_create_dirs(project_root: Path) -> dict:
    """
    Verifies the folder structure and creates missing folders.

    Parameters:
    -----------
    project_root : Path
        The root directory of the project.

    Returns:
    --------
    dict
        A dictionary containing resolved paths to project directories.
    """
    dirs = {
        "datasets": project_root / "datasets",
        "notebook": project_root / "notebook",
        "src": project_root / "src",
        "outputs": project_root / "outputs",
        "figures": project_root / "outputs" / "figures",
        "cleaned_data": project_root / "outputs" / "cleaned_data",
        "tables": project_root / "outputs" / "tables",
        "report": project_root / "report",
    }
    
    for name, path in dirs.items():
        if not path.exists():
            logger.info(f"Creating directory: {path}")
            path.mkdir(parents=True, exist_ok=True)
            
    return dirs
