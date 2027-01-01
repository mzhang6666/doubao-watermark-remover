"""Where things live. In a PyInstaller build (the Windows portable folder) bundled data sits in
sys._MEIPASS (`_internal`), while settings and logs go next to the executable so the folder stays portable."""

import os
import sys


def frozen():
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def package_root():
    return os.path.dirname(os.path.abspath(__file__))


def resource_root():
    """models/ and assets/."""
    return sys._MEIPASS if frozen() else os.path.dirname(package_root())


def user_root():
    """settings.json, error.log - next to the executable when frozen, else the project folder."""
    return os.path.dirname(os.path.abspath(sys.executable)) if frozen() else os.path.dirname(package_root())
