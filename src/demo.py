"""Launcher for the Streamlit demo: ``uv run bts-demo`` (extra args are passed to streamlit)."""

import sys
from pathlib import Path


def main() -> None:
    from streamlit.web import cli as stcli

    app = Path(__file__).with_name("demo_app.py")
    # Clean look for the live demo: no "Deploy" button, one calm accent colour
    look = ["--client.toolbarMode=minimal", "--theme.base=light", "--theme.primaryColor=#1f4e79"]
    sys.argv = ["streamlit", "run", str(app), *look, *sys.argv[1:]]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
