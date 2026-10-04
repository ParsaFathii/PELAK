"""Render the README terminal snippet from the real CLI output."""

import subprocess
import sys
from pathlib import Path

from rich.console import Console

CMD = [sys.executable, "-m", "pelak", "image", "samples/images/sample_0008.png"]

console = Console(record=True, width=88, force_terminal=True, color_system="truecolor")
console.print(
    "[dim]$[/dim] pelak image samples/images/sample_0008.png --output out --annotated --csv"
)
result = subprocess.run(CMD, capture_output=True, text=True, check=True)
for line in result.stderr.splitlines():
    console.print(line, markup=False, highlight=False)
console.print("[dim]$[/dim] pelak image ./photos/ --json | jq '.[0].results[0].plate'")

with Path("docs/assets/cli.svg").open("w") as fh:
    fh.write(console.export_svg(title="pelak — CLI"))
print("wrote docs/assets/cli.svg")
