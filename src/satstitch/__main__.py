"""Allow "python -m satstitch" as well as the "satstitch" command."""

import sys

from .cli import main

sys.exit(main())
