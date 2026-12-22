# SPDX-License-Identifier: Apache-2.0

"""python -m starforge.live: start the stage server from live.local.json."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one body's sums need one thread; numpy sets 30 MB aside for each

from starforge.live.server import main  # noqa: E402  (numpy reads the line above as it loads)

main()
