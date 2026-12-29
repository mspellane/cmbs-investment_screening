"""The first deal entered, BANK 2024-BNK47, under the names the earlier scripts and tests use.

Everything here is the general machinery of cmbs.library with the deal's key filled in.
"""
from __future__ import annotations

from functools import partial

from . import library

KEY = "bnk47"
ROOT = library.ROOT
FILES = library.files(KEY)
EDGAR_DIR = FILES.folder
PROSPECTUS = FILES.path(FILES.prospectus)
DEAL_FILE = FILES.deal_file

load = partial(library.load, KEY)
run_base_case = partial(library.run_base_case, KEY)
replay_statement = partial(library.replay_statement, KEY)
replay_history = partial(library.replay_history, KEY)
tie_out_summary = partial(library.tie_out_summary, KEY)
