import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

import streamlit.web.cli as stcli
import sys

sys.argv = ["streamlit", "run", "src/app_streamlit.py"]
stcli.main()
