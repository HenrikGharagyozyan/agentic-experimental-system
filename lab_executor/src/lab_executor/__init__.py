"""Lab executor: runs device plans of the experimental system on the lab PC.

Python 3.9 (the lab's myenv), standard library and numpy only. It never imports the
experimental system: the two sides share a JSON contract and the exported registry.
"""

__version__ = "0.1.0"
FORMAT_VERSION = 1  # version of the plan / result JSON contract
