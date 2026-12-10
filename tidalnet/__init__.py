"""TidalNet: time-dependent directed road network training map.

Modules:
  generator   deterministic demo city + 90 measured trips + scenarios + 400k graph
  schedule    legal intervals and conservative schedule merging
  router      exact pure-Python time-dependent Dijkstra (reference oracle)
  cext        ctypes binding for the C++ accelerated core
  training    batch vs partitioned training and consistency guarantees
  announcements  late road announcements, new-version re-verification
  handover    post-flip pressure inference, three-stage sign-off board and
              thread-safe duty reassignment (vacancy alerts, person-post lock)
  bench       5000-QPS / P95 latency gates
  verify      one-command acceptance suite
  server      zero-dependency HTTP API + map UI
"""

__version__ = "1.0.0"
