"""Read-only helpers for the worker-screens view (see ``hermes_cli.web_routers.worker_screens``).

:mod:`discovery` finds the headless Chromes a Kanban run started and names the card each belongs
to; :mod:`screencast` holds the only CDP session a viewer's frames come from. Neither writes to a
browser, and every socket they open is loopback.
"""
