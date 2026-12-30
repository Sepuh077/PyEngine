"""In-game UI written in an HTML and CSS subset, drawn by the engine."""
from .binding import Stats, register_format
from .document import HtmlDocument
from .dom import Element, Event
from .stats import ShooterStats, track_shooter


def load_html(path, **kw) -> HtmlDocument:
    return HtmlDocument.load(path, **kw)


__all__ = ["HtmlDocument", "Element", "Event", "Stats", "ShooterStats",
           "track_shooter", "register_format", "load_html"]
