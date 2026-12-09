import sys

# Windows consoles (and redirected output) default to cp1252, which can't print the
# arrows and box-drawing characters the lessons use. Every `python -m lang_course.<...>`
# run imports this package first, so switching to UTF-8 here fixes all lessons at once.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


def main() -> None:
    print("Hello from lang-course!")
