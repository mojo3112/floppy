import floppy


def test_public_api():
    for name in floppy.__all__:
        assert hasattr(floppy, name), name


def test_version_string():
    assert isinstance(floppy.__version__, str) and floppy.__version__
