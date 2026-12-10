from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("shopping-grpo-win4060")
except PackageNotFoundError:
    __version__ = "0+local"
