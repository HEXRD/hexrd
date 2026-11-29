from typing import TypeVar, TYPE_CHECKING

if TYPE_CHECKING:
    import hexrd.hedm.preprocess.profiles as profiles

_T = TypeVar("_T", bound="profiles.HexrdPPScript_Arguments")


class ArgumentClassesFactory:
    """A factory to collect all Argument classes"""

    _creators: dict[str, type["profiles.HexrdPPScript_Arguments"]] = {}

    @classmethod
    def register(cls, klass: type["profiles.HexrdPPScript_Arguments"]) -> None:
        cls._creators[klass.profile_name] = klass

    @classmethod
    def get_registered(cls) -> list[str]:
        return list(cls._creators)

    @classmethod
    def get_registered_types(cls) -> tuple[type["profiles.HexrdPPScript_Arguments"], ...]:
        return tuple(cls._creators.values())

    @classmethod
    def get_args(cls, profile_name: str) -> type["profiles.HexrdPPScript_Arguments"]:
        creator = cls._creators.get(profile_name)
        if not creator:
            raise ValueError(f"Unknown preprocessing profile: {profile_name}")
        return creator


def autoregister(cls: type[_T]) -> type[_T]:
    """decorator that registers cls with ArgumentClassesFactory"""
    ArgumentClassesFactory.register(cls)
    return cls
