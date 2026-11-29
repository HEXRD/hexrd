from typing import Any
import yaml


class HexrdPPScriptArgumentsDumper(yaml.Dumper):
    def ignore_aliases(self, data: Any) -> bool:
        """Write repeated values literally in generated detector configurations."""
        return True
