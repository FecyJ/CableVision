import os
import re
import yaml
from pathlib import Path

class Config:
    def __init__(self, config_path):
        self.config_path = Path(config_path)
        with open(self.config_path, 'r', encoding='utf-8') as file:
            self.config = yaml.safe_load(file)

    def _resolve_path(self, value):
        if not value:
            return ''

        def replace_default(match):
            env_name = match.group(1)
            default_value = match.group(2)
            return os.environ.get(env_name, default_value)

        expanded = re.sub(r'\$\{([^}:]+):-([^}]+)\}', replace_default, str(value))
        expanded = os.path.expandvars(os.path.expanduser(expanded))

        path = Path(expanded)
        if not path.is_absolute():
            path = (self.config_path.parent / path).resolve()
        return str(path)
    
    @property
    def camera_params(self):
        return self.config.get('camera', {})

    @property
    def model_weight(self):
        return self._resolve_path(self.config.get('paths', {}).get('model_weight', ''))

    @property
    def image_dir(self):
        return self._resolve_path(self.config.get('paths', {}).get('image_dir', ''))

    @property
    def depth_dir(self):
        return self._resolve_path(self.config.get('paths', {}).get('depth_dir', ''))
    
    @property
    def output_dir(self):
        return self._resolve_path(self.config.get('paths', {}).get('output_dir', ''))

    @property
    def algorithm_params(self):
        return self.config.get('algorithm', {})
    
    @property
    def depth_params(self):
        return self.config.get('depth', {})
