import yaml
from pathlib import Path

class Config:
    def __init__(self, config_path):
        self.config_path = Path(config_path)
        with open(self.config_path, 'r', encoding='utf-8') as file:
            self.config = yaml.safe_load(file)
    
    @property
    def camera_params(self):
        return self.config.get('camera', {})

    @property
    def model_weight(self):
        return self.config.get('paths', {}).get('model_weight', '')

    @property
    def image_dir(self):
        return self.config.get('paths', {}).get('image_dir', '')

    @property
    def depth_dir(self):
        return self.config.get('paths', {}).get('depth_dir', '')
    
    @property
    def output_dir(self):
        return self.config.get('paths', {}).get('output_dir', '')

    @property
    def algorithm_params(self):
        return self.config.get('algorithm', {})
    
    @property
    def img_width(self):
        return self.config.get('size', {}).get('input_width', 640)

    @property
    def img_height(self):
        return self.config.get('size', {}).get('input_height', 640)