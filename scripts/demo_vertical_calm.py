"""Same interactive stand, with an explicitly CALM-trained executor."""
import json
import hashlib
from pathlib import Path
import sys

from demo_vertical_hierarchy import main
from myo.vertical_calm_hierarchy import load_high


if __name__=='__main__':
    if '--controller' not in sys.argv and not any(a.startswith('--controller=') for a in sys.argv):
        manifest=json.loads(Path('runs/calm_vertical/stand.json').read_text())
        if hashlib.sha256(Path(manifest['controller']).read_bytes()).hexdigest()!=manifest['checkpoint_sha256']:
            raise ValueError('CALM demo manifest checkpoint identity mismatch')
        sys.argv.extend(['--controller',manifest['controller']])
    main(load_controller=load_high,title='CALM EXPERIMENT')
